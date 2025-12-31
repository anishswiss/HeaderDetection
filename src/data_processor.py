"""
Data processing utilities for sequence labeling of table rows.
Each table is treated as a sequence where each row is a token.
"""
import json
import torch
from typing import List, Dict, Tuple, Optional
from transformers import AutoTokenizer
from torch.utils.data import Dataset
import numpy as np


class TableRowDataset(Dataset):
    """
    Dataset for sequence labeling where each table is a sequence of rows.
    Each row is labeled as HEADER (1) or DATA (0).
    """
    
    def __init__(
        self,
        data_file: str,
        tokenizer: AutoTokenizer,
        max_length: int = 512,
        max_rows_per_table: int = 100,
        row_truncation_length: int = 200
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.max_rows_per_table = max_rows_per_table
        self.row_truncation_length = row_truncation_length
        
        # Load data
        self.examples = self._load_data(data_file)
        
    def _load_data(self, data_file: str) -> List[Dict]:
        """Load data from JSONL file."""
        examples = []
        with open(data_file, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    examples.append(json.loads(line))
        return examples
    
    def _truncate_row(self, row_text: str) -> str:
        """Truncate row text if too long."""
        if len(row_text) > self.row_truncation_length:
            return row_text[:self.row_truncation_length] + "..."
        return row_text
    
    def _tokenize_rows(self, rows: List[str]) -> Dict:
        """
        Tokenize each row separately and combine.
        Returns tokenized input with special tokens.
        """
        # Truncate rows if table is too large
        if len(rows) > self.max_rows_per_table:
            rows = rows[:self.max_rows_per_table]
        
        # Truncate individual row text
        rows = [self._truncate_row(row) for row in rows]
        
        # Tokenize each row
        # We'll use a special approach: tokenize each row and combine with separators
        all_input_ids = []
        all_attention_mask = []
        row_boundaries = []  # Track which tokens belong to which row
        
        # Add CLS token
        cls_token = self.tokenizer.cls_token_id
        all_input_ids.append(cls_token)
        all_attention_mask.append(1)
        current_row = -1
        
        for row_idx, row_text in enumerate(rows):
            # Tokenize this row
            encoded = self.tokenizer(
                row_text,
                add_special_tokens=False,
                truncation=True,
                max_length=self.max_length // len(rows) if len(rows) > 0 else 50,
                padding=False,
                return_attention_mask=True
            )
            
            row_start = len(all_input_ids)
            all_input_ids.extend(encoded['input_ids'])
            all_attention_mask.extend(encoded['attention_mask'])
            row_end = len(all_input_ids)
            
            row_boundaries.append((row_start, row_end))
            
            # Add SEP token between rows (except after last row)
            if row_idx < len(rows) - 1:
                sep_token = self.tokenizer.sep_token_id
                all_input_ids.append(sep_token)
                all_attention_mask.append(1)
        
        # Add final SEP token
        sep_token = self.tokenizer.sep_token_id
        all_input_ids.append(sep_token)
        all_attention_mask.append(1)
        
        # Truncate if exceeds max_length
        if len(all_input_ids) > self.max_length:
            all_input_ids = all_input_ids[:self.max_length]
            all_attention_mask = all_attention_mask[:self.max_length]
            # Adjust row boundaries
            row_boundaries = [
                (start, min(end, self.max_length))
                for start, end in row_boundaries
                if start < self.max_length
            ]
        
        # Pad to max_length
        padding_length = self.max_length - len(all_input_ids)
        all_input_ids.extend([self.tokenizer.pad_token_id] * padding_length)
        all_attention_mask.extend([0] * padding_length)
        
        return {
            'input_ids': all_input_ids,
            'attention_mask': all_attention_mask,
            'row_boundaries': row_boundaries
        }
    
    def _create_labels(self, labels: List[int], row_boundaries: List[Tuple[int, int]]) -> List[int]:
        """
        Create token-level labels from row-level labels.
        Each token in a row gets the same label as the row.
        Special tokens (CLS, SEP, PAD) get label -100 (ignored in loss).
        """
        token_labels = [-100] * self.max_length  # Initialize with ignore index
        
        for row_idx, (start, end) in enumerate(row_boundaries):
            if row_idx < len(labels):
                label = labels[row_idx]
                # Assign label to all tokens in this row
                for token_idx in range(start, min(end, self.max_length)):
                    token_labels[token_idx] = label
        
        return token_labels
    
    def __len__(self):
        return len(self.examples)
    
    def __getitem__(self, idx):
        example = self.examples[idx]
        
        # Extract rows and labels
        rows = example['rows']  # List of row text strings
        labels = example['labels']  # List of 0 (DATA) or 1 (HEADER)
        
        # Ensure labels match number of rows
        if len(labels) != len(rows):
            # Pad or truncate labels
            if len(labels) < len(rows):
                labels.extend([0] * (len(rows) - len(labels)))  # Default to DATA
            else:
                labels = labels[:len(rows)]
        
        # Tokenize rows
        tokenized = self._tokenize_rows(rows)
        
        # Create token-level labels
        token_labels = self._create_labels(
            labels,
            tokenized['row_boundaries']
        )
        
        return {
            'input_ids': torch.tensor(tokenized['input_ids'], dtype=torch.long),
            'attention_mask': torch.tensor(tokenized['attention_mask'], dtype=torch.long),
            'labels': torch.tensor(token_labels, dtype=torch.long),
            'row_boundaries': tokenized['row_boundaries'],  # For evaluation
            'original_rows': rows,  # For evaluation
            'original_labels': labels  # For evaluation
        }

