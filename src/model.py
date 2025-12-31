"""
Model architecture for sequence labeling of table rows.
Uses a transformer base model with a token classification head.
"""
import torch
import torch.nn as nn
from transformers import AutoModel, AutoConfig
from typing import Optional


class TableHeaderClassifier(nn.Module):
    """
    Token classification model for detecting table headers.
    Each row in a table is treated as a sequence element.
    """
    
    def __init__(
        self,
        model_name: str = "distilbert-base-uncased",
        num_labels: int = 2,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.config = AutoConfig.from_pretrained(model_name)
        self.base_model = AutoModel.from_pretrained(model_name)
        
        # Token classification head
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.config.hidden_size, num_labels)
        
        # Initialize classifier weights
        self.classifier.weight.data.normal_(mean=0.0, std=0.02)
        self.classifier.bias.data.zero_()
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None
    ):
        """
        Forward pass.
        
        Args:
            input_ids: Token IDs [batch_size, seq_length]
            attention_mask: Attention mask [batch_size, seq_length]
            labels: Token-level labels [batch_size, seq_length] (optional)
        
        Returns:
            loss: Cross-entropy loss (if labels provided)
            logits: Classification logits [batch_size, seq_length, num_labels]
        """
        # Get base model outputs
        outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        # Get sequence output (hidden states)
        sequence_output = outputs.last_hidden_state  # [batch_size, seq_length, hidden_size]
        
        # Apply dropout
        sequence_output = self.dropout(sequence_output)
        
        # Classification head
        logits = self.classifier(sequence_output)  # [batch_size, seq_length, num_labels]
        
        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
            # Reshape for loss calculation
            loss = loss_fct(
                logits.view(-1, logits.size(-1)),
                labels.view(-1)
            )
        
        return {
            'loss': loss,
            'logits': logits
        }

