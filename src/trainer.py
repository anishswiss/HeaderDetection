"""
Training script for table header detection using sequence labeling.
"""
import os
import yaml
import torch
import numpy as np
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import json
import torch

from src.model import TableHeaderClassifier
from src.data_processor import TableRowDataset


def collate_fn(batch):
    """Custom collate function to handle variable-length sequences and non-tensor fields."""
    # Stack tensor fields
    input_ids = torch.stack([item['input_ids'] for item in batch])
    attention_mask = torch.stack([item['attention_mask'] for item in batch])
    labels = torch.stack([item['labels'] for item in batch])
    
    # Keep non-tensor fields as lists
    row_boundaries = [item['row_boundaries'] for item in batch]
    original_rows = [item['original_rows'] for item in batch]
    original_labels = [item['original_labels'] for item in batch]
    
    return {
        'input_ids': input_ids,
        'attention_mask': attention_mask,
        'labels': labels,
        'row_boundaries': row_boundaries,
        'original_rows': original_rows,
        'original_labels': original_labels
    }


class HeaderDetectionTrainer:
    """Trainer for table header detection model."""
    
    def __init__(self, config_path: str = "config.yaml"):
        """Initialize trainer with configuration."""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Set random seed
        seed = int(self.config['training']['seed'])
        torch.manual_seed(seed)
        np.random.seed(seed)
        
        # Initialize tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config['model']['base_model']
        )
        
        # Initialize model
        self.model = TableHeaderClassifier(
            model_name=self.config['model']['base_model'],
            num_labels=int(self.config['model']['num_labels']),
            dropout=float(self.config['model']['dropout'])
        )
        
        # Move model to device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        print(f"Using device: {self.device}")
        print(f"Model: {self.config['model']['base_model']}")
    
    def _create_data_loader(self, data_file: str, shuffle: bool = False):
        """Create DataLoader for dataset."""
        dataset = TableRowDataset(
            data_file=data_file,
            tokenizer=self.tokenizer,
            max_length=int(self.config['model']['max_length']),
            max_rows_per_table=int(self.config['data']['max_rows_per_table']),
            row_truncation_length=int(self.config['data']['row_truncation_length'])
        )
        
        return DataLoader(
            dataset,
            batch_size=int(self.config['training']['batch_size']),
            shuffle=shuffle,
            num_workers=0,  # Set to 0 for Windows compatibility
            collate_fn=collate_fn
        )
    
    def _compute_metrics(self, predictions: np.ndarray, labels: np.ndarray):
        """Compute evaluation metrics."""
        # Flatten predictions and labels
        predictions_flat = predictions.flatten()
        labels_flat = labels.flatten()
        
        # Remove ignored indices (-100)
        mask = labels_flat != -100
        predictions_flat = predictions_flat[mask]
        labels_flat = labels_flat[mask]
        
        if len(predictions_flat) == 0:
            return {
                'accuracy': 0.0,
                'precision': 0.0,
                'recall': 0.0,
                'f1': 0.0
            }
        
        accuracy = accuracy_score(labels_flat, predictions_flat)
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels_flat,
            predictions_flat,
            average='weighted',
            zero_division=0
        )
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }
    
    def _compute_row_level_metrics(self, batch_results: list):
        """Compute metrics at row level (aggregating tokens per row)."""
        all_row_predictions = []
        all_row_labels = []
        
        for result in batch_results:
            logits = result['logits']  # [seq_length, num_labels]
            labels = result['labels']  # [seq_length]
            row_boundaries = result['row_boundaries']
            original_labels = result['original_labels']
            
            # Get predictions for each row
            row_predictions = []
            for start, end in row_boundaries:
                # Get tokens for this row (excluding special tokens)
                row_tokens = logits[start:end]
                if len(row_tokens) > 0:
                    # Average logits across tokens in row, then predict
                    # Convert to numpy if needed
                    if isinstance(row_tokens, np.ndarray):
                        row_logits = row_tokens.mean(axis=0)
                        row_pred = row_logits.argmax()
                    else:
                        row_logits = row_tokens.mean(dim=0)
                        row_pred = row_logits.argmax().item()
                    row_predictions.append(int(row_pred))
            
            # Match with original labels
            min_len = min(len(row_predictions), len(original_labels))
            all_row_predictions.extend(row_predictions[:min_len])
            all_row_labels.extend(original_labels[:min_len])
        
        if len(all_row_predictions) == 0:
            return {
                'row_accuracy': 0.0,
                'row_precision': 0.0,
                'row_recall': 0.0,
                'row_f1': 0.0
            }
        
        accuracy = accuracy_score(all_row_labels, all_row_predictions)
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_row_labels,
            all_row_predictions,
            average='weighted',
            zero_division=0
        )
        
        return {
            'row_accuracy': accuracy,
            'row_precision': precision,
            'row_recall': recall,
            'row_f1': f1
        }
    
    def evaluate(self, data_loader: DataLoader):
        """Evaluate model on validation/test set."""
        self.model.eval()
        total_loss = 0
        all_predictions = []
        all_labels = []
        batch_results = []
        
        with torch.no_grad():
            for batch in tqdm(data_loader, desc="Evaluating"):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                # Forward pass
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                
                loss = outputs['loss']
                logits = outputs['logits']
                
                total_loss += loss.item()
                
                # Get predictions
                predictions = logits.argmax(dim=-1).cpu().numpy()
                labels_np = labels.cpu().numpy()
                
                all_predictions.append(predictions)
                all_labels.append(labels_np)
                
                # Store for row-level metrics
                for i in range(len(batch['original_rows'])):
                    batch_results.append({
                        'logits': logits[i].cpu().numpy(),
                        'labels': labels_np[i],
                        'row_boundaries': batch['row_boundaries'][i],
                        'original_labels': batch['original_labels'][i]
                    })
        
        # Compute metrics
        all_predictions = np.concatenate(all_predictions, axis=0)
        all_labels = np.concatenate(all_labels, axis=0)
        
        token_metrics = self._compute_metrics(all_predictions, all_labels)
        row_metrics = self._compute_row_level_metrics(batch_results)
        
        avg_loss = total_loss / len(data_loader)
        
        metrics = {
            'loss': avg_loss,
            **token_metrics,
            **row_metrics
        }
        
        return metrics
    
    def train(self):
        """Train the model."""
        # Create data loaders
        train_loader = self._create_data_loader(
            self.config['data']['train_file'],
            shuffle=True
        )
        val_loader = self._create_data_loader(
            self.config['data']['val_file'],
            shuffle=False
        )
        
        # Setup optimizer
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=float(self.config['training']['learning_rate']),
            weight_decay=float(self.config['training']['weight_decay'])
        )
        
        # Setup learning rate scheduler
        total_steps = len(train_loader) * int(self.config['training']['num_epochs'])
        warmup_steps = int(self.config['training']['warmup_steps'])
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )
        
        # Create output directory
        os.makedirs(self.config['training']['output_dir'], exist_ok=True)
        
        # Training loop
        global_step = 0
        best_f1 = 0
        
        for epoch in range(int(self.config['training']['num_epochs'])):
            self.model.train()
            total_loss = 0
            
            progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{self.config['training']['num_epochs']}")
            
            for batch in progress_bar:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                # Forward pass
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                
                loss = outputs['loss']
                
                # Backward pass
                loss.backward()
                
                # Gradient accumulation
                if (global_step + 1) % int(self.config['training']['gradient_accumulation_steps']) == 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                
                total_loss += loss.item()
                global_step += 1
                
                # Logging
                if global_step % int(self.config['training']['logging_steps']) == 0:
                    avg_loss = total_loss / self.config['training']['logging_steps']
                    progress_bar.set_postfix({'loss': avg_loss})
                    total_loss = 0
                
                # Evaluation
                if global_step % int(self.config['training']['eval_steps']) == 0:
                    metrics = self.evaluate(val_loader)
                    print(f"\nStep {global_step} - Validation Metrics:")
                    print(f"  Loss: {metrics['loss']:.4f}")
                    print(f"  Token Accuracy: {metrics['accuracy']:.4f}")
                    print(f"  Row Accuracy: {metrics['row_accuracy']:.4f}")
                    print(f"  Row F1: {metrics['row_f1']:.4f}")
                    
                    # Save best model
                    if metrics['row_f1'] > best_f1:
                        best_f1 = metrics['row_f1']
                        self.save_model(os.path.join(self.config['training']['output_dir'], 'best_model'))
                        print(f"  Saved best model (F1: {best_f1:.4f})")
                    
                    self.model.train()
                
                # Save checkpoint
                if global_step % int(self.config['training']['save_steps']) == 0:
                    checkpoint_dir = os.path.join(
                        self.config['training']['output_dir'],
                        f'checkpoint-{global_step}'
                    )
                    self.save_model(checkpoint_dir)
            
            # End of epoch evaluation
            print(f"\nEpoch {epoch+1} completed")
            metrics = self.evaluate(val_loader)
            print(f"Validation Metrics:")
            for key, value in metrics.items():
                print(f"  {key}: {value:.4f}")
        
        # Save final model
        self.save_model(os.path.join(self.config['training']['output_dir'], 'final_model'))
        print("\nTraining completed!")
    
    def save_model(self, save_path: str):
        """Save model and tokenizer."""
        os.makedirs(save_path, exist_ok=True)
        
        # Save model state
        torch.save(self.model.state_dict(), os.path.join(save_path, 'pytorch_model.bin'))
        
        # Save tokenizer
        self.tokenizer.save_pretrained(save_path)
        
        # Save config
        with open(os.path.join(save_path, 'config.json'), 'w') as f:
            json.dump({
                'model_name': self.config['model']['base_model'],
                'num_labels': self.config['model']['num_labels'],
                'dropout': self.config['model']['dropout']
            }, f, indent=2)


if __name__ == "__main__":
    trainer = HeaderDetectionTrainer()
    trainer.train()

