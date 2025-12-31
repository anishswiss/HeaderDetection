# Table Header Detection - Training Pipeline

Sequence labeling model for detecting table headers in text extracted from tables (Camelot or OCR).

## Architecture

- **Model Type**: Token Classification (Sequence Labeling)
- **Base Model**: DistilBERT/RoBERTa/BERT (configurable)
- **Task**: Each table row is treated as a sequence element, labeled as HEADER (1) or DATA (0)

## Project Structure

```
.
├── config.yaml                    # Training configuration
├── requirements.txt               # Python dependencies
├── scripts/                       # Training scripts
│   ├── train.py                  # Main training script
│   └── prepare_training_data.py  # Data preparation script
├── src/
│   ├── model.py                  # Model architecture
│   ├── data_processor.py         # Dataset and data processing
│   ├── trainer.py                # Training loop and evaluation
│   └── train/                    # Training data
│       ├── training_data.jsonl
│       ├── val_data.jsonl
│       └── test_data.jsonl
└── models/                        # Trained models
    └── header_detector/
```

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Prepare data files in JSONL format (see Data Format section below)

3. Update `config.yaml` with your paths and hyperparameters

## Data Format

Each line in the JSONL file should be a JSON object with:
- `rows`: List of row text strings (each row is one element)
- `labels`: List of integers (0 = DATA, 1 = HEADER), one per row

Example:
```json
{"rows": ["Product Name | Price | Quantity", "Apple | $1.00 | 10", "Banana | $0.50 | 20"], "labels": [1, 0, 0]}
```

## Training

1. Prepare training data:
```bash
python scripts/prepare_training_data.py
```

2. Run training:
```bash
python scripts/train.py
```

Or with custom config:
```bash
python scripts/train.py custom_config.yaml
```

## Configuration

Key parameters in `config.yaml`:
- `model.base_model`: Base transformer model (distilbert-base-uncased, roberta-base, etc.)
- `training.num_epochs`: Number of training epochs
- `training.batch_size`: Batch size
- `training.learning_rate`: Learning rate
- `data.max_rows_per_table`: Maximum rows to process per table
- `data.row_truncation_length`: Max characters per row

## Model Output

Trained models are saved in `./models/header_detector/`:
- `best_model/`: Best model based on validation F1 score
- `final_model/`: Final model after all epochs
- `checkpoint-*/`: Intermediate checkpoints

