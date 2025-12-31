"""
Prepare training data from labeled tables.
Combines all labeled tables and splits into train/val/test sets.
"""
import json
import random
import sys
from pathlib import Path

# Add parent directory to path to allow imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_preparation import combine_tables_for_training


def split_data(
    input_file: str,
    train_file: str,
    val_file: str,
    test_file: str,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42
):
    """
    Split JSONL data into train/val/test sets.
    
    Args:
        input_file: Input JSONL file with all examples
        train_file: Output file for training set
        val_file: Output file for validation set
        test_file: Output file for test set
        train_ratio: Proportion for training (default 0.7)
        val_ratio: Proportion for validation (default 0.15)
        test_ratio: Proportion for test (default 0.15)
        seed: Random seed for reproducibility
    """
    # Load all examples
    examples = []
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                examples.append(json.loads(line))
    
    print(f"\nLoaded {len(examples)} examples from {input_file}")
    
    # Shuffle with seed
    random.seed(seed)
    random.shuffle(examples)
    
    # Calculate split indices
    total = len(examples)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)
    
    train_examples = examples[:train_end]
    val_examples = examples[train_end:val_end]
    test_examples = examples[val_end:]
    
    # Save splits
    def save_examples(examples, output_file):
        with open(output_file, 'w', encoding='utf-8') as f:
            for example in examples:
                json.dump(example, f, ensure_ascii=False)
                f.write('\n')
    
    save_examples(train_examples, train_file)
    save_examples(val_examples, val_file)
    save_examples(test_examples, test_file)
    
    print(f"\nSplit data:")
    print(f"  Training: {len(train_examples)} examples -> {train_file}")
    print(f"  Validation: {len(val_examples)} examples -> {val_file}")
    print(f"  Test: {len(test_examples)} examples -> {test_file}")


def main():
    """Main function to prepare training data."""
    # Get project root for relative paths
    project_root = Path(__file__).parent.parent
    
    # Paths relative to project root
    extracted_tables_dir = str(project_root / "src" / "train" / "extracted_tables")
    combined_file = str(project_root / "src" / "train" / "all_data.jsonl")
    train_file = str(project_root / "src" / "train" / "training_data.jsonl")
    val_file = str(project_root / "src" / "train" / "val_data.jsonl")
    test_file = str(project_root / "src" / "train" / "test_data.jsonl")
    
    print("=" * 60)
    print("Preparing Training Data")
    print("=" * 60)
    
    # Step 1: Combine all labeled tables
    print("\nStep 1: Combining labeled tables...")
    combine_tables_for_training(
        extracted_tables_dir=extracted_tables_dir,
        output_file=combined_file
    )
    
    # Step 2: Split into train/val/test
    print("\nStep 2: Splitting into train/val/test sets...")
    split_data(
        input_file=combined_file,
        train_file=train_file,
        val_file=val_file,
        test_file=test_file,
        train_ratio=0.7,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=42
    )
    
    print("\n" + "=" * 60)
    print("Training data preparation complete!")
    print("=" * 60)
    print(f"\nNext step: Run training with:")
    print(f"  python scripts/train.py")


if __name__ == "__main__":
    main()

