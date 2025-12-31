"""
Main training script for table header detection.
"""
import sys
import os
from pathlib import Path

# Add parent directory to path to allow imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.trainer import HeaderDetectionTrainer


def main():
    """Main training function."""
    # Get config path relative to project root
    project_root = Path(__file__).parent.parent
    config_path = sys.argv[1] if len(sys.argv) > 1 else str(project_root / "config.yaml")
    
    # If relative path provided, make it relative to project root
    if not os.path.isabs(config_path):
        config_path = str(project_root / config_path)
    
    print("=" * 50)
    print("Table Header Detection - Training Pipeline")
    print("=" * 50)
    
    trainer = HeaderDetectionTrainer(config_path=config_path)
    trainer.train()


if __name__ == "__main__":
    main()

