#!/usr/bin/env python3
"""
Training script for BabyCryNet
"""
import os
import sys
import argparse
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.models.trainer import BabyCryTrainer
from src.config.config import MODEL_CONFIG, DATA_CONFIG
from src.utils.helpers import setup_logging, print_dataset_summary, create_data_summary


def main():
    parser = argparse.ArgumentParser(description='Train BabyCryNet model')
    parser.add_argument('--data_dir', type=str, required=True,
                       help='Path to dataset directory')
    parser.add_argument('--epochs', type=int, default=MODEL_CONFIG['epochs'],
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=MODEL_CONFIG['batch_size'],
                       help='Batch size for training')
    parser.add_argument('--learning_rate', type=float, default=MODEL_CONFIG['learning_rate'],
                       help='Learning rate')
    parser.add_argument('--class_names', nargs='+', default=MODEL_CONFIG['class_names'],
                       help='List of class names')
    parser.add_argument('--log_level', type=str, default='INFO',
                       choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       help='Logging level')
    
    args = parser.parse_args()
    
    # Setup logging
    logger = setup_logging(args.log_level)
    logger.info("Starting BabyCryNet training")
    
    # Validate data directory
    if not os.path.exists(args.data_dir):
        logger.error(f"Data directory does not exist: {args.data_dir}")
        return 1
    
    # Create dataset summary
    logger.info("Creating dataset summary...")
    summary = create_data_summary(args.data_dir)
    print_dataset_summary(summary)
    
    # Validate dataset
    if summary['total_files'] == 0:
        logger.error("No audio files found in dataset directory")
        return 1
    
    # Check minimum files per class
    min_files = DATA_CONFIG['min_clips_per_class']
    for class_name, count in summary['class_distribution'].items():
        if count < min_files:
            logger.warning(f"Class '{class_name}' has only {count} files (minimum: {min_files})")
    
    # Initialize trainer
    logger.info("Initializing trainer...")
    trainer = BabyCryTrainer(args.data_dir, args.class_names)
    
    # Setup model
    logger.info("Setting up model...")
    trainer.setup_model()
    
    # Update model config with command line arguments
    MODEL_CONFIG['epochs'] = args.epochs
    MODEL_CONFIG['batch_size'] = args.batch_size
    MODEL_CONFIG['learning_rate'] = args.learning_rate
    
    # Train model
    logger.info("Starting training...")
    try:
        history = trainer.train(epochs=args.epochs)
        logger.info("Training completed successfully!")
        
        # Evaluate model
        logger.info("Evaluating model...")
        evaluation_results = trainer.evaluate_model()
        
        logger.info(f"Final test accuracy: {evaluation_results['test_accuracy']:.4f}")
        logger.info(f"Training results saved to: {trainer.run_dir}")
        
        return 0
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        return 1


if __name__ == "__main__":
    exit(main())
