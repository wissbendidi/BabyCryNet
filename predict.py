#!/usr/bin/env python3
"""
Prediction script for BabyCryNet
"""
import os
import sys
import argparse
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.models.inference import BabyCryInference
from src.config.config import MODEL_CONFIG
from src.utils.helpers import setup_logging, save_json


def main():
    parser = argparse.ArgumentParser(description='Predict baby cry sounds using BabyCryNet')
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to trained model')
    parser.add_argument('--audio_file', type=str,
                       help='Path to single audio file for prediction')
    parser.add_argument('--audio_dir', type=str,
                       help='Path to directory containing audio files')
    parser.add_argument('--output_file', type=str,
                       help='Path to save prediction results')
    parser.add_argument('--class_names', nargs='+', default=MODEL_CONFIG['class_names'],
                       help='List of class names')
    parser.add_argument('--log_level', type=str, default='INFO',
                       choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       help='Logging level')
    
    args = parser.parse_args()
    
    # Setup logging
    logger = setup_logging(args.log_level)
    logger.info("Starting BabyCryNet prediction")
    
    # Validate model path
    if not os.path.exists(args.model_path):
        logger.error(f"Model file does not exist: {args.model_path}")
        return 1
    
    # Initialize inference
    logger.info("Loading model...")
    inference = BabyCryInference(args.model_path, args.class_names)
    
    if inference.model is None:
        logger.error("Failed to load model")
        return 1
    
    # Get model info
    model_info = inference.get_model_info()
    logger.info(f"Model loaded: {model_info['num_classes']} classes")
    logger.info(f"Classes: {model_info['class_names']}")
    
    results = []
    
    # Single file prediction
    if args.audio_file:
        if not os.path.exists(args.audio_file):
            logger.error(f"Audio file does not exist: {args.audio_file}")
            return 1
        
        logger.info(f"Predicting: {args.audio_file}")
        result = inference.predict_from_file(args.audio_file)
        results.append(result)
        
        if 'error' in result:
            logger.error(f"Prediction failed: {result['error']}")
        else:
            logger.info(f"Predicted: {result['predicted_class']} (confidence: {result['confidence']:.3f})")
    
    # Directory prediction
    elif args.audio_dir:
        if not os.path.exists(args.audio_dir):
            logger.error(f"Audio directory does not exist: {args.audio_dir}")
            return 1
        
        # Find all audio files
        audio_files = []
        for ext in ['*.wav', '*.mp3', '*.flac', '*.m4a', '*.ogg']:
            audio_files.extend(Path(args.audio_dir).glob(f"**/{ext}"))
        
        if not audio_files:
            logger.error("No audio files found in directory")
            return 1
        
        logger.info(f"Found {len(audio_files)} audio files")
        
        # Predict all files
        for audio_file in audio_files:
            logger.info(f"Predicting: {audio_file}")
            result = inference.predict_from_file(str(audio_file))
            results.append(result)
            
            if 'error' in result:
                logger.warning(f"Prediction failed for {audio_file}: {result['error']}")
            else:
                logger.info(f"  -> {result['predicted_class']} (confidence: {result['confidence']:.3f})")
    
    else:
        logger.error("Either --audio_file or --audio_dir must be specified")
        return 1
    
    # Save results
    if args.output_file:
        logger.info(f"Saving results to: {args.output_file}")
        save_json(results, args.output_file)
    
    # Print summary
    successful_predictions = [r for r in results if 'error' not in r]
    failed_predictions = [r for r in results if 'error' in r]
    
    logger.info(f"Prediction Summary:")
    logger.info(f"  Total files: {len(results)}")
    logger.info(f"  Successful: {len(successful_predictions)}")
    logger.info(f"  Failed: {len(failed_predictions)}")
    
    if successful_predictions:
        # Show class distribution
        class_counts = {}
        for result in successful_predictions:
            class_name = result['predicted_class']
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
        
        logger.info("Prediction distribution:")
        for class_name, count in class_counts.items():
            logger.info(f"  {class_name}: {count} files")
    
    return 0


if __name__ == "__main__":
    exit(main())
