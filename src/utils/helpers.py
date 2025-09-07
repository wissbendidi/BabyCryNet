"""
Helper utilities for BabyCryNet
"""
import os
import json
import pickle
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional
from datetime import datetime
import logging


def setup_logging(log_level: str = "INFO", log_file: str = None) -> logging.Logger:
    """
    Setup logging configuration
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
        log_file: Optional log file path
        
    Returns:
        Configured logger
    """
    logger = logging.getLogger('BabyCryNet')
    logger.setLevel(getattr(logging, log_level.upper()))
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler (if specified)
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def save_json(data: Dict, file_path: str) -> bool:
    """
    Save data to JSON file
    
    Args:
        data: Data to save
        file_path: Output file path
        
    Returns:
        True if successful, False otherwise
    """
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, 'w') as f:
            json.dump(data, f, indent=2)
        return True
    except Exception as e:
        print(f"Error saving JSON file {file_path}: {e}")
        return False


def load_json(file_path: str) -> Optional[Dict]:
    """
    Load data from JSON file
    
    Args:
        file_path: Input file path
        
    Returns:
        Loaded data or None if error
    """
    try:
        with open(file_path, 'r') as f:
            return json.load(f)
    except Exception as e:
        print(f"Error loading JSON file {file_path}: {e}")
        return None


def save_pickle(data: Any, file_path: str) -> bool:
    """
    Save data to pickle file
    
    Args:
        data: Data to save
        file_path: Output file path
        
    Returns:
        True if successful, False otherwise
    """
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, 'wb') as f:
            pickle.dump(data, f)
        return True
    except Exception as e:
        print(f"Error saving pickle file {file_path}: {e}")
        return False


def load_pickle(file_path: str) -> Optional[Any]:
    """
    Load data from pickle file
    
    Args:
        file_path: Input file path
        
    Returns:
        Loaded data or None if error
    """
    try:
        with open(file_path, 'rb') as f:
            return pickle.load(f)
    except Exception as e:
        print(f"Error loading pickle file {file_path}: {e}")
        return None


def create_timestamp() -> str:
    """
    Create timestamp string
    
    Returns:
        Timestamp string in format YYYYMMDD_HHMMSS
    """
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def ensure_directory(directory_path: str) -> bool:
    """
    Ensure directory exists, create if it doesn't
    
    Args:
        directory_path: Directory path
        
    Returns:
        True if successful, False otherwise
    """
    try:
        os.makedirs(directory_path, exist_ok=True)
        return True
    except Exception as e:
        print(f"Error creating directory {directory_path}: {e}")
        return False


def get_file_size_mb(file_path: str) -> float:
    """
    Get file size in MB
    
    Args:
        file_path: File path
        
    Returns:
        File size in MB
    """
    try:
        size_bytes = os.path.getsize(file_path)
        return size_bytes / (1024 * 1024)
    except Exception as e:
        print(f"Error getting file size for {file_path}: {e}")
        return 0.0


def validate_audio_file(file_path: str, supported_formats: List[str] = None) -> bool:
    """
    Validate audio file format and existence
    
    Args:
        file_path: Path to audio file
        supported_formats: List of supported file extensions
        
    Returns:
        True if valid, False otherwise
    """
    if supported_formats is None:
        supported_formats = ['.wav', '.mp3', '.flac', '.m4a', '.ogg']
    
    if not os.path.exists(file_path):
        return False
    
    file_ext = os.path.splitext(file_path)[1].lower()
    return file_ext in supported_formats


def calculate_audio_duration(file_path: str) -> float:
    """
    Calculate audio file duration in seconds
    
    Args:
        file_path: Path to audio file
        
    Returns:
        Duration in seconds
    """
    try:
        import librosa
        duration = librosa.get_duration(filename=file_path)
        return duration
    except Exception as e:
        print(f"Error calculating duration for {file_path}: {e}")
        return 0.0


def normalize_audio(audio: np.ndarray) -> np.ndarray:
    """
    Normalize audio to [-1, 1] range
    
    Args:
        audio: Input audio array
        
    Returns:
        Normalized audio array
    """
    if np.max(np.abs(audio)) == 0:
        return audio
    
    return audio / np.max(np.abs(audio))


def calculate_snr(signal: np.ndarray, noise: np.ndarray) -> float:
    """
    Calculate Signal-to-Noise Ratio
    
    Args:
        signal: Signal array
        noise: Noise array
        
    Returns:
        SNR in dB
    """
    signal_power = np.mean(signal ** 2)
    noise_power = np.mean(noise ** 2)
    
    if noise_power == 0:
        return float('inf')
    
    snr = 10 * np.log10(signal_power / noise_power)
    return snr


def create_data_summary(dataset_path: str) -> Dict[str, Any]:
    """
    Create summary of dataset
    
    Args:
        dataset_path: Path to dataset directory
        
    Returns:
        Dictionary with dataset summary
    """
    summary = {
        'total_files': 0,
        'total_duration': 0.0,
        'class_distribution': {},
        'file_formats': {},
        'average_duration': 0.0,
        'min_duration': float('inf'),
        'max_duration': 0.0
    }
    
    if not os.path.exists(dataset_path):
        return summary
    
    durations = []
    
    for root, dirs, files in os.walk(dataset_path):
        for file in files:
            if file.lower().endswith(('.wav', '.mp3', '.flac', '.m4a', '.ogg')):
                file_path = os.path.join(root, file)
                class_name = os.path.basename(root)
                
                # Update counters
                summary['total_files'] += 1
                
                if class_name not in summary['class_distribution']:
                    summary['class_distribution'][class_name] = 0
                summary['class_distribution'][class_name] += 1
                
                # File format
                file_ext = os.path.splitext(file)[1].lower()
                if file_ext not in summary['file_formats']:
                    summary['file_formats'][file_ext] = 0
                summary['file_formats'][file_ext] += 1
                
                # Duration
                duration = calculate_audio_duration(file_path)
                durations.append(duration)
                summary['total_duration'] += duration
                summary['min_duration'] = min(summary['min_duration'], duration)
                summary['max_duration'] = max(summary['max_duration'], duration)
    
    if durations:
        summary['average_duration'] = np.mean(durations)
    
    if summary['min_duration'] == float('inf'):
        summary['min_duration'] = 0.0
    
    return summary


def format_duration(seconds: float) -> str:
    """
    Format duration in seconds to human-readable string
    
    Args:
        seconds: Duration in seconds
        
    Returns:
        Formatted duration string
    """
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.1f}m"
    else:
        hours = seconds / 3600
        return f"{hours:.1f}h"


def print_dataset_summary(summary: Dict[str, Any]):
    """
    Print formatted dataset summary
    
    Args:
        summary: Dataset summary dictionary
    """
    print("Dataset Summary")
    print("=" * 50)
    print(f"Total files: {summary['total_files']}")
    print(f"Total duration: {format_duration(summary['total_duration'])}")
    print(f"Average duration: {format_duration(summary['average_duration'])}")
    print(f"Duration range: {format_duration(summary['min_duration'])} - {format_duration(summary['max_duration'])}")
    
    print("\nClass Distribution:")
    for class_name, count in summary['class_distribution'].items():
        print(f"  {class_name}: {count} files")
    
    print("\nFile Formats:")
    for format_ext, count in summary['file_formats'].items():
        print(f"  {format_ext}: {count} files")
