"""
Configuration settings for BabyCryNet project
"""
import os

# Audio processing parameters
AUDIO_CONFIG = {
    'sample_rate': 16000,  # YAMNet expects 16kHz
    'duration': 5.0,       # Maximum duration in seconds
    'hop_length': 512,     # For mel-spectrogram
    'n_fft': 2048,         # FFT window size
    'n_mels': 64,          # Number of mel bands
    'fmin': 0,             # Minimum frequency
    'fmax': 8000,          # Maximum frequency
}

# Model parameters
MODEL_CONFIG = {
    'yamnet_embedding_dim': 1024,  # YAMNet output dimension
    'num_classes': 4,              # Will be updated based on your data
    'class_names': ['hungry', 'sleepy', 'playful', 'pain'],  # Example classes
    'dropout_rate': 0.3,
    'learning_rate': 0.001,
    'batch_size': 32,
    'epochs': 100,
}

# Data parameters
DATA_CONFIG = {
    'train_split': 0.8,
    'val_split': 0.2,
    'min_clips_per_class': 50,
    'target_clips_per_class': 100,
}

# Augmentation parameters
AUGMENTATION_CONFIG = {
    'pitch_shift_range': 2,        # Semitones
    'time_stretch_range': 0.1,     # ±10%
    'noise_factor': 0.005,         # Background noise level
    'augmentation_prob': 0.5,      # Probability of applying augmentation
}

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, 'processed')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')

# Create directories if they don't exist
for directory in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, RESULTS_DIR]:
    os.makedirs(directory, exist_ok=True)
