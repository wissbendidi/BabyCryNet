"""
Dataset management and data loading utilities for BabyCryNet
"""
import os
import pandas as pd
import numpy as np
import tensorflow as tf
from typing import Tuple, List, Dict
from .audio_processor import AudioProcessor
from .augmentation import AudioAugmentation
from ..config.config import DATA_CONFIG, AUDIO_CONFIG


class BabyCryDataset:
    """Dataset class for managing baby cry audio data"""
    
    def __init__(self, data_dir: str, class_names: List[str] = None):
        self.data_dir = data_dir
        self.class_names = class_names or ['hungry', 'sleepy', 'playful', 'pain']
        self.num_classes = len(self.class_names)
        self.audio_processor = AudioProcessor()
        self.augmentation = AudioAugmentation()
        
        # Data storage
        self.metadata = pd.DataFrame()
        self.features = {}
        
    def scan_data_directory(self) -> pd.DataFrame:
        """
        Scan data directory and create metadata DataFrame
        
        Returns:
            DataFrame with file paths and labels
        """
        metadata = []
        
        for class_idx, class_name in enumerate(self.class_names):
            class_dir = os.path.join(self.data_dir, class_name)
            
            if not os.path.exists(class_dir):
                print(f"Warning: Directory {class_dir} does not exist")
                continue
            
            # Get all audio files in class directory
            audio_files = []
            for ext in ['*.wav', '*.mp3', '*.flac', '*.m4a']:
                audio_files.extend(
                    [f for f in os.listdir(class_dir) if f.lower().endswith(ext.replace('*', ''))]
                )
            
            # Create metadata entries
            for audio_file in audio_files:
                file_path = os.path.join(class_dir, audio_file)
                metadata.append({
                    'file_path': file_path,
                    'class_name': class_name,
                    'class_idx': class_idx,
                    'filename': audio_file
                })
        
        self.metadata = pd.DataFrame(metadata)
        return self.metadata
    
    def load_and_process_data(self, use_augmentation: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load and process all audio files
        
        Args:
            use_augmentation: Whether to apply data augmentation
            
        Returns:
            Tuple of (features, labels)
        """
        if self.metadata.empty:
            self.scan_data_directory()
        
        features = []
        labels = []
        
        print(f"Processing {len(self.metadata)} audio files...")
        
        for idx, row in self.metadata.iterrows():
            try:
                # Load and process audio
                audio_data = self.audio_processor.process_audio_file(row['file_path'])
                
                if audio_data is None:
                    continue
                
                # Extract YAMNet features (simplified - you'll need the actual YAMNet model)
                # For now, we'll use mel-spectrogram as features
                features.append(audio_data['mel_spectrogram'].flatten())
                labels.append(row['class_idx'])
                
                # Apply augmentation if requested
                if use_augmentation:
                    augmented_versions = self.augmentation.apply_multiple_augmentations(
                        audio_data['waveform'], 
                        audio_data['sample_rate'],
                        num_augmentations=2
                    )
                    
                    for aug_audio in augmented_versions:
                        aug_data = self.audio_processor.extract_mel_spectrogram(aug_audio)
                        features.append(aug_data.flatten())
                        labels.append(row['class_idx'])
                
            except Exception as e:
                print(f"Error processing {row['file_path']}: {e}")
                continue
        
        return np.array(features), np.array(labels)
    
    def create_tf_dataset(self, batch_size: int = 32, use_augmentation: bool = True) -> tf.data.Dataset:
        """
        Create TensorFlow dataset
        
        Args:
            batch_size: Batch size for dataset
            use_augmentation: Whether to apply data augmentation
            
        Returns:
            TensorFlow dataset
        """
        features, labels = self.load_and_process_data(use_augmentation)
        
        # Create dataset
        dataset = tf.data.Dataset.from_tensor_slices((features, labels))
        dataset = dataset.batch(batch_size)
        dataset = dataset.prefetch(tf.data.AUTOTUNE)
        
        return dataset
    
    def train_test_split(self, test_size: float = 0.2, random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Split metadata into train and test sets
        
        Args:
            test_size: Proportion of data for testing
            random_state: Random seed for reproducibility
            
        Returns:
            Tuple of (train_metadata, test_metadata)
        """
        if self.metadata.empty:
            self.scan_data_directory()
        
        # Stratified split to maintain class distribution
        train_metadata = []
        test_metadata = []
        
        for class_name in self.class_names:
            class_data = self.metadata[self.metadata['class_name'] == class_name]
            
            if len(class_data) == 0:
                continue
            
            # Shuffle and split
            class_data = class_data.sample(frac=1, random_state=random_state)
            split_idx = int(len(class_data) * (1 - test_size))
            
            train_metadata.append(class_data.iloc[:split_idx])
            test_metadata.append(class_data.iloc[split_idx:])
        
        train_df = pd.concat(train_metadata, ignore_index=True)
        test_df = pd.concat(test_metadata, ignore_index=True)
        
        return train_df, test_df
    
    def get_class_distribution(self) -> Dict[str, int]:
        """
        Get distribution of classes in dataset
        
        Returns:
            Dictionary with class names and counts
        """
        if self.metadata.empty:
            self.scan_data_directory()
        
        return self.metadata['class_name'].value_counts().to_dict()
    
    def validate_dataset(self) -> Dict[str, any]:
        """
        Validate dataset and return statistics
        
        Returns:
            Dictionary with validation results
        """
        if self.metadata.empty:
            self.scan_data_directory()
        
        stats = {
            'total_files': len(self.metadata),
            'class_distribution': self.get_class_distribution(),
            'missing_files': [],
            'invalid_files': []
        }
        
        # Check for missing files
        for idx, row in self.metadata.iterrows():
            if not os.path.exists(row['file_path']):
                stats['missing_files'].append(row['file_path'])
        
        # Check minimum files per class
        min_files = DATA_CONFIG['min_clips_per_class']
        for class_name, count in stats['class_distribution'].items():
            if count < min_files:
                stats['invalid_files'].append(f"{class_name}: {count} files (minimum: {min_files})")
        
        return stats
