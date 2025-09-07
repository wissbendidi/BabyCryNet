"""
Audio augmentation utilities for BabyCryNet
"""
import librosa
import numpy as np
import random
from typing import Tuple
from ..config.config import AUGMENTATION_CONFIG


class AudioAugmentation:
    """Handles audio data augmentation techniques"""
    
    def __init__(self, config: dict = None):
        self.config = config or AUGMENTATION_CONFIG
    
    def pitch_shift(self, audio: np.ndarray, sample_rate: int, 
                   shift_range: int = None) -> np.ndarray:
        """
        Apply pitch shifting to audio
        
        Args:
            audio: Input audio waveform
            sample_rate: Sample rate of audio
            shift_range: Range of pitch shift in semitones
            
        Returns:
            Pitch-shifted audio
        """
        shift_range = shift_range or self.config['pitch_shift_range']
        shift = random.uniform(-shift_range, shift_range)
        
        return librosa.effects.pitch_shift(audio, sr=sample_rate, n_steps=shift)
    
    def time_stretch(self, audio: np.ndarray, 
                    stretch_range: float = None) -> np.ndarray:
        """
        Apply time stretching to audio
        
        Args:
            audio: Input audio waveform
            stretch_range: Range of time stretch (±percentage)
            
        Returns:
            Time-stretched audio
        """
        stretch_range = stretch_range or self.config['time_stretch_range']
        stretch_factor = 1.0 + random.uniform(-stretch_range, stretch_range)
        
        return librosa.effects.time_stretch(audio, rate=stretch_factor)
    
    def add_noise(self, audio: np.ndarray, noise_factor: float = None) -> np.ndarray:
        """
        Add background noise to audio
        
        Args:
            audio: Input audio waveform
            noise_factor: Noise level factor
            
        Returns:
            Audio with added noise
        """
        noise_factor = noise_factor or self.config['noise_factor']
        
        # Generate white noise
        noise = np.random.normal(0, noise_factor, len(audio))
        
        return audio + noise
    
    def volume_scale(self, audio: np.ndarray, scale_range: Tuple[float, float] = (0.7, 1.3)) -> np.ndarray:
        """
        Apply volume scaling to audio
        
        Args:
            audio: Input audio waveform
            scale_range: Range of volume scaling factors
            
        Returns:
            Volume-scaled audio
        """
        scale_factor = random.uniform(scale_range[0], scale_range[1])
        return audio * scale_factor
    
    def apply_augmentation(self, audio: np.ndarray, sample_rate: int, 
                          augmentation_prob: float = None) -> np.ndarray:
        """
        Apply random augmentation to audio
        
        Args:
            audio: Input audio waveform
            sample_rate: Sample rate of audio
            augmentation_prob: Probability of applying augmentation
            
        Returns:
            Augmented audio
        """
        augmentation_prob = augmentation_prob or self.config['augmentation_prob']
        
        if random.random() > augmentation_prob:
            return audio
        
        # Apply random augmentation
        augmentation_methods = [
            lambda: self.pitch_shift(audio, sample_rate),
            lambda: self.time_stretch(audio),
            lambda: self.add_noise(audio),
            lambda: self.volume_scale(audio)
        ]
        
        # Randomly select and apply augmentation
        method = random.choice(augmentation_methods)
        augmented_audio = method()
        
        return augmented_audio
    
    def apply_multiple_augmentations(self, audio: np.ndarray, sample_rate: int, 
                                   num_augmentations: int = 2) -> list:
        """
        Apply multiple augmentations to create multiple versions
        
        Args:
            audio: Input audio waveform
            sample_rate: Sample rate of audio
            num_augmentations: Number of augmented versions to create
            
        Returns:
            List of augmented audio versions
        """
        augmented_versions = []
        
        for _ in range(num_augmentations):
            # Apply random combination of augmentations
            augmented = audio.copy()
            
            if random.random() < 0.5:
                augmented = self.pitch_shift(augmented, sample_rate)
            
            if random.random() < 0.5:
                augmented = self.time_stretch(augmented)
            
            if random.random() < 0.3:
                augmented = self.add_noise(augmented)
            
            if random.random() < 0.5:
                augmented = self.volume_scale(augmented)
            
            augmented_versions.append(augmented)
        
        return augmented_versions
