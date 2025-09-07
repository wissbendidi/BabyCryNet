"""
Audio processing utilities for BabyCryNet
"""
import librosa
import numpy as np
import soundfile as sf
from typing import Tuple, Optional
import os
from ..config.config import AUDIO_CONFIG


class AudioProcessor:
    """Handles audio loading, preprocessing, and feature extraction"""
    
    def __init__(self, sample_rate: int = None, duration: float = None):
        self.sample_rate = sample_rate or AUDIO_CONFIG['sample_rate']
        self.duration = duration or AUDIO_CONFIG['duration']
        self.max_samples = int(self.sample_rate * self.duration)
    
    def load_audio(self, file_path: str) -> np.ndarray:
        """
        Load audio file and resample to target sample rate
        
        Args:
            file_path: Path to audio file
            
        Returns:
            Audio waveform as numpy array
        """
        try:
            # Load audio file
            audio, sr = librosa.load(file_path, sr=self.sample_rate)
            
            # Pad or truncate to fixed duration
            audio = self._pad_or_truncate(audio)
            
            return audio
        except Exception as e:
            print(f"Error loading audio file {file_path}: {e}")
            return None
    
    def _pad_or_truncate(self, audio: np.ndarray) -> np.ndarray:
        """
        Pad or truncate audio to fixed length
        
        Args:
            audio: Input audio waveform
            
        Returns:
            Fixed-length audio waveform
        """
        if len(audio) > self.max_samples:
            # Truncate
            audio = audio[:self.max_samples]
        elif len(audio) < self.max_samples:
            # Pad with zeros
            padding = self.max_samples - len(audio)
            audio = np.pad(audio, (0, padding), mode='constant')
        
        return audio
    
    def extract_mel_spectrogram(self, audio: np.ndarray) -> np.ndarray:
        """
        Extract mel-spectrogram from audio waveform
        
        Args:
            audio: Input audio waveform
            
        Returns:
            Mel-spectrogram as numpy array
        """
        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=self.sample_rate,
            n_fft=AUDIO_CONFIG['n_fft'],
            hop_length=AUDIO_CONFIG['hop_length'],
            n_mels=AUDIO_CONFIG['n_mels'],
            fmin=AUDIO_CONFIG['fmin'],
            fmax=AUDIO_CONFIG['fmax']
        )
        
        # Convert to log scale
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        
        return mel_spec_db
    
    def extract_mfcc(self, audio: np.ndarray, n_mfcc: int = 13) -> np.ndarray:
        """
        Extract MFCC features from audio waveform
        
        Args:
            audio: Input audio waveform
            n_mfcc: Number of MFCC coefficients
            
        Returns:
            MFCC features as numpy array
        """
        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=self.sample_rate,
            n_mfcc=n_mfcc,
            n_fft=AUDIO_CONFIG['n_fft'],
            hop_length=AUDIO_CONFIG['hop_length']
        )
        
        return mfcc
    
    def save_processed_audio(self, audio: np.ndarray, file_path: str) -> bool:
        """
        Save processed audio to file
        
        Args:
            audio: Audio waveform to save
            file_path: Output file path
            
        Returns:
            True if successful, False otherwise
        """
        try:
            sf.write(file_path, audio, self.sample_rate)
            return True
        except Exception as e:
            print(f"Error saving audio file {file_path}: {e}")
            return False
    
    def process_audio_file(self, input_path: str, output_path: str = None) -> dict:
        """
        Complete audio processing pipeline
        
        Args:
            input_path: Path to input audio file
            output_path: Optional path to save processed audio
            
        Returns:
            Dictionary containing processed features
        """
        # Load audio
        audio = self.load_audio(input_path)
        if audio is None:
            return None
        
        # Extract features
        mel_spec = self.extract_mel_spectrogram(audio)
        mfcc = self.extract_mfcc(audio)
        
        # Save processed audio if output path provided
        if output_path:
            self.save_processed_audio(audio, output_path)
        
        return {
            'waveform': audio,
            'mel_spectrogram': mel_spec,
            'mfcc': mfcc,
            'sample_rate': self.sample_rate,
            'duration': len(audio) / self.sample_rate
        }
