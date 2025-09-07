"""
Visualization utilities for BabyCryNet
"""
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple
import librosa.display
from sklearn.metrics import confusion_matrix, classification_report


class BabyCryVisualizer:
    """Visualization utilities for baby cry analysis"""
    
    def __init__(self, class_names: List[str] = None):
        self.class_names = class_names or ['hungry', 'sleepy', 'playful', 'pain']
        
        # Set style
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
    
    def plot_audio_waveform(self, audio: np.ndarray, sample_rate: int, 
                           title: str = "Audio Waveform", save_path: str = None):
        """
        Plot audio waveform
        
        Args:
            audio: Audio waveform
            sample_rate: Sample rate
            title: Plot title
            save_path: Path to save plot
        """
        plt.figure(figsize=(12, 4))
        
        time = np.linspace(0, len(audio) / sample_rate, len(audio))
        plt.plot(time, audio)
        plt.title(title)
        plt.xlabel('Time (s)')
        plt.ylabel('Amplitude')
        plt.grid(True)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_mel_spectrogram(self, mel_spec: np.ndarray, sample_rate: int,
                           title: str = "Mel-Spectrogram", save_path: str = None):
        """
        Plot mel-spectrogram
        
        Args:
            mel_spec: Mel-spectrogram data
            sample_rate: Sample rate
            title: Plot title
            save_path: Path to save plot
        """
        plt.figure(figsize=(12, 6))
        
        librosa.display.specshow(
            mel_spec,
            sr=sample_rate,
            hop_length=512,
            x_axis='time',
            y_axis='mel'
        )
        plt.colorbar(format='%+2.0f dB')
        plt.title(title)
        plt.xlabel('Time (s)')
        plt.ylabel('Mel Frequency')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_class_distribution(self, class_counts: Dict[str, int], 
                               title: str = "Class Distribution", save_path: str = None):
        """
        Plot class distribution
        
        Args:
            class_counts: Dictionary with class names and counts
            title: Plot title
            save_path: Path to save plot
        """
        plt.figure(figsize=(10, 6))
        
        classes = list(class_counts.keys())
        counts = list(class_counts.values())
        
        bars = plt.bar(classes, counts, color=sns.color_palette("husl", len(classes)))
        plt.title(title)
        plt.xlabel('Class')
        plt.ylabel('Number of Samples')
        plt.xticks(rotation=45)
        
        # Add value labels on bars
        for bar, count in zip(bars, counts):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    str(count), ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray,
                            title: str = "Confusion Matrix", save_path: str = None):
        """
        Plot confusion matrix
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            title: Plot title
            save_path: Path to save plot
        """
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.class_names,
                   yticklabels=self.class_names)
        plt.title(title)
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_training_history(self, history: Dict, save_path: str = None):
        """
        Plot training history
        
        Args:
            history: Training history dictionary
            save_path: Path to save plot
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Plot accuracy
        ax1.plot(history['accuracy'], label='Training Accuracy')
        ax1.plot(history['val_accuracy'], label='Validation Accuracy')
        ax1.set_title('Model Accuracy')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True)
        
        # Plot loss
        ax2.plot(history['loss'], label='Training Loss')
        ax2.plot(history['val_loss'], label='Validation Loss')
        ax2.set_title('Model Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_prediction_confidence(self, predictions: List[Dict], 
                                 title: str = "Prediction Confidence", save_path: str = None):
        """
        Plot prediction confidence distribution
        
        Args:
            predictions: List of prediction dictionaries
            title: Plot title
            save_path: Path to save plot
        """
        confidences = [p['confidence'] for p in predictions if 'confidence' in p]
        predicted_classes = [p['predicted_class'] for p in predictions if 'predicted_class' in p]
        
        if not confidences:
            print("No valid predictions to plot")
            return
        
        plt.figure(figsize=(12, 6))
        
        # Create DataFrame for easier plotting
        df = pd.DataFrame({
            'confidence': confidences,
            'predicted_class': predicted_classes
        })
        
        # Box plot of confidence by class
        sns.boxplot(data=df, x='predicted_class', y='confidence')
        plt.title(title)
        plt.xlabel('Predicted Class')
        plt.ylabel('Confidence')
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_feature_importance(self, feature_importance: np.ndarray,
                              feature_names: List[str] = None,
                              title: str = "Feature Importance", save_path: str = None):
        """
        Plot feature importance
        
        Args:
            feature_importance: Feature importance scores
            feature_names: Names of features
            title: Plot title
            save_path: Path to save plot
        """
        if feature_names is None:
            feature_names = [f'Feature {i}' for i in range(len(feature_importance))]
        
        # Sort features by importance
        sorted_indices = np.argsort(feature_importance)[::-1]
        sorted_importance = feature_importance[sorted_indices]
        sorted_names = [feature_names[i] for i in sorted_indices]
        
        # Plot top 20 features
        top_n = min(20, len(sorted_importance))
        
        plt.figure(figsize=(12, 8))
        bars = plt.barh(range(top_n), sorted_importance[:top_n])
        plt.yticks(range(top_n), sorted_names[:top_n])
        plt.xlabel('Importance')
        plt.title(title)
        plt.gca().invert_yaxis()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def create_audio_analysis_dashboard(self, audio_data: Dict, save_path: str = None):
        """
        Create comprehensive audio analysis dashboard
        
        Args:
            audio_data: Dictionary containing audio analysis data
            save_path: Path to save plot
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Waveform
        time = np.linspace(0, len(audio_data['waveform']) / audio_data['sample_rate'], 
                          len(audio_data['waveform']))
        axes[0, 0].plot(time, audio_data['waveform'])
        axes[0, 0].set_title('Audio Waveform')
        axes[0, 0].set_xlabel('Time (s)')
        axes[0, 0].set_ylabel('Amplitude')
        axes[0, 0].grid(True)
        
        # Mel-spectrogram
        librosa.display.specshow(
            audio_data['mel_spectrogram'],
            sr=audio_data['sample_rate'],
            hop_length=512,
            x_axis='time',
            y_axis='mel',
            ax=axes[0, 1]
        )
        axes[0, 1].set_title('Mel-Spectrogram')
        
        # MFCC
        if 'mfcc' in audio_data:
            librosa.display.specshow(
                audio_data['mfcc'],
                sr=audio_data['sample_rate'],
                hop_length=512,
                x_axis='time',
                ax=axes[1, 0]
            )
            axes[1, 0].set_title('MFCC')
        
        # Frequency spectrum
        fft = np.fft.fft(audio_data['waveform'])
        freqs = np.fft.fftfreq(len(audio_data['waveform']), 1/audio_data['sample_rate'])
        axes[1, 1].plot(freqs[:len(freqs)//2], np.abs(fft[:len(fft)//2]))
        axes[1, 1].set_title('Frequency Spectrum')
        axes[1, 1].set_xlabel('Frequency (Hz)')
        axes[1, 1].set_ylabel('Magnitude')
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
