"""
Inference pipeline for BabyCryNet
"""
import numpy as np
import tensorflow as tf
from typing import Tuple, Dict, List
import os
from .yamnet_model import YAMNetBabyClassifier
from ..data.audio_processor import AudioProcessor
from ..config.config import MODEL_CONFIG, AUDIO_CONFIG


class BabyCryInference:
    """Inference pipeline for baby cry classification"""
    
    def __init__(self, model_path: str = None, class_names: List[str] = None):
        self.class_names = class_names or MODEL_CONFIG['class_names']
        self.audio_processor = AudioProcessor()
        self.model = None
        
        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
    
    def load_model(self, model_path: str):
        """
        Load trained model
        
        Args:
            model_path: Path to saved model
        """
        try:
            print(f"Loading model from {model_path}")
            self.model = tf.keras.models.load_model(model_path)
            print("Model loaded successfully!")
        except Exception as e:
            print(f"Error loading model: {e}")
            # Fallback to creating new model
            self.model = YAMNetBabyClassifier(
                num_classes=len(self.class_names),
                class_names=self.class_names
            )
    
    def predict_from_file(self, audio_file_path: str) -> Dict:
        """
        Make prediction from audio file
        
        Args:
            audio_file_path: Path to audio file
            
        Returns:
            Dictionary with prediction results
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        # Load and process audio
        audio_data = self.audio_processor.process_audio_file(audio_file_path)
        
        if audio_data is None:
            return {
                'error': 'Failed to load audio file',
                'file_path': audio_file_path
            }
        
        # Make prediction
        predicted_class, confidence = self.model.predict(audio_data['waveform'])
        
        # Get all class probabilities
        audio_tensor = tf.convert_to_tensor(audio_data['waveform'], dtype=tf.float32)
        audio_tensor = tf.expand_dims(audio_tensor, 0)
        predictions = self.model.model.predict(audio_tensor)
        
        # Create results
        results = {
            'file_path': audio_file_path,
            'predicted_class': predicted_class,
            'confidence': float(confidence),
            'all_probabilities': {
                class_name: float(prob) 
                for class_name, prob in zip(self.class_names, predictions[0])
            },
            'audio_duration': audio_data['duration'],
            'sample_rate': audio_data['sample_rate']
        }
        
        return results
    
    def predict_from_waveform(self, waveform: np.ndarray, sample_rate: int = None) -> Dict:
        """
        Make prediction from audio waveform
        
        Args:
            waveform: Audio waveform array
            sample_rate: Sample rate of audio
            
        Returns:
            Dictionary with prediction results
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        sample_rate = sample_rate or AUDIO_CONFIG['sample_rate']
        
        # Process waveform
        processed_waveform = self.audio_processor._pad_or_truncate(waveform)
        
        # Make prediction
        predicted_class, confidence = self.model.predict(processed_waveform)
        
        # Get all class probabilities
        audio_tensor = tf.convert_to_tensor(processed_waveform, dtype=tf.float32)
        audio_tensor = tf.expand_dims(audio_tensor, 0)
        predictions = self.model.model.predict(audio_tensor)
        
        # Create results
        results = {
            'predicted_class': predicted_class,
            'confidence': float(confidence),
            'all_probabilities': {
                class_name: float(prob) 
                for class_name, prob in zip(self.class_names, predictions[0])
            },
            'audio_duration': len(processed_waveform) / sample_rate,
            'sample_rate': sample_rate
        }
        
        return results
    
    def batch_predict(self, audio_files: List[str]) -> List[Dict]:
        """
        Make predictions on multiple audio files
        
        Args:
            audio_files: List of audio file paths
            
        Returns:
            List of prediction results
        """
        results = []
        
        for audio_file in audio_files:
            try:
                result = self.predict_from_file(audio_file)
                results.append(result)
            except Exception as e:
                results.append({
                    'file_path': audio_file,
                    'error': str(e)
                })
        
        return results
    
    def real_time_predict(self, audio_stream, chunk_size: int = 16000) -> Dict:
        """
        Real-time prediction from audio stream
        
        Args:
            audio_stream: Audio stream or generator
            chunk_size: Size of audio chunks to process
            
        Returns:
            Dictionary with prediction results
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        # This is a simplified version - in practice, you'd need
        # proper audio streaming implementation
        try:
            # Get audio chunk
            audio_chunk = next(audio_stream)
            
            # Ensure chunk is the right size
            if len(audio_chunk) != chunk_size:
                audio_chunk = self.audio_processor._pad_or_truncate(audio_chunk)
            
            # Make prediction
            result = self.predict_from_waveform(audio_chunk)
            
            return result
            
        except Exception as e:
            return {
                'error': f'Real-time prediction failed: {str(e)}'
            }
    
    def get_model_info(self) -> Dict:
        """
        Get information about the loaded model
        
        Returns:
            Dictionary with model information
        """
        if self.model is None:
            return {'error': 'No model loaded'}
        
        return {
            'class_names': self.class_names,
            'num_classes': len(self.class_names),
            'model_loaded': True,
            'input_shape': self.model.model.input_shape,
            'output_shape': self.model.model.output_shape
        }
    
    def save_prediction_results(self, results: List[Dict], output_path: str):
        """
        Save prediction results to file
        
        Args:
            results: List of prediction results
            output_path: Path to save results
        """
        import json
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"Prediction results saved to {output_path}")
    
    def create_prediction_report(self, results: List[Dict]) -> str:
        """
        Create a human-readable prediction report
        
        Args:
            results: List of prediction results
            
        Returns:
            Formatted report string
        """
        report = "BabyCryNet Prediction Report\n"
        report += "=" * 50 + "\n\n"
        
        successful_predictions = [r for r in results if 'error' not in r]
        failed_predictions = [r for r in results if 'error' in r]
        
        report += f"Total files processed: {len(results)}\n"
        report += f"Successful predictions: {len(successful_predictions)}\n"
        report += f"Failed predictions: {len(failed_predictions)}\n\n"
        
        if successful_predictions:
            report += "Prediction Summary:\n"
            report += "-" * 30 + "\n"
            
            for result in successful_predictions:
                report += f"File: {os.path.basename(result['file_path'])}\n"
                report += f"Predicted: {result['predicted_class']}\n"
                report += f"Confidence: {result['confidence']:.3f}\n"
                report += f"Duration: {result['audio_duration']:.2f}s\n"
                report += "\n"
        
        if failed_predictions:
            report += "Failed Predictions:\n"
            report += "-" * 30 + "\n"
            
            for result in failed_predictions:
                report += f"File: {result.get('file_path', 'Unknown')}\n"
                report += f"Error: {result['error']}\n"
                report += "\n"
        
        return report
