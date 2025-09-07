"""
YAMNet integration and custom classifier for BabyCryNet
"""
import tensorflow as tf
import tensorflow_hub as hub
import numpy as np
from typing import Tuple, Optional
from ..config.config import MODEL_CONFIG, AUDIO_CONFIG


class YAMNetBabyClassifier:
    """YAMNet-based baby cry classifier"""
    
    def __init__(self, num_classes: int = None, class_names: list = None):
        self.num_classes = num_classes or MODEL_CONFIG['num_classes']
        self.class_names = class_names or MODEL_CONFIG['class_names']
        self.sample_rate = AUDIO_CONFIG['sample_rate']
        
        # Load YAMNet model
        self.yamnet_model = self._load_yamnet()
        
        # Build custom classifier
        self.classifier = self._build_classifier()
        
        # Combined model
        self.model = self._build_combined_model()
    
    def _load_yamnet(self):
        """Load pre-trained YAMNet model from TensorFlow Hub"""
        try:
            # YAMNet model URL
            yamnet_model_url = 'https://tfhub.dev/google/yamnet/1'
            yamnet_model = hub.load(yamnet_model_url)
            return yamnet_model
        except Exception as e:
            print(f"Error loading YAMNet model: {e}")
            return None
    
    def _build_classifier(self):
        """Build custom classifier head"""
        classifier = tf.keras.Sequential([
            tf.keras.layers.Dense(512, activation='relu'),
            tf.keras.layers.Dropout(MODEL_CONFIG['dropout_rate']),
            tf.keras.layers.Dense(256, activation='relu'),
            tf.keras.layers.Dropout(MODEL_CONFIG['dropout_rate']),
            tf.keras.layers.Dense(self.num_classes, activation='softmax')
        ])
        return classifier
    
    def _build_combined_model(self):
        """Build combined YAMNet + classifier model"""
        # Input layer
        audio_input = tf.keras.layers.Input(shape=(None,), dtype=tf.float32, name='audio')
        
        # YAMNet feature extraction
        yamnet_output = self.yamnet_model(audio_input)
        embeddings = yamnet_output['embeddings']
        
        # Global average pooling over time dimension
        pooled_embeddings = tf.keras.layers.GlobalAveragePooling1D()(embeddings)
        
        # Custom classifier
        predictions = self.classifier(pooled_embeddings)
        
        # Create model
        model = tf.keras.Model(inputs=audio_input, outputs=predictions)
        
        return model
    
    def extract_yamnet_features(self, audio: np.ndarray) -> np.ndarray:
        """
        Extract YAMNet embeddings from audio
        
        Args:
            audio: Input audio waveform
            
        Returns:
            YAMNet embeddings
        """
        if self.yamnet_model is None:
            raise ValueError("YAMNet model not loaded")
        
        # Ensure audio is the right length and format
        if len(audio) != self.sample_rate * 1.0:  # YAMNet expects 1 second
            audio = self._resize_audio(audio)
        
        # Convert to tensor
        audio_tensor = tf.convert_to_tensor(audio, dtype=tf.float32)
        audio_tensor = tf.expand_dims(audio_tensor, 0)  # Add batch dimension
        
        # Extract features
        yamnet_output = self.yamnet_model(audio_tensor)
        embeddings = yamnet_output['embeddings']
        
        # Global average pooling
        pooled_embeddings = tf.reduce_mean(embeddings, axis=1)
        
        return pooled_embeddings.numpy()
    
    def _resize_audio(self, audio: np.ndarray) -> np.ndarray:
        """
        Resize audio to 1 second for YAMNet
        
        Args:
            audio: Input audio waveform
            
        Returns:
            Resized audio waveform
        """
        target_length = self.sample_rate  # 1 second
        
        if len(audio) > target_length:
            # Truncate
            return audio[:target_length]
        else:
            # Pad
            padding = target_length - len(audio)
            return np.pad(audio, (0, padding), mode='constant')
    
    def compile_model(self, learning_rate: float = None):
        """
        Compile the model with optimizer and loss function
        
        Args:
            learning_rate: Learning rate for optimizer
        """
        learning_rate = learning_rate or MODEL_CONFIG['learning_rate']
        
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
    
    def train(self, train_data, val_data, epochs: int = None, 
              batch_size: int = None, callbacks: list = None):
        """
        Train the model
        
        Args:
            train_data: Training dataset
            val_data: Validation dataset
            epochs: Number of training epochs
            batch_size: Batch size for training
            callbacks: List of training callbacks
        """
        epochs = epochs or MODEL_CONFIG['epochs']
        batch_size = batch_size or MODEL_CONFIG['batch_size']
        
        # Compile model if not already compiled
        if not hasattr(self.model, 'optimizer') or self.model.optimizer is None:
            self.compile_model()
        
        # Train the model
        history = self.model.fit(
            train_data,
            validation_data=val_data,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks or []
        )
        
        return history
    
    def predict(self, audio: np.ndarray) -> Tuple[str, float]:
        """
        Make prediction on audio input
        
        Args:
            audio: Input audio waveform
            
        Returns:
            Tuple of (predicted_class, confidence)
        """
        # Preprocess audio
        if len(audio) != self.sample_rate * 1.0:
            audio = self._resize_audio(audio)
        
        # Convert to tensor
        audio_tensor = tf.convert_to_tensor(audio, dtype=tf.float32)
        audio_tensor = tf.expand_dims(audio_tensor, 0)
        
        # Make prediction
        predictions = self.model.predict(audio_tensor)
        predicted_class_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_class_idx])
        
        predicted_class = self.class_names[predicted_class_idx]
        
        return predicted_class, confidence
    
    def save_model(self, filepath: str):
        """Save the trained model"""
        self.model.save(filepath)
    
    def load_model(self, filepath: str):
        """Load a trained model"""
        self.model = tf.keras.models.load_model(filepath)
