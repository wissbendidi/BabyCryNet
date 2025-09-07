"""
Training pipeline for BabyCryNet
"""
import os
import numpy as np
import tensorflow as tf
from typing import Tuple, Dict, List
import matplotlib.pyplot as plt
from datetime import datetime

from .yamnet_model import YAMNetBabyClassifier
from ..data.dataset import BabyCryDataset
from ..config.config import MODEL_CONFIG, DATA_CONFIG, MODELS_DIR, RESULTS_DIR


class BabyCryTrainer:
    """Training pipeline for baby cry classification"""
    
    def __init__(self, data_dir: str, class_names: List[str] = None):
        self.data_dir = data_dir
        self.class_names = class_names or MODEL_CONFIG['class_names']
        self.dataset = BabyCryDataset(data_dir, class_names)
        self.model = None
        self.history = None
        
        # Create results directory
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = os.path.join(RESULTS_DIR, f"run_{self.timestamp}")
        os.makedirs(self.run_dir, exist_ok=True)
    
    def prepare_data(self) -> Tuple[tf.data.Dataset, tf.data.Dataset]:
        """
        Prepare training and validation datasets
        
        Returns:
            Tuple of (train_dataset, val_dataset)
        """
        print("Preparing datasets...")
        
        # Scan data directory
        metadata = self.dataset.scan_data_directory()
        print(f"Found {len(metadata)} audio files")
        
        # Validate dataset
        validation_stats = self.dataset.validate_dataset()
        print("Dataset validation:")
        for key, value in validation_stats.items():
            print(f"  {key}: {value}")
        
        # Split data
        train_metadata, val_metadata = self.dataset.train_test_split(
            test_size=DATA_CONFIG['val_split']
        )
        
        print(f"Train samples: {len(train_metadata)}")
        print(f"Validation samples: {len(val_metadata)}")
        
        # Create datasets
        train_dataset = self.dataset.create_tf_dataset(
            batch_size=MODEL_CONFIG['batch_size'],
            use_augmentation=True
        )
        
        val_dataset = self.dataset.create_tf_dataset(
            batch_size=MODEL_CONFIG['batch_size'],
            use_augmentation=False
        )
        
        return train_dataset, val_dataset
    
    def setup_model(self, num_classes: int = None):
        """
        Setup the YAMNet-based model
        
        Args:
            num_classes: Number of classes (will be inferred from data if None)
        """
        if num_classes is None:
            num_classes = len(self.class_names)
        
        print(f"Setting up model with {num_classes} classes: {self.class_names}")
        
        self.model = YAMNetBabyClassifier(
            num_classes=num_classes,
            class_names=self.class_names
        )
        
        # Compile model
        self.model.compile_model()
        
        print("Model setup complete!")
        print(f"Model summary:")
        self.model.model.summary()
    
    def setup_callbacks(self) -> List[tf.keras.callbacks.Callback]:
        """
        Setup training callbacks
        
        Returns:
            List of Keras callbacks
        """
        callbacks = []
        
        # Model checkpoint
        checkpoint_path = os.path.join(self.run_dir, "best_model.h5")
        checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_path,
            monitor='val_accuracy',
            save_best_only=True,
            save_weights_only=False,
            mode='max',
            verbose=1
        )
        callbacks.append(checkpoint_callback)
        
        # Early stopping
        early_stopping = tf.keras.callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=10,
            restore_best_weights=True,
            verbose=1
        )
        callbacks.append(early_stopping)
        
        # Learning rate reduction
        lr_scheduler = tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )
        callbacks.append(lr_scheduler)
        
        # TensorBoard logging
        tensorboard_dir = os.path.join(self.run_dir, "tensorboard")
        tensorboard_callback = tf.keras.callbacks.TensorBoard(
            log_dir=tensorboard_dir,
            histogram_freq=1,
            write_graph=True,
            write_images=True
        )
        callbacks.append(tensorboard_callback)
        
        return callbacks
    
    def train(self, epochs: int = None) -> Dict:
        """
        Train the model
        
        Args:
            epochs: Number of training epochs
            
        Returns:
            Training history
        """
        if self.model is None:
            raise ValueError("Model not setup. Call setup_model() first.")
        
        epochs = epochs or MODEL_CONFIG['epochs']
        
        print("Starting training...")
        
        # Prepare data
        train_dataset, val_dataset = self.prepare_data()
        
        # Setup callbacks
        callbacks = self.setup_callbacks()
        
        # Train model
        self.history = self.model.train(
            train_data=train_dataset,
            val_data=val_dataset,
            epochs=epochs,
            callbacks=callbacks
        )
        
        print("Training completed!")
        
        # Save final model
        final_model_path = os.path.join(self.run_dir, "final_model.h5")
        self.model.save_model(final_model_path)
        
        # Save training history
        self.save_training_history()
        
        return self.history
    
    def save_training_history(self):
        """Save training history and plots"""
        if self.history is None:
            return
        
        # Save history as JSON
        import json
        history_path = os.path.join(self.run_dir, "training_history.json")
        with open(history_path, 'w') as f:
            json.dump(self.history.history, f, indent=2)
        
        # Create training plots
        self.plot_training_history()
    
    def plot_training_history(self):
        """Plot and save training history"""
        if self.history is None:
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Plot accuracy
        ax1.plot(self.history.history['accuracy'], label='Training Accuracy')
        ax1.plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        ax1.set_title('Model Accuracy')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True)
        
        # Plot loss
        ax2.plot(self.history.history['loss'], label='Training Loss')
        ax2.plot(self.history.history['val_loss'], label='Validation Loss')
        ax2.set_title('Model Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        
        # Save plot
        plot_path = os.path.join(self.run_dir, "training_history.png")
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Training plots saved to {plot_path}")
    
    def evaluate_model(self, test_dataset: tf.data.Dataset = None) -> Dict:
        """
        Evaluate the trained model
        
        Args:
            test_dataset: Test dataset (if None, uses validation data)
            
        Returns:
            Evaluation metrics
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        if test_dataset is None:
            _, test_dataset = self.prepare_data()
        
        print("Evaluating model...")
        
        # Evaluate model
        results = self.model.model.evaluate(test_dataset, verbose=1)
        
        # Get predictions for detailed analysis
        predictions = self.model.model.predict(test_dataset)
        y_pred = np.argmax(predictions, axis=1)
        
        # Get true labels
        y_true = []
        for _, labels in test_dataset:
            y_true.extend(labels.numpy())
        y_true = np.array(y_true)
        
        # Calculate additional metrics
        from sklearn.metrics import classification_report, confusion_matrix
        
        report = classification_report(
            y_true, y_pred, 
            target_names=self.class_names,
            output_dict=True
        )
        
        cm = confusion_matrix(y_true, y_pred)
        
        evaluation_results = {
            'test_loss': results[0],
            'test_accuracy': results[1],
            'classification_report': report,
            'confusion_matrix': cm.tolist(),
            'predictions': y_pred.tolist(),
            'true_labels': y_true.tolist()
        }
        
        # Save evaluation results
        import json
        eval_path = os.path.join(self.run_dir, "evaluation_results.json")
        with open(eval_path, 'w') as f:
            json.dump(evaluation_results, f, indent=2)
        
        print(f"Evaluation results saved to {eval_path}")
        
        return evaluation_results
