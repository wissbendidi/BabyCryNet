# BabyCryNet - Personalized Baby Sound Classification

A deep learning system for classifying baby sounds (cries, coos, babbles, laughter) to help parents understand their baby's needs.

## 🎯 Project Overview

BabyCryNet uses YAMNet (a pre-trained audio classification model) combined with a custom classifier to create personalized baby sound classification. The system learns from your specific baby's audio patterns to provide accurate predictions.

## 🏗️ Architecture

- **Audio Processing**: Mel-spectrogram extraction, MFCC features
- **Model**: YAMNet embeddings + custom dense classifier
- **Data Augmentation**: Pitch shifting, time stretching, noise addition
- **Training**: TensorFlow/Keras with validation and early stopping

## 📁 Project Structure

```
BabyCryNet/
├── src/
│   ├── config/          # Configuration settings
│   ├── data/            # Data processing and augmentation
│   ├── models/          # Model architecture and training
│   └── utils/           # Helper utilities and visualization
├── data/
│   ├── raw/             # Raw audio files (organized by class)
│   └── processed/       # Processed audio features
├── models/              # Saved trained models
├── results/             # Training results and logs
├── notebooks/           # Jupyter notebooks for analysis
├── train.py             # Training script
├── predict.py           # Prediction script
└── requirements.txt     # Python dependencies
```

## 🚀 Quick Start

### 1. Installation

```bash
# Clone the repository
git clone <repository-url>
cd BabyCryNet

# Install dependencies
pip install -r requirements.txt
```

### 2. Data Preparation

Organize your audio files in the following structure:

```
data/raw/
├── hungry/
│   ├── hungry_001.wav
│   ├── hungry_002.wav
│   └── ...
├── sleepy/
│   ├── sleepy_001.wav
│   └── ...
├── playful/
│   └── ...
└── pain/
    └── ...
```

**Requirements:**
- At least 50-100 audio clips per class
- Audio duration: 2-5 seconds each
- Supported formats: WAV, MP3, FLAC, M4A, OGG
- Sample rate: Any (will be resampled to 16kHz)

### 3. Training

```bash
# Basic training
python train.py --data_dir data/raw

# Custom training parameters
python train.py --data_dir data/raw --epochs 50 --batch_size 16 --learning_rate 0.0005
```

### 4. Prediction

```bash
# Predict single file
python predict.py --model_path results/run_20231201_120000/best_model.h5 --audio_file test_audio.wav

# Predict directory of files
python predict.py --model_path results/run_20231201_120000/best_model.h5 --audio_dir test_audio_dir/

# Save results to file
python predict.py --model_path results/run_20231201_120000/best_model.h5 --audio_dir test_audio_dir/ --output_file predictions.json
```

## ⚙️ Configuration

Edit `src/config/config.py` to customize:

- **Audio parameters**: Sample rate, duration, mel-spectrogram settings
- **Model parameters**: Learning rate, batch size, epochs, class names
- **Data parameters**: Train/validation split, minimum files per class
- **Augmentation**: Pitch shift range, time stretch, noise levels

## 📊 Features

### Audio Processing
- Automatic resampling to 16kHz
- Mel-spectrogram extraction
- MFCC feature computation
- Audio normalization and padding

### Data Augmentation
- Pitch shifting (±2 semitones)
- Time stretching (±10%)
- Background noise addition
- Volume scaling

### Model Architecture
- YAMNet pre-trained embeddings
- Custom dense classifier (512 → 256 → num_classes)
- Dropout regularization
- Global average pooling

### Training Features
- Early stopping
- Learning rate reduction
- Model checkpointing
- TensorBoard logging
- Validation monitoring

## 📈 Monitoring

Training progress is logged to:
- **Console**: Real-time training metrics
- **TensorBoard**: `results/run_YYYYMMDD_HHMMSS/tensorboard/`
- **JSON**: Training history and evaluation results
- **Plots**: Accuracy/loss curves and confusion matrices

## 🔧 Advanced Usage

### Custom Class Names

```bash
python train.py --data_dir data/raw --class_names "hungry" "tired" "happy" "uncomfortable"
```

### Model Evaluation

```python
from src.models.trainer import BabyCryTrainer

trainer = BabyCryTrainer("data/raw")
trainer.setup_model()
trainer.load_model("path/to/model.h5")
results = trainer.evaluate_model()
```

### Real-time Inference

```python
from src.models.inference import BabyCryInference

inference = BabyCryInference("path/to/model.h5")
result = inference.predict_from_file("audio.wav")
print(f"Predicted: {result['predicted_class']} (confidence: {result['confidence']:.3f})")
```

## 📋 Data Collection Guidelines

### Recording Tips
1. **Environment**: Quiet room, minimal background noise
2. **Duration**: 2-5 seconds per clip
3. **Quality**: Clear audio, no distortion
4. **Consistency**: Similar recording conditions

### Labeling Guidelines
- **Hungry**: Cries with hunger patterns, feeding-related sounds
- **Sleepy**: Tired cries, yawns, sleep-related sounds
- **Playful**: Laughter, coos, happy babbling
- **Pain**: Distressed cries, discomfort sounds

### Privacy & Ethics
- Always obtain proper consent for recording
- Store audio data securely
- Consider data retention policies
- Respect privacy regulations

## 🐛 Troubleshooting

### Common Issues

**"No audio files found"**
- Check file formats (WAV, MP3, FLAC, M4A, OGG)
- Verify directory structure matches expected format
- Ensure files are not corrupted

**"Model training fails"**
- Check minimum files per class (50+ recommended)
- Verify audio files can be loaded
- Check available memory and disk space

**"Low prediction accuracy"**
- Collect more training data
- Ensure balanced class distribution
- Check audio quality and labeling consistency
- Try different augmentation parameters

### Performance Tips
- Use GPU for faster training
- Increase batch size if memory allows
- Use data augmentation to expand dataset
- Monitor validation metrics to prevent overfitting

## 📚 Dependencies

- TensorFlow >= 2.10.0
- librosa >= 0.9.2
- numpy >= 1.21.0
- scipy >= 1.7.0
- matplotlib >= 3.5.0
- seaborn >= 0.11.0
- scikit-learn >= 1.0.0
- soundfile >= 0.10.0
- pandas >= 1.3.0

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## ⚠️ Disclaimer

This tool is for educational and research purposes. Always consult with healthcare professionals for medical concerns about your baby's health and well-being.