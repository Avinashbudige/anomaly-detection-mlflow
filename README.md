# Nandi Anomaly Detection - MLflow Integration

A lightweight machine learning project for detecting anomalies in surveillance images using autoencoder architecture with MLflow experiment tracking.

## Quick Start

### Prerequisites
- Python 3.8+
- pip or conda

### Installation

```bash
# Clone repository
cd nandi-anomaly-detection-small

# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Running Experiments

```bash
# Run training with MLflow tracking
python src/train.py --config configs/config.yaml

# View MLflow UI
mlflow ui
```

## Project Structure

```
├── data/                    # Training data
│   ├── raw/                # Original surveillance images
│   └── processed/          # Preprocessed features
├── notebooks/              # Jupyter notebooks for exploration
├── src/                    # Source code
│   ├── data_loader.py     # Data loading and preprocessing
│   ├── train.py           # Training loop with MLflow
│   └── evaluate.py        # Model evaluation metrics
├── configs/               # Configuration files
└── models/                # Saved model artifacts
```

## Usage

### 1. Data Preparation
Place surveillance images in `data/raw/` or use the data generation script.

### 2. Configuration
Edit `configs/config.yaml` with your hyperparameters:

```yaml
model:
  input_dim: 784
  hidden_dims: [512, 256, 128]
  batch_size: 32

training:
  epochs: 50
  learning_rate: 0.001
  split_ratio: 0.8
```

### 3. Train Model
```bash
python src/train.py --config configs/config.yaml
```

### 4. Evaluate
```bash
python src/evaluate.py --model-path models/autoencoder.pkl
```

## Features

- **MLflow Tracking**: Automatic logging of metrics, parameters, and model artifacts
- **Autoencoder Architecture**: Unsupervised learning for anomaly detection
- **Modular Code**: Clean separation of concerns (data, training, evaluation)
- **YAML Configuration**: Easy hyperparameter management

## MLflow

View experiments and run details:
```bash
mlflow ui --host 0.0.0.0 --port 5000
```

Browse to `http://localhost:5000` to see tracked experiments.

## Docker (Optional)

Build and run with Docker:
```bash
docker build -t anomaly-detection .
docker run -p 5000:5000 -v $(pwd)/mlruns:/app/mlruns anomaly-detection
```

## License

MIT License
