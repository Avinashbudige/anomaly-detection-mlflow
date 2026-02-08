#!/bin/bash

# Quick training script for anomaly detection model

echo "Starting Nandi Anomaly Detection training..."
echo "==========================================="

# Check if virtual environment is activated
if [[ "$VIRTUAL_ENV" == "" ]]; then
    echo "Virtual environment not activated. Activating..."
    source venv/bin/activate
fi

# Run training
echo "Training model with config: configs/config.yaml"
python src/train.py --config configs/config.yaml

echo ""
echo "Training completed!"
echo ""
echo "To view MLflow UI:"
echo "  mlflow ui"
echo ""
echo "To evaluate the model:"
echo "  python src/evaluate.py --config configs/config.yaml --model-path models/autoencoder.pt"
