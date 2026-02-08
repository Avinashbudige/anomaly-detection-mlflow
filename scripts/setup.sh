#!/bin/bash

# Setup script for Nandi Anomaly Detection project

echo "Setting up Nandi Anomaly Detection project..."

# Create virtual environment
echo "Creating virtual environment..."
python -m venv venv

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Install dependencies
echo "Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

# Create necessary directories
echo "Creating directories..."
mkdir -p data/raw
mkdir -p data/processed
mkdir -p models
mkdir -p mlruns

echo "Setup complete!"
echo "To activate the virtual environment, run: source venv/bin/activate"
