"""
Evaluation Module
Evaluate trained model and compute anomaly detection metrics.
"""

import argparse
import numpy as np
import torch
import yaml
from pathlib import Path
from sklearn.metrics import precision_recall_curve, auc, roc_auc_score
from data_loader import generate_synthetic_data, create_dataloader
from train import Autoencoder


def compute_reconstruction_error(model, dataloader, device):
    """
    Compute reconstruction error for all samples.
    
    Args:
        model: Trained autoencoder model
        dataloader: Data loader
        device: Device to use
    
    Returns:
        Array of reconstruction errors
    """
    model.eval()
    errors = []
    
    with torch.no_grad():
        for batch_data in dataloader:
            X = batch_data[0].to(device)
            output = model(X)
            
            # MSE per sample
            error = torch.mean((output - X) ** 2, dim=1)
            errors.extend(error.cpu().numpy())
    
    return np.array(errors)


def detect_anomalies(errors, threshold=None, method='percentile', percentile=95):
    """
    Detect anomalies based on reconstruction error.
    
    Args:
        errors: Array of reconstruction errors
        threshold: Fixed threshold (if method is 'fixed')
        method: 'fixed' or 'percentile'
        percentile: Percentile threshold if method is 'percentile'
    
    Returns:
        Binary predictions (1 = anomaly, 0 = normal)
    """
    if method == 'percentile':
        threshold = np.percentile(errors, percentile)
    elif method == 'fixed' and threshold is None:
        threshold = np.mean(errors) + 3 * np.std(errors)
    
    predictions = (errors > threshold).astype(int)
    return predictions, threshold


def evaluate(config, model_path='models/autoencoder.pt'):
    """
    Evaluate trained model.
    
    Args:
        config: Configuration dictionary
        model_path: Path to saved model
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load data
    print("Loading data...")
    X_train, X_test, y_train, y_test = generate_synthetic_data(
        n_samples=1000,
        image_size=config['data']['image_size']
    )
    
    test_loader = create_dataloader(
        X_test,
        batch_size=config['training']['batch_size'],
        shuffle=False
    )
    
    # Load model
    print(f"Loading model from {model_path}...")
    model = Autoencoder(
        input_dim=config['model']['input_dim'],
        hidden_dims=config['model']['hidden_dims'],
        dropout=config['model']['dropout']
    ).to(device)
    
    model.load_state_dict(torch.load(model_path, map_location=device))
    
    # Compute reconstruction errors
    print("Computing reconstruction errors...")
    errors = compute_reconstruction_error(model, test_loader, device)
    
    # Detect anomalies
    predictions, threshold = detect_anomalies(
        errors,
        method=config['evaluation']['threshold_method'],
        percentile=config['evaluation']['anomaly_threshold']
    )
    
    # Compute metrics
    if len(np.unique(y_test)) > 1:
        roc_auc = roc_auc_score(y_test, errors)
        precision, recall, _ = precision_recall_curve(y_test, errors)
        pr_auc = auc(recall, precision)
        
        print("\n=== Evaluation Results ===")
        print(f"ROC AUC Score: {roc_auc:.4f}")
        print(f"PR AUC Score: {pr_auc:.4f}")
        print(f"Threshold: {threshold:.4f}")
        print(f"Anomalies detected: {predictions.sum()} / {len(predictions)}")
    else:
        print("Insufficient labels for metric computation. Showing error statistics:")
        print(f"Mean error: {errors.mean():.4f}")
        print(f"Std error: {errors.std():.4f}")
        print(f"Min error: {errors.min():.4f}")
        print(f"Max error: {errors.max():.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate autoencoder model")
    parser.add_argument(
        '--config',
        type=str,
        default='configs/config.yaml',
        help='Path to config file'
    )
    parser.add_argument(
        '--model-path',
        type=str,
        default='models/autoencoder.pt',
        help='Path to saved model'
    )
    
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Evaluate
    evaluate(config, args.model_path)
