"""
Training Module with MLflow Integration
Trains an autoencoder model for anomaly detection with experiment tracking.
"""

import argparse
import yaml
import numpy as np
import torch
import torch.nn as nn
import mlflow
import mlflow.pytorch
from pathlib import Path
from data_loader import generate_synthetic_data, create_dataloader


class Autoencoder(nn.Module):
    """Autoencoder model for anomaly detection."""
    
    def __init__(self, input_dim, hidden_dims, dropout=0.2):
        """
        Initialize autoencoder.
        
        Args:
            input_dim: Input feature dimension
            hidden_dims: List of hidden layer dimensions
            dropout: Dropout rate
        """
        super(Autoencoder, self).__init__()
        
        # Encoder
        encoder_layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            encoder_layers.append(nn.Linear(prev_dim, hidden_dim))
            encoder_layers.append(nn.ReLU())
            encoder_layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        
        self.encoder = nn.Sequential(*encoder_layers)
        
        # Decoder (mirror of encoder)
        decoder_dims = list(reversed(hidden_dims))
        decoder_layers = []
        for hidden_dim in decoder_dims[:-1]:
            decoder_layers.append(nn.Linear(prev_dim, hidden_dim))
            decoder_layers.append(nn.ReLU())
            decoder_layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        
        decoder_layers.append(nn.Linear(prev_dim, decoder_dims[-1]))
        decoder_layers.append(nn.ReLU())
        decoder_layers.append(nn.Linear(decoder_dims[-1], input_dim))
        decoder_layers.append(nn.Sigmoid())
        
        self.decoder = nn.Sequential(*decoder_layers)
    
    def forward(self, x):
        """Forward pass through encoder and decoder."""
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded
    
    def encode(self, x):
        """Get encoded representation."""
        return self.encoder(x)


def train_epoch(model, dataloader, optimizer, criterion, device):
    """Train model for one epoch."""
    model.train()
    total_loss = 0.0
    
    for batch_data in dataloader:
        X = batch_data[0].to(device)
        
        optimizer.zero_grad()
        output = model(X)
        loss = criterion(output, X)
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(dataloader)


def validate(model, dataloader, criterion, device):
    """Validate model."""
    model.eval()
    total_loss = 0.0
    
    with torch.no_grad():
        for batch_data in dataloader:
            X = batch_data[0].to(device)
            output = model(X)
            loss = criterion(output, X)
            total_loss += loss.item()
    
    return total_loss / len(dataloader)


def train(config):
    """
    Train autoencoder with MLflow tracking.
    
    Args:
        config: Configuration dictionary
    """
    # MLflow setup
    mlflow.set_experiment(config['mlflow']['experiment_name'])
    
    with mlflow.start_run():
        # Log parameters
        mlflow.log_params({
            'epochs': config['training']['epochs'],
            'batch_size': config['training']['batch_size'],
            'learning_rate': config['training']['learning_rate'],
            'input_dim': config['model']['input_dim'],
            'hidden_dims': str(config['model']['hidden_dims']),
        })
        
        # Set device
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {device}")
        
        # Load data
        print("Loading data...")
        X_train, X_test, y_train, y_test = generate_synthetic_data(
            n_samples=1000,
            image_size=config['data']['image_size']
        )
        
        train_loader = create_dataloader(
            X_train, 
            batch_size=config['training']['batch_size'],
            shuffle=True
        )
        test_loader = create_dataloader(
            X_test,
            batch_size=config['training']['batch_size'],
            shuffle=False
        )
        
        # Create model
        print("Creating model...")
        model = Autoencoder(
            input_dim=config['model']['input_dim'],
            hidden_dims=config['model']['hidden_dims'],
            dropout=config['model']['dropout']
        ).to(device)
        
        # Optimizer and loss
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config['training']['learning_rate']
        )
        criterion = nn.MSELoss()
        
        # Training loop
        print("\nStarting training...")
        best_val_loss = float('inf')
        
        for epoch in range(config['training']['epochs']):
            train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
            val_loss = validate(model, test_loader, criterion, device)
            
            # Log metrics
            mlflow.log_metric('train_loss', train_loss, step=epoch)
            mlflow.log_metric('val_loss', val_loss, step=epoch)
            
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{config['training']['epochs']} - "
                      f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
        
        # Save model
        model_path = Path('models') / 'autoencoder.pt'
        model_path.parent.mkdir(exist_ok=True)
        torch.save(model.state_dict(), model_path)
        
        # Log model
        mlflow.pytorch.log_model(model, "model")
        
        print(f"\nTraining completed! Model saved to {model_path}")
        print(f"Best validation loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train autoencoder model")
    parser.add_argument(
        '--config',
        type=str,
        default='configs/config.yaml',
        help='Path to config file'
    )
    
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Train
    train(config)
