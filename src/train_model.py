"""
ICS Anomaly Detection Model Training Script

This script provides functionality to train an autoencoder-based anomaly detection
model for Industrial Control Systems using network flow data.

Author: AI Assistant
Date: September 2025
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Input, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns
import argparse
import os
from datetime import datetime
import joblib
import pickle

from preprocess import load_ics_data, extract_flow_features
import sys
sys.path.append('.')

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)


def build_autoencoder(input_dim, encoding_dim=32, dropout_rate=0.2):
    """
    Build autoencoder model for anomaly detection in ICS networks
    
    Args:
        input_dim (int): Number of input features
        encoding_dim (int): Dimension of encoded representation
        dropout_rate (float): Dropout rate for regularization
    
    Returns:
        tuple: (autoencoder, encoder) models
    """
    
    # Input layer
    input_layer = Input(shape=(input_dim,), name='input')
    
    # Encoder
    encoded = Dense(128, activation='relu', name='encoder_dense_1')(input_layer)
    encoded = BatchNormalization(name='encoder_bn_1')(encoded)
    encoded = Dropout(dropout_rate, name='encoder_dropout_1')(encoded)
    
    encoded = Dense(64, activation='relu', name='encoder_dense_2')(encoded)
    encoded = BatchNormalization(name='encoder_bn_2')(encoded)
    encoded = Dropout(dropout_rate, name='encoder_dropout_2')(encoded)
    
    encoded = Dense(encoding_dim, activation='relu', name='encoded')(encoded)
    
    # Decoder
    decoded = Dense(64, activation='relu', name='decoder_dense_1')(encoded)
    decoded = BatchNormalization(name='decoder_bn_1')(decoded)
    decoded = Dropout(dropout_rate, name='decoder_dropout_1')(decoded)
    
    decoded = Dense(128, activation='relu', name='decoder_dense_2')(decoded)
    decoded = BatchNormalization(name='decoder_bn_2')(decoded)
    decoded = Dropout(dropout_rate, name='decoder_dropout_2')(decoded)
    
    decoded = Dense(input_dim, activation='linear', name='decoded')(decoded)
    
    # Create models
    autoencoder = Model(input_layer, decoded, name='autoencoder')
    encoder = Model(input_layer, encoded, name='encoder')
    
    return autoencoder, encoder


def calculate_reconstruction_error(model, X_data):
    """
    Calculate reconstruction error for anomaly detection
    
    Args:
        model: Trained autoencoder model
        X_data (np.array): Input data
    
    Returns:
        np.array: Reconstruction errors
    """
    
    reconstructed = model.predict(X_data, verbose=0)
    mse = np.mean(np.power(X_data - reconstructed, 2), axis=1)
    return mse


def find_optimal_threshold(reconstruction_errors, y_true, method='percentile'):
    """
    Find optimal threshold for anomaly detection
    
    Args:
        reconstruction_errors (np.array): Reconstruction errors
        y_true (np.array): True labels
        method (str): Method to determine threshold
    
    Returns:
        float: Optimal threshold
    """
    
    if method == 'percentile':
        # Use 95th percentile of normal data reconstruction errors
        normal_errors = reconstruction_errors[y_true == 0]
        threshold = np.percentile(normal_errors, 95)
    
    elif method == 'roc':
        # Find threshold that maximizes F1 score
        from sklearn.metrics import f1_score
        thresholds = np.linspace(reconstruction_errors.min(), reconstruction_errors.max(), 100)
        f1_scores = []
        
        for threshold in thresholds:
            y_pred = (reconstruction_errors > threshold).astype(int)
            f1_scores.append(f1_score(y_true, y_pred))
        
        optimal_idx = np.argmax(f1_scores)
        threshold = thresholds[optimal_idx]
    
    else:
        # Use standard deviation method
        normal_errors = reconstruction_errors[y_true == 0]
        threshold = normal_errors.mean() + 2 * normal_errors.std()
    
    return threshold


def train_autoencoder(data_path, model_save_path='../models/', epochs=100, batch_size=256):
    """
    Train the ICS anomaly detection autoencoder
    
    Args:
        data_path (str): Path to the training data
        model_save_path (str): Path to save the trained model
        epochs (int): Number of training epochs
        batch_size (int): Training batch size
    
    Returns:
        tuple: (autoencoder, encoder, scaler, threshold)
    """
    
    print("🚀 Starting ICS Anomaly Detection Model Training")
    print("="*60)
    
    # Load and prepare data
    print("📁 Loading ICS network flow data...")
    df = load_ics_data(data_path)
    
    # Extract features
    print("🔄 Extracting network flow features...")
    feature_columns = [col for col in df.columns if col != 'label']
    X = df[feature_columns].values
    y = df['label'].values
    
    print(f"Dataset shape: {X.shape}")
    print(f"Normal flows: {np.sum(y == 0)}")
    print(f"Anomalous flows: {np.sum(y == 1)}")
    print(f"Anomaly ratio: {y.mean():.3f}")
    
    # Split data - use only normal data for training autoencoder
    normal_indices = y == 0
    X_normal = X[normal_indices]
    
    # Split normal data into train/validation
    X_train, X_val = train_test_split(X_normal, test_size=0.2, random_state=42)
    
    # Normalize features
    print("📊 Normalizing features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_scaled = scaler.transform(X)  # Full dataset for evaluation
    
    print(f"Training samples: {len(X_train_scaled)}")
    print(f"Validation samples: {len(X_val_scaled)}")
    
    # Build autoencoder
    print("🏗️ Building autoencoder architecture...")
    input_dim = X_train_scaled.shape[1]
    autoencoder, encoder = build_autoencoder(input_dim, encoding_dim=16)
    
    # Compile model
    autoencoder.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='mse',
        metrics=['mae']
    )
    
    print("Model Architecture:")
    autoencoder.summary()
    
    # Setup callbacks
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_filename = f"ics_autoencoder_{timestamp}.h5"
    model_filepath = os.path.join(model_save_path, model_filename)
    
    # Create model directory if it doesn't exist
    os.makedirs(model_save_path, exist_ok=True)
    
    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=20,
            restore_best_weights=True,
            verbose=1
        ),
        ModelCheckpoint(
            filepath=model_filepath,
            monitor='val_loss',
            save_best_only=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=10,
            min_lr=1e-7,
            verbose=1
        )
    ]
    
    # Train autoencoder
    print(f"🎯 Training autoencoder for {epochs} epochs...")
    history = autoencoder.fit(
        X_train_scaled, X_train_scaled,  # Autoencoder: input = target
        validation_data=(X_val_scaled, X_val_scaled),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1
    )
    
    # Calculate reconstruction errors on full dataset
    print("📊 Calculating reconstruction errors...")
    reconstruction_errors = calculate_reconstruction_error(autoencoder, X_scaled)
    
    # Find optimal threshold
    print("🎯 Finding optimal anomaly threshold...")
    threshold = find_optimal_threshold(reconstruction_errors, y, method='percentile')
    
    # Evaluate model
    y_pred = (reconstruction_errors > threshold).astype(int)
    
    # Performance metrics
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    
    accuracy = accuracy_score(y, y_pred)
    precision = precision_score(y, y_pred)
    recall = recall_score(y, y_pred)
    f1 = f1_score(y, y_pred)
    
    print(f"\n🎉 Training Complete!")
    print(f"Optimal Threshold: {threshold:.6f}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")
    
    # Save additional components
    scaler_filepath = os.path.join(model_save_path, f"ics_scaler_{timestamp}.joblib")
    threshold_filepath = os.path.join(model_save_path, f"ics_threshold_{timestamp}.pkl")
    
    joblib.dump(scaler, scaler_filepath)
    with open(threshold_filepath, 'wb') as f:
        pickle.dump(threshold, f)
    
    print(f"✅ Scaler saved to: {scaler_filepath}")
    print(f"✅ Threshold saved to: {threshold_filepath}")
    
    # Generate evaluation plots
    plot_training_results(history, reconstruction_errors, y, threshold, model_save_path, timestamp)
    
    print(f"✅ Model saved to: {model_filepath}")
    
    return autoencoder, encoder, scaler, threshold


def plot_training_results(history, reconstruction_errors, y_true, threshold, save_path, timestamp):
    """
    Plot training results and evaluation metrics
    
    Args:
        history: Keras training history
        reconstruction_errors: Reconstruction errors
        y_true: True labels
        threshold: Anomaly threshold
        save_path: Path to save plots
        timestamp: Timestamp for file naming
    """
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Training history
    axes[0, 0].plot(history.history['loss'], label='Training Loss', marker='o')
    axes[0, 0].plot(history.history['val_loss'], label='Validation Loss', marker='s')
    axes[0, 0].set_title('Autoencoder Training Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('MSE Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Reconstruction error distribution
    normal_errors = reconstruction_errors[y_true == 0]
    anomaly_errors = reconstruction_errors[y_true == 1]
    
    axes[0, 1].hist(normal_errors, bins=50, alpha=0.7, label='Normal', density=True)
    axes[0, 1].hist(anomaly_errors, bins=50, alpha=0.7, label='Anomaly', density=True)
    axes[0, 1].axvline(threshold, color='red', linestyle='--', label=f'Threshold: {threshold:.4f}')
    axes[0, 1].set_title('Reconstruction Error Distribution')
    axes[0, 1].set_xlabel('Reconstruction Error')
    axes[0, 1].set_ylabel('Density')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # ROC Curve
    from sklearn.metrics import roc_curve, auc
    fpr, tpr, _ = roc_curve(y_true, reconstruction_errors)
    roc_auc = auc(fpr, tpr)
    
    axes[1, 0].plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
    axes[1, 0].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    axes[1, 0].set_xlim([0.0, 1.0])
    axes[1, 0].set_ylim([0.0, 1.05])
    axes[1, 0].set_xlabel('False Positive Rate')
    axes[1, 0].set_ylabel('True Positive Rate')
    axes[1, 0].set_title('ROC Curve')
    axes[1, 0].legend(loc="lower right")
    axes[1, 0].grid(True, alpha=0.3)
    
    # Confusion Matrix
    y_pred = (reconstruction_errors > threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Normal', 'Anomaly'],
                yticklabels=['Normal', 'Anomaly'],
                ax=axes[1, 1])
    axes[1, 1].set_title('Confusion Matrix')
    axes[1, 1].set_xlabel('Predicted')
    axes[1, 1].set_ylabel('Actual')
    
    plt.tight_layout()
    
    # Save plot
    plot_path = os.path.join(save_path, f"ics_training_results_{timestamp}.png")
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"✅ Training results plot saved to: {plot_path}")


def main():
    """Main function to handle command line arguments and start training"""
    
    parser = argparse.ArgumentParser(description='Train ICS Anomaly Detection Model')
    parser.add_argument('--data_path', type=str, default='../data/',
                        help='Path to the training data directory')
    parser.add_argument('--model_path', type=str, default='../models/',
                        help='Path to save the trained model')
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=256,
                        help='Training batch size')
    parser.add_argument('--encoding_dim', type=int, default=16,
                        help='Autoencoder encoding dimension')
    
    args = parser.parse_args()
    
    # Train the model
    autoencoder, encoder, scaler, threshold = train_autoencoder(
        data_path=args.data_path,
        model_save_path=args.model_path,
        epochs=args.epochs,
        batch_size=args.batch_size
    )
    
    print("🎯 ICS Anomaly Detection training pipeline completed successfully!")


if __name__ == "__main__":
    main()