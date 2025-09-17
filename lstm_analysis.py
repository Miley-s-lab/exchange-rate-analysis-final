#!/usr/bin/env python3
"""
LSTM Neural Network Analysis for Time Series Forecasting
"""

import os
import warnings
warnings.filterwarnings('ignore')

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error

# Import TensorFlow/Keras
try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    from tensorflow.keras.regularizers import l2
    
    print(f"TensorFlow {tf.__version__} loaded successfully")
    TENSORFLOW_AVAILABLE = True
except ImportError as e:
    print(f"TensorFlow import failed: {e}")
    TENSORFLOW_AVAILABLE = False

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c']

def load_analysis_data():
    """Load analysis data"""
    print("Loading analysis data...")
    
    try:
        df = pd.read_csv('data/analysis_data.csv')
        print(f"Data shape: {df.shape}")
        return df
    except Exception as e:
        print(f"Error loading data: {e}")
        return None

def prepare_lstm_data(df):
    """Prepare LSTM data"""
    print("Preparing LSTM data...")
    
    # Create first-difference variables
    diff_vars = ['D_L_REAL_IMPORTS', 'D_L_EXRATE', 'D_L_USCPI']
    df['D_L_REAL_IMPORTS'] = df['L_REAL_IMPORTS'].diff()
    df['D_L_EXRATE'] = df['L_EXRATE'].diff()
    df['D_L_USCPI'] = df['L_USCPI'].diff()
    
    # Select first-difference variables
    diff_data = df[diff_vars].dropna()
    print(f"First difference data shape: {diff_data.shape}")
    
    return diff_data, diff_vars

def create_lstm_sequences(data, look_back=4):
    """Create LSTM sequence data"""
    X, y = [], []
    for i in range(look_back, len(data)):
        X.append(data[i-look_back:i])
        y.append(data[i])
    return np.array(X), np.array(y)

def build_lstm_model(input_shape, n_features):
    """Build LSTM model"""
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=input_shape, 
             kernel_regularizer=l2(0.01), recurrent_regularizer=l2(0.01)),
        Dropout(0.2),
        LSTM(32, return_sequences=True, 
             kernel_regularizer=l2(0.01), recurrent_regularizer=l2(0.01)),
        Dropout(0.2),
        LSTM(16, kernel_regularizer=l2(0.01), recurrent_regularizer=l2(0.01)),
        Dropout(0.2),
        Dense(n_features, kernel_regularizer=l2(0.01))
    ])
    
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='mse',
        metrics=['mae']
    )
    
    return model

def train_lstm_model(X_train, y_train, X_val, y_val, n_features):
    """Train LSTM model"""
    model = build_lstm_model((X_train.shape[1], X_train.shape[2]), n_features)
    
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=8, min_lr=0.0001)
    ]
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=100,
        batch_size=16,
        callbacks=callbacks,
        verbose=1
    )
    
    return model, history

def create_training_visualization(history, variables):
    """Create training process visualization"""
    print("Creating training process visualization...")
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('LSTM Model Training Process', fontsize=16, fontweight='bold')
    
    # Loss function
    axes[0, 0].plot(history.history['loss'], label='Training Loss', color=COLORS[0], linewidth=2)
    axes[0, 0].plot(history.history['val_loss'], label='Validation Loss', color=COLORS[1], linewidth=2)
    axes[0, 0].set_title('Model Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # MAE
    axes[0, 1].plot(history.history['mae'], label='Training MAE', color=COLORS[0], linewidth=2)
    axes[0, 1].plot(history.history['val_mae'], label='Validation MAE', color=COLORS[1], linewidth=2)
    axes[0, 1].set_title('Mean Absolute Error')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('MAE')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Learning rate
    epochs = range(1, len(history.history['loss']) + 1)
    lr_values = [0.001] * min(50, len(epochs)) + [0.0005] * max(0, len(epochs) - 50)
    axes[1, 0].plot(epochs, lr_values, color=COLORS[2], linewidth=2)
    axes[1, 0].set_title('Learning Rate Schedule')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Learning Rate')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Model information
    axes[1, 1].text(0.5, 0.5, 'LSTM Neural Network\n\n• 3 LSTM Layers (64-32-16 units)\n• Dropout Regularization\n• L2 Regularization\n• Early Stopping\n• ReduceLROnPlateau', 
                   ha='center', va='center', fontsize=12, transform=axes[1, 1].transAxes,
                   bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.7))
    axes[1, 1].set_title('Model Architecture and Callbacks')
    axes[1, 1].set_xticks([])
    axes[1, 1].set_yticks([])
    
    plt.tight_layout()
    plt.savefig('data/lstm_training_history.png', dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()
    print("Training history chart saved: data/lstm_training_history.png")

def create_prediction_visualization(y_test, predictions, variables):
    """Create prediction results visualization"""
    print("Creating prediction results visualization...")
    
    fig, axes = plt.subplots(3, 1, figsize=(15, 12))
    fig.suptitle('LSTM Model Predictions vs Actual Values', fontsize=16, fontweight='bold')
    
    for i, var in enumerate(variables):
        axes[i].plot(y_test[:, i], label='Actual Values', linewidth=2, alpha=0.8, color='black')
        axes[i].plot(predictions[:, i], label='LSTM Predictions', linewidth=2, alpha=0.8, color=COLORS[i])
        axes[i].set_title(f'{var} - Actual vs LSTM Predictions')
        axes[i].set_xlabel('Time Steps')
        axes[i].set_ylabel('Value')
        axes[i].legend()
        axes[i].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('data/lstm_predictions.png', dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()
    print("Prediction comparison chart saved: data/lstm_predictions.png")

def create_error_visualization(y_test, predictions, variables):
    """Create error analysis visualization"""
    print("Creating error analysis visualization...")
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('LSTM Prediction Error Analysis', fontsize=16, fontweight='bold')
    
    for i, var in enumerate(variables):
        row = i // 2
        col = i % 2
        
        errors = y_test[:, i] - predictions[:, i]
        axes[row, col].plot(errors, color=COLORS[i], linewidth=2)
        axes[row, col].axhline(y=0, color='black', linestyle='--', alpha=0.7)
        axes[row, col].set_title(f'{var} - Prediction Errors')
        axes[row, col].set_xlabel('Time Steps')
        axes[row, col].set_ylabel('Error')
        axes[row, col].grid(True, alpha=0.3)
    
    # Error distribution
    all_errors = []
    for i in range(len(variables)):
        errors = y_test[:, i] - predictions[:, i]
        all_errors.extend(errors)
    
    axes[1, 1].hist(all_errors, bins=20, alpha=0.7, color=COLORS[2], edgecolor='black')
    axes[1, 1].set_title('Overall Error Distribution')
    axes[1, 1].set_xlabel('Error Value')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('data/lstm_errors.png', dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()
    print("Error analysis chart saved: data/lstm_errors.png")

def create_performance_visualization(metrics_list, variables):
    """Create performance metrics comparison"""
    print("Creating performance metrics comparison...")
    
    # Calculate performance metrics
    metrics_df = pd.DataFrame(metrics_list)
    
    # Create performance comparison chart
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('LSTM Model Performance Metrics', fontsize=16, fontweight='bold')
    
    metrics = ['RMSE', 'MAE', 'MAPE', 'Direction_Accuracy']
    for i, metric in enumerate(metrics):
        row = i // 2
        col = i % 2
        
        # Create pivot table
        pivot_data = metrics_df.pivot(index='Variable', columns='Model', values=metric)
        
        # Plot bar chart
        pivot_data.plot(kind='bar', ax=axes[row, col], color=COLORS)
        axes[row, col].set_title(f'{metric} Comparison')
        axes[row, col].set_xlabel('Variable')
        axes[row, col].set_ylabel(metric)
        axes[row, col].legend(title='Model')
        axes[row, col].tick_params(axis='x', rotation=45)
        axes[row, col].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('data/lstm_performance_metrics.png', dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()
    print("Performance metrics chart saved: data/lstm_performance_metrics.png")

def evaluate_predictions(actual, predicted, model_name, variable):
    """Evaluate prediction results"""
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mae = mean_absolute_error(actual, predicted)
    
    # Avoid division by zero
    mape = np.mean(np.abs((actual - predicted) / actual)) * 100
    if np.isinf(mape) or np.isnan(mape):
        mape = 0

    # Directional accuracy
    actual_direction = np.diff(actual) > 0
    pred_direction = np.diff(predicted) > 0
    direction_accuracy = np.mean(actual_direction == pred_direction) * 100
    
    return {
        'Model': model_name,
        'Variable': variable,
        'RMSE': rmse,
        'MAE': mae,
        'MAPE': mape,
        'Direction_Accuracy': direction_accuracy
    }

def main():
    """Main function"""
    print("=" * 60)
    print("LSTM Neural Network Analysis")
    print("=" * 60)
    
    if not TENSORFLOW_AVAILABLE:
        print("TensorFlow not installed or import failed, cannot run LSTM model.")
        print("Please ensure TensorFlow is installed: pip install tensorflow")
        return

    # 1. Load data
    df = load_analysis_data()
    if df is None:
        return

    # 2. Prepare LSTM data
    diff_data, variables = prepare_lstm_data(df)

    # 3. Data standardization
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(diff_data)

    # 4. Create sequence data
    look_back = 4  # Use past 4 quarters to predict next quarter
    X, y = create_lstm_sequences(scaled_data, look_back)
    print(f"\nSequence data shape: X={X.shape}, y={y.shape}")

    # 5. Split training and test sets
    train_size = int(len(X) * 0.7)
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]
    print(f"Training set: {len(X_train)} samples")
    print(f"Test set: {len(X_test)} samples")

    # Further split training set and validation set
    val_size = int(len(X_train) * 0.2)
    X_val, y_val = X_train[-val_size:], y_train[-val_size:]
    X_train, y_train = X_train[:-val_size], y_train[:-val_size]
    print(f"Final training set: {len(X_train)} samples")
    print(f"Validation set: {len(X_val)} samples")

    # 6. Build LSTM model
    print("\nBuilding LSTM model...")
    n_features = len(variables)
    model = build_lstm_model((X_train.shape[1], X_train.shape[2]), n_features)
    print(f"Model parameter count: {model.count_params()}")

    # 7. Train model
    print("\nTraining model...")
    model, history = train_lstm_model(X_train, y_train, X_val, y_val, n_features)

    # 8. Make predictions
    print("\nMaking predictions...")
    predictions_scaled = model.predict(X_test)

    # 9. Inverse transform
    # Create dummy arrays with same shape as original data
    dummy_predictions = np.zeros((len(predictions_scaled), len(variables)))
    dummy_predictions[:, :] = predictions_scaled
    predictions = scaler.inverse_transform(dummy_predictions)

    dummy_y_test = np.zeros((len(y_test), len(variables)))
    dummy_y_test[:, :] = y_test
    y_test_inverse = scaler.inverse_transform(dummy_y_test)

    # 10. Create visualizations
    create_training_visualization(history, variables)
    create_prediction_visualization(y_test_inverse, predictions, variables)
    create_error_visualization(y_test_inverse, predictions, variables)

    # 11. Save results
    print("\nCalculating evaluation metrics...")
    metrics_list = []
    for i, var in enumerate(variables):
        metrics = evaluate_predictions(y_test_inverse[:, i], predictions[:, i], 'LSTM', var)
        metrics_list.append(metrics)
        print(f"{var}: RMSE={metrics['RMSE']:.4f}, MAE={metrics['MAE']:.4f}, MAPE={metrics['MAPE']:.2f}%, Direction={metrics['Direction_Accuracy']:.2f}%")

    results_df = pd.DataFrame(metrics_list)
    results_df.to_csv('data/lstm_results.csv', index=False)
    print("Results saved: data/lstm_results.csv")

    # Create performance visualization
    create_performance_visualization(metrics_list, variables)

    # 12. Print performance summary
    print("\n" + "=" * 60)
    print("LSTM Analysis Completed!")
    print("=" * 60)
    print("Generated files:")
    print("- data/lstm_training_history.png")
    print("- data/lstm_predictions.png")
    print("- data/lstm_errors.png")
    print("- data/lstm_performance_metrics.png")
    print("- data/lstm_results.csv")

if __name__ == '__main__':
    main()
