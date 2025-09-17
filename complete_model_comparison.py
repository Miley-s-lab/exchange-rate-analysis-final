#!/usr/bin/env python3
"""
Model Comparison Analysis: VAR vs ARIMA vs LSTM
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

# Import necessary libraries
try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False

# Import other analysis modules
from statsmodels.tsa.vector_ar.var_model import VAR
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller

def load_data():
    """Load data"""
    print("Loading data...")
    df = pd.read_csv('data/analysis_data.csv')
    
    # Create first-difference variables
    diff_vars = ['D_L_REAL_IMPORTS', 'D_L_EXRATE', 'D_L_USCPI']
    df['D_L_REAL_IMPORTS'] = df['L_REAL_IMPORTS'].diff()
    df['D_L_EXRATE'] = df['L_EXRATE'].diff()
    df['D_L_USCPI'] = df['L_USCPI'].diff()
    
    # Select first-difference variables
    diff_data = df[diff_vars].dropna()
    
    print(f"Data shape: {diff_data.shape}")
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
        LSTM(64, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        LSTM(32, return_sequences=True),
        Dropout(0.2),
        LSTM(16),
        Dropout(0.2),
        Dense(n_features)
    ])
    model.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])
    return model

def train_lstm_model(X_train, y_train, X_val, y_val, n_features):
    """Train LSTM model"""
    model = build_lstm_model((X_train.shape[1], X_train.shape[2]), n_features)
    
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=0.0001)
    ]
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=100,
        batch_size=16,
        callbacks=callbacks,
        verbose=0
    )
    
    return model, history

def var_forecasting(train_data, test_data, variables):
    """VAR model forecasting"""
    print("Training VAR model...")
    
    # Select optimal lag order
    model = VAR(train_data)
    lag_order = model.select_order(maxlags=8)
    optimal_lag = lag_order.aic
    
    # Fit VAR model
    var_model = VAR(train_data)
    fitted_model = var_model.fit(maxlags=optimal_lag)
    
    # Forecast
    forecast = fitted_model.forecast(train_data.values, steps=len(test_data))
    return forecast

def arima_forecasting(train_data, test_data, variables):
    """ARIMA model forecasting"""
    print("Training ARIMA model...")
    arima_predictions = []
    
    for i, var in enumerate(variables):
        try:
            # Create series with time index
            series = train_data[var].dropna()
            
            # Fit ARIMA model
            model = ARIMA(series, order=(1, 0, 1))
            fitted_model = model.fit()
            
            # Forecast
            forecast = fitted_model.forecast(steps=len(test_data))
            arima_predictions.append(forecast)
            
        except Exception as e:
            print(f"ARIMA model fitting failed {var}: {e}")
            # Use simple moving average as fallback
            forecast = np.full(len(test_data), train_data[var].mean())
            arima_predictions.append(forecast)
    
    # Check and handle NaN values
    arima_predictions = np.array(arima_predictions).T
    if np.isnan(arima_predictions).any():
        print("Warning: ARIMA predictions contain NaN values, using forward fill")
        arima_predictions = pd.DataFrame(arima_predictions).fillna(method='ffill').values
    
    # If still NaN values, fill with mean
    if np.isnan(arima_predictions).any():
        for i in range(arima_predictions.shape[1]):
            if np.isnan(arima_predictions[:, i]).any():
                mean_val = np.nanmean(arima_predictions[:, i])
                arima_predictions[:, i] = np.nan_to_num(arima_predictions[:, i], nan=mean_val)
    
    return arima_predictions

def lstm_forecasting(train_data, test_data, variables):
    """LSTM model forecasting"""
    if not TENSORFLOW_AVAILABLE:
        print("TensorFlow not available, skipping LSTM analysis")
        return None
    
    print("Training LSTM model...")
    
    # Data standardization
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_train = scaler.fit_transform(train_data)
    scaled_test = scaler.transform(test_data)
    
    # Create sequence data
    look_back = 4
    X_train, y_train = create_lstm_sequences(scaled_train, look_back)
    
    # Split validation set
    val_size = int(len(X_train) * 0.2)
    X_val, y_val = X_train[-val_size:], y_train[-val_size:]
    X_train, y_train = X_train[:-val_size], y_train[:-val_size]
    
    # Train model
    n_features = len(variables)
    model, history = train_lstm_model(X_train, y_train, X_val, y_val, n_features)
    
    # Forecast
    lstm_predictions = []
    last_sequence = X_train[-1:]  # Use last training sequence
    
    for i in range(len(test_data)):
        # Predict next step
        next_pred = model.predict(last_sequence, verbose=0)
        lstm_predictions.append(next_pred[0])
        
        # Update sequence (sliding window)
        last_sequence = np.roll(last_sequence, -1, axis=1)
        last_sequence[0, -1] = next_pred[0]
    
    # Inverse transform
    lstm_predictions = np.array(lstm_predictions)
    lstm_predictions = scaler.inverse_transform(lstm_predictions)
    
    return lstm_predictions

def calculate_metrics(actual, predicted, model_name, variable):
    """Calculate evaluation metrics"""
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mae = mean_absolute_error(actual, predicted)
    
    # MAPE calculation
    mape = np.mean(np.abs((actual - predicted) / actual)) * 100
    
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

def create_comparison_plots(test_data, var_pred, arima_pred, lstm_pred, variables):
    """Create comparison visualization"""
    print("Creating comparison visualization...")
    
    # Colors
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    
    fig, axes = plt.subplots(3, 1, figsize=(15, 12))
    fig.suptitle('Model Comparison: VAR vs ARIMA vs LSTM', fontsize=16, fontweight='bold')
    
    for i, var in enumerate(variables):
        ax = axes[i]
        
        # Plot actual values
        ax.plot(test_data[var].values, label='Actual', linewidth=2, color='black', alpha=0.8)
        
        # Plot predictions
        ax.plot(var_pred[:, i], label='VAR', linewidth=2, color=colors[0], alpha=0.8)
        ax.plot(arima_pred[:, i], label='ARIMA', linewidth=2, color=colors[1], alpha=0.8)
        if lstm_pred is not None:
            ax.plot(lstm_pred[:, i], label='LSTM', linewidth=2, color=colors[2], alpha=0.8)
        
        ax.set_title(f'{var} - Model Predictions Comparison')
        ax.set_xlabel('Time Steps')
        ax.set_ylabel('Value')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('data/complete_model_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()

def create_performance_plot(metrics_df):
    """Create performance comparison plot"""
    print("Creating performance comparison plot...")
    
    # Prepare data
    metrics = ['RMSE', 'MAE', 'Direction_Accuracy']
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    for i, metric in enumerate(metrics):
        ax = axes[i]
        
        # Create pivot table
        pivot_data = metrics_df.pivot(index='Variable', columns='Model', values=metric)
        
        # Plot bar chart
        pivot_data.plot(kind='bar', ax=ax, color=['#1f77b4', '#ff7f0e', '#2ca02c'])
        ax.set_title(f'{metric} Comparison')
        ax.set_xlabel('Variable')
        ax.set_ylabel(metric)
        ax.legend(title='Model')
        ax.tick_params(axis='x', rotation=45)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('data/complete_model_performance.png', dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()

def create_forecast_error_analysis(test_data, var_pred, arima_pred, lstm_pred, variables):
    """Create forecast error analysis"""
    print("Creating forecast error analysis...")
    
    fig, axes = plt.subplots(3, 3, figsize=(18, 15))
    fig.suptitle('Forecast Error Analysis by Model and Variable', fontsize=16, fontweight='bold')
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    model_names = ['VAR', 'ARIMA', 'LSTM']
    predictions = [var_pred, arima_pred, lstm_pred]
    
    for i, var in enumerate(variables):
        for j, (model_name, pred) in enumerate(zip(model_names, predictions)):
            if pred is not None:
                ax = axes[i, j]
                
                # Calculate errors
                actual = test_data[var].values
                predicted = pred[:, i]
                errors = actual - predicted
                
                # Plot error time series
                ax.plot(errors, color=colors[j], linewidth=2, alpha=0.8)
                ax.axhline(y=0, color='black', linestyle='--', alpha=0.7)
                ax.set_title(f'{var} - {model_name} Errors')
                ax.set_xlabel('Time Steps')
                ax.set_ylabel('Error')
                ax.grid(True, alpha=0.3)
                
                # Add error statistics
                rmse = np.sqrt(np.mean(errors**2))
                mae = np.mean(np.abs(errors))
                ax.text(0.02, 0.98, f'RMSE: {rmse:.4f}\nMAE: {mae:.4f}', 
                       transform=ax.transAxes, verticalalignment='top',
                       bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
            else:
                axes[i, j].text(0.5, 0.5, f'{model_name}\nNot Available', 
                               ha='center', va='center', transform=axes[i, j].transAxes)
                axes[i, j].set_title(f'{var} - {model_name} Errors')
    
    plt.tight_layout()
    plt.savefig('data/forecast_error_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()
    print("Forecast error analysis chart saved: data/forecast_error_analysis.png")

def main():
    """Main function"""
    print("Complete Model Comparison Analysis: VAR vs ARIMA vs LSTM")
    print("=" * 60)
    
    # 1. Load data
    diff_data, variables = load_data()
    
    # 2. Split data
    train_size = int(len(diff_data) * 0.7)
    train_data = diff_data[:train_size]
    test_data = diff_data[train_size:]
    
    print(f"Training set: {len(train_data)} samples")
    print(f"Test set: {len(test_data)} samples")
    
    # 3. Model forecasting
    print("\nModel forecasting")
    print("-" * 30)
    
    # VAR forecasting
    var_pred = var_forecasting(train_data, test_data, variables)
    print("VAR forecasting completed")
    
    # ARIMA forecasting
    arima_pred = arima_forecasting(train_data, test_data, variables)
    print("ARIMA forecasting completed")
    
    # LSTM forecasting
    lstm_pred = lstm_forecasting(train_data, test_data, variables)
    if lstm_pred is not None:
        print("LSTM forecasting completed")
    else:
        print("LSTM forecasting skipped")
    
    # 4. Calculate evaluation metrics
    print("\nCalculating evaluation metrics")
    print("-" * 30)
    
    metrics_list = []
    for i, var in enumerate(variables):
        # VAR results
        var_metrics = calculate_metrics(test_data[var].values, var_pred[:, i], 'VAR', var)
        metrics_list.append(var_metrics)
        
        # ARIMA results
        arima_metrics = calculate_metrics(test_data[var].values, arima_pred[:, i], 'ARIMA', var)
        metrics_list.append(arima_metrics)
        
        # LSTM results
        if lstm_pred is not None:
            lstm_metrics = calculate_metrics(test_data[var].values, lstm_pred[:, i], 'LSTM', var)
            metrics_list.append(lstm_metrics)
    
    # 5. Display results in table format
    print("\n" + "=" * 80)
    print("MODEL COMPARISON RESULTS")
    print("=" * 80)
    
    for i, var in enumerate(variables):
        print(f"\n{var} - Model Comparison:")
        print("-" * 60)
        print(f"{'Model':<8} {'RMSE':<8} {'MAE':<8} {'MAPE':<10} {'Direction':<10}")
        print("-" * 60)
        
        # Get metrics for this variable
        var_metrics = [m for m in metrics_list if m['Variable'] == var]
        
        for metrics in var_metrics:
            model = metrics['Model']
            rmse = metrics['RMSE']
            mae = metrics['MAE']
            mape = metrics['MAPE']
            direction = metrics['Direction_Accuracy']
            
            print(f"{model:<8} {rmse:<8.4f} {mae:<8.4f} {mape:<10.2f} {direction:<10.2f}")
        
        print("-" * 60)
    
    print("\n" + "=" * 80)
    
    # 5. Save results
    metrics_df = pd.DataFrame(metrics_list)
    metrics_df.to_csv('data/complete_model_comparison_results.csv', index=False)
    print(f"\nComparison results saved to: data/complete_model_comparison_results.csv")
    
    # 6. Create visualization
    create_comparison_plots(test_data, var_pred, arima_pred, lstm_pred, variables)
    create_performance_plot(metrics_df)
    create_forecast_error_analysis(test_data, var_pred, arima_pred, lstm_pred, variables)
    
    print("\nComplete model comparison analysis completed!")

if __name__ == '__main__':
    main()
