#!/usr/bin/env python3
"""
Impulse Response Function Analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.vector_ar.var_model import VAR
from statsmodels.tsa.stattools import adfuller
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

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

def prepare_var_data(df):
    """Prepare VAR model data"""
    print("Preparing VAR model data...")
    
    # Create first-difference variables
    diff_vars = ['D_L_REAL_IMPORTS', 'D_L_EXRATE', 'D_L_USCPI']
    df['D_L_REAL_IMPORTS'] = df['L_REAL_IMPORTS'].diff()
    df['D_L_EXRATE'] = df['L_EXRATE'].diff()
    df['D_L_USCPI'] = df['L_USCPI'].diff()
    
    # Select first-difference variables
    diff_data = df[diff_vars].dropna()
    print(f"First difference data shape: {diff_data.shape}")
    
    # Check stationarity
    print("\nStationarity test results:")
    for var in diff_vars:
        result = adfuller(diff_data[var].dropna())
        print(f"{var}: ADF statistic = {result[0]:.4f}, p-value = {result[1]:.4f}")
    
    return diff_data, diff_vars

def fit_var_model(data, variables):
    """Fit VAR model"""
    print("Fitting VAR model...")
    
    # Select optimal lag order
    model = VAR(data)
    lag_order = model.select_order(maxlags=8)
    optimal_lag = lag_order.aic
    print(f"Optimal lag order (AIC): {optimal_lag}")
    
    # Fit VAR model
    var_model = VAR(data)
    fitted_model = var_model.fit(maxlags=optimal_lag)
    print(f"VAR model fitted successfully")
    print(f"Model summary:\n{fitted_model.summary()}")
    
    return fitted_model

def perform_irf_analysis(fitted_model, variables):
    """Perform Impulse Response Function analysis"""
    print("Performing IRF analysis...")
    
    # Create IRF analysis object
    irf = fitted_model.irf(periods=20)
    
    # Calculate impulse response functions
    irf_data = irf.irfs
    
    # Get variable names
    var_names = fitted_model.names
    
    print(f"IRF analysis completed for {len(var_names)} variables")
    print(f"Response periods: {irf_data.shape[0]}")
    
    return irf, irf_data, var_names

def create_irf_visualization(irf, var_names):
    """Create IRF visualization charts"""
    print("Creating IRF visualization charts...")
    
    # Get actual number of periods
    periods = irf.irfs.shape[0]
    
    # Create subplots
    fig, axes = plt.subplots(3, 3, figsize=(18, 15))
    fig.suptitle('Impulse Response Functions (IRF)', fontsize=16, fontweight='bold')
    
    # Set colors
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    
    # Plot each shock's response to each variable
    for i, shock_var in enumerate(var_names):
        for j, response_var in enumerate(var_names):
            ax = axes[i, j]
            
            # Get IRF data
            irf_values = irf.irfs[:, j, i]
            
            # Plot response curve
            ax.plot(range(periods), irf_values, linewidth=2, color=colors[i])
            ax.axhline(y=0, color='black', linestyle='--', alpha=0.5)
            ax.grid(True, alpha=0.3)
            
            # Set title and labels
            ax.set_title(f'Response of {response_var}\nto {shock_var} shock')
            ax.set_xlabel('Periods')
            ax.set_ylabel('Response')
            
            # Set x-axis ticks
            ax.set_xticks(range(0, periods, 5))
    
    plt.tight_layout()
    plt.savefig('data/irf_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()
    print("IRF analysis chart saved: data/irf_analysis.png")

def create_cumulative_irf_visualization(irf, var_names):
    """Create cumulative IRF visualization"""
    print("Creating cumulative IRF visualization...")
    
    # Get actual number of periods
    periods = irf.irfs.shape[0]
    
    # Create subplots
    fig, axes = plt.subplots(3, 3, figsize=(18, 15))
    fig.suptitle('Cumulative Impulse Response Functions', fontsize=16, fontweight='bold')
    
    # Set colors
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    
    # Plot cumulative response for each shock
    for i, shock_var in enumerate(var_names):
        for j, response_var in enumerate(var_names):
            ax = axes[i, j]
            
            # Get IRF data and calculate cumulative response
            irf_values = irf.irfs[:, j, i]
            cumulative_response = np.cumsum(irf_values)
            
            # Plot cumulative response curve
            ax.plot(range(periods), cumulative_response, linewidth=2, color=colors[i])
            ax.axhline(y=0, color='black', linestyle='--', alpha=0.5)
            ax.grid(True, alpha=0.3)
            
            # Set title and labels
            ax.set_title(f'Cumulative Response of {response_var}\nto {shock_var} shock')
            ax.set_xlabel('Periods')
            ax.set_ylabel('Cumulative Response')
            
            # Set x-axis ticks
            ax.set_xticks(range(0, periods, 5))
    
    plt.tight_layout()
    plt.savefig('data/cumulative_irf_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()
    print("Cumulative IRF analysis chart saved: data/cumulative_irf_analysis.png")

def save_irf_results(irf, var_names):
    """Save IRF results to CSV file"""
    print("Saving IRF results to CSV file...")
    
    # Get actual number of periods
    periods = irf.irfs.shape[0]
    
    # Create result DataFrame
    results = []
    for i, shock_var in enumerate(var_names):
        for j, response_var in enumerate(var_names):
            for t in range(periods):
                results.append({
                    'Shock_Variable': shock_var,
                    'Response_Variable': response_var,
                    'Period': t,
                    'Response': irf.irfs[t, j, i],
                    'Cumulative_Response': np.cumsum(irf.irfs[:, j, i])[t]
                })
    
    results_df = pd.DataFrame(results)
    
    # Save to CSV
    output_file = 'data/irf_results.csv'
    results_df.to_csv(output_file, index=False)
    print(f"IRF results saved to: {output_file}")
    
    # Save detailed results for each shock
    for i, shock_var in enumerate(var_names):
        shock_results = results_df[results_df['Shock_Variable'] == shock_var]
        shock_file = f'data/irf_{shock_var.lower()}_shock.csv'
        shock_results.to_csv(shock_file, index=False)
        print(f"{shock_var} shock results saved to: {shock_file}")

def print_irf_summary(irf, var_names):
    """Print IRF analysis summary"""
    print("\n" + "=" * 60)
    print("IRF Analysis Summary")
    print("=" * 60)
    
    # Get actual number of periods
    periods = irf.irfs.shape[0]
    
    for i, shock_var in enumerate(var_names):
        print(f"\n{shock_var} Shock Analysis:")
        print("-" * 30)
        
        for j, response_var in enumerate(var_names):
            if i != j:  # Skip self-response
                # Get IRF data
                irf_values = irf.irfs[:, j, i]
                cumulative_response = np.cumsum(irf_values)
                
                # Calculate key statistics
                max_response = np.max(irf_values)
                min_response = np.min(irf_values)
                final_response = irf_values[-1]
                cumulative_final = cumulative_response[-1]
                
                print(f"  Response of {response_var}:")
                print(f"    Max response: {max_response:.4f}")
                print(f"    Min response: {min_response:.4f}")
                print(f"    Final response: {final_response:.4f}")
                print(f"    Cumulative response: {cumulative_final:.4f}")

def main():
    """Main function"""
    print("Impulse Response Function (IRF) Analysis")
    print("=" * 50)
    
    # Load data
    df = load_analysis_data()
    if df is None:
        return
    
    # Prepare VAR data
    diff_data, variables = prepare_var_data(df)
    
    # Fit VAR model
    fitted_model = fit_var_model(diff_data, variables)
    
    # Perform IRF analysis
    irf, irf_data, var_names = perform_irf_analysis(fitted_model, variables)
    
    # Create visualization
    create_irf_visualization(irf, var_names)
    create_cumulative_irf_visualization(irf, var_names)
    
    # Save results
    save_irf_results(irf, var_names)
    
    # Print summary
    print_irf_summary(irf, var_names)
    
    print("\nIRF analysis completed!")

if __name__ == '__main__':
    main()
