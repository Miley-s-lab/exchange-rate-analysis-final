#!/usr/bin/env python3
"""
Simple Impulse Response Function (IRF) Analysis for VAR Model
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.vector_ar.var_model import VAR
import warnings
warnings.filterwarnings('ignore')

def perform_simple_irf_analysis():
    """Perform Simple Impulse Response Function Analysis"""
    
    print("=" * 60)
    print("IMPULSE RESPONSE FUNCTION (IRF) ANALYSIS")
    print("=" * 60)
    
    # Load data
    df = pd.read_csv('data/analysis_data.csv')
    df['Quarter_Date'] = pd.to_datetime(df['Quarter'].str.replace('Q', '-Q'))
    
    print(f"Data period: {df['Quarter'].min()} to {df['Quarter'].max()}")
    print(f"Number of observations: {len(df)}")
    
    # Define first-difference variables for VAR
    diff_vars = ['D_L_REAL_IMPORTS', 'D_L_EXRATE', 'D_L_USCPI']
    
    # Create first differences
    df['D_L_REAL_IMPORTS'] = df['L_REAL_IMPORTS'].diff()
    df['D_L_EXRATE'] = df['L_EXRATE'].diff()
    df['D_L_USCPI'] = df['L_USCPI'].diff()
    
    # Remove NaN values
    data = df[diff_vars].dropna()
    print(f"Data shape after removing NaN: {data.shape}")
    
    # 1. Fit VAR model
    print("\n" + "=" * 50)
    print("VAR MODEL ESTIMATION")
    print("=" * 50)
    
    model = VAR(data)
    lag_order = model.select_order(maxlags=8)
    optimal_lag = lag_order.aic
    print(f"Optimal lag length (AIC): {optimal_lag}")
    
    var_model = model.fit(maxlags=optimal_lag)
    print("VAR Model fitted successfully")
    
    # 2. Model stability test
    print("\n" + "=" * 50)
    print("MODEL STABILITY TEST")
    print("=" * 50)
    
    stability_results = var_model.is_stable(verbose=True)
    print(f"Model is stable: {stability_results}")
    
    if not stability_results:
        print("Warning: Model is not stable, IRF results may be unreliable")
        return None
    
    # 3. Impulse Response Function Analysis
    print("\n" + "=" * 50)
    print("IMPULSE RESPONSE FUNCTION ANALYSIS")
    print("=" * 50)
    
    # Set periods for IRF
    periods = 20
    print(f"IRF periods: {periods}")
    
    # Generate IRF using the built-in method
    try:
        irf = var_model.irf(periods)
        print("IRF generated successfully")
        
        # Get actual IRF data to check dimensions
        irf_data = irf.irfs
        actual_periods = irf_data.shape[0]
        print(f"Actual IRF periods: {actual_periods}")
        
        # 4. Create IRF visualizations
        create_irf_visualizations(irf, diff_vars, actual_periods)
        
        # 5. Analyze IRF results
        analyze_irf_results(irf, diff_vars, actual_periods)
        
        # 6. Save IRF data
        save_irf_data(irf, diff_vars, actual_periods)
        
        return irf, var_model
        
    except Exception as e:
        print(f"Error generating IRF: {e}")
        return None, var_model

def create_irf_visualizations(irf, variables, periods):
    """Create IRF visualizations"""
    
    print("\n" + "=" * 50)
    print("CREATING IRF VISUALIZATIONS")
    print("=" * 50)
    
    # Create figure with subplots
    fig, axes = plt.subplots(3, 3, figsize=(18, 15))
    fig.suptitle('Impulse Response Functions (IRF)', fontsize=16, fontweight='bold')
    
    # Define colors
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    
    # Plot IRF for each variable pair
    for i, response_var in enumerate(variables):
        for j, impulse_var in enumerate(variables):
            ax = axes[i, j]
            
            # Get IRF data for this pair
            irf_data = irf.irfs[:, i, j]
            
            # Plot IRF
            ax.plot(range(periods), irf_data, 
                   color=colors[j], linewidth=2, marker='o', markersize=3)
            ax.axhline(y=0, color='black', linestyle='--', alpha=0.5)
            ax.grid(True, alpha=0.3)
            
            # Set labels and title
            ax.set_title(f'{impulse_var} → {response_var}', fontweight='bold')
            ax.set_xlabel('Periods')
            ax.set_ylabel('Response')
    
    plt.tight_layout()
    plt.savefig('data/impulse_response_functions.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Create cumulative IRF plot
    create_cumulative_irf_plot(irf, variables, periods)

def create_cumulative_irf_plot(irf, variables, periods):
    """Create cumulative IRF plot"""
    
    fig, axes = plt.subplots(3, 3, figsize=(18, 15))
    fig.suptitle('Cumulative Impulse Response Functions', fontsize=16, fontweight='bold')
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    
    for i, response_var in enumerate(variables):
        for j, impulse_var in enumerate(variables):
            ax = axes[i, j]
            
            # Get IRF data for this pair
            irf_data = irf.irfs[:, i, j]
            
            # Calculate cumulative IRF
            cumulative_irf = np.cumsum(irf_data)
            
            # Plot cumulative IRF
            ax.plot(range(periods), cumulative_irf, 
                   color=colors[j], linewidth=2, marker='o', markersize=3)
            ax.axhline(y=0, color='black', linestyle='--', alpha=0.5)
            ax.grid(True, alpha=0.3)
            
            # Set labels and title
            ax.set_title(f'Cumulative: {impulse_var} → {response_var}', fontweight='bold')
            ax.set_xlabel('Periods')
            ax.set_ylabel('Cumulative Response')
    
    plt.tight_layout()
    plt.savefig('data/cumulative_impulse_response_functions.png', dpi=300, bbox_inches='tight')
    plt.show()

def analyze_irf_results(irf, variables, periods):
    """Analyze IRF results"""
    
    print("\n" + "=" * 50)
    print("IMPULSE RESPONSE ANALYSIS")
    print("=" * 50)
    
    # Analyze each impulse response
    for i, response_var in enumerate(variables):
        for j, impulse_var in enumerate(variables):
            print(f"\n{impulse_var} → {response_var}:")
            print("-" * 40)
            
            # Get response data
            response = irf.irfs[:, i, j]
            
            # Find peak response
            peak_idx = np.argmax(np.abs(response))
            peak_value = response[peak_idx]
            peak_period = peak_idx + 1
            
            print(f"  Peak response: {peak_value:.6f} at period {peak_period}")
            
            # Find when response becomes negligible (within 5% of peak)
            threshold = 0.05 * np.abs(peak_value)
            negligible_idx = np.where(np.abs(response) < threshold)[0]
            if len(negligible_idx) > 0:
                negligible_period = negligible_idx[0] + 1
                print(f"  Becomes negligible (< 5% of peak) at period {negligible_period}")
            else:
                print(f"  Response remains significant throughout {periods} periods")
            
            # Calculate persistence
            cumulative_response = np.sum(np.abs(response))
            print(f"  Cumulative absolute response: {cumulative_response:.6f}")
            
            # Check for oscillatory behavior
            sign_changes = np.sum(np.diff(np.sign(response)) != 0)
            print(f"  Sign changes: {sign_changes}")

def save_irf_data(irf, variables, periods):
    """Save IRF data to CSV files"""
    
    print("\n" + "=" * 50)
    print("SAVING IRF DATA")
    print("=" * 50)
    
    # Save detailed IRF data
    irf_data = irf.irfs
    
    # Create DataFrame for each variable pair
    for i, response_var in enumerate(variables):
        for j, impulse_var in enumerate(variables):
            response_data = irf_data[:, i, j]
            
            # Create DataFrame
            df = pd.DataFrame({
                'Period': range(1, periods + 1),
                'Response': response_data,
                'Cumulative_Response': np.cumsum(response_data),
                'Absolute_Response': np.abs(response_data)
            })
            
            # Save to CSV
            filename = f'data/irf_{impulse_var}_to_{response_var}.csv'
            df.to_csv(filename, index=False)
            print(f"Saved: {filename}")
    
    # Save summary statistics
    summary_data = []
    for i, response_var in enumerate(variables):
        for j, impulse_var in enumerate(variables):
            response = irf_data[:, i, j]
            
            # Find peak response
            peak_idx = np.argmax(np.abs(response))
            peak_value = response[peak_idx]
            peak_period = peak_idx + 1
            
            # Calculate statistics
            cumulative_response = np.sum(np.abs(response))
            sign_changes = np.sum(np.diff(np.sign(response)) != 0)
            
            summary_data.append({
                'Impulse_Variable': impulse_var,
                'Response_Variable': response_var,
                'Peak_Response': peak_value,
                'Peak_Period': peak_period,
                'Cumulative_Absolute': cumulative_response,
                'Sign_Changes': sign_changes,
                'Final_Response': response[-1]
            })
    
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv('data/irf_summary.csv', index=False)
    print("Saved: data/irf_summary.csv")

def main():
    """Main function"""
    try:
        irf, var_model = perform_simple_irf_analysis()
        
        if irf is not None:
            print("\n" + "=" * 60)
            print("IMPULSE RESPONSE FUNCTION ANALYSIS COMPLETED")
            print("=" * 60)
        else:
            print("\nIRF analysis failed")
            
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
