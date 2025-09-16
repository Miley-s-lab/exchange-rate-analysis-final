#!/usr/bin/env python3
"""
Variance Decomposition Analysis for VAR Model
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.vector_ar.var_model import VAR
import warnings
warnings.filterwarnings('ignore')

def perform_variance_decomposition_analysis():
    """Perform Variance Decomposition Analysis"""
    
    print("=" * 60)
    print("VARIANCE DECOMPOSITION ANALYSIS")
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
        print("Warning: Model is not stable, variance decomposition results may be unreliable")
        return None
    
    # 3. Variance Decomposition Analysis
    print("\n" + "=" * 50)
    print("VARIANCE DECOMPOSITION ANALYSIS")
    print("=" * 50)
    
    # Set periods for variance decomposition
    periods = 20
    print(f"Variance decomposition periods: {periods}")
    
    # Generate variance decomposition
    try:
        # Get variance decomposition
        vd = var_model.fevd(periods)
        print("Variance decomposition computed successfully")
        
        # 4. Analyze variance decomposition results
        analyze_variance_decomposition(vd, diff_vars, periods)
        
        # 5. Create variance decomposition visualizations
        create_variance_decomposition_visualizations(vd, diff_vars, periods)
        
        # 6. Save variance decomposition results
        save_variance_decomposition_data(vd, diff_vars, periods)
        
        return vd, var_model
        
    except Exception as e:
        print(f"Error in variance decomposition: {e}")
        return None, var_model

def analyze_variance_decomposition(vd, variables, periods):
    """Analyze variance decomposition results"""
    
    print("\n" + "=" * 50)
    print("VARIANCE DECOMPOSITION ANALYSIS")
    print("=" * 50)
    
    # Print variance decomposition results
    for i, response_var in enumerate(variables):
        print(f"\n{response_var} - Forecast Error Variance Decomposition:")
        print("-" * 60)
        
        # Get variance decomposition for this variable
        vd_data = vd.decomp[i]
        
        # Print header
        print(f"{'Period':<8}", end="")
        for j, impulse_var in enumerate(variables):
            print(f"{impulse_var:<20}", end="")
        print("Total")
        print("-" * 80)
        
        # Print results for each period
        for period in range(periods):
            print(f"{period+1:<8}", end="")
            total = 0
            for j in range(len(variables)):
                value = vd_data[period, j]
                total += value
                print(f"{value:<20.4f}", end="")
            print(f"{total:.4f}")
        
        # Analyze the results
        print(f"\n{response_var} - Analysis:")
        print("-" * 30)
        
        # Final period analysis
        final_vd = vd_data[-1, :]
        total_final = np.sum(final_vd)
        
        for j, impulse_var in enumerate(variables):
            contribution = final_vd[j]
            percentage = (contribution / total_final) * 100
            print(f"  {impulse_var}: {contribution:.4f} ({percentage:.2f}%)")
        
        # Find dominant shock
        dominant_idx = np.argmax(final_vd)
        dominant_var = variables[dominant_idx]
        dominant_contribution = final_vd[dominant_idx]
        dominant_percentage = (dominant_contribution / total_final) * 100
        
        print(f"  Dominant shock: {dominant_var} ({dominant_percentage:.2f}%)")

def create_variance_decomposition_visualizations(vd, variables, periods):
    """Create variance decomposition visualizations"""
    
    print("\n" + "=" * 50)
    print("CREATING VARIANCE DECOMPOSITION VISUALIZATIONS")
    print("=" * 50)
    
    # Create figure with subplots
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle('Variance Decomposition Analysis', fontsize=16, fontweight='bold')
    
    # Define colors
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    
    # Plot variance decomposition for each variable
    for i, response_var in enumerate(variables):
        ax = axes[i]
        
        # Get variance decomposition data
        vd_data = vd.decomp[i]
        
        # Create stacked area plot
        periods_range = range(1, periods + 1)
        
        # Plot each shock's contribution
        bottom = np.zeros(periods)
        for j, impulse_var in enumerate(variables):
            ax.fill_between(periods_range, bottom, bottom + vd_data[:, j], 
                           label=impulse_var, color=colors[j], alpha=0.7)
            bottom += vd_data[:, j]
        
        # Customize plot
        ax.set_title(f'{response_var}\nForecast Error Variance Decomposition', fontweight='bold')
        ax.set_xlabel('Periods')
        ax.set_ylabel('Variance Contribution')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1)
    
    plt.tight_layout()
    plt.savefig('data/variance_decomposition_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Create percentage contribution plot
    create_percentage_contribution_plot(vd, variables, periods)

def create_percentage_contribution_plot(vd, variables, periods):
    """Create percentage contribution plot"""
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle('Percentage Contribution to Forecast Error Variance', fontsize=16, fontweight='bold')
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    
    for i, response_var in enumerate(variables):
        ax = axes[i]
        
        # Get variance decomposition data
        vd_data = vd.decomp[i]
        
        # Calculate percentage contributions
        percentage_data = vd_data * 100
        
        # Plot each shock's percentage contribution
        periods_range = range(1, periods + 1)
        
        for j, impulse_var in enumerate(variables):
            ax.plot(periods_range, percentage_data[:, j], 
                   label=impulse_var, color=colors[j], linewidth=2, marker='o', markersize=3)
        
        # Customize plot
        ax.set_title(f'{response_var}\nPercentage Contribution (%)', fontweight='bold')
        ax.set_xlabel('Periods')
        ax.set_ylabel('Percentage Contribution (%)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 100)
    
    plt.tight_layout()
    plt.savefig('data/variance_decomposition_percentage.png', dpi=300, bbox_inches='tight')
    plt.show()

def save_variance_decomposition_data(vd, variables, periods):
    """Save variance decomposition data"""
    
    print("\n" + "=" * 50)
    print("SAVING VARIANCE DECOMPOSITION DATA")
    print("=" * 50)
    
    # Save detailed variance decomposition data
    for i, response_var in enumerate(variables):
        vd_data = vd.decomp[i]
        
        # Create DataFrame
        df = pd.DataFrame(vd_data, columns=variables)
        df.index = range(1, periods + 1)
        df.index.name = 'Period'
        
        # Save to CSV
        filename = f'data/variance_decomposition_{response_var}.csv'
        df.to_csv(filename)
        print(f"Saved: {filename}")
    
    # Save summary statistics
    summary_data = []
    for i, response_var in enumerate(variables):
        vd_data = vd.decomp[i]
        final_vd = vd_data[-1, :]
        total = np.sum(final_vd)
        
        for j, impulse_var in enumerate(variables):
            contribution = final_vd[j]
            percentage = (contribution / total) * 100
            
            summary_data.append({
                'Response_Variable': response_var,
                'Impulse_Variable': impulse_var,
                'Final_Contribution': contribution,
                'Final_Percentage': percentage
            })
    
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv('data/variance_decomposition_summary.csv', index=False)
    print("Saved: data/variance_decomposition_summary.csv")

def main():
    """Main function"""
    try:
        vd, var_model = perform_variance_decomposition_analysis()
        
        if vd is not None:
            print("\n" + "=" * 60)
            print("VARIANCE DECOMPOSITION ANALYSIS COMPLETED")
            print("=" * 60)
        else:
            print("\nVariance decomposition analysis failed")
            
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
