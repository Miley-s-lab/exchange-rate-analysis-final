#!/usr/bin/env python3
"""
Granger Causality Test for VAR Model
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.vector_ar.var_model import VAR
from statsmodels.tsa.stattools import grangercausalitytests
from statsmodels.stats.diagnostic import acorr_ljungbox
import warnings
warnings.filterwarnings('ignore')

def perform_granger_causality_test():
    """Perform Granger Causality Test"""
    
    print("=" * 60)
    print("GRANGER CAUSALITY TEST")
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
    
    # 1. Determine optimal lag length
    print("\n" + "=" * 50)
    print("DETERMINING OPTIMAL LAG LENGTH")
    print("=" * 50)
    
    model = VAR(data)
    lag_order = model.select_order(maxlags=8)
    print("Lag order selection results:")
    print(lag_order.summary())
    
    optimal_lag = lag_order.aic
    print(f"\nOptimal lag length (AIC): {optimal_lag}")
    
    # 2. Fit VAR model
    print("\n" + "=" * 50)
    print("VAR MODEL ESTIMATION")
    print("=" * 50)
    
    var_model = model.fit(maxlags=optimal_lag)
    print("VAR Model Summary:")
    print(var_model.summary())
    
    # 3. Model stability test
    print("\n" + "=" * 50)
    print("MODEL STABILITY TEST")
    print("=" * 50)
    
    stability_results = var_model.is_stable(verbose=True)
    print(f"Model is stable: {stability_results}")
    
    if stability_results:
        print("All eigenvalues are inside the unit circle")
    else:
        print("Warning: Some eigenvalues are outside the unit circle")
        return None, None
    
    # 4. Granger Causality Tests
    print("\n" + "=" * 50)
    print("GRANGER CAUSALITY TESTS")
    print("=" * 50)
    
    # Test all possible pairs
    variables = ['D_L_REAL_IMPORTS', 'D_L_EXRATE', 'D_L_USCPI']
    var_names = ['D_L_REAL_IMPORTS', 'D_L_EXRATE', 'D_L_USCPI']
    
    granger_results = {}
    
    for i, cause_var in enumerate(variables):
        for j, effect_var in enumerate(variables):
            if i != j:  # Don't test self-causality
                print(f"\nTesting: {var_names[i]} → {var_names[j]}")
                print("-" * 40)
                
                try:
                    # Perform Granger causality test
                    test_result = grangercausalitytests(
                        data[[effect_var, cause_var]], 
                        maxlag=optimal_lag, 
                        verbose=False
                    )
                    
                    # Extract p-values for different lags
                    p_values = []
                    for lag in range(1, optimal_lag + 1):
                        p_val = test_result[lag][0]['ssr_ftest'][1]
                        p_values.append(p_val)
                        print(f"  Lag {lag}: p-value = {p_val:.4f}")
                    
                    # Overall result
                    min_p_value = min(p_values)
                    if min_p_value < 0.05:
                        result = "Reject H0 - Granger causes"
                    else:
                        result = "Fail to reject H0 - No Granger causality"
                    
                    print(f"  Result: {result}")
                    print(f"  Minimum p-value: {min_p_value:.4f}")
                    
                    granger_results[f"{var_names[i]} → {var_names[j]}"] = {
                        'p_values': p_values,
                        'min_p_value': min_p_value,
                        'result': result
                    }
                    
                except Exception as e:
                    print(f"  Error: {e}")
                    granger_results[f"{var_names[i]} → {var_names[j]}"] = {
                        'p_values': None,
                        'min_p_value': None,
                        'result': 'Error'
                    }
    
    # 5. Summary table
    print("\n" + "=" * 50)
    print("GRANGER CAUSALITY SUMMARY")
    print("=" * 50)
    
    summary_data = []
    for test_name, result in granger_results.items():
        summary_data.append({
            'Test': test_name,
            'Min_P_Value': result['min_p_value'],
            'Result': result['result']
        })
    
    summary_df = pd.DataFrame(summary_data)
    print(summary_df.to_string(index=False, float_format='%.4f'))
    
    # 6. Create visualization
    create_granger_visualization(data, variables, var_names)
    
    # 7. Save results
    save_granger_results(summary_df, granger_results)
    
    return data, granger_results

def create_granger_visualization(data, variables, var_names):
    """Create visualization for Granger causality results"""
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Time series plots
    for i, var in enumerate(variables):
        row = i // 2
        col = i % 2
        axes[row, col].plot(data.index, data[var], linewidth=2, label=var_names[i])
        axes[row, col].set_title(f'{var_names[i]} - First Difference')
        axes[row, col].set_ylabel('First Difference')
        axes[row, col].grid(True, alpha=0.3)
        axes[row, col].legend()
    
    # Correlation heatmap
    corr_matrix = data.corr()
    im = axes[1, 1].imshow(corr_matrix, cmap='RdBu_r', vmin=-1, vmax=1)
    axes[1, 1].set_xticks(range(len(variables)))
    axes[1, 1].set_yticks(range(len(variables)))
    axes[1, 1].set_xticklabels(var_names, rotation=45)
    axes[1, 1].set_yticklabels(var_names)
    axes[1, 1].set_title('Correlation Matrix')
    
    # Add correlation values
    for i in range(len(variables)):
        for j in range(len(variables)):
            text = axes[1, 1].text(j, i, f'{corr_matrix.iloc[i, j]:.3f}',
                                 ha="center", va="center", color="black")
    
    plt.colorbar(im, ax=axes[1, 1])
    
    plt.tight_layout()
    plt.savefig('data/granger_causality_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

def save_granger_results(summary_df, granger_results):
    """Save Granger causality test results"""
    
    # Save summary table
    summary_df.to_csv('data/granger_causality_summary.csv', index=False)
    
    # Save detailed results
    detailed_results = {}
    for test_name, result in granger_results.items():
        detailed_results[test_name] = {
            'p_values': result['p_values'],
            'min_p_value': result['min_p_value'],
            'result': result['result']
        }
    
    import json
    with open('data/granger_detailed_results.json', 'w') as f:
        json.dump(detailed_results, f, indent=2)

def main():
    """Main function"""
    try:
        data, granger_results = perform_granger_causality_test()
        
        if granger_results is not None:
            print("\n" + "=" * 60)
            print("GRANGER CAUSALITY TEST COMPLETED")
            print("=" * 60)
        else:
            print("\nGranger causality test failed")
            
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
