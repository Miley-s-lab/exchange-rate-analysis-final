#!/usr/bin/env python3
"""
Granger Causality Test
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
    print(f"\nOptimal lag order (AIC): {optimal_lag}")
    
    # 2. Fit VAR model
    print("\n" + "=" * 50)
    print("FITTING VAR MODEL")
    print("=" * 50)
    
    var_model = VAR(data)
    fitted_model = var_model.fit(maxlags=optimal_lag)
    print("VAR model fitted successfully")
    print(f"Model summary:\n{fitted_model.summary()}")
    
    # 3. Perform Granger Causality Tests
    print("\n" + "=" * 50)
    print("GRANGER CAUSALITY TESTS")
    print("=" * 50)
    
    # Test all possible causal relationships
    test_results = {}
    
    # Test each variable as dependent variable
    for dependent_var in diff_vars:
        print(f"\nTesting {dependent_var} as dependent variable:")
        print("-" * 40)
        
        # Test each other variable as independent variable
        for independent_var in diff_vars:
            if independent_var != dependent_var:
                print(f"\nTesting if {independent_var} Granger-causes {dependent_var}:")
                
                # Perform Granger causality test
                test_data = data[[dependent_var, independent_var]]
                try:
                    gc_result = grangercausalitytests(test_data, maxlag=optimal_lag, verbose=False)
                    
                    # Extract p-values for different lag lengths
                    p_values = []
                    for lag in range(1, optimal_lag + 1):
                        p_value = gc_result[lag][0]['ssr_ftest'][1]
                        p_values.append(p_value)
                    
                    # Store results
                    test_results[f"{independent_var} -> {dependent_var}"] = {
                        'p_values': p_values,
                        'min_p_value': min(p_values),
                        'significant_lags': [i+1 for i, p in enumerate(p_values) if p < 0.05]
                    }
                    
                    print(f"  P-values for lags 1-{optimal_lag}: {[f'{p:.4f}' for p in p_values]}")
                    print(f"  Minimum p-value: {min(p_values):.4f}")
                    print(f"  Significant at 5% level: {'Yes' if min(p_values) < 0.05 else 'No'}")
                    
                    if min(p_values) < 0.05:
                        significant_lags = [i+1 for i, p in enumerate(p_values) if p < 0.05]
                        print(f"  Significant lags: {significant_lags}")
                
                except Exception as e:
                    print(f"  Error in Granger causality test: {e}")
                    test_results[f"{independent_var} -> {dependent_var}"] = {
                        'p_values': [],
                        'min_p_value': 1.0,
                        'significant_lags': []
                    }
    
    # 4. Create summary table
    print("\n" + "=" * 50)
    print("GRANGER CAUSALITY SUMMARY")
    print("=" * 50)
    
    summary_data = []
    for test_name, results in test_results.items():
        summary_data.append({
            'Causal_Relationship': test_name,
            'Min_P_Value': results['min_p_value'],
            'Significant_5pct': 'Yes' if results['min_p_value'] < 0.05 else 'No',
            'Significant_Lags': ', '.join(map(str, results['significant_lags'])) if results['significant_lags'] else 'None'
        })
    
    summary_df = pd.DataFrame(summary_data)
    print(summary_df.to_string(index=False))
    
    # 5. Create visualization
    print("\n" + "=" * 50)
    print("CREATING VISUALIZATION")
    print("=" * 50)
    
    # Create p-value heatmap
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # P-value heatmap
    p_value_matrix = np.ones((len(diff_vars), len(diff_vars)))
    for i, dependent_var in enumerate(diff_vars):
        for j, independent_var in enumerate(diff_vars):
            if i != j:
                test_name = f"{independent_var} -> {dependent_var}"
                if test_name in test_results:
                    p_value_matrix[i, j] = test_results[test_name]['min_p_value']
    
    # Plot p-value heatmap
    im1 = axes[0].imshow(p_value_matrix, cmap='RdYlBu_r', aspect='auto')
    axes[0].set_xticks(range(len(diff_vars)))
    axes[0].set_yticks(range(len(diff_vars)))
    axes[0].set_xticklabels(diff_vars, rotation=45)
    axes[0].set_yticklabels(diff_vars)
    axes[0].set_title('Granger Causality P-Values\n(Lower = More Significant)')
    
    # Add text annotations
    for i in range(len(diff_vars)):
        for j in range(len(diff_vars)):
            if i != j:
                text = f'{p_value_matrix[i, j]:.3f}'
                axes[0].text(j, i, text, ha='center', va='center', 
                           color='white' if p_value_matrix[i, j] < 0.5 else 'black')
    
    # Add colorbar
    plt.colorbar(im1, ax=axes[0])
    
    # Significance matrix
    significance_matrix = (p_value_matrix < 0.05).astype(int)
    im2 = axes[1].imshow(significance_matrix, cmap='RdYlGn', aspect='auto')
    axes[1].set_xticks(range(len(diff_vars)))
    axes[1].set_yticks(range(len(diff_vars)))
    axes[1].set_xticklabels(diff_vars, rotation=45)
    axes[1].set_yticklabels(diff_vars)
    axes[1].set_title('Granger Causality Significance\n(1 = Significant at 5%, 0 = Not Significant)')
    
    # Add text annotations
    for i in range(len(diff_vars)):
        for j in range(len(diff_vars)):
            if i != j:
                text = 'Yes' if significance_matrix[i, j] == 1 else 'No'
                axes[1].text(j, i, text, ha='center', va='center', 
                           color='white' if significance_matrix[i, j] == 1 else 'black')
    
    # Add colorbar
    plt.colorbar(im2, ax=axes[1])
    
    plt.tight_layout()
    plt.savefig('data/granger_causality_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()
    print("Granger causality analysis chart saved: data/granger_causality_analysis.png")
    
    # 6. Save results
    print("\n" + "=" * 50)
    print("SAVING RESULTS")
    print("=" * 50)
    
    # Save summary table
    summary_df.to_csv('data/granger_causality_summary.csv', index=False)
    print("Summary table saved: data/granger_causality_summary.csv")
    
    # Save detailed results
    detailed_results = []
    for test_name, results in test_results.items():
        for lag, p_value in enumerate(results['p_values'], 1):
            detailed_results.append({
                'Causal_Relationship': test_name,
                'Lag': lag,
                'P_Value': p_value,
                'Significant_5pct': 'Yes' if p_value < 0.05 else 'No'
            })
    
    detailed_df = pd.DataFrame(detailed_results)
    detailed_df.to_csv('data/granger_causality_detailed.csv', index=False)
    print("Detailed results saved: data/granger_causality_detailed.csv")
    
    # 7. Print final summary
    print("\n" + "=" * 50)
    print("FINAL SUMMARY")
    print("=" * 50)
    
    significant_relationships = [name for name, results in test_results.items() 
                               if results['min_p_value'] < 0.05]
    
    if significant_relationships:
        print("Significant Granger causality relationships found:")
        for rel in significant_relationships:
            min_p = test_results[rel]['min_p_value']
            sig_lags = test_results[rel]['significant_lags']
            print(f"  - {rel}: p-value = {min_p:.4f}, significant lags = {sig_lags}")
    else:
        print("No significant Granger causality relationships found at 5% level.")
    
    print(f"\nTotal tests performed: {len(test_results)}")
    print(f"Significant relationships: {len(significant_relationships)}")
    
    print("\nGranger causality test completed!")

if __name__ == '__main__':
    perform_granger_causality_test()
