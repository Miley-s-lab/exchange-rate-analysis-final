#!/usr/bin/env python3
"""
Augmented Dickey-Fuller (ADF) Unit Root Tests
Testing for stationarity in log-level and first-difference sequences
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.stattools import adfuller
import warnings
warnings.filterwarnings('ignore')

def perform_adf_tests():
    """Perform ADF tests on all sequences"""
    
    print("=" * 60)
    print("AUGMENTED DICKEY-FULLER (ADF) UNIT ROOT TESTS")
    print("=" * 60)
    
    # Load data
    df = pd.read_csv('data/analysis_data.csv')
    df['Quarter_Date'] = pd.to_datetime(df['Quarter'].str.replace('Q', '-Q'))
    
    print(f"Data period: {df['Quarter'].min()} to {df['Quarter'].max()}")
    print(f"Number of observations: {len(df)}")
    
    # Define variables
    log_vars = ['L_REAL_IMPORTS', 'L_EXRATE', 'L_USCPI']
    
    print(f"\nVariables to test: {log_vars}")
    
    # 1. ADF tests on log-level sequences
    print("\n" + "=" * 50)
    print("ADF TESTS ON LOG-LEVEL SEQUENCES")
    print("=" * 50)
    
    log_level_results = {}
    
    for var in log_vars:
        print(f"\nTesting {var} (log-level):")
        result = adfuller(df[var].dropna(), autolag='AIC')
        
        adf_stat = result[0]
        p_value = result[1]
        critical_values = result[4]
        
        print(f"ADF Statistic: {adf_stat:.6f}")
        print(f"p-value: {p_value:.6f}")
        print("Critical Values:")
        for key, value in critical_values.items():
            print(f"  {key}: {value:.6f}")
        
        # Decision
        if p_value < 0.05:
            print("✅ Result: Reject H0 - Series is STATIONARY")
            decision = "Stationary"
        else:
            print("❌ Result: Fail to reject H0 - Series is NON-STATIONARY")
            decision = "Non-stationary"
        
        log_level_results[var] = {
            'adf_stat': adf_stat,
            'p_value': p_value,
            'critical_values': critical_values,
            'decision': decision
        }
    
    # 2. Calculate first differences
    print("\n" + "=" * 50)
    print("CALCULATING FIRST DIFFERENCES")
    print("=" * 50)
    
    # Define first-difference variable names
    diff_var_names = {
        'L_REAL_IMPORTS': 'D_L_REAL_IMPORTS',
        'L_EXRATE': 'D_L_EXRATE', 
        'L_USCPI': 'D_L_USCPI'
    }
    
    for var in log_vars:
        diff_var = diff_var_names[var]
        df[diff_var] = df[var].diff()
        print(f"Created {diff_var} (first difference of {var})")
    
    # 3. ADF tests on first-difference sequences
    print("\n" + "=" * 50)
    print("ADF TESTS ON FIRST-DIFFERENCE SEQUENCES")
    print("=" * 50)
    
    first_diff_results = {}
    
    for var in log_vars:
        diff_var = diff_var_names[var]
        print(f"\nTesting {diff_var} (first-difference):")
        result = adfuller(df[diff_var].dropna(), autolag='AIC')
        
        adf_stat = result[0]
        p_value = result[1]
        critical_values = result[4]
        
        print(f"ADF Statistic: {adf_stat:.6f}")
        print(f"p-value: {p_value:.6f}")
        print("Critical Values:")
        for key, value in critical_values.items():
            print(f"  {key}: {value:.6f}")
        
        # Decision
        if p_value < 0.05:
            print("✅ Result: Reject H0 - Series is STATIONARY")
            decision = "Stationary"
        else:
            print("❌ Result: Fail to reject H0 - Series is NON-STATIONARY")
            decision = "Non-stationary"
        
        first_diff_results[diff_var] = {
            'adf_stat': adf_stat,
            'p_value': p_value,
            'critical_values': critical_values,
            'decision': decision
        }
    
    # 4. Summary table
    print("\n" + "=" * 50)
    print("SUMMARY OF ADF TEST RESULTS")
    print("=" * 50)
    
    summary_data = []
    
    # Log-level results
    for var in log_vars:
        summary_data.append({
            'Variable': var,
            'Type': 'Log-level',
            'ADF_Statistic': log_level_results[var]['adf_stat'],
            'P_Value': log_level_results[var]['p_value'],
            'Decision': log_level_results[var]['decision']
        })
    
    # First-difference results
    for var in log_vars:
        diff_var = diff_var_names[var]
        summary_data.append({
            'Variable': diff_var,
            'Type': 'First-difference',
            'ADF_Statistic': first_diff_results[diff_var]['adf_stat'],
            'P_Value': first_diff_results[diff_var]['p_value'],
            'Decision': first_diff_results[diff_var]['decision']
        })
    
    summary_df = pd.DataFrame(summary_data)
    print(summary_df.to_string(index=False, float_format='%.6f'))
    
    # 5. Create visualization
    create_adf_visualization(df, log_vars)
    
    # 6. VAR model implications
    print("\n" + "=" * 50)
    print("VAR MODEL IMPLICATIONS")
    print("=" * 50)
    
    # Check if all log-level series are non-stationary
    log_level_non_stationary = all(result['decision'] == 'Non-stationary' 
                                 for result in log_level_results.values())
    
    # Check if all first-difference series are stationary
    first_diff_stationary = all(result['decision'] == 'Stationary' 
                              for result in first_diff_results.values())
    
    if log_level_non_stationary and first_diff_stationary:
        print("✅ All log-level series are NON-STATIONARY")
        print("✅ All first-difference series are STATIONARY")
        print("\n📋 VAR MODEL RECOMMENDATIONS:")
        print("1. Use first-difference series for VAR model")
        print("2. Test for cointegration relationships")
        print("3. Consider VECM (Vector Error Correction Model) if cointegrated")
    else:
        print("⚠️  Mixed stationarity results - need further analysis")
        print("📋 VAR MODEL RECOMMENDATIONS:")
        print("1. Use appropriate transformation based on stationarity")
        print("2. Consider mixed VAR model")
        print("3. Test for cointegration if some series are I(1)")
    
    # Save results
    save_adf_results(summary_df, log_level_results, first_diff_results)
    
    return df, log_level_results, first_diff_results

def create_adf_visualization(df, log_vars):
    """Create visualization for ADF test results"""
    
    print("\nCreating ADF test visualization...")
    
    # Define first-difference variable names
    diff_var_names = {
        'L_REAL_IMPORTS': 'D_L_REAL_IMPORTS',
        'L_EXRATE': 'D_L_EXRATE', 
        'L_USCPI': 'D_L_USCPI'
    }
    
    fig, axes = plt.subplots(3, 2, figsize=(15, 12))
    
    for i, var in enumerate(log_vars):
        # Log-level series
        axes[i, 0].plot(df['Quarter_Date'], df[var], linewidth=2, label=f'{var} (log-level)')
        axes[i, 0].set_title(f'{var} - Log Level')
        axes[i, 0].set_ylabel('Value')
        axes[i, 0].tick_params(axis='x', rotation=45)
        axes[i, 0].grid(True, alpha=0.3)
        
        # First-difference series
        diff_var = diff_var_names[var]
        axes[i, 1].plot(df['Quarter_Date'], df[diff_var], linewidth=2, 
                       color='red', label=f'{diff_var} (first-diff)')
        axes[i, 1].axhline(y=0, color='black', linestyle='--', alpha=0.5)
        axes[i, 1].set_title(f'{diff_var} - First Difference')
        axes[i, 1].set_ylabel('Change')
        axes[i, 1].tick_params(axis='x', rotation=45)
        axes[i, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('data/adf_test_visualization.png', dpi=300, bbox_inches='tight')
    print("✅ ADF test visualization saved to: data/adf_test_visualization.png")
    plt.show()

def save_adf_results(summary_df, log_level_results, first_diff_results):
    """Save ADF test results"""
    
    # Save summary table
    summary_df.to_csv('data/adf_test_summary.csv', index=False)
    print("✅ ADF test summary saved to: data/adf_test_summary.csv")
    
    # Save detailed results
    detailed_results = {
        'log_level': log_level_results,
        'first_difference': first_diff_results
    }
    
    import json
    with open('data/adf_detailed_results.json', 'w') as f:
        # Convert numpy types to Python types for JSON serialization
        json_results = {}
        for level, results in detailed_results.items():
            json_results[level] = {}
            for var, result in results.items():
                json_results[level][var] = {
                    'adf_stat': float(result['adf_stat']),
                    'p_value': float(result['p_value']),
                    'critical_values': {k: float(v) for k, v in result['critical_values'].items()},
                    'decision': result['decision']
                }
        
        json.dump(json_results, f, indent=2)
    
    print("✅ Detailed ADF results saved to: data/adf_detailed_results.json")

def main():
    """Main function"""
    try:
        df, log_level_results, first_diff_results = perform_adf_tests()
        
        print("\n" + "=" * 60)
        print("ADF UNIT ROOT TESTS COMPLETED")
        print("=" * 60)
        print("Next steps:")
        print("1. Review stationarity results")
        print("2. Test for cointegration if needed")
        print("3. Build appropriate VAR model")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
