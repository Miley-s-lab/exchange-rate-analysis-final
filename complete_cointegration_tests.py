#!/usr/bin/env python3
"""
Complete Johansen Cointegration Tests with Full Results
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.vector_ar.vecm import coint_johansen
from statsmodels.tsa.vector_ar.var_model import VAR
import warnings
warnings.filterwarnings('ignore')

def perform_complete_johansen_tests():
    """Perform complete Johansen cointegration tests with full results"""
    
    print("=" * 60)
    print("JOHANSEN COINTEGRATION TESTS")
    print("=" * 60)
    
    # Load data
    df = pd.read_csv('data/analysis_data.csv')
    df['Quarter_Date'] = pd.to_datetime(df['Quarter'].str.replace('Q', '-Q'))
    
    print(f"Data period: {df['Quarter'].min()} to {df['Quarter'].max()}")
    print(f"Number of observations: {len(df)}")
    
    # Define log-level variables for cointegration test
    log_vars = ['L_REAL_IMPORTS', 'L_EXRATE', 'L_USCPI']
    
    print(f"\nVariables for cointegration test: {log_vars}")
    
    # Prepare data for Johansen test
    data = df[log_vars].dropna()
    print(f"Data shape after removing NaN: {data.shape}")
    
    # Convert to numpy array
    data_array = data.values
    
    # 1. Determine optimal lag length
    print("\n" + "=" * 50)
    print("DETERMINING OPTIMAL LAG LENGTH")
    print("=" * 50)
    
    optimal_lag = 2  # Start with lag 2
    try:
        # Try different lag lengths
        aic_values = []
        for lag in range(1, 6):
            try:
                model = VAR(data)
                fitted = model.fit(maxlags=lag)
                aic_values.append((lag, fitted.aic))
                print(f"Lag {lag}: AIC = {fitted.aic:.4f}")
            except Exception as e:
                print(f"Lag {lag}: Error - {e}")
                continue
        
        if aic_values:
            best_lag = min(aic_values, key=lambda x: x[1])[0]
            optimal_lag = best_lag
            print(f"\nOptimal lag length (AIC): {optimal_lag}")
        else:
            print(f"Using default lag length: {optimal_lag}")
            
    except Exception as e:
        print(f"Error in lag selection: {e}")
        print(f"Using default lag length: {optimal_lag}")
    
    # 2. Perform Johansen cointegration test
    print("\n" + "=" * 50)
    print("JOHANSEN COINTEGRATION TEST RESULTS")
    print("=" * 50)
    
    # Test with constant term
    print("Testing with constant term:")
    print("-" * 30)
    
    try:
        result = coint_johansen(data_array, det_order=1, k_ar_diff=optimal_lag-1)
        print_complete_johansen_results(result, "Constant", optimal_lag)
        
        # Save results
        save_cointegration_results(result, "Constant", optimal_lag)
        
    except Exception as e:
        print(f"Error with constant term: {e}")
        
        # Try with no constant
        print("\nTesting with no constant term:")
        print("-" * 30)
        try:
            result = coint_johansen(data_array, det_order=0, k_ar_diff=optimal_lag-1)
            print_complete_johansen_results(result, "No constant", optimal_lag)
            save_cointegration_results(result, "No constant", optimal_lag)
        except Exception as e2:
            print(f"Error with no constant term: {e2}")
            return None, None
    
    # 3. Create visualization
    create_cointegration_visualization(data, log_vars)
    
    return data, result

def print_complete_johansen_results(result, det_name, lag):
    """Print complete Johansen test results"""
    
    print(f"Deterministic term: {det_name}")
    print(f"Lag length: {lag}")
    
    # Get number of cointegrating relationships
    num_coint = 0
    trace_stats = result.lr1
    trace_crits = result.cvt[:, 1]  # 5% critical values
    
    for i, (stat, crit) in enumerate(zip(trace_stats, trace_crits)):
        if stat > crit:
            num_coint = i + 1
        else:
            break
    
    print(f"Number of cointegrating relationships: {num_coint}")
    
    # Trace test
    print("\nTRACE TEST:")
    print("H0: r = 0, H1: r > 0")
    trace_stat = result.lr1[0]
    trace_crit = result.cvt[0, 1]  # 5% critical value
    
    print(f"  Trace statistic: {trace_stat:.4f}")
    print(f"  5% Critical value: {trace_crit:.4f}")
    
    # Calculate approximate p-value
    if hasattr(result, 'pvt') and len(result.pvt) > 0:
        trace_pval = result.pvt[0]
        print(f"  p-value: {trace_pval:.4f}")
    else:
        print("  p-value: Not available")
    
    if trace_stat > trace_crit:
        print("  Result: Reject H0 - At least 1 cointegrating relationship")
        trace_result = "Reject H0"
    else:
        print("  Result: Fail to reject H0 - No cointegrating relationship")
        trace_result = "Fail to reject H0"
    
    # Maximum eigenvalue test (if available)
    print("\nMAXIMUM EIGENVALUE TEST:")
    print("H0: r = 0, H1: r = 1")
    
    try:
        max_eigen_stat = result.lr2[0]
        max_eigen_crit = result.cve[0, 1]  # 5% critical value
        
        print(f"  Max eigenvalue statistic: {max_eigen_stat:.4f}")
        print(f"  5% Critical value: {max_eigen_crit:.4f}")
        
        # Calculate approximate p-value for max eigenvalue test
        if hasattr(result, 'pve') and len(result.pve) > 0:
            max_eigen_pval = result.pve[0]
            print(f"  p-value: {max_eigen_pval:.4f}")
        else:
            print("  p-value: Not available")
        
        if max_eigen_stat > max_eigen_crit:
            print("  Result: Reject H0 - At least 1 cointegrating relationship")
            max_eigen_result = "Reject H0"
        else:
            print("  Result: Fail to reject H0 - No cointegrating relationship")
            max_eigen_result = "Fail to reject H0"
    except AttributeError:
        print("  ⚠️  Maximum eigenvalue test not available")
        max_eigen_result = "Not available"
    
    # Print all trace test results
    print(f"\nCOMPLETE TRACE TEST RESULTS:")
    print("H0: r <= k, H1: r > k")
    for i in range(len(result.lr1)):
        trace_stat = result.lr1[i]
        trace_crit = result.cvt[i, 1]
        result_text = "Reject H0" if trace_stat > trace_crit else "Fail to reject H0"
        print(f"  k = {i}: Trace = {trace_stat:.4f}, Critical = {trace_crit:.4f}, {result_text}")
    
    # Print all max eigenvalue test results (if available)
    try:
        print(f"\nCOMPLETE MAX EIGENVALUE TEST RESULTS:")
        print("H0: r = k, H1: r = k+1")
        for i in range(len(result.lr2)):
            max_eigen_stat = result.lr2[i]
            max_eigen_crit = result.cve[i, 1]
            result_text = "Reject H0" if max_eigen_stat > max_eigen_crit else "Fail to reject H0"
            print(f"  k = {i}: Max Eigen = {max_eigen_stat:.4f}, Critical = {max_eigen_crit:.4f}, {result_text}")
    except AttributeError:
        print("  ⚠️  Maximum eigenvalue test results not available")
    
    # Cointegrating vectors
    if num_coint > 0 and hasattr(result, 'evec'):
        print(f"\nCOINTEGRATING VECTORS:")
        print("Normalized cointegrating vectors:")
        for i in range(num_coint):
            print(f"  Vector {i+1}:")
            for j, var in enumerate(['L_REAL_IMPORTS', 'L_EXRATE', 'L_USCPI']):
                print(f"    {var}: {result.evec[j, i]:.4f}")
    
    # Summary
    print(f"\nSUMMARY:")
    if num_coint > 0:
        print("COINTEGRATION FOUND")
        print(f"Number of cointegrating relationships: {num_coint}")
    else:
        print("NO COINTEGRATION FOUND")
        print("All variables are independent in the long run")

def create_cointegration_visualization(data, log_vars):
    """Create visualization for cointegration analysis"""
    
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Time series plots
    for i, var in enumerate(log_vars):
        row = i // 2
        col = i % 2
        axes[row, col].plot(data.index, data[var], linewidth=2, label=var)
        axes[row, col].set_title(f'{var} - Log Level')
        axes[row, col].set_ylabel('Value')
        axes[row, col].grid(True, alpha=0.3)
        axes[row, col].legend()
    
    # Scatter plot matrix
    if len(log_vars) >= 2:
        # Create correlation matrix
        corr_matrix = data.corr()
        
        # Plot correlation heatmap
        im = axes[1, 1].imshow(corr_matrix, cmap='RdBu_r', vmin=-1, vmax=1)
        axes[1, 1].set_xticks(range(len(log_vars)))
        axes[1, 1].set_yticks(range(len(log_vars)))
        axes[1, 1].set_xticklabels(log_vars, rotation=45)
        axes[1, 1].set_yticklabels(log_vars)
        axes[1, 1].set_title('Correlation Matrix')
        
        # Add correlation values
        for i in range(len(log_vars)):
            for j in range(len(log_vars)):
                text = axes[1, 1].text(j, i, f'{corr_matrix.iloc[i, j]:.3f}',
                                     ha="center", va="center", color="black")
        
        plt.colorbar(im, ax=axes[1, 1])
    
    plt.tight_layout()
    plt.savefig('data/cointegration_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

def save_cointegration_results(result, det_name, lag):
    """Save cointegration test results"""
    
    # Get number of cointegrating relationships
    num_coint = 0
    trace_stats = result.lr1
    trace_crits = result.cvt[:, 1]
    for i, (stat, crit) in enumerate(zip(trace_stats, trace_crits)):
        if stat > crit:
            num_coint = i + 1
        else:
            break
    
    # Create summary
    summary_data = {
        'Deterministic_Term': det_name,
        'Lag_Length': lag,
        'Num_Cointegrating': num_coint,
        'Trace_Statistic': result.lr1[0],
        'Trace_Critical_5pct': result.cvt[0, 1]
    }
    
    # Add max eigenvalue if available
    try:
        summary_data['Max_Eigenvalue_Stat'] = result.lr2[0]
        summary_data['Max_Eigenvalue_Critical_5pct'] = result.cve[0, 1]
    except AttributeError:
        summary_data['Max_Eigenvalue_Stat'] = "N/A"
        summary_data['Max_Eigenvalue_Critical_5pct'] = "N/A"
    
    # Save to CSV
    summary_df = pd.DataFrame([summary_data])
    summary_df.to_csv('data/cointegration_test_summary.csv', index=False)

def main():
    """Main function"""
    try:
        data, result = perform_complete_johansen_tests()
        
        if result is not None:
            print("\n" + "=" * 60)
            print("JOHANSEN COINTEGRATION TESTS COMPLETED")
            print("=" * 60)
        else:
            print("\nCointegration tests failed")
            
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()

