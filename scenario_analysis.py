#!/usr/bin/env python3
"""
Policy Scenario Analysis using VAR Model
Baseline: 2024Q4
Scenario 1: RMB appreciation 5% over next two years
Scenario 2: US CPI additional 2% increase over next two years
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.vector_ar.var_model import VAR
import warnings
warnings.filterwarnings('ignore')

def prepare_data():
    """Prepare data for scenario analysis"""
    
    print("=" * 60)
    print("SCENARIO ANALYSIS DATA PREPARATION")
    print("=" * 60)
    
    # Load data
    df = pd.read_csv('data/analysis_data.csv')
    df['Quarter_Date'] = pd.to_datetime(df['Quarter'].str.replace('Q', '-Q'))
    
    print(f"Data period: {df['Quarter'].min()} to {df['Quarter'].max()}")
    print(f"Number of observations: {len(df)}")
    
    # Define variables
    variables = ['D_L_REAL_IMPORTS', 'D_L_EXRATE', 'D_L_USCPI']
    
    # Create first differences
    df['D_L_REAL_IMPORTS'] = df['L_REAL_IMPORTS'].diff()
    df['D_L_EXRATE'] = df['L_EXRATE'].diff()
    df['D_L_USCPI'] = df['L_USCPI'].diff()
    
    # Remove NaN values
    data = df[variables].dropna()
    print(f"Data shape after removing NaN: {data.shape}")
    
    # Find 2024Q4 baseline
    baseline_idx = df[df['Quarter'] == '2024Q4'].index[0]
    baseline_data_idx = baseline_idx - 1  # After diff operation
    print(f"2024Q4 baseline index: {baseline_data_idx}")
    
    return df, data, baseline_data_idx, variables

def fit_var_model(data, variables):
    """Fit VAR model for scenario analysis"""
    
    print("\n" + "=" * 60)
    print("VAR MODEL ESTIMATION")
    print("=" * 60)
    
    # Fit VAR model
    model = VAR(data[variables])
    lag_order = model.select_order(maxlags=8)
    optimal_lag = lag_order.aic
    print(f"Optimal lag order (AIC): {optimal_lag}")
    
    var_model = model.fit(maxlags=optimal_lag)
    print(f"VAR({optimal_lag}) model fitted successfully")
    
    # Model stability test
    eigenvalues = var_model.roots
    print(f"Model stability: {np.all(np.abs(eigenvalues) < 1)}")
    print(f"Max eigenvalue: {np.max(np.abs(eigenvalues)):.4f}")
    
    return var_model, optimal_lag

def create_baseline_forecast(var_model, data, variables, periods=8):
    """Create baseline forecast from 2024Q4 for next two years"""
    
    print("\n" + "=" * 60)
    print("BASELINE FORECAST (2024Q4)")
    print("=" * 60)
    
    # Get last 4 observations for VAR(4) forecasting
    last_obs = data.iloc[-4:][variables].values
    
    # Generate baseline forecast
    baseline_forecast = var_model.forecast(last_obs, steps=periods)
    
    print(f"Baseline forecast for next {periods} quarters (2025Q1-2026Q4):")
    quarters = ['2025Q1', '2025Q2', '2025Q3', '2025Q4', '2026Q1', '2026Q2', '2026Q3', '2026Q4']
    for i in range(periods):
        print(f"  {quarters[i]}: D_L_REAL_IMPORTS={baseline_forecast[i,0]:.4f}, "
              f"D_L_EXRATE={baseline_forecast[i,1]:.4f}, "
              f"D_L_USCPI={baseline_forecast[i,2]:.4f}")
    
    return baseline_forecast

def scenario_1_rmb_appreciation(var_model, data, variables, periods=8):
    """Scenario 1: RMB appreciation 5% over next two years"""
    
    print("\n" + "=" * 60)
    print("SCENARIO 1: RMB APPRECIATION 5%")
    print("=" * 60)
    
    # Get last 4 observations for VAR(4) forecasting
    last_obs = data.iloc[-4:][variables].values.copy()
    
    # Apply 5% appreciation shock (negative shock to D_L_EXRATE)
    # 5% appreciation means L_EXRATE decreases by 5%
    # D_L_EXRATE = L_EXRATE(t) - L_EXRATE(t-1)
    # If L_EXRATE decreases by 5%, D_L_EXRATE becomes -0.05
    shock = -0.05
    last_obs[-1, 1] = shock  # D_L_EXRATE shock in the last observation
    
    print(f"Applied shock: D_L_EXRATE = {shock:.4f} (5% RMB appreciation)")
    
    # Generate forecast with shock
    scenario_forecast = var_model.forecast(last_obs, steps=periods)
    
    print(f"Scenario 1 forecast for next {periods} quarters (2025Q1-2026Q4):")
    quarters = ['2025Q1', '2025Q2', '2025Q3', '2025Q4', '2026Q1', '2026Q2', '2026Q3', '2026Q4']
    for i in range(periods):
        print(f"  {quarters[i]}: D_L_REAL_IMPORTS={scenario_forecast[i,0]:.4f}, "
              f"D_L_EXRATE={scenario_forecast[i,1]:.4f}, "
              f"D_L_USCPI={scenario_forecast[i,2]:.4f}")
    
    return scenario_forecast

def scenario_2_us_inflation(var_model, data, variables, periods=8):
    """Scenario 2: US CPI additional 2% increase over next two years"""
    
    print("\n" + "=" * 60)
    print("SCENARIO 2: US CPI ADDITIONAL 2% INCREASE")
    print("=" * 60)
    
    # Get last 4 observations for VAR(4) forecasting
    last_obs = data.iloc[-4:][variables].values.copy()
    
    # Apply 2% inflation shock (positive shock to D_L_USCPI)
    # 2% additional inflation means L_USCPI increases by 2%
    # D_L_USCPI = L_USCPI(t) - L_USCPI(t-1)
    # If L_USCPI increases by 2%, D_L_USCPI becomes 0.02
    shock = 0.02
    last_obs[-1, 2] = shock  # D_L_USCPI shock in the last observation
    
    print(f"Applied shock: D_L_USCPI = {shock:.4f} (2% additional US inflation)")
    
    # Generate forecast with shock
    scenario_forecast = var_model.forecast(last_obs, steps=periods)
    
    print(f"Scenario 2 forecast for next {periods} quarters (2025Q1-2026Q4):")
    quarters = ['2025Q1', '2025Q2', '2025Q3', '2025Q4', '2026Q1', '2026Q2', '2026Q3', '2026Q4']
    for i in range(periods):
        print(f"  {quarters[i]}: D_L_REAL_IMPORTS={scenario_forecast[i,0]:.4f}, "
              f"D_L_EXRATE={scenario_forecast[i,1]:.4f}, "
              f"D_L_USCPI={scenario_forecast[i,2]:.4f}")
    
    return scenario_forecast

def create_scenario_visualizations(baseline_forecast, scenario1_forecast, scenario2_forecast, variables):
    """Create visualizations for scenario analysis"""
    
    print("\n" + "=" * 60)
    print("CREATING SCENARIO VISUALIZATIONS")
    print("=" * 60)
    
    # Set up the plot
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Policy Scenario Analysis: 2024Q4 Baseline (2025Q1-2026Q4)', fontsize=16, fontweight='bold')
    
    # Quarters for x-axis
    quarters = ['2025Q1', '2025Q2', '2025Q3', '2025Q4', '2026Q1', '2026Q2', '2026Q3', '2026Q4']
    x_pos = np.arange(len(quarters))
    
    # Variable names for titles
    var_names = ['D_L_REAL_IMPORTS', 'D_L_EXRATE', 'D_L_USCPI']
    var_titles = ['Real Imports (1st Diff)', 'Exchange Rate (1st Diff)', 'US CPI (1st Diff)']
    
    # Plot each variable
    for i, (var, title) in enumerate(zip(var_names, var_titles)):
        ax = axes[i//2, i%2]
        
        # Plot baseline
        ax.plot(x_pos, baseline_forecast[:, i], 'b-o', label='Baseline', linewidth=2, markersize=6)
        
        # Plot scenario 1
        ax.plot(x_pos, scenario1_forecast[:, i], 'r-s', label='Scenario 1: RMB +5%', linewidth=2, markersize=6)
        
        # Plot scenario 2
        ax.plot(x_pos, scenario2_forecast[:, i], 'g-^', label='Scenario 2: US CPI +2%', linewidth=2, markersize=6)
        
        ax.set_title(f'{title}', fontweight='bold')
        ax.set_xlabel('Quarter')
        ax.set_ylabel('Value')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(quarters)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Add value annotations
        for j, quarter in enumerate(quarters):
            ax.annotate(f'{baseline_forecast[j, i]:.3f}', 
                       (j, baseline_forecast[j, i]), 
                       textcoords="offset points", xytext=(0,10), ha='center', fontsize=8)
    
    # Add scenario comparison table
    ax = axes[1, 1]
    ax.axis('off')
    
    # Create comparison table
    table_data = []
    for i, quarter in enumerate(quarters):
        baseline_imports = baseline_forecast[i, 0]
        scenario1_imports = scenario1_forecast[i, 0]
        scenario2_imports = scenario2_forecast[i, 0]
        
        table_data.append([
            quarter,
            f'{baseline_imports:.3f}',
            f'{scenario1_imports:.3f}',
            f'{scenario2_imports:.3f}',
            f'{((scenario1_imports - baseline_imports) / baseline_imports * 100):.1f}%',
            f'{((scenario2_imports - baseline_imports) / baseline_imports * 100):.1f}%'
        ])
    
    table = ax.table(cellText=table_data,
                    colLabels=['Quarter', 'Baseline', 'Scenario 1', 'Scenario 2', 'S1 vs B', 'S2 vs B'],
                    cellLoc='center',
                    loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.2, 1.5)
    ax.set_title('Import Volume Impact Comparison (2025Q1-2026Q4)', fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig('data/scenario_analysis.png', dpi=300, bbox_inches='tight')
    print("✅ Scenario analysis visualization saved to: data/scenario_analysis.png")
    plt.show()

def save_scenario_results(baseline_forecast, scenario1_forecast, scenario2_forecast, variables):
    """Save scenario analysis results to CSV"""
    
    print("\n" + "=" * 60)
    print("SAVING SCENARIO RESULTS")
    print("=" * 60)
    
    # Create results DataFrame
    quarters = ['2025Q1', '2025Q2', '2025Q3', '2025Q4', '2026Q1', '2026Q2', '2026Q3', '2026Q4']
    
    results_data = []
    for i, quarter in enumerate(quarters):
        for j, var in enumerate(variables):
            results_data.append({
                'Quarter': quarter,
                'Variable': var,
                'Baseline': baseline_forecast[i, j],
                'Scenario_1_RMB_Appreciation': scenario1_forecast[i, j],
                'Scenario_2_US_Inflation': scenario2_forecast[i, j],
                'S1_vs_Baseline_Change': scenario1_forecast[i, j] - baseline_forecast[i, j],
                'S2_vs_Baseline_Change': scenario2_forecast[i, j] - baseline_forecast[i, j],
                'S1_vs_Baseline_Pct': ((scenario1_forecast[i, j] - baseline_forecast[i, j]) / baseline_forecast[i, j] * 100) if baseline_forecast[i, j] != 0 else 0,
                'S2_vs_Baseline_Pct': ((scenario2_forecast[i, j] - baseline_forecast[i, j]) / baseline_forecast[i, j] * 100) if baseline_forecast[i, j] != 0 else 0
            })
    
    results_df = pd.DataFrame(results_data)
    results_df.to_csv('data/scenario_analysis_results.csv', index=False)
    print("✅ Scenario analysis results saved to: data/scenario_analysis_results.csv")
    
    # Print summary
    print("\nSCENARIO ANALYSIS SUMMARY (2025Q1-2026Q4):")
    print("=" * 50)
    
    # Focus on import volume impact
    imports_data = results_df[results_df['Variable'] == 'D_L_REAL_IMPORTS']
    print("\nImport Volume Impact (D_L_REAL_IMPORTS):")
    print(imports_data[['Quarter', 'Baseline', 'Scenario_1_RMB_Appreciation', 'Scenario_2_US_Inflation', 
                       'S1_vs_Baseline_Pct', 'S2_vs_Baseline_Pct']].to_string(index=False))
    
    return results_df

def main():
    """Main function for scenario analysis"""
    
    try:
        # 1. Prepare data
        df, data, baseline_idx, variables = prepare_data()
        
        # 2. Fit VAR model
        var_model, optimal_lag = fit_var_model(data, variables)
        
        # 3. Create baseline forecast
        baseline_forecast = create_baseline_forecast(var_model, data, variables, periods=8)
        
        # 4. Scenario 1: RMB appreciation 5%
        scenario1_forecast = scenario_1_rmb_appreciation(var_model, data, variables, periods=8)
        
        # 5. Scenario 2: US inflation +2%
        scenario2_forecast = scenario_2_us_inflation(var_model, data, variables, periods=8)
        
        # 6. Create visualizations
        create_scenario_visualizations(baseline_forecast, scenario1_forecast, scenario2_forecast, variables)
        
        # 7. Save results
        results_df = save_scenario_results(baseline_forecast, scenario1_forecast, scenario2_forecast, variables)
        
        print("\n" + "=" * 60)
        print("SCENARIO ANALYSIS COMPLETED SUCCESSFULLY")
        print("=" * 60)
        
        return results_df
        
    except Exception as e:
        print(f"❌ Error in scenario analysis: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    main()
