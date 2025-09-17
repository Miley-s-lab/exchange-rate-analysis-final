#!/usr/bin/env python3
"""
Data Preparation Script
"""

import pandas as pd
import numpy as np
from pathlib import Path

def prepare_analysis_data():
    """Prepare analysis data"""
    print("Reading data files...")
    
    # 1. Read real import data
    print("Reading real import data...")
    try:
        real_df = pd.read_csv('data/real_quarterly_imports.csv')
        print(f"Real import data shape: {real_df.shape}")
    except Exception as e:
        print(f"Error reading real import data: {e}")
        return None
    
    # 2. Read exchange rate data
    print("Reading exchange rate data...")
    try:
        fx_df = pd.read_csv('data/DEXCHUS.csv')
        # Convert DATE column to datetime
        fx_df['DATE'] = pd.to_datetime(fx_df['DATE'])
        # Convert DEXCHUS to numeric
        fx_df['DEXCHUS'] = pd.to_numeric(fx_df['DEXCHUS'], errors='coerce')
        print(f"Exchange rate data shape: {fx_df.shape}")
    except Exception as e:
        print(f"Error reading exchange rate data: {e}")
        return None
    
    # 3. Read CPI data
    print("Reading CPI data...")
    try:
        cpi_df = pd.read_csv('data/CPIAUCSL_NBD20170101.csv')
        # Convert DATE column to datetime
        cpi_df['DATE'] = pd.to_datetime(cpi_df['DATE'])
        # Convert CPIAUCSL to numeric
        cpi_df['CPIAUCSL'] = pd.to_numeric(cpi_df['CPIAUCSL'], errors='coerce')
        print(f"CPI data shape: {cpi_df.shape}")
    except Exception as e:
        print(f"Error reading CPI data: {e}")
        return None
    
    # 4. Merge data
    print("\nMerging data...")
    try:
        # Merge real imports with exchange rate
        merged_df = pd.merge(real_df, fx_df, left_on='Quarter', right_on='DATE', how='left')
        # Merge with CPI
        merged_df = pd.merge(merged_df, cpi_df, left_on='Quarter', right_on='DATE', how='left')
        
        print(f"Merged data shape: {merged_df.shape}")
        print(f"Quarter range: {merged_df['Quarter'].min()} to {merged_df['Quarter'].max()}")
    except Exception as e:
        print(f"Error merging data: {e}")
        return None
    
    # 5. Calculate log variables
    print("\nCalculating log variables...")
    print("Formula: L_VARIABLE = ln(VARIABLE)")
    
    # Calculate log variables
    merged_df['L_REAL_IMPORTS'] = np.log(merged_df['REAL_IMPORTS'])
    merged_df['L_EXRATE'] = np.log(merged_df['DEXCHUS'])
    merged_df['L_USCPI'] = np.log(merged_df['CPIAUCSL'])
    
    # 6. Select final variables
    final_vars = ['Quarter', 'REAL_IMPORTS', 'EXRATE', 'USCPI', 
                  'L_REAL_IMPORTS', 'L_EXRATE', 'L_USCPI']
    final_df = merged_df[final_vars].copy()
    
    # Sort by quarter
    final_df = final_df.sort_values('Quarter')
    
    print(f"\nFinal data shape: {final_df.shape}")
    print(f"Variable list: {list(final_df.columns)}")
    
    # Show first 10 rows
    print(f"\nFirst 10 rows of data:")
    print(final_df.head(10).to_string(index=False))
    
    # Show last 10 rows
    print(f"\nLast 10 rows of data:")
    print(final_df.tail(10).to_string(index=False))
    
    # 7. Save results
    output_file = 'data/analysis_data.xlsx'
    final_df.to_excel(output_file, index=False)
    print(f"\nAnalysis data saved to: {output_file}")
    
    # Save as CSV format
    csv_file = 'data/analysis_data.csv'
    final_df.to_csv(csv_file, index=False)
    print(f"Analysis data saved to: {csv_file}")
    
    # 8. Data statistics
    print(f"\nData statistics:")
    print(f"Number of observations: {len(final_df)}")
    print(f"Time span: {final_df['Quarter'].min()} to {final_df['Quarter'].max()}")
    
    print(f"\nOriginal variable statistics:")
    print(final_df[['REAL_IMPORTS', 'EXRATE', 'USCPI']].describe())
    
    print(f"\nLog variable statistics:")
    print(final_df[['L_REAL_IMPORTS', 'L_EXRATE', 'L_USCPI']].describe())
    
    return final_df

def main():
    """Main function"""
    print("Prepare Analysis Data")
    print("=" * 30)
    
    try:
        result = prepare_analysis_data()
        if result is not None:
            print("Data preparation completed!")
            print("Included variables:")
            print("- Original variables: REAL_IMPORTS, EXRATE, USCPI")
            print("- Log variables: L_REAL_IMPORTS, L_EXRATE, L_USCPI")
        else:
            print("\nData preparation failed")
    except Exception as e:
        print(f"\nError: {e}")

if __name__ == '__main__':
    main()
