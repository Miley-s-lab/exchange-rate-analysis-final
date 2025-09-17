#!/usr/bin/env python3
"""
Trade Data Comparison Analysis
"""

import pandas as pd
import numpy as np
import os
import glob
from pathlib import Path

def load_china_export_data():
    """Load Chinese export data"""
    print("Loading Chinese export data...")
    
    # Get all CSV files
    csv_files = glob.glob('data/*CN_exports_USA_UN*.csv')
    print(f"Found {len(csv_files)} CSV files")
    
    china_data = []
    for file in csv_files:
        print(f"Processing file: {os.path.basename(file)}")
        try:
            df = pd.read_csv(file)
            
            # Parse refMonth column to get year and month
            df['Year'] = pd.to_datetime(df['refMonth']).dt.year
            df['Month'] = pd.to_datetime(df['refMonth']).dt.month
            
            # Filter data for 2016-2024
            df_filtered = df[(df['Year'] >= 2016) & (df['Year'] <= 2024)]
            
            if not df_filtered.empty:
                # Extract key information
                export_data = df_filtered[['Year', 'Month', 'refMonth', 'TradeValue']].copy()
                export_data.columns = ['Year', 'Month', 'Quarter', 'Export_Value']
                china_data.append(export_data)
                
                print(f"  - Year range: {df_filtered['Year'].min()}-{df_filtered['Year'].max()}")
                print(f"  - Data rows: {len(df_filtered)}")
        except Exception as e:
            print(f"  - Error processing {file}: {e}")
    
    if china_data:
        china_df = pd.concat(china_data, ignore_index=True)
        print(f"Chinese export data total: {len(china_df)} rows")
        return china_df
    else:
        print("No Chinese export data found")
        return None

def load_us_import_data():
    """Load US import data"""
    print("\nLoading US import data...")
    
    try:
        df = pd.read_excel('data/DataWeb-Query-Export.xlsx')
        print(f"Raw data shape: {df.shape}")
        print(f"Column names: {list(df.columns)}")
        
        # Filter data for 2016-2024
        if 'Year' in df.columns:
            import_data = df[(df['Year'] >= 2016) & (df['Year'] <= 2024)].copy()
            
            if not import_data.empty:
                # Rename columns to match
                if 'Import_Value' not in import_data.columns:
                    import_data['Import_Value'] = import_data.iloc[:, -1]  # Use last column as import value
                
                print(f"US import data: {len(import_data)} rows")
                print(f"Year range: {import_data['Year'].min()}-{import_data['Year'].max()}")
                return import_data
            else:
                print("No US import data found for 2016-2024")
                return None
        else:
            print("Year column not found in US import data")
            return None
    except Exception as e:
        print(f"Error reading US import data: {e}")
        return None

def compare_data_sources(china_df, us_df):
    """Compare two data sources"""
    print("\nData comparison analysis")
    print("=" * 40)
    
    if china_df is None or us_df is None:
        print("Data loading failed, cannot perform comparison")
        return
    
    # Basic statistics
    print(f"\n1. Data volume comparison:")
    print(f"   Chinese export data: {len(china_df)} rows")
    print(f"   US import data: {len(us_df)} rows")
    
    # Year coverage
    print(f"\n2. Year coverage range:")
    print(f"   Chinese export: {china_df['Year'].min()}-{china_df['Year'].max()}")
    print(f"   US import: {us_df['Year'].min()}-{us_df['Year'].max()}")
    
    # Monthly coverage
    print(f"\n3. Monthly coverage range:")
    print(f"   Chinese export: {china_df['Month'].min()}-{china_df['Month'].max()}")
    print(f"   US import: {us_df['Month'].min()}-{us_df['Month'].max()}")
    
    # Data value statistics
    print(f"\n4. Data value statistics (Unit: USD):")
    print(f"   Chinese export - Min: {china_df['Export_Value'].min():,.0f}")
    print(f"   Chinese export - Max: {china_df['Export_Value'].max():,.0f}")
    print(f"   Chinese export - Mean: {china_df['Export_Value'].mean():,.0f}")
    print(f"   Chinese export - Total: {china_df['Export_Value'].sum():,.0f}")
    
    print(f"   US import - Min: {us_df['Import_Value'].min():,.0f}")
    print(f"   US import - Max: {us_df['Import_Value'].max():,.0f}")
    print(f"   US import - Mean: {us_df['Import_Value'].mean():,.0f}")
    print(f"   US import - Total: {us_df['Import_Value'].sum():,.0f}")
    
    # Create merged data for detailed comparison
    print(f"\n5. Creating merged data...")
    
    # Merge data
    merged_df = pd.merge(
        china_df.groupby(['Year', 'Month'])['Export_Value'].sum().reset_index(),
        us_df.groupby(['Year', 'Month'])['Import_Value'].sum().reset_index(),
        on=['Year', 'Month'],
        how='outer'
    )
    
    print(f"   Merged data: {len(merged_df)} rows")
    
    # Calculate differences
    merged_df['Difference'] = merged_df['Export_Value'] - merged_df['Import_Value']
    merged_df['Difference_Pct'] = (merged_df['Difference'] / merged_df['Export_Value']) * 100
    
    # Show first 20 rows comparison
    print(f"\n6. Detailed comparison (first 20 rows):")
    print(merged_df.head(20).to_string(index=False))
    
    # Annual summary comparison
    print(f"\n7. Annual summary comparison:")
    annual_china = china_df.groupby('Year')['Export_Value'].sum()
    annual_us = us_df.groupby('Year')['Import_Value'].sum()
    annual_comparison = pd.DataFrame({
        'Chinese_Export': annual_china,
        'US_Import': annual_us,
        'Difference': annual_china - annual_us,
        'Difference_Pct': ((annual_china - annual_us) / annual_china) * 100
    })
    print(annual_comparison.to_string())
    
    # Save comparison results
    output_file = 'data/trade_data_comparison.csv'
    merged_df.to_csv(output_file, index=False)
    print(f"\nComparison results saved to: {output_file}")
    
    yearly_output = 'data/annual_trade_comparison.csv'
    annual_comparison.to_csv(yearly_output, index=False)
    print(f"Annual comparison results saved to: {yearly_output}")

def main():
    """Main function"""
    print("China-US Electronics Trade Data Comparison Analysis")
    print("=" * 60)
    
    try:
        # Load data
        china_df = load_china_export_data()
        us_df = load_us_import_data()
        
        # Compare analysis
        compare_data_sources(china_df, us_df)
        
        print("\nData comparison completed successfully!")
        
    except Exception as e:
        print("Data loading failed, please check file paths and formats")

if __name__ == '__main__':
    main()
