#!/usr/bin/env python3
"""
Monthly to Quarterly Data Conversion
"""

import pandas as pd
import numpy as np
import argparse
import sys
from pathlib import Path

def detect_date_column(df):
    """
    Automatically detect date column
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Data frame
        
    Returns:
    --------
    str
        Detected date column name
    """
    # Possible date column name keywords
    date_keywords = ['date', 'time', 'year', 'month']
    
    for col in df.columns:
        col_lower = col.lower()
        if any(keyword in col_lower for keyword in date_keywords):
            try:
                # Try to parse as date
                pd.to_datetime(df[col])
                return col
            except:
                continue
    
    return None

def detect_numeric_columns(df):
    """
    Automatically detect numeric columns
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Data frame
        
    Returns:
    --------
    list
        List of numeric column names
    """
    # Exclude possible ID columns
    exclude_keywords = ['id', 'index']
    
    numeric_cols = []
    for col in df.columns:
        col_lower = col.lower()
        if not any(keyword in col_lower for keyword in exclude_keywords):
            if pd.api.types.is_numeric_dtype(df[col]):
                numeric_cols.append(col)
    
    return numeric_cols

def convert_monthly_to_quarterly(input_file, output_file, date_col=None, value_cols=None, 
                                agg_method='sum', sheet_name=None):
    """
    Convert monthly data to quarterly data
    
    Parameters:
    -----------
    input_file : str
        Input file path
    output_file : str
        Output file path
    date_col : str, optional
        Date column name, if None will auto-detect
    value_cols : list, optional
        Numeric columns to aggregate, if None will auto-detect
    agg_method : str
        Aggregation method: 'sum' or 'mean'
    sheet_name : str, optional
        Excel worksheet name
        
    Returns:
    --------
    pandas.DataFrame
        Converted quarterly data
    """
    print(f"Reading file: {input_file}")
    
    # Read data
    file_path = Path(input_file)
    if file_path.suffix.lower() == '.xlsx':
        try:
            if sheet_name:
                df = pd.read_excel(input_file, sheet_name=sheet_name)
            else:
                # Try to read first worksheet
                excel_file = pd.ExcelFile(input_file)
                df = pd.read_excel(input_file, sheet_name=excel_file.sheet_names[0])
                print(f"Using worksheet: {excel_file.sheet_names[0]}")
        except Exception as e:
            raise ValueError(f"Error reading Excel file: {e}")
    elif file_path.suffix.lower() == '.csv':
        df = pd.read_csv(input_file)
    else:
        raise ValueError(f"Unsupported file format: {file_path.suffix}")
    
    print(f"Data shape: {df.shape}")
    print(f"Column names: {list(df.columns)}")
    
    # Auto-detect date column
    if date_col is None:
        date_col = detect_date_column(df)
        if date_col is None:
            raise ValueError("Cannot auto-detect date column, please specify --date-col parameter")
        else:
            print(f"Auto-detected date column: {date_col}")
    else:
        if date_col not in df.columns:
            raise ValueError(f"Specified date column '{date_col}' does not exist")
    
    # Auto-detect numeric columns
    if value_cols is None:
        value_cols = detect_numeric_columns(df)
        if not value_cols:
            raise ValueError("No aggregatable numeric columns found")
        else:
            print(f"Auto-detected numeric columns: {value_cols}")
    else:
        # Check if specified columns exist
        missing_cols = [col for col in value_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Specified numeric columns do not exist: {missing_cols}")
    
    # Convert date column
    print("Converting date format...")
    df[date_col] = pd.to_datetime(df[date_col])
    
    # Remove invalid dates
    df = df.dropna(subset=[date_col])
    if len(df) == 0:
        raise ValueError("No valid data after date conversion")
    
    print(f"Valid data rows: {len(df)}")
    
    # Create quarterly column
    df['Quarter'] = df[date_col].dt.to_period('Q').astype(str)
    
    # Aggregate by quarter
    print(f"Aggregating data by quarter (method: {agg_method})...")
    if agg_method == 'sum':
        quarterly_data = df.groupby('Quarter')[value_cols].sum()
    elif agg_method == 'mean':
        quarterly_data = df.groupby('Quarter')[value_cols].mean()
    else:
        raise ValueError(f"Unsupported aggregation method: {agg_method}")
    
    # Reset index
    quarterly_data = quarterly_data.reset_index()
    
    # Sort by quarter
    quarterly_data = quarterly_data.sort_values('Quarter')
    
    print(f"Quarterly data shape: {quarterly_data.shape}")
    print(f"Quarter range: {quarterly_data['Quarter'].min()} to {quarterly_data['Quarter'].max()}")
    
    # Save results
    print(f"Saving to: {output_file}")
    output_path = Path(output_file)
    if output_path.suffix.lower() == '.xlsx':
        quarterly_data.to_excel(output_file, index=False)
    elif output_path.suffix.lower() == '.csv':
        quarterly_data.to_csv(output_file, index=False)
    else:
        raise ValueError(f"Unsupported output format: {output_path.suffix}")
    
    print("Conversion completed!")
    return quarterly_data

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='Convert monthly data to quarterly data')
    parser.add_argument('--input', '-i', required=True, help='Input file path')
    parser.add_argument('--output', '-o', required=True, help='Output file path')
    parser.add_argument('--date-col', '-d', help='Date column name (optional, will auto-detect)')
    parser.add_argument('--value-cols', '-v', help='Numeric column names, comma-separated (optional, will auto-detect)')
    parser.add_argument('--agg', '-a', choices=['sum', 'mean'], default='sum', help='Aggregation method')
    parser.add_argument('--sheet', '-s', help='Excel worksheet name (optional)')
    
    args = parser.parse_args()
    
    # Process numeric columns parameter
    value_cols = None
    if args.value_cols:
        value_cols = [col.strip() for col in args.value_cols.split(',')]
    
    try:
        result = convert_monthly_to_quarterly(
            input_file=args.input,
            output_file=args.output,
            date_col=args.date_col,
            value_cols=value_cols,
            agg_method=args.agg,
            sheet_name=args.sheet
        )
        
        print("\nConversion result preview:")
        print(result.head())
        print(f"\nTotal quarters: {len(result)}")
        
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)

if __name__ == '__main__':
    main()
