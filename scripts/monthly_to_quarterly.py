#!/usr/bin/env python3
"""
月度数据转季度数据脚本

专门用于将进口月度数据转换为季度数据，支持：
- Excel文件处理
- 自动识别日期列
- 多种聚合方式（求和、均值）
- 输出为Excel或CSV格式
"""

import pandas as pd
import numpy as np
from pathlib import Path
import argparse
import sys
from typing import Optional, List

def detect_date_column(df: pd.DataFrame) -> Optional[str]:
    """
    自动检测日期列
    
    Parameters:
    -----------
    df : pd.DataFrame
        数据框
        
    Returns:
    --------
    str or None
        检测到的日期列名
    """
    # 可能的日期列名关键词
    date_keywords = ['date', 'time', 'year', 'month', '日期', '时间', '年份', '月份']
    
    for col in df.columns:
        col_lower = str(col).lower()
        if any(keyword in col_lower for keyword in date_keywords):
            # 尝试解析为日期
            try:
                pd.to_datetime(df[col], errors='coerce')
                return col
            except:
                continue
    
    return None

def detect_value_columns(df: pd.DataFrame) -> List[str]:
    """
    自动检测数值列
    
    Parameters:
    -----------
    df : pd.DataFrame
        数据框
        
    Returns:
    --------
    List[str]
        数值列名列表
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    # 排除可能的ID列
    exclude_keywords = ['id', 'index', '序号', '编号']
    filtered_cols = []
    
    for col in numeric_cols:
        col_lower = str(col).lower()
        if not any(keyword in col_lower for keyword in exclude_keywords):
            filtered_cols.append(col)
    
    return filtered_cols

def convert_monthly_to_quarterly(input_file: str, 
                                output_file: str,
                                date_col: Optional[str] = None,
                                value_cols: Optional[List[str]] = None,
                                agg_method: str = 'sum',
                                sheet_name: Optional[str] = None) -> pd.DataFrame:
    """
    将月度数据转换为季度数据
    
    Parameters:
    -----------
    input_file : str
        输入文件路径
    output_file : str
        输出文件路径
    date_col : str, optional
        日期列名，如果为None则自动检测
    value_cols : List[str], optional
        需要聚合的数值列，如果为None则自动检测
    agg_method : str
        聚合方法：'sum' 或 'mean'
    sheet_name : str, optional
        Excel工作表名
        
    Returns:
    --------
    pd.DataFrame
        转换后的季度数据
    """
    print(f"正在读取文件: {input_file}")
    
    # 读取数据
    file_path = Path(input_file)
    if file_path.suffix.lower() in ['.xlsx', '.xls']:
        if sheet_name:
            df = pd.read_excel(input_file, sheet_name=sheet_name)
        else:
            # 尝试读取第一个工作表
            excel_file = pd.ExcelFile(input_file)
            df = pd.read_excel(input_file, sheet_name=excel_file.sheet_names[0])
            print(f"使用工作表: {excel_file.sheet_names[0]}")
    elif file_path.suffix.lower() == '.csv':
        df = pd.read_csv(input_file, encoding='utf-8')
    else:
        raise ValueError(f"不支持的文件格式: {file_path.suffix}")
    
    print(f"数据形状: {df.shape}")
    print(f"列名: {list(df.columns)}")
    
    # 自动检测日期列
    if date_col is None:
        date_col = detect_date_column(df)
        if date_col:
            print(f"自动检测到日期列: {date_col}")
        else:
            raise ValueError("无法自动检测日期列，请手动指定 --date-col 参数")
    elif date_col not in df.columns:
        raise ValueError(f"指定的日期列 '{date_col}' 不存在")
    
    # 自动检测数值列
    if value_cols is None:
        value_cols = detect_value_columns(df)
        print(f"自动检测到数值列: {value_cols}")
    else:
        # 检查指定的列是否存在
        missing_cols = [col for col in value_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"指定的数值列不存在: {missing_cols}")
    
    if not value_cols:
        raise ValueError("未找到可聚合的数值列")
    
    # 转换日期列
    print("正在转换日期格式...")
    df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
    
    # 移除无效日期
    valid_dates = df[date_col].notna()
    df = df[valid_dates].copy()
    
    if len(df) == 0:
        raise ValueError("转换后没有有效数据")
    
    print(f"有效数据行数: {len(df)}")
    
    # 创建季度列
    df['季度'] = df[date_col].dt.to_period('Q').astype(str)
    
    # 按季度聚合
    print(f"正在按季度聚合数据 (方法: {agg_method})...")
    
    if agg_method == 'sum':
        quarterly_data = df.groupby('季度')[value_cols].sum()
    elif agg_method == 'mean':
        quarterly_data = df.groupby('季度')[value_cols].mean()
    else:
        raise ValueError(f"不支持的聚合方法: {agg_method}")
    
    # 重置索引
    quarterly_data = quarterly_data.reset_index()
    
    # 按季度排序
    quarterly_data = quarterly_data.sort_values('季度')
    
    print(f"季度数据形状: {quarterly_data.shape}")
    print(f"季度范围: {quarterly_data['季度'].min()} 至 {quarterly_data['季度'].max()}")
    
    # 保存结果
    print(f"正在保存到: {output_file}")
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    if output_path.suffix.lower() in ['.xlsx', '.xls']:
        quarterly_data.to_excel(output_file, index=False, sheet_name='Quarterly')
    elif output_path.suffix.lower() == '.csv':
        quarterly_data.to_csv(output_file, index=False, encoding='utf-8')
    else:
        raise ValueError(f"不支持的输出格式: {output_path.suffix}")
    
    print("✅ 转换完成！")
    return quarterly_data

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='将月度数据转换为季度数据')
    parser.add_argument('--input', '-i', required=True, help='输入文件路径')
    parser.add_argument('--output', '-o', required=True, help='输出文件路径')
    parser.add_argument('--date-col', '-d', help='日期列名（可选，会自动检测）')
    parser.add_argument('--value-cols', '-v', help='数值列名，用逗号分隔（可选，会自动检测）')
    parser.add_argument('--agg', '-a', choices=['sum', 'mean'], default='sum', help='聚合方法')
    parser.add_argument('--sheet', '-s', help='Excel工作表名（可选）')
    
    args = parser.parse_args()
    
    # 处理数值列参数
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
        
        print("\n转换结果预览:")
        print(result.head(10))
        
    except Exception as e:
        print(f"❌ 错误: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()

