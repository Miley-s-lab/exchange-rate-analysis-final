#!/usr/bin/env python3
"""
将DataWeb-Query-Export.xlsx中的月度进口数据转换为季度数据

输入：
- 工作表：Query Results
- 日期列：year, month
- 金额列：General Customs Value

输出：
- 季度汇总数据
"""

import pandas as pd
import numpy as np
from pathlib import Path

def convert_imports_to_quarterly():
    """转换进口数据为季度数据"""
    
    print("正在读取DataWeb-Query-Export.xlsx文件...")
    
    # 读取Query Results工作表
    df = pd.read_excel('data/DataWeb-Query-Export.xlsx', sheet_name='Query Results')
    
    print(f"原始数据形状: {df.shape}")
    print(f"列名: {list(df.columns)}")
    print(f"\n前5行数据:")
    print(df.head())
    
    # 检查必要的列是否存在
    required_cols = ['Year', 'Month', 'General Customs Value']
    missing_cols = [col for col in required_cols if col not in df.columns]
    
    if missing_cols:
        print(f"❌ 缺少必要的列: {missing_cols}")
        return None
    
    # 检查数据类型
    print(f"\n数据类型:")
    print(f"Year: {df['Year'].dtype}")
    print(f"Month: {df['Month'].dtype}")
    print(f"General Customs Value: {df['General Customs Value'].dtype}")
    
    # 转换数据类型
    df['Year'] = pd.to_numeric(df['Year'], errors='coerce')
    df['Month'] = pd.to_numeric(df['Month'], errors='coerce')
    df['General Customs Value'] = pd.to_numeric(df['General Customs Value'], errors='coerce')
    
    # 移除无效数据
    valid_data = df.dropna(subset=['Year', 'Month', 'General Customs Value'])
    print(f"\n有效数据行数: {len(valid_data)}")
    
    if len(valid_data) == 0:
        print("❌ 没有有效数据")
        return None
    
    # 创建日期列
    print("正在创建日期列...")
    valid_data['date'] = pd.to_datetime(valid_data[['Year', 'Month']].assign(day=1))
    
    # 创建季度列
    valid_data['Quarter'] = valid_data['date'].dt.to_period('Q').astype(str)
    
    print(f"日期范围: {valid_data['date'].min()} 至 {valid_data['date'].max()}")
    print(f"季度范围: {valid_data['Quarter'].min()} 至 {valid_data['Quarter'].max()}")
    
    # 按季度汇总金额
    print("正在按季度汇总数据...")
    quarterly_data = valid_data.groupby('Quarter')['General Customs Value'].sum().reset_index()
    
    # 按季度排序
    quarterly_data = quarterly_data.sort_values('Quarter')
    
    print(f"\n季度数据形状: {quarterly_data.shape}")
    print(f"\n季度汇总结果:")
    print(quarterly_data)
    
    # 保存结果
    output_file = 'data/quarterly_imports.xlsx'
    quarterly_data.to_excel(output_file, index=False, sheet_name='Quarterly')
    print(f"\n✅ 季度数据已保存到: {output_file}")
    
    # 也保存为CSV格式
    csv_file = 'data/quarterly_imports.csv'
    quarterly_data.to_csv(csv_file, index=False, encoding='utf-8')
    print(f"✅ 季度数据已保存到: {csv_file}")
    
    return quarterly_data

def main():
    """主函数"""
    print("=" * 60)
    print("月度进口数据转季度数据")
    print("=" * 60)
    
    try:
        result = convert_imports_to_quarterly()
        
        if result is not None:
            print("\n" + "=" * 60)
            print("转换完成！")
            print("=" * 60)
            print(f"共生成 {len(result)} 个季度的数据")
            print(f"总进口金额: {result['General Customs Value'].sum():,.2f}")
        else:
            print("\n❌ 转换失败")
            
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
