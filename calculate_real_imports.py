#!/usr/bin/env python3
"""
计算实际季度进口数据

公式：实际季度进口 = (名义季度进口 / 当前季度GDP平减指数) × 100
基准年：2017年 = 100
"""

import pandas as pd
import numpy as np
from pathlib import Path

def calculate_real_imports():
    """计算实际进口数据"""
    
    print("正在读取名义进口数据...")
    # 读取名义进口数据
    imports_df = pd.read_csv('data/quarterly_imports.csv')
    print(f"名义进口数据形状: {imports_df.shape}")
    print(f"列名: {list(imports_df.columns)}")
    
    print("\n正在读取GDP平减指数数据...")
    # 读取GDP平减指数数据
    gdp_df = pd.read_csv('data/GDPDEF.csv')
    gdp_df['observation_date'] = pd.to_datetime(gdp_df['observation_date'])
    print(f"GDP平减指数数据形状: {gdp_df.shape}")
    
    # 创建季度列用于匹配
    gdp_df['Quarter'] = gdp_df['observation_date'].dt.to_period('Q').astype(str)
    
    print(f"\nGDP平减指数季度范围: {gdp_df['Quarter'].min()} 至 {gdp_df['Quarter'].max()}")
    print(f"名义进口季度范围: {imports_df['Quarter'].min()} 至 {imports_df['Quarter'].max()}")
    
    # 合并数据
    print("\n正在合并数据...")
    merged_df = pd.merge(imports_df, gdp_df[['Quarter', 'GDPDEF']], on='Quarter', how='inner')
    print(f"合并后数据形状: {merged_df.shape}")
    
    if len(merged_df) == 0:
        print("❌ 没有匹配的数据")
        return None
    
    # 计算实际进口
    print("\n正在计算实际进口数据...")
    print("公式: 实际进口 = (名义进口 / GDP平减指数) × 100")
    print("基准年: 2017年 = 100")
    
    merged_df['Real_Imports'] = (merged_df['General Customs Value'] / merged_df['GDPDEF']) * 100
    
    # 选择需要的列
    result_df = merged_df[['Quarter', 'General Customs Value', 'GDPDEF', 'Real_Imports']].copy()
    
    # 按季度排序
    result_df = result_df.sort_values('Quarter')
    
    print(f"\n计算结果:")
    print(f"数据形状: {result_df.shape}")
    print(f"季度范围: {result_df['Quarter'].min()} 至 {result_df['Quarter'].max()}")
    
    # 显示前10行结果
    print(f"\n前10行结果:")
    print(result_df.head(10))
    
    # 显示最后10行结果
    print(f"\n最后10行结果:")
    print(result_df.tail(10))
    
    # 保存结果
    output_file = 'data/real_quarterly_imports.xlsx'
    result_df.to_excel(output_file, index=False, sheet_name='Real_Imports')
    print(f"\n✅ 实际进口数据已保存到: {output_file}")
    
    # 也保存为CSV格式
    csv_file = 'data/real_quarterly_imports.csv'
    result_df.to_csv(csv_file, index=False, encoding='utf-8')
    print(f"✅ 实际进口数据已保存到: {csv_file}")
    
    # 统计信息
    print(f"\n统计信息:")
    print(f"名义进口总额: {result_df['General Customs Value'].sum():,.2f}")
    print(f"实际进口总额: {result_df['Real_Imports'].sum():,.2f}")
    print(f"平均名义进口: {result_df['General Customs Value'].mean():,.2f}")
    print(f"平均实际进口: {result_df['Real_Imports'].mean():,.2f}")
    
    return result_df

def main():
    """主函数"""
    print("=" * 60)
    print("计算实际季度进口数据")
    print("=" * 60)
    
    try:
        result = calculate_real_imports()
        
        if result is not None:
            print("\n" + "=" * 60)
            print("计算完成！")
            print("=" * 60)
            print(f"共处理 {len(result)} 个季度的数据")
        else:
            print("\n❌ 计算失败")
            
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()

