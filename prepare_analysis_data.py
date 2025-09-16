#!/usr/bin/env python3
"""
准备分析数据：合并季度数据并计算对数变量

输入文件：
- real_quarterly_imports.csv → REAL_IMPORTS
- DEXCHUS.csv → EXRATE  
- CPIAUCSL_NBD20170101.csv → USCPI

输出变量：
- 原始变量：REAL_IMPORTS, EXRATE, USCPI
- 对数变量：L_REAL_IMPORTS, L_EXRATE, L_USCPI
"""

import pandas as pd
import numpy as np
from pathlib import Path

def prepare_analysis_data():
    """准备分析数据"""
    
    print("正在读取数据文件...")
    
    # 1. 读取实际进口数据
    print("读取实际进口数据...")
    real_df = pd.read_csv('data/real_quarterly_imports.csv')
    real_df = real_df[['Quarter', 'Real_Imports']].copy()
    real_df.rename(columns={'Real_Imports': 'REAL_IMPORTS'}, inplace=True)
    print(f"实际进口数据形状: {real_df.shape}")
    
    # 2. 读取汇率数据
    print("读取汇率数据...")
    fx_df = pd.read_csv('data/DEXCHUS.csv')
    fx_df['observation_date'] = pd.to_datetime(fx_df['observation_date'])
    fx_df['Quarter'] = fx_df['observation_date'].dt.to_period('Q').astype(str)
    fx_df = fx_df[['Quarter', 'DEXCHUS']].copy()
    fx_df.rename(columns={'DEXCHUS': 'EXRATE'}, inplace=True)
    print(f"汇率数据形状: {fx_df.shape}")
    
    # 3. 读取CPI数据
    print("读取CPI数据...")
    cpi_df = pd.read_csv('data/CPIAUCSL_NBD20170101.csv')
    cpi_df['observation_date'] = pd.to_datetime(cpi_df['observation_date'])
    cpi_df['Quarter'] = cpi_df['observation_date'].dt.to_period('Q').astype(str)
    cpi_df = cpi_df[['Quarter', 'CPIAUCSL_NBD20170101']].copy()
    cpi_df.rename(columns={'CPIAUCSL_NBD20170101': 'USCPI'}, inplace=True)
    print(f"CPI数据形状: {cpi_df.shape}")
    
    # 4. 合并数据
    print("\n正在合并数据...")
    merged_df = real_df.merge(fx_df, on='Quarter', how='inner')
    merged_df = merged_df.merge(cpi_df, on='Quarter', how='inner')
    
    print(f"合并后数据形状: {merged_df.shape}")
    print(f"季度范围: {merged_df['Quarter'].min()} 至 {merged_df['Quarter'].max()}")
    
    # 5. 计算对数变量
    print("\n正在计算对数变量...")
    print("公式: L_VARIABLE = ln(VARIABLE)")
    
    merged_df['L_REAL_IMPORTS'] = np.log(merged_df['REAL_IMPORTS'])
    merged_df['L_EXRATE'] = np.log(merged_df['EXRATE'])
    merged_df['L_USCPI'] = np.log(merged_df['USCPI'])
    
    # 6. 选择最终变量
    final_df = merged_df[['Quarter', 'REAL_IMPORTS', 'EXRATE', 'USCPI', 
                         'L_REAL_IMPORTS', 'L_EXRATE', 'L_USCPI']].copy()
    
    # 按季度排序
    final_df = final_df.sort_values('Quarter')
    
    print(f"\n最终数据形状: {final_df.shape}")
    print(f"变量列表: {list(final_df.columns)}")
    
    # 显示前10行
    print(f"\n前10行数据:")
    print(final_df.head(10))
    
    # 显示最后10行
    print(f"\n最后10行数据:")
    print(final_df.tail(10))
    
    # 7. 保存结果
    output_file = 'data/analysis_data.xlsx'
    final_df.to_excel(output_file, index=False, sheet_name='Analysis_Data')
    print(f"\n✅ 分析数据已保存到: {output_file}")
    
    # 也保存为CSV格式
    csv_file = 'data/analysis_data.csv'
    final_df.to_csv(csv_file, index=False, encoding='utf-8')
    print(f"✅ 分析数据已保存到: {csv_file}")
    
    # 8. 数据统计
    print(f"\n数据统计:")
    print(f"观测值数量: {len(final_df)}")
    print(f"时间跨度: {final_df['Quarter'].min()} 至 {final_df['Quarter'].max()}")
    
    print(f"\n原始变量统计:")
    print(final_df[['REAL_IMPORTS', 'EXRATE', 'USCPI']].describe())
    
    print(f"\n对数变量统计:")
    print(final_df[['L_REAL_IMPORTS', 'L_EXRATE', 'L_USCPI']].describe())
    
    return final_df

def main():
    """主函数"""
    print("=" * 60)
    print("准备分析数据")
    print("=" * 60)
    
    try:
        result = prepare_analysis_data()
        
        if result is not None:
            print("\n" + "=" * 60)
            print("数据准备完成！")
            print("=" * 60)
            print("包含变量:")
            print("- 原始变量: REAL_IMPORTS, EXRATE, USCPI")
            print("- 对数变量: L_REAL_IMPORTS, L_EXRATE, L_USCPI")
        else:
            print("\n❌ 数据准备失败")
            
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
