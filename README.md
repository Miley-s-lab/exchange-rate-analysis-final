# 人民币汇率和CPI对出口影响分析项目

## 项目概述
研究人民币/美元汇率和美国CPI对中国电子产品出口的影响

## 已完成的工作

### 1. 数据准备
- ✅ 月度进口数据转季度数据 (`convert_imports_data.py`)
- ✅ 计算实际进口数据 (`calculate_real_imports.py`)
- ✅ 合并数据并计算对数变量 (`prepare_analysis_data.py`)

### 2. 数据文件
- `data/quarterly_imports.csv` - 名义季度进口数据
- `data/real_quarterly_imports.csv` - 实际季度进口数据
- `data/analysis_data.csv` - 最终分析数据

### 3. 变量说明
- **原始变量**: REAL_IMPORTS, EXRATE, USCPI
- **对数变量**: L_REAL_IMPORTS, L_EXRATE, L_USCPI

### 4. 下一步计划
- 平稳性检验
- VAR模型构建
- ARIMA模型分析
- LSTM深度学习模型

## 脚本说明
- `convert_imports_data.py` - 月度转季度数据
- `calculate_real_imports.py` - 计算实际进口
- `prepare_analysis_data.py` - 准备分析数据
