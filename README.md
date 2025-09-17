# Exchange Rate and CPI Impact on Export Analysis Project

## Project Overview
Research on the impact of RMB/USD exchange rate and US CPI on Chinese electronics exports

## Completed Work

### 1. Data Preparation
- ✅ Monthly import data to quarterly conversion (`convert_imports_data.py`)
- ✅ Real import data calculation (`calculate_real_imports.py`)
- ✅ Data merging and log variable calculation (`prepare_analysis_data.py`)

### 2. Data Files
- `data/quarterly_imports.csv` - Nominal quarterly import data
- `data/real_quarterly_imports.csv` - Real quarterly import data
- `data/analysis_data.csv` - Final analysis data

### 3. Variable Description
- **Original Variables**: REAL_IMPORTS, EXRATE, USCPI
- **Log Variables**: L_REAL_IMPORTS, L_EXRATE, L_USCPI

### 4. Analysis Scripts
- `lstm_analysis.py` - LSTM neural network analysis
- `irf_analysis.py` - Impulse response function analysis
- `granger_causality_test.py` - Granger causality test
- `complete_model_comparison.py` - Complete model comparison
- `scenario_analysis.py` - Policy scenario analysis
- `complete_cointegration_tests.py` - Cointegration tests
- `unit_root_tests.py` - Unit root tests
- `variance_decomposition_analysis.py` - Variance decomposition analysis
- `compare_trade_data.py` - Trade data comparison
- `prepare_analysis_data.py` - Data preparation

### 5. Generated Visualizations
- LSTM training history and predictions
- Impulse response function analysis
- Granger causality analysis
- Model performance comparisons
- Policy scenario simulations

## Project Structure
```
exchange-rate-analysis/
├── data/                          # Data files
│   ├── analysis_data.csv         # Main analysis dataset
│   ├── *.png                     # Generated visualizations
│   └── *.csv                     # Raw and processed data
├── scripts/                      # Utility scripts
│   └── monthly_to_quarterly.py   # Data conversion tool
├── *.py                          # Main analysis scripts
└── README.md                     # Project documentation
```

## Usage
1. Run `prepare_analysis_data.py` to prepare the dataset
2. Execute individual analysis scripts as needed
3. View generated visualizations in the `data/` folder
4. Check CSV results for detailed numerical outputs

## Requirements
- Python 3.9+
- TensorFlow 2.20.0+
- pandas, numpy, matplotlib, seaborn
- statsmodels, scikit-learn