# Stock Market Time Series Analysis and Investment Insights

This project performs a comprehensive financial time series analysis and portfolio simulation on five leading technology companies: **Apple (AAPL)**, **Microsoft (MSFT)**, **Amazon (AMZN)**, **Alphabet (GOOGL)**, and **Tesla (TSLA)**. Using historical data downloaded from Yahoo Finance, it cleans the datasets, computes various statistical metrics, produces 12 data visualizations, simulates a ₹10,00,000 equal-weighted portfolio, runs crash analyses (2020 & 2022), and generates a professional investment report and an executable Jupyter Notebook.

## Directory Structure

```
stock-market-analysis/
├── data/
│   ├── raw/                 # Downloaded raw CSV data from yfinance
│   └── cleaned/             # Cleaned and processed CSV data
├── notebooks/
│   └── stock_market_analysis.ipynb  # Interactive analysis notebook
├── images/                  # Exported PNG plots
├── reports/
│   └── final_insights_report.pdf  # Comprehensive business insights PDF report
├── README.md                # Project documentation
├── requirements.txt         # Project dependencies
├── LICENSE                  # MIT License
└── analysis_pipeline.py     # Main Python script orchestrating the pipeline
```

## Setup & Execution

### Prerequisites

Make sure Python 3.7+ is installed.

### Installation

Install the required packages using pip:

```bash
pip install -r requirements.txt
```

### Running the Pipeline

Execute the master pipeline script to run the analysis, generate datasets, export plots, compile the PDF report, and create the Jupyter Notebook:

```bash
python analysis_pipeline.py
```

## Summary of Analysis & Insights

- **Exploratory Data Analysis (EDA)**: Inspections of daily stock closing prices, trading volume patterns, and daily/cumulative returns.
- **Time Series Analysis**: Calculated moving averages (20-day, 50-day, 100-day), daily/monthly/annualized volatility, rolling volatility, and Bollinger Bands.
- **Correlation & Risk vs. Return**: Developed correlation heatmaps and calculated Sharpe Ratios to compare risk-reward profiles.
- **Portfolio Simulation**: Simulated a ₹10,00,000 portfolio (₹2,00,000 per stock) showing growth, total returns, and compound annual growth rate (CAGR).
- **Market Crash Analysis**: Evaluated stock resilience and recovery speed during the 2020 COVID-19 Crash and the 2022 Tech Sector Correction.
- **Seasonal Analysis**: Determined monthly and yearly return trends.
## 📄 License

This project is licensed under the MIT License. See the LICENSE file for details.
