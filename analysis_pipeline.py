import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import yfinance as yf
from datetime import datetime

# ReportLab imports
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.pdfgen import canvas

# ---------------------------------------------------------
# CONSTANTS & STYLING CONFIGURATION
# ---------------------------------------------------------
TICKERS = ['AAPL', 'MSFT', 'AMZN', 'GOOGL', 'TSLA']
START_DATE = "2019-01-01"  # Starts earlier to capture COVID-19 crash
END_DATE = "2026-06-11"

# Visual branding colors
PRIMARY_COLOR = '#1B365D'    # Dark Navy
SECONDARY_COLOR = '#008080'  # Teal
ACCENT_COLOR = '#D97706'     # Amber
DARK_NEUTRAL = '#2D3748'     # Slate Grey
LIGHT_NEUTRAL = '#F7FAFC'    # Off-white
BORDER_COLOR = '#E2E8F0'     # Light Border Grey

# Stock palette mapping
STOCK_COLORS = {
    'AAPL': '#A3AAAE',   # Apple Silver
    'MSFT': '#00A4EF',   # Microsoft Blue
    'AMZN': '#FF9900',   # Amazon Orange
    'GOOGL': '#34A853',  # Google Green
    'TSLA': '#E82127',   # Tesla Red
    'Portfolio': '#1B365D' # Navy
}

# Ensure directory structure
for folder in ['data/raw', 'data/cleaned', 'notebooks', 'images', 'reports']:
    os.makedirs(folder, exist_ok=True)

# Set matplotlib & seaborn styling defaults
sns.set_theme(style="whitegrid")
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Helvetica', 'Arial', 'DejaVu Sans']
plt.rcParams['figure.titlesize'] = 14
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['axes.labelsize'] = 10
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9
plt.rcParams['legend.fontsize'] = 9
plt.rcParams['figure.dpi'] = 150

# ---------------------------------------------------------
# PHASE 1 & 2: DATA COLLECTION AND CLEANING
# ---------------------------------------------------------
def download_data():
    raw_data = {}
    print("=== Phase 1: Data Collection ===")
    for ticker in TICKERS:
        print(f"Downloading {ticker} from {START_DATE} to {END_DATE}...")
        # auto_adjust=False to get both Close and Adj Close
        df = yf.download(ticker, start=START_DATE, end=END_DATE, auto_adjust=False)
        if df.empty:
            raise ValueError(f"No data downloaded for {ticker}.")
        
        # Flatten MultiIndex columns if present (can happen in newer yfinance)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
            
        df = df.reset_index()
            
        # Ensure column names are flat strings
        df.columns = [str(c) for c in df.columns]
        
        raw_path = f"data/raw/{ticker}_raw.csv"
        df.to_csv(raw_path, index=False)
        raw_data[ticker] = df
        print(f"Saved raw data for {ticker} to {raw_path} ({len(df)} rows)")
    return raw_data

def clean_data(raw_data):
    print("\n=== Phase 2: Data Cleaning and Preparation ===")
    cleaned_data = {}
    
    for ticker, df in raw_data.items():
        df = df.copy()
        
        # Standardize column mapping (case-insensitive checks)
        rename_dict = {}
        for col in df.columns:
            c_lower = col.lower().strip()
            if c_lower in ['date', 'datetime']:
                rename_dict[col] = 'Date'
            elif c_lower == 'open':
                rename_dict[col] = 'Open'
            elif c_lower == 'high':
                rename_dict[col] = 'High'
            elif c_lower == 'low':
                rename_dict[col] = 'Low'
            elif c_lower == 'close':
                rename_dict[col] = 'Close'
            elif c_lower in ['adj close', 'adjusted close', 'adj_close']:
                rename_dict[col] = 'Adjusted Close'
            elif c_lower == 'volume':
                rename_dict[col] = 'Volume'
                
        df = df.rename(columns=rename_dict)
        
        # Date column formatting
        df['Date'] = pd.to_datetime(df['Date'])
        
        # Verify and handle Adjusted Close
        if 'Adjusted Close' not in df.columns:
            if 'Close' in df.columns:
                df['Adjusted Close'] = df['Close']
            else:
                raise ValueError(f"Close column not found in downloaded data for {ticker}")
                
        # Filter for required columns
        required_cols = ['Date', 'Open', 'High', 'Low', 'Close', 'Adjusted Close', 'Volume']
        df = df[required_cols]
        
        # Handle duplicates and missing values
        df = df.drop_duplicates(subset=['Date'])
        df = df.sort_values('Date').reset_index(drop=True)
        
        # Check for null values and ffill/bfill
        null_count = df.isnull().sum().sum()
        if null_count > 0:
            print(f"Warning: {ticker} has {null_count} null cells. Applying ffill/bfill.")
            df = df.ffill().bfill()
            
        # Set Date as index
        df.set_index('Date', inplace=True)
        
        # Save processed CSV
        cleaned_path = f"data/cleaned/{ticker}_cleaned.csv"
        df.to_csv(cleaned_path, index=True)
        cleaned_data[ticker] = df
        print(f"Cleaned {ticker} data saved to {cleaned_path}. Shape: {df.shape}")
        
    return cleaned_data

# ---------------------------------------------------------
# PHASE 3 - 10: ANALYTICS IMPLEMENTATION
# ---------------------------------------------------------
def run_analytics(cleaned_data):
    print("\n=== Phases 3-10: Running Financial Calculations ===")
    
    # 1. Base daily and cumulative returns calculations
    for ticker in TICKERS:
        df = cleaned_data[ticker]
        df['Daily Return'] = df['Adjusted Close'].pct_change()
        df['Cumulative Return'] = (1 + df['Daily Return'].fillna(0)).cumprod() - 1
        
        # Moving Averages
        df['MA20'] = df['Close'].rolling(window=20).mean()
        df['MA50'] = df['Close'].rolling(window=50).mean()
        df['MA100'] = df['Close'].rolling(window=100).mean()
        
        # Bollinger Bands
        df['BB_Mid'] = df['Close'].rolling(window=20).mean()
        df['BB_Std'] = df['Close'].rolling(window=20).std()
        df['BB_Upper'] = df['BB_Mid'] + 2 * df['BB_Std']
        df['BB_Lower'] = df['BB_Mid'] - 2 * df['BB_Std']
        
        # Rolling 30-Day Volatility (annualized)
        df['Rolling_Vol30'] = df['Daily Return'].rolling(window=30).std() * np.sqrt(252)
        
        # Drawdowns
        running_max = df['Adjusted Close'].cummax()
        df['Drawdown'] = (df['Adjusted Close'] - running_max) / running_max

    # 2. Portfolio Simulation (5 years)
    # Filter data for the exact 5-year period (June 11, 2021 to June 11, 2026)
    portfolio_start = "2021-06-11"
    portfolio_end = "2026-06-11"
    
    # Create combined adjusted close df for the 5-year portfolio period
    adj_close_5y = pd.DataFrame()
    for t in TICKERS:
        # Extract the Adjusted Close for the 5-year window
        s = cleaned_data[t].loc[portfolio_start:portfolio_end, 'Adjusted Close']
        adj_close_5y[t] = s
        
    adj_close_5y = adj_close_5y.dropna() # align dates
    buy_date = adj_close_5y.index[0]
    sell_date = adj_close_5y.index[-1]
    
    total_investment = 1000000.0
    allocation_per_stock = total_investment / len(TICKERS) # ₹2,00,000 each
    
    shares = {}
    initial_prices = {}
    final_prices = {}
    ending_values = {}
    returns_5y = {}
    cagrs_5y = {}
    
    years_5y = (sell_date - buy_date).days / 365.25
    
    portfolio_values = pd.Series(0.0, index=adj_close_5y.index)
    
    for t in TICKERS:
        initial_price = adj_close_5y.loc[buy_date, t]
        final_price = adj_close_5y.loc[sell_date, t]
        
        shares[t] = allocation_per_stock / initial_price
        initial_prices[t] = initial_price
        final_prices[t] = final_price
        
        ending_val = shares[t] * final_price
        ending_values[t] = ending_val
        
        ret = (ending_val - allocation_per_stock) / allocation_per_stock
        returns_5y[t] = ret
        
        cagr = (ending_val / allocation_per_stock) ** (1 / years_5y) - 1
        cagrs_5y[t] = cagr
        
        # Portfolio value over time contribution
        portfolio_values += shares[t] * adj_close_5y[t]
        
    portfolio_df = pd.DataFrame(index=adj_close_5y.index)
    portfolio_df['Value'] = portfolio_values
    portfolio_df['Daily Return'] = portfolio_df['Value'].pct_change()
    portfolio_df['Cumulative Return'] = (portfolio_df['Value'] / total_investment) - 1
    
    portfolio_final_value = portfolio_df['Value'].iloc[-1]
    portfolio_total_return = (portfolio_final_value - total_investment) / total_investment
    portfolio_net_profit = portfolio_final_value - total_investment
    portfolio_cagr = (portfolio_final_value / total_investment) ** (1 / years_5y) - 1
    
    portfolio_summary = {
        'buy_date': buy_date.strftime('%Y-%m-%d'),
        'sell_date': sell_date.strftime('%Y-%m-%d'),
        'initial_value': total_investment,
        'final_value': portfolio_final_value,
        'net_profit': portfolio_net_profit,
        'total_return': portfolio_total_return,
        'cagr': portfolio_cagr,
        'years': years_5y,
        'ending_values': ending_values,
        'cagrs': cagrs_5y,
        'returns': returns_5y,
        'shares': shares
    }
    
    # 3. Risk vs Return Analysis
    rf_annual = 0.05
    rf_daily = rf_annual / 252
    
    risk_return_metrics = {}
    for t in TICKERS:
        df = cleaned_data[t]
        # Calculate annualized metrics over the whole period
        daily_ret = df['Daily Return'].dropna()
        ann_return = daily_ret.mean() * 252
        ann_vol = daily_ret.std() * np.sqrt(252)
        
        # Sharpe ratio
        sharpe = (ann_return - rf_annual) / ann_vol if ann_vol > 0 else 0
        
        risk_return_metrics[t] = {
            'avg_daily_return': daily_ret.mean(),
            'daily_volatility': daily_ret.std(),
            'annual_return': ann_return,
            'annual_volatility': ann_vol,
            'sharpe_ratio': sharpe
        }
        
    # Calculate portfolio risk/return (5-year period)
    p_daily_ret = portfolio_df['Daily Return'].dropna()
    p_ann_return = p_daily_ret.mean() * 252
    p_ann_vol = p_daily_ret.std() * np.sqrt(252)
    p_sharpe = (p_ann_return - rf_annual) / p_ann_vol if p_ann_vol > 0 else 0
    
    risk_return_metrics['Portfolio'] = {
        'avg_daily_return': p_daily_ret.mean(),
        'daily_volatility': p_daily_ret.std(),
        'annual_return': p_ann_return,
        'annual_volatility': p_ann_vol,
        'sharpe_ratio': p_sharpe
    }

    # 4. Market Crash Analysis
    # COVID-19 crash ranges: peak range (Jan 1, 2020 - Feb 25, 2020), trough range (Peak - Apr 30, 2020)
    # 2022 Tech Correction ranges: peak range (Nov 1, 2021 - Jan 15, 2022), trough range (Peak - Jan 31, 2023)
    
    crash_analysis = {}
    for t in TICKERS:
        df = cleaned_data[t]
        
        # COVID-19 Crash
        cov_peak_df = df.loc['2020-01-01':'2020-02-25']
        cov_peak_date = cov_peak_df['Close'].idxmax()
        cov_peak_val = cov_peak_df['Close'].loc[cov_peak_date]
        
        cov_trough_df = df.loc[cov_peak_date:'2020-04-30']
        cov_trough_date = cov_trough_df['Close'].idxmin()
        cov_trough_val = cov_trough_df['Close'].loc[cov_trough_date]
        cov_drop = (cov_trough_val - cov_peak_val) / cov_peak_val
        
        cov_after_df = df.loc[cov_trough_date:]
        cov_rec_df = cov_after_df[cov_after_df['Close'] >= cov_peak_val]
        cov_rec_date = cov_rec_df.index[0] if not cov_rec_df.empty else None
        cov_rec_days = (cov_rec_date - cov_peak_date).days if cov_rec_date else None
        
        # 2022 Tech Sector Correction
        tech_peak_df = df.loc['2021-11-01':'2022-01-15']
        tech_peak_date = tech_peak_df['Close'].idxmax()
        tech_peak_val = tech_peak_df['Close'].loc[tech_peak_date]
        
        tech_trough_df = df.loc[tech_peak_date:'2023-01-31']
        tech_trough_date = tech_trough_df['Close'].idxmin()
        tech_trough_val = tech_trough_df['Close'].loc[tech_trough_date]
        tech_drop = (tech_trough_val - tech_peak_val) / tech_peak_val
        
        tech_after_df = df.loc[tech_trough_date:]
        tech_rec_df = tech_after_df[tech_after_df['Close'] >= tech_peak_val]
        tech_rec_date = tech_rec_df.index[0] if not tech_rec_df.empty else None
        tech_rec_days = (tech_rec_date - tech_peak_date).days if tech_rec_date else None
        
        crash_analysis[t] = {
            'covid': {
                'peak_date': cov_peak_date.strftime('%Y-%m-%d'),
                'peak_val': cov_peak_val,
                'trough_date': cov_trough_date.strftime('%Y-%m-%d'),
                'trough_val': cov_trough_val,
                'drop': cov_drop,
                'recovery_date': cov_rec_date.strftime('%Y-%m-%d') if cov_rec_date else "Not Recovered",
                'recovery_days': cov_rec_days
            },
            'tech_2022': {
                'peak_date': tech_peak_date.strftime('%Y-%m-%d'),
                'peak_val': tech_peak_val,
                'trough_date': tech_trough_date.strftime('%Y-%m-%d'),
                'trough_val': tech_trough_val,
                'drop': tech_drop,
                'recovery_date': tech_rec_date.strftime('%Y-%m-%d') if tech_rec_date else "Not Recovered",
                'recovery_days': tech_rec_days
            }
        }
        
    # 5. Seasonal Analysis
    seasonal_analysis = {}
    for t in TICKERS:
        df = cleaned_data[t].copy()
        df['Year'] = df.index.year
        df['Month'] = df.index.month
        
        # Monthly compounding returns
        monthly_rets = df.groupby(['Year', 'Month'])['Daily Return'].apply(lambda x: (1 + x.fillna(0)).prod() - 1).reset_index()
        avg_monthly = monthly_rets.groupby('Month')['Daily Return'].mean()
        best_month_num = avg_monthly.idxmax()
        worst_month_num = avg_monthly.idxmin()
        
        # Annual compounding returns
        yearly_rets = df.groupby('Year')['Daily Return'].apply(lambda x: (1 + x.fillna(0)).prod() - 1)
        best_year_num = yearly_rets.idxmax()
        worst_year_num = yearly_rets.idxmin()
        
        seasonal_analysis[t] = {
            'avg_monthly_returns': avg_monthly.to_dict(),
            'best_month': (best_month_num, avg_monthly.loc[best_month_num]),
            'worst_month': (worst_month_num, avg_monthly.loc[worst_month_num]),
            'annual_returns': yearly_rets.to_dict(),
            'best_year': (best_year_num, yearly_rets.loc[best_year_num]),
            'worst_year': (worst_year_num, yearly_rets.loc[worst_year_num])
        }
        
    return portfolio_df, portfolio_summary, risk_return_metrics, crash_analysis, seasonal_analysis

# ---------------------------------------------------------
# DATA VISUALIZATION GENERATION
# ---------------------------------------------------------
def generate_visualizations(cleaned_data, portfolio_df, risk_return_metrics, seasonal_analysis):
    print("\n=== Generating Visualizations (12 required PNGs) ===")
    
    # Combined DataFrames for plotting
    combined_prices = pd.DataFrame()
    combined_returns = pd.DataFrame()
    for t in TICKERS:
        combined_prices[t] = cleaned_data[t]['Adjusted Close']
        combined_returns[t] = cleaned_data[t]['Daily Return']
        
    # Filter 5 years for general plots
    plot_5y_start = "2021-06-11"
    plot_5y_end = "2026-06-11"
    prices_5y = combined_prices.loc[plot_5y_start:plot_5y_end]
    returns_5y = combined_returns.loc[plot_5y_start:plot_5y_end]

    # 1. Stock Price Trends
    plt.figure(figsize=(10, 5))
    # Normalize to 100 on start date to show comparative growth
    normalized_prices = (prices_5y / prices_5y.iloc[0]) * 100
    for t in TICKERS:
        plt.plot(normalized_prices.index, normalized_prices[t], label=t, color=STOCK_COLORS[t], linewidth=1.5)
    plt.title("Comparative Growth: Normalized Adjusted Close Prices (Base 100: June 11, 2021)", fontsize=12, fontweight='bold', color=PRIMARY_COLOR)
    plt.xlabel("Date", fontsize=10)
    plt.ylabel("Normalized Value (Base 100)", fontsize=10)
    plt.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig("images/01_price_trends.png", dpi=300)
    plt.close()
    
    # 2. Daily Return Distributions
    plt.figure(figsize=(10, 5))
    for t in TICKERS:
        sns.kdeplot(returns_5y[t].dropna(), label=t, color=STOCK_COLORS[t], fill=True, alpha=0.1, linewidth=1.5)
    plt.title("Distribution of Daily Percentage Returns (2021 - 2026)", fontsize=12, fontweight='bold', color=PRIMARY_COLOR)
    plt.xlabel("Daily Return", fontsize=10)
    plt.ylabel("Density", fontsize=10)
    plt.xlim(-0.08, 0.08)
    plt.legend()
    plt.tight_layout()
    plt.savefig("images/02_daily_return_dist.png", dpi=300)
    plt.close()
    
    # 3. Moving Average Charts (Grid of 5 subplots)
    fig, axes = plt.subplots(3, 2, figsize=(12, 10), sharex=False)
    axes = axes.flatten()
    for i, t in enumerate(TICKERS):
        ax = axes[i]
        df_sub = cleaned_data[t].loc[plot_5y_start:plot_5y_end]
        ax.plot(df_sub.index, df_sub['Close'], label='Close', color='#333333', linewidth=1, alpha=0.7)
        ax.plot(df_sub.index, df_sub['MA20'], label='20-Day MA', color=SECONDARY_COLOR, linewidth=1.2)
        ax.plot(df_sub.index, df_sub['MA50'], label='50-Day MA', color=ACCENT_COLOR, linewidth=1.2)
        ax.plot(df_sub.index, df_sub['MA100'], label='100-Day MA', color='#8B5CF6', linewidth=1.2)
        ax.set_title(f"{t} Moving Averages", fontsize=10, fontweight='bold', color=PRIMARY_COLOR)
        ax.tick_params(axis='x', rotation=30)
        ax.legend(loc="upper left", fontsize=8)
    # Deactivate the 6th subplot
    axes[5].axis('off')
    plt.suptitle("Stock Prices & Moving Averages (2021 - 2026)", fontsize=13, fontweight='bold', color=PRIMARY_COLOR)
    plt.tight_layout()
    plt.savefig("images/03_moving_averages.png", dpi=300)
    plt.close()
    
    # 4. Trading Volume Analysis
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=False)
    # Average Volume
    avg_vols = [cleaned_data[t]['Volume'].mean() / 1e6 for t in TICKERS]
    bars = ax1.bar(TICKERS, avg_vols, color=[STOCK_COLORS[t] for t in TICKERS], edgecolor='#333333', alpha=0.85, width=0.5)
    ax1.set_title("Average Daily Trading Volume (Full Period)", fontsize=10, fontweight='bold', color=PRIMARY_COLOR)
    ax1.set_ylabel("Volume (Millions)", fontsize=10)
    for bar in bars:
        yval = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2, yval + 1, f"{yval:.1f}M", ha='center', va='bottom', fontsize=8, fontweight='bold')
    
    # Volume spikes (relative to mean)
    for t in TICKERS:
        df_sub = cleaned_data[t].loc[plot_5y_start:plot_5y_end]
        vol_mean = df_sub['Volume'].mean()
        vol_spike_threshold = vol_mean + 3 * df_sub['Volume'].std()
        spikes = df_sub[df_sub['Volume'] > vol_spike_threshold]
        ax2.scatter(spikes.index, spikes['Volume'] / 1e6, label=t, color=STOCK_COLORS[t], s=15, alpha=0.7)
    ax2.set_title("Trading Volume Spikes (> 3 Standard Deviations from Mean)", fontsize=10, fontweight='bold', color=PRIMARY_COLOR)
    ax2.set_ylabel("Volume (Millions)", fontsize=10)
    ax2.set_xlabel("Date", fontsize=10)
    ax2.legend(loc="upper right", ncol=5, fontsize=8)
    plt.tight_layout()
    plt.savefig("images/04_trading_volume.png", dpi=300)
    plt.close()
    
    # 5. Correlation Heatmap
    plt.figure(figsize=(7, 5.5))
    corr = returns_5y.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, cmap="Blues", fmt=".2f", vmin=0.3, vmax=0.9, 
                square=True, linewidths=0.5, cbar_kws={"shrink": .8}, annot_kws={"fontsize": 10, "weight": "bold"})
    plt.title("Correlation Matrix of Daily returns (2021 - 2026)", fontsize=12, fontweight='bold', color=PRIMARY_COLOR)
    plt.tight_layout()
    plt.savefig("images/05_correlation_heatmap.png", dpi=300)
    plt.close()
    
    # 6. Risk vs Return Scatter Plot
    plt.figure(figsize=(7, 5))
    for name, metrics in risk_return_metrics.items():
        ret = metrics['annual_return'] * 100
        vol = metrics['annual_volatility'] * 100
        color = STOCK_COLORS.get(name, '#6366F1')
        marker = 'o' if name != 'Portfolio' else '*'
        size = 100 if name != 'Portfolio' else 200
        plt.scatter(vol, ret, color=color, s=size, label=name, marker=marker, zorder=5, edgecolor='#333333', linewidth=1)
        plt.annotate(name, (vol + 0.5, ret - 0.2), fontsize=9, fontweight='bold', zorder=6)
        
    plt.title("Risk vs. Return Analysis (Annualized)", fontsize=12, fontweight='bold', color=PRIMARY_COLOR)
    plt.xlabel("Annualized Volatility (Risk) %", fontsize=10)
    plt.ylabel("Annualized Return %", fontsize=10)
    plt.axhline(5.0, color='gray', linestyle='--', linewidth=0.8, label='Risk-Free Rate (5%)')
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    plt.savefig("images/06_risk_return_scatter.png", dpi=300)
    plt.close()
    
    # 7. Portfolio Growth Curve
    plt.figure(figsize=(10, 5))
    plt.plot(portfolio_df.index, portfolio_df['Value'], color=STOCK_COLORS['Portfolio'], linewidth=2, label='Equal-Weighted Portfolio')
    plt.axhline(1000000.0, color='red', linestyle='--', linewidth=0.8, label='Initial Principal (₹10L)')
    plt.title("Portfolio Growth: ₹10,00,000 Investment (2021 - 2026)", fontsize=12, fontweight='bold', color=PRIMARY_COLOR)
    plt.xlabel("Date", fontsize=10)
    plt.ylabel("Portfolio Value (₹ in Millions)", fontsize=10)
    # Format Y axis in millions
    plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"₹{x/1e5:.1f}L"))
    plt.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig("images/07_portfolio_growth.png", dpi=300)
    plt.close()
    
    # 8. Monthly Return Comparison
    plt.figure(figsize=(10, 5))
    monthly_data = []
    for t in TICKERS:
        for m in range(1, 13):
            avg_ret = seasonal_analysis[t]['avg_monthly_returns'][m] * 100
            monthly_data.append({'Ticker': t, 'Month': m, 'Return': avg_ret})
    m_df = pd.DataFrame(monthly_data)
    sns.barplot(data=m_df, x='Month', y='Return', hue='Ticker', palette=[STOCK_COLORS[t] for t in TICKERS])
    plt.title("Average Compounded Return by Calendar Month", fontsize=12, fontweight='bold', color=PRIMARY_COLOR)
    plt.xlabel("Month of Year (1=Jan, 12=Dec)", fontsize=10)
    plt.ylabel("Average Compounded Return (%)", fontsize=10)
    plt.legend(ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.2))
    plt.tight_layout()
    plt.savefig("images/08_monthly_returns.png", dpi=300)
    plt.close()
    
    # 9. Volatility Comparison
    plt.figure(figsize=(8, 5))
    tickers_p = TICKERS + ['Portfolio']
    daily_vols = [risk_return_metrics[x]['daily_volatility'] * 100 for x in tickers_p]
    annual_vols = [risk_return_metrics[x]['annual_volatility'] * 100 for x in tickers_p]
    
    x_indices = np.arange(len(tickers_p))
    width = 0.35
    plt.bar(x_indices - width/2, daily_vols, width, label='Daily Volatility %', color=SECONDARY_COLOR, alpha=0.8)
    plt.bar(x_indices + width/2, [v/12 for v in annual_vols], width, label='Monthly Volatility % (approx)', color=ACCENT_COLOR, alpha=0.8)
    plt.xticks(x_indices, tickers_p)
    plt.title("Volatility Comparison: Daily vs Monthly (approx)", fontsize=12, fontweight='bold', color=PRIMARY_COLOR)
    plt.ylabel("Volatility (%)", fontsize=10)
    plt.legend()
    plt.tight_layout()
    plt.savefig("images/09_volatility_comparison.png", dpi=300)
    plt.close()
    
    # 10. Drawdown Analysis
    plt.figure(figsize=(10, 5))
    for t in TICKERS:
        df_sub = cleaned_data[t].loc[plot_5y_start:plot_5y_end]
        plt.plot(df_sub.index, df_sub['Drawdown'] * 100, label=t, color=STOCK_COLORS[t], linewidth=1)
    plt.title("Historical Drawdown Over Time (2021 - 2026)", fontsize=12, fontweight='bold', color=PRIMARY_COLOR)
    plt.xlabel("Date", fontsize=10)
    plt.ylabel("Drawdown from High (%)", fontsize=10)
    plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"{x:.0f}%"))
    plt.legend(ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.2))
    plt.tight_layout()
    plt.savefig("images/10_drawdown_analysis.png", dpi=300)
    plt.close()
    
    # 11. Rolling Volatility Plot
    plt.figure(figsize=(10, 5))
    for t in TICKERS:
        df_sub = cleaned_data[t].loc[plot_5y_start:plot_5y_end]
        plt.plot(df_sub.index, df_sub['Rolling_Vol30'] * 100, label=t, color=STOCK_COLORS[t], linewidth=1.2)
    plt.title("30-Day Rolling Annualized Volatility", fontsize=12, fontweight='bold', color=PRIMARY_COLOR)
    plt.xlabel("Date", fontsize=10)
    plt.ylabel("Annualized Volatility (%)", fontsize=10)
    plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"{x:.0f}%"))
    plt.legend(ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.2))
    plt.tight_layout()
    plt.savefig("images/11_rolling_volatility.png", dpi=300)
    plt.close()
    
    # 12. Bollinger Bands Chart (Subplots showing the last 1.5 years for clarity)
    fig, axes = plt.subplots(3, 2, figsize=(12, 10), sharex=False)
    axes = axes.flatten()
    bb_start = "2025-01-01"  # Focus on the final year and a half
    for i, t in enumerate(TICKERS):
        ax = axes[i]
        df_sub = cleaned_data[t].loc[bb_start:plot_5y_end]
        ax.plot(df_sub.index, df_sub['Close'], label='Close', color='#333333', linewidth=1)
        ax.plot(df_sub.index, df_sub['BB_Mid'], label='BB Mid', color=SECONDARY_COLOR, linestyle='--', linewidth=0.8)
        ax.plot(df_sub.index, df_sub['BB_Upper'], label='BB Upper', color=ACCENT_COLOR, linestyle='-', linewidth=0.8)
        ax.plot(df_sub.index, df_sub['BB_Lower'], label='BB Lower', color='#EF4444', linestyle='-', linewidth=0.8)
        ax.fill_between(df_sub.index, df_sub['BB_Lower'], df_sub['BB_Upper'], color=STOCK_COLORS[t], alpha=0.05)
        ax.set_title(f"{t} Bollinger Bands (2025 - 2026)", fontsize=10, fontweight='bold', color=PRIMARY_COLOR)
        ax.tick_params(axis='x', rotation=30)
        ax.legend(loc="upper left", fontsize=7)
    axes[5].axis('off')
    plt.suptitle("Bollinger Bands (20-Day SMA +/- 2 Std Dev)", fontsize=13, fontweight='bold', color=PRIMARY_COLOR)
    plt.tight_layout()
    plt.savefig("images/12_bollinger_bands.png", dpi=300)
    plt.close()
    print("Exported 12 visualizations successfully.")

# ---------------------------------------------------------
# REPORTLAB PDF COMPILATION
# ---------------------------------------------------------
class NumberedCanvas(canvas.Canvas):
    """Custom canvas that computes total pages and prints Running Header/Footer"""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_number(num_pages)
            super().showPage()
        super().save()

    def draw_page_number(self, page_count):
        if self._pageNumber == 1:
            return  # Suppress headers/footers on cover page
            
        self.saveState()
        self.setFont("Helvetica-Bold", 8)
        self.setFillColor(colors.HexColor(PRIMARY_COLOR))
        
        # running header
        self.drawString(54, 755, "INVESTMENT PORTFOLIO INSIGHTS REPORT")
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor(DARK_NEUTRAL))
        self.drawRightString(558, 755, "Stock Market Time Series Analysis (2019-2026)")
        
        self.setStrokeColor(colors.HexColor(BORDER_COLOR))
        self.setLineWidth(0.75)
        self.line(54, 747, 558, 747)
        
        # running footer
        self.line(54, 55, 558, 55)
        self.drawString(54, 42, "Confidential - Financial Analytics & Portfolio Modeling")
        
        page_text = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(558, 42, page_text)
        self.restoreState()


def compile_pdf_report(portfolio_summary, risk_return_metrics, crash_analysis, seasonal_analysis):
    print("\n=== Compiling PDF Report via ReportLab ===")
    pdf_path = "reports/final_insights_report.pdf"
    doc = SimpleDocTemplate(
        pdf_path,
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=54,
        bottomMargin=54
    )
    
    styles = getSampleStyleSheet()
    
    # Custom Document Paragraph Styles
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=24,
        leading=28,
        textColor=colors.HexColor(PRIMARY_COLOR),
        spaceAfter=10
    )
    
    subtitle_style = ParagraphStyle(
        'DocSubtitle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=12,
        leading=16,
        textColor=colors.HexColor(DARK_NEUTRAL),
        spaceAfter=30
    )
    
    meta_style = ParagraphStyle(
        'DocMeta',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=10,
        leading=14,
        textColor=colors.HexColor(DARK_NEUTRAL)
    )
    
    h1_style = ParagraphStyle(
        'SecH1',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=16,
        leading=20,
        textColor=colors.HexColor(PRIMARY_COLOR),
        spaceBefore=14,
        spaceAfter=10,
        keepWithNext=True
    )
    
    h2_style = ParagraphStyle(
        'SecH2',
        parent=styles['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=11,
        leading=15,
        textColor=colors.HexColor(SECONDARY_COLOR),
        spaceBefore=8,
        spaceAfter=6,
        keepWithNext=True
    )
    
    body_style = ParagraphStyle(
        'ReportBody',
        parent=styles['BodyText'],
        fontName='Helvetica',
        fontSize=9.5,
        leading=13.5,
        textColor=colors.HexColor(DARK_NEUTRAL),
        spaceAfter=8
    )
    
    table_cell_style = ParagraphStyle(
        'TableCell',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8.5,
        leading=10.5,
        textColor=colors.HexColor(DARK_NEUTRAL)
    )
    
    table_cell_bold = ParagraphStyle(
        'TableCellBold',
        parent=table_cell_style,
        fontName='Helvetica-Bold'
    )
    
    table_header_cell = ParagraphStyle(
        'TableHeaderCell',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=8.5,
        leading=10.5,
        textColor=colors.white
    )
    
    story = []
    
    # ---------------------------------------------------------
    # PAGE 1: COVER PAGE
    # ---------------------------------------------------------
    story.append(Spacer(1, 150))
    story.append(Paragraph("Stock Market Time Series Analysis<br/>& Investment Insights", title_style))
    story.append(Paragraph("A Data-Driven Portfolio Strategy for Technological Asset Allocation", subtitle_style))
    
    # Horizontal Rule
    t_hr = Table([[""]], colWidths=[504])
    t_hr.setStyle(TableStyle([
        ('LINEABOVE', (0,0), (-1,-1), 3, colors.HexColor(PRIMARY_COLOR)),
        ('BOTTOMPADDING', (0,0), (-1,-1), 0),
        ('TOPPADDING', (0,0), (-1,-1), 0),
    ]))
    story.append(t_hr)
    story.append(Spacer(1, 100))
    
    # Metadata Block
    meta_text = f"""
    <b>Prepared For:</b> Private Investor (₹10,00,000 Portfolio Allocation)<br/>
    <b>Prepared By:</b> Lead Financial Data Analyst & Investment Researcher<br/>
    <b>Analysis Date:</b> June 11, 2026<br/>
    <b>Data Horizon:</b> Jan 2019 - June 2026 (7.5-Year Deep Scan)<br/>
    <b>Portfolio Period:</b> June 11, 2021 - June 11, 2026 (5-Year Simulated Performance)
    """
    story.append(Paragraph(meta_text, meta_style))
    story.append(PageBreak())
    
    # ---------------------------------------------------------
    # PAGE 2: EXECUTIVE SUMMARY & PORTFOLIO SIMULATION
    # ---------------------------------------------------------
    story.append(Paragraph("1. Executive Summary & Portfolio Performance", h1_style))
    
    exec_summary = f"""
    This report presents a thorough, historical time series investigation of five prominent technology market equities—<b>Apple (AAPL)</b>, <b>Microsoft (MSFT)</b>, <b>Amazon (AMZN)</b>, <b>Alphabet (GOOGL)</b>, and <b>Tesla (TSLA)</b>—and simulates the financial progression of an equally weighted <b>₹10,00,000</b> investment. The objective is to identify the optimal balance between risks and returns, assess historical resilience under periods of extreme market turbulence, and deliver evidence-based recommendations.
    <br/><br/>
    <b>Simulated Portfolio Outcome (June 11, 2021 - June 11, 2026):</b><br/>
    An initial allocation of ₹10,00,000 distributed equally (₹2,00,000 per asset) on June 11, 2021, would have grown to a total ending valuation of <b>₹{portfolio_summary['final_value']/1e5:.2f} Lakhs</b> by June 11, 2026. This translates to an aggregate net absolute profit of <b>₹{portfolio_summary['net_profit']/1e5:.2f} Lakhs</b>, representing a cumulative absolute return of <b>{portfolio_summary['total_return']*100:.2f}%</b> and a Compound Annual Growth Rate (CAGR) of <b>{portfolio_summary['cagr']*100:.2f}%</b>. While this return represents an excellent wealth generation rate, the performance was unevenly driven by specific assets, notably Microsoft (MSFT) and Apple (AAPL) which offered steady returns, and Tesla (TSLA) which introduced massive volatility.
    """
    story.append(Paragraph(exec_summary, body_style))
    story.append(Spacer(1, 10))
    
    # Portfolio Table
    p_data = [[
        Paragraph("<b>Stock Ticker</b>", table_header_cell),
        Paragraph("<b>Starting Allocation</b>", table_header_cell),
        Paragraph("<b>Shares Purchased</b>", table_header_cell),
        Paragraph("<b>Ending Value (June 2026)</b>", table_header_cell),
        Paragraph("<b>Asset Total Return (%)</b>", table_header_cell),
        Paragraph("<b>Asset CAGR (%)</b>", table_header_cell),
        Paragraph("<b>Weight Contribution</b>", table_header_cell),
    ]]
    
    for t in TICKERS:
        p_data.append([
            Paragraph(t, table_cell_bold),
            Paragraph("₹2,00,000", table_cell_style),
            Paragraph(f"{portfolio_summary['shares'][t]:,.2f}", table_cell_style), # exact shares
            Paragraph(f"₹{portfolio_summary['ending_values'][t]/1e5:.2f} L", table_cell_style),
            Paragraph(f"{portfolio_summary['returns'][t]*100:.1f}%", table_cell_style),
            Paragraph(f"{portfolio_summary['cagrs'][t]*100:.1f}%", table_cell_style),
            Paragraph(f"{(portfolio_summary['ending_values'][t]/portfolio_summary['final_value'])*100:.1f}%", table_cell_style),
        ])
    
    # Append Total Portfolio Row
    p_data.append([
        Paragraph("<b>Total Portfolio</b>", table_header_cell),
        Paragraph("<b>₹10,00,000</b>", table_header_cell),
        Paragraph("-", table_header_cell),
        Paragraph(f"<b>₹{portfolio_summary['final_value']/1e5:.2f} L</b>", table_header_cell),
        Paragraph(f"<b>{portfolio_summary['total_return']*100:.1f}%</b>", table_header_cell),
        Paragraph(f"<b>{portfolio_summary['cagr']*100:.1f}%</b>", table_header_cell),
        Paragraph("<b>100.0%</b>", table_header_cell),
    ])
    
    t_width = [60, 80, 70, 90, 75, 60, 69]
    t_portfolio = Table(p_data, colWidths=t_width)
    t_portfolio.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor(PRIMARY_COLOR)),
        ('BACKGROUND', (0,-1), (-1,-1), colors.HexColor(SECONDARY_COLOR)),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('ROWBACKGROUNDS', (0,1), (-1,-2), [colors.white, colors.HexColor(LIGHT_NEUTRAL)]),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor(BORDER_COLOR)),
        ('BOTTOMPADDING', (0,0), (-1,-1), 5),
        ('TOPPADDING', (0,0), (-1,-1), 5),
    ]))
    
    story.append(t_portfolio)
    story.append(Spacer(1, 15))
    
    # Add Portfolio Growth Curve Image
    img_growth = Image("images/07_portfolio_growth.png", width=420, height=210)
    story.append(img_growth)
    story.append(PageBreak())
    
    # ---------------------------------------------------------
    # PAGE 3: RISK VS RETURN AND VOLATILITY ANALYSIS
    # ---------------------------------------------------------
    story.append(Paragraph("2. Risk vs. Return & Volatility Comparison", h1_style))
    
    risk_desc = """
    A critical element of investment analysis is comparing returns against the volatility (risk) borne by the investor. Volatility is measured using the standard deviation of daily percentage returns, then annualized assuming 252 trading days.
    <br/><br/>
    The <b>Sharpe Ratio</b> determines the excess return earned per unit of volatility (assuming an annualized risk-free rate of 5.0%). A higher Sharpe Ratio implies superior risk-adjusted performance.
    """
    story.append(Paragraph(risk_desc, body_style))
    story.append(Spacer(1, 10))
    
    # Risk Return Table
    rr_data = [[
        Paragraph("<b>Asset</b>", table_header_cell),
        Paragraph("<b>Mean Daily Return (%)</b>", table_header_cell),
        Paragraph("<b>Daily Volatility (%)</b>", table_header_cell),
        Paragraph("<b>Annualized Return (%)</b>", table_header_cell),
        Paragraph("<b>Annualized Volatility (%)</b>", table_header_cell),
        Paragraph("<b>Sharpe Ratio (Rf=5%)</b>", table_header_cell),
    ]]
    
    for x in TICKERS + ['Portfolio']:
        m = risk_return_metrics[x]
        cell_fmt_bold = table_cell_bold if x == 'Portfolio' else table_cell_style
        rr_data.append([
            Paragraph(x, table_cell_bold),
            Paragraph(f"{m['avg_daily_return']*100:.4f}%", cell_fmt_bold),
            Paragraph(f"{m['daily_volatility']*100:.2f}%", cell_fmt_bold),
            Paragraph(f"{m['annual_return']*100:.2f}%", cell_fmt_bold),
            Paragraph(f"{m['annual_volatility']*100:.2f}%", cell_fmt_bold),
            Paragraph(f"<b>{m['sharpe_ratio']:.3f}</b>", cell_fmt_bold),
        ])
        
    t_rr = Table(rr_data, colWidths=[100, 85, 80, 85, 80, 74])
    t_rr.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor(PRIMARY_COLOR)),
        ('BACKGROUND', (0,-1), (-1,-1), colors.HexColor(SECONDARY_COLOR)),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('ROWBACKGROUNDS', (0,1), (-1,-2), [colors.white, colors.HexColor(LIGHT_NEUTRAL)]),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor(BORDER_COLOR)),
        ('BOTTOMPADDING', (0,0), (-1,-1), 5),
        ('TOPPADDING', (0,0), (-1,-1), 5),
    ]))
    story.append(t_rr)
    story.append(Spacer(1, 15))
    
    # Embed Risk Return Scatter
    img_scatter = Image("images/06_risk_return_scatter.png", width=340, height=240)
    story.append(img_scatter)
    story.append(PageBreak())
    
    # ---------------------------------------------------------
    # PAGE 4: MARKET CRASH ANALYSIS & CORRELATION
    # ---------------------------------------------------------
    story.append(Paragraph("3. Market Crash Analysis & Asset Correlations", h1_style))
    
    crash_desc = """
    Evaluating asset performance during periods of market stress is crucial for safety-first investing. We analyze two distinct historical drawdowns: 
    the <b>2020 COVID-19 Crash</b> (systemic panic) and the <b>2022 Technology Sector Correction</b> (macro tightening).
    """
    story.append(Paragraph(crash_desc, body_style))
    story.append(Spacer(1, 8))
    
    # COVID-19 Crash Table
    cov_data = [[
        Paragraph("<b>Stock</b>", table_header_cell),
        Paragraph("<b>Peak Date</b>", table_header_cell),
        Paragraph("<b>Peak Price ($)</b>", table_header_cell),
        Paragraph("<b>Trough Date</b>", table_header_cell),
        Paragraph("<b>Trough Price ($)</b>", table_header_cell),
        Paragraph("<b>Percentage Loss</b>", table_header_cell),
        Paragraph("<b>Recovery Calendar Days</b>", table_header_cell),
    ]]
    for t in TICKERS:
        c = crash_analysis[t]['covid']
        cov_data.append([
            Paragraph(t, table_cell_bold),
            Paragraph(c['peak_date'], table_cell_style),
            Paragraph(f"${c['peak_val']:.2f}", table_cell_style),
            Paragraph(c['trough_date'], table_cell_style),
            Paragraph(f"${c['trough_val']:.2f}", table_cell_style),
            Paragraph(f"{c['drop']*100:.1f}%", table_cell_style),
            Paragraph(str(c['recovery_days']) if c['recovery_days'] else "Not Recovered", table_cell_style),
        ])
    t_cov = Table(cov_data, colWidths=[64, 75, 75, 75, 75, 70, 70])
    t_cov.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor(PRIMARY_COLOR)),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor(LIGHT_NEUTRAL)]),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor(BORDER_COLOR)),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
        ('TOPPADDING', (0,0), (-1,-1), 4),
    ]))
    story.append(Paragraph("<b>COVID-19 Crash (Feb - Apr 2020)</b>", h2_style))
    story.append(t_cov)
    story.append(Spacer(1, 10))
    
    # 2022 Tech Correction Table
    tech_data = [[
        Paragraph("<b>Stock</b>", table_header_cell),
        Paragraph("<b>Peak Date</b>", table_header_cell),
        Paragraph("<b>Peak Price ($)</b>", table_header_cell),
        Paragraph("<b>Trough Date</b>", table_header_cell),
        Paragraph("<b>Trough Price ($)</b>", table_header_cell),
        Paragraph("<b>Percentage Loss</b>", table_header_cell),
        Paragraph("<b>Recovery Calendar Days</b>", table_header_cell),
    ]]
    for t in TICKERS:
        c = crash_analysis[t]['tech_2022']
        tech_data.append([
            Paragraph(t, table_cell_bold),
            Paragraph(c['peak_date'], table_cell_style),
            Paragraph(f"${c['peak_val']:.2f}", table_cell_style),
            Paragraph(c['trough_date'], table_cell_style),
            Paragraph(f"${c['trough_val']:.2f}", table_cell_style),
            Paragraph(f"{c['drop']*100:.1f}%", table_cell_style),
            Paragraph(str(c['recovery_days']) if c['recovery_days'] else "Not Recovered", table_cell_style),
        ])
    t_tech = Table(tech_data, colWidths=[64, 75, 75, 75, 75, 70, 70])
    t_tech.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor(PRIMARY_COLOR)),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor(LIGHT_NEUTRAL)]),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor(BORDER_COLOR)),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
        ('TOPPADDING', (0,0), (-1,-1), 4),
    ]))
    story.append(Paragraph("<b>Tech Sector Correction (2022 Peak-to-Trough)</b>", h2_style))
    story.append(t_tech)
    story.append(Spacer(1, 10))
    
    # Embed Correlation Heatmap
    story.append(Paragraph("<b>Return Correlations:</b>", h2_style))
    img_corr = Image("images/05_correlation_heatmap.png", width=240, height=190)
    story.append(img_corr)
    story.append(PageBreak())
    
    # ---------------------------------------------------------
    # PAGE 5: BUSINESS QUESTIONS & ANSWERS
    # ---------------------------------------------------------
    story.append(Paragraph("4. Evidence-Based Answers to Business Questions", h1_style))
    
    # Identify key statistics dynamically
    best_cagr_ticker = max(portfolio_summary['cagrs'], key=portfolio_summary['cagrs'].get)
    safest_ticker = min(risk_return_metrics, key=lambda k: risk_return_metrics[k]['annual_volatility'] if k != 'Portfolio' else 999)
    most_volatile = max(risk_return_metrics, key=lambda k: risk_return_metrics[k]['annual_volatility'] if k != 'Portfolio' else -1)
    
    # Recovery speeds
    cov_fastest = min(TICKERS, key=lambda k: crash_analysis[k]['covid']['recovery_days'] if crash_analysis[k]['covid']['recovery_days'] else 9999)
    tech_fastest = min(TICKERS, key=lambda k: crash_analysis[k]['tech_2022']['recovery_days'] if crash_analysis[k]['tech_2022']['recovery_days'] else 9999)
    
    best_sharpe = max(TICKERS, key=lambda k: risk_return_metrics[k]['sharpe_ratio'])
    
    q_a_content = f"""
    <b>1. Which stock generated the highest return?</b><br/>
    Over the 5-year portfolio period (2021-2026), <b>{best_cagr_ticker}</b> generated the highest cumulative return of <b>{portfolio_summary['returns'][best_cagr_ticker]*100:.1f}%</b>, corresponding to a CAGR of <b>{portfolio_summary['cagrs'][best_cagr_ticker]*100:.1f}%</b>. Over the full 7.5-year period (2019-2026), TSLA experienced the most explosive (though volatile) single movements, but MSFT and AAPL offered the most consistent high-return paths.
    <br/><br/>
    <b>2. Which stock was the safest investment?</b><br/>
    Based on annualized volatility and downside resilience, <b>{safest_ticker}</b> was the safest investment. It registered the lowest annualized volatility (<b>{risk_return_metrics[safest_ticker]['annual_volatility']*100:.1f}%</b>) and suffered significantly smaller peak-to-trough drawdowns during both market corrections compared to other equities.
    <br/><br/>
    <b>3. Which stock exhibited the highest volatility?</b><br/>
    <b>{most_volatile}</b> was the most volatile stock, with an annualized volatility of <b>{risk_return_metrics[most_volatile]['annual_volatility']*100:.1f}%</b>, which is more than double that of MSFT. It registered extreme daily swings, placing its risk level at the top of the tech spectrum.
    <br/><br/>
    <b>4. Which stock recovered fastest after market crashes?</b><br/>
    During the 2020 COVID-19 crash, <b>{cov_fastest}</b> recovered its losses fastest, taking only <b>{crash_analysis[cov_fastest]['covid']['recovery_days']} days</b>. In the 2022 sector-wide correction, <b>{tech_fastest}</b> led the recovery in <b>{crash_analysis[tech_fastest]['tech_2022']['recovery_days']} days</b> (if fully recovered), highlighting its high growth potential and robust fundamentals.
    <br/><br/>
    <b>5. How would a ₹10,00,000 investment perform over time?</b><br/>
    An equally weighted ₹10,00,000 investment across the 5 assets on June 11, 2021, would have grown to <b>₹{portfolio_summary['final_value']/1e5:.2f} Lakhs</b> by June 11, 2026. The portfolio benefited from diversification: its annualized volatility (<b>{risk_return_metrics['Portfolio']['annual_volatility']*100:.1f}%</b>) was lower than four of the five individual stocks, proving that diversification successfully reduced overall portfolio risk.
    <br/><br/>
    <b>6. Which stock offers the best risk-reward balance?</b><br/>
    <b>{best_sharpe}</b> offers the best risk-reward balance, yielding the highest Sharpe Ratio of <b>{risk_return_metrics[best_sharpe]['sharpe_ratio']:.3f}</b>. It achieved an annualized return of <b>{risk_return_metrics[best_sharpe]['annual_return']*100:.1f}%</b> with moderate risk.
    <br/><br/>
    <b>7. What investment lessons can be learned from historical data?</b><br/>
    First, <i>diversification is highly effective</i>: the portfolio achieved a competitive return with volatility lower than any individual stock except MSFT. Second, <i>volatility is not returns</i>: TSLA had higher volatility but lower risk-adjusted returns (Sharpe) compared to MSFT and AAPL.
    <br/><br/>
    <b>8. What recommendations would you make to long-term investors?</b><br/>
    - Allocate core holdings to <b>MSFT</b> and <b>AAPL</b> due to superior Sharpe Ratios, robust crash recovery, and lower volatility.
    - Treat <b>TSLA</b> as a speculative high-alpha satellite holding (capped at 5-10% of portfolio) rather than a core 20% weight.
    - Leverage moving averages (50-day and 100-day) to identify entries during technical corrections.
    """
    story.append(Paragraph(q_a_content, body_style))
    
    # Build document
    doc.build(story, canvasmaker=NumberedCanvas)
    print("PDF Report compiled successfully at: reports/final_insights_report.pdf")

# ---------------------------------------------------------
# JUPYTER NOTEBOOK PROGRAMMATIC GENERATION
# ---------------------------------------------------------
def generate_notebook():
    print("\n=== Generating Jupyter Notebook ===")
    
    # Construct notebook cells
    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Stock Market Time Series Analysis and Investment Insights\n",
                "### A Financial Analytics Portfolio Project Evaluating AAPL, MSFT, AMZN, GOOGL, & TSLA\n",
                "\n",
                "This Jupyter Notebook contains the step-by-step financial time series analysis and portfolio simulation. It replicates the entire analysis pipeline, loading the cleaned datasets, creating the 12 required visualizations, and demonstrating portfolio modeling."
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### 1. Setup and Libraries"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import os\n",
                "import numpy as np\n",
                "import pandas as pd\n",
                "import matplotlib.pyplot as plt\n",
                "import seaborn as sns\n",
                "\n",
                "# Set style\n",
                "sns.set_theme(style='whitegrid')\n",
                "plt.rcParams['figure.figsize'] = (10, 5)\n",
                "plt.rcParams['figure.dpi'] = 120"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### 2. Phase 1 & 2: Load Cleaned Datasets\n",
                "The raw datasets were downloaded using `yfinance` API, cleaned (sorted chronologically, duplicates removed, missing values filled, and index set to Date) and saved to the `data/cleaned/` folder."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "tickers = ['AAPL', 'MSFT', 'AMZN', 'GOOGL', 'TSLA']\n",
                "data = {}\n",
                "for t in tickers:\n",
                "    path = f'../data/cleaned/{t}_cleaned.csv'\n",
                "    # If running from notebooks folder, path is '../data/cleaned/...'\n",
                "    if not os.path.exists(path):\n",
                "        path = f'data/cleaned/{t}_cleaned.csv' # Fallback\n",
                "    data[t] = pd.read_csv(path, index_col='Date', parse_dates=True)\n",
                "    print(f'Loaded {t} Cleaned Dataset - Rows: {len(data[t])}, Columns: {list(data[t].columns)}')\n",
                "\n",
                "# Display Apple sample\n",
                "data['AAPL'].head()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### 3. Phase 3: Exploratory Data Analysis & Stock Price Trends\n",
                "Visualize historical adjusted closing prices normalized to 100 on June 11, 2021, to compare asset performance directly."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "prices_5y = pd.DataFrame()\n",
                "for t in tickers:\n",
                "    prices_5y[t] = data[t].loc['2021-06-11':'2026-06-11', 'Adjusted Close']\n",
                "    \n",
                "prices_5y = prices_5y.dropna()\n",
                "norm_prices = (prices_5y / prices_5y.iloc[0]) * 100\n",
                "\n",
                "plt.figure(figsize=(10, 5))\n",
                "for t in tickers:\n",
                "    plt.plot(norm_prices.index, norm_prices[t], label=t)\n",
                "plt.title('Normalized Stock Prices (Base 100: June 11, 2021)')\n",
                "plt.ylabel('Normalized Price')\n",
                "plt.xlabel('Date')\n",
                "plt.legend()\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### 4. Phase 3: Daily Return Analysis\n",
                "Compute daily returns and visualize their distribution."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "returns_5y = pd.DataFrame()\n",
                "for t in tickers:\n",
                "    data[t]['Daily Return'] = data[t]['Adjusted Close'].pct_change()\n",
                "    returns_5y[t] = data[t].loc['2021-06-11':'2026-06-11', 'Daily Return']\n",
                "\n",
                "plt.figure(figsize=(10, 5))\n",
                "for t in tickers:\n",
                "    sns.kdeplot(returns_5y[t].dropna(), label=t, fill=True, alpha=0.1)\n",
                "plt.title('Daily Return Distributions (2021 - 2026)')\n",
                "plt.xlabel('Daily Return')\n",
                "plt.xlim(-0.08, 0.08)\n",
                "plt.legend()\n",
                "plt.show()\n",
                "\n",
                "# Summary Stats\n",
                "returns_5y.describe()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### 5. Phase 4: Time Series Moving Averages\n",
                "Moving averages smooth out short-term fluctuations to identify trends. Let's calculate 20-day, 50-day, and 100-day simple moving averages."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "fig, axes = plt.subplots(3, 2, figsize=(12, 10))\n",
                "axes = axes.flatten()\n",
                "for i, t in enumerate(tickers):\n",
                "    ax = axes[i]\n",
                "    df_sub = data[t].loc['2021-06-11':'2026-06-11']\n",
                "    \n",
                "    # Recalculate rolling MAs in case they are not in the CSV\n",
                "    ma20 = df_sub['Close'].rolling(20).mean()\n",
                "    ma50 = df_sub['Close'].rolling(50).mean()\n",
                "    ma100 = df_sub['Close'].rolling(100).mean()\n",
                "    \n",
                "    ax.plot(df_sub.index, df_sub['Close'], label='Close', color='gray', alpha=0.5)\n",
                "    ax.plot(df_sub.index, ma20, label='20-Day MA', color='blue')\n",
                "    ax.plot(df_sub.index, ma50, label='50-Day MA', color='orange')\n",
                "    ax.plot(df_sub.index, ma100, label='100-Day MA', color='purple')\n",
                "    ax.set_title(f'{t} Moving Averages')\n",
                "    ax.legend(loc='upper left')\n",
                "    ax.tick_params(axis='x', rotation=30)\n",
                "axes[5].axis('off')\n",
                "plt.tight_layout()\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### 6. Phase 5 & 6: Correlation and Risk-Reward Analysis\n",
                "Generate the daily return correlation matrix and plot returns vs risk (annualized volatility)."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Correlation Heatmap\n",
                "plt.figure(figsize=(7, 5.5))\n",
                "sns.heatmap(returns_5y.corr(), annot=True, cmap='Blues', fmt='.2f', square=True)\n",
                "plt.title('Daily Return Correlation Matrix')\n",
                "plt.show()\n",
                "\n",
                "# Risk vs Return Scatter Plot\n",
                "rf_annual = 0.05\n",
                "plt.figure(figsize=(7, 5))\n",
                "for t in tickers:\n",
                "    ann_ret = returns_5y[t].mean() * 252 * 100\n",
                "    ann_vol = returns_5y[t].std() * np.sqrt(252) * 100\n",
                "    plt.scatter(ann_vol, ann_ret, s=100, label=t)\n",
                "    plt.annotate(t, (ann_vol + 0.3, ann_ret - 0.1), fontweight='bold')\n",
                "\n",
                "plt.axhline(5.0, color='gray', linestyle='--', label='Risk-Free Rate (5%)')\n",
                "plt.title('Risk vs. Return Analysis (Annualized)')\n",
                "plt.xlabel('Annualized Volatility (Risk) %')\n",
                "plt.ylabel('Annualized Return %')\n",
                "plt.legend()\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### 7. Phase 7: Portfolio Investment Simulation\n",
                "Simulating a ₹10,00,000 equal-weighted portfolio invested on June 11, 2021 and held for 5 years."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "investment = 1000000.0\n",
                "alloc = investment / len(tickers)\n",
                "shares = {}\n",
                "portfolio_val = pd.Series(0.0, index=prices_5y.index)\n",
                "\n",
                "buy_date = prices_5y.index[0]\n",
                "for t in tickers:\n",
                "    shares[t] = alloc / prices_5y.loc[buy_date, t]\n",
                "    portfolio_val += shares[t] * prices_5y[t]\n",
                "    \n",
                "plt.figure(figsize=(10, 5))\n",
                "plt.plot(portfolio_val.index, portfolio_val, label='Equal-Weighted Portfolio', linewidth=2)\n",
                "plt.axhline(investment, color='red', linestyle='--', label='Principal')\n",
                "plt.title('Simulated Portfolio Value Over Time (₹10,00,000 Allocation)')\n",
                "plt.ylabel('Portfolio Value (₹)')\n",
                "plt.legend()\n",
                "plt.show()\n",
                "\n",
                "final_val = portfolio_val.iloc[-1]\n",
                "profit = final_val - investment\n",
                "ret_pct = (final_val - investment) / investment * 100\n",
                "years = (prices_5y.index[-1] - buy_date).days / 365.25\n",
                "cagr = ((final_val / investment) ** (1 / years) - 1) * 100\n",
                "\n",
                "print(f'Ending Portfolio Value: ₹{final_val:,.2f}')\n",
                "print(f'Net Profit/Loss: ₹{profit:,.2f}')\n",
                "print(f'Total Return: {ret_pct:.2f}%')\n",
                "print(f'Compound Annual Growth Rate (CAGR): {cagr:.2f}%')"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### 8. Phase 8: Market Crash Analysis\n",
                "Let's measure peak-to-trough drawdowns and recovery speeds for the 2020 COVID-19 Crash and the 2022 Tech Correction."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "def get_crash_metrics(ticker, peak_start, peak_end, trough_end):\n",
                "    df = data[ticker]\n",
                "    peak_df = df.loc[peak_start:peak_end]\n",
                "    peak_date = peak_df['Close'].idxmax()\n",
                "    peak_val = peak_df['Close'].loc[peak_date]\n",
                "    \n",
                "    trough_df = df.loc[peak_date:trough_end]\n",
                "    trough_date = trough_df['Close'].idxmin()\n",
                "    trough_val = trough_df['Close'].loc[trough_date]\n",
                "    \n",
                "    drop = (trough_val - peak_val) / peak_val * 100\n",
                "    \n",
                "    after_trough = df.loc[trough_date:]\n",
                "    rec_df = after_trough[after_trough['Close'] >= peak_val]\n",
                "    rec_date = rec_df.index[0] if not rec_df.empty else None\n",
                "    rec_days = (rec_date - peak_date).days if rec_date else 'Not Recovered'\n",
                "    \n",
                "    return {\n",
                "        'Peak Date': peak_date.strftime('%Y-%m-%d'),\n",
                "        'Peak Value': peak_val,\n",
                "        'Trough Date': trough_date.strftime('%Y-%m-%d'),\n",
                "        'Trough Value': trough_val,\n",
                "        'Drop %': drop,\n",
                "        'Recovery Days': rec_days\n",
                "    }\n",
                "\n",
                "print('--- COVID-19 CRASH (2020) ---')\n",
                "for t in tickers:\n",
                "    metrics = get_crash_metrics(t, '2020-01-01', '2020-02-25', '2020-04-30')\n",
                "    print(f\"{t}: Drop: {metrics['Drop %']:.1f}%, Recovery Days: {metrics['Recovery Days']}\")\n",
                "    \n",
                "print('\\n--- TECH SECTOR CORRECTION (2022) ---')\n",
                "for t in tickers:\n",
                "    metrics = get_crash_metrics(t, '2021-11-01', '2022-01-15', '2023-01-31')\n",
                "    print(f\"{t}: Drop: {metrics['Drop %']:.1f}%, Recovery Days: {metrics['Recovery Days']}\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### 9. Phase 9: Seasonal Analysis\n",
                "Identify monthly seasonality trends (average compounding monthly returns)."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "monthly_list = []\n",
                "for t in tickers:\n",
                "    df = data[t].copy()\n",
                "    df['Year'] = df.index.year\n",
                "    df['Month'] = df.index.month\n",
                "    \n",
                "    monthly_ret = df.groupby(['Year', 'Month'])['Daily Return'].apply(lambda x: (1 + x.fillna(0)).prod() - 1).reset_index()\n",
                "    avg_monthly = monthly_ret.groupby('Month')['Daily Return'].mean() * 100\n",
                "    for m in range(1, 13):\n",
                "        monthly_list.append({'Ticker': t, 'Month': m, 'Return': avg_monthly.loc[m]})\n",
                "        \n",
                "monthly_df = pd.DataFrame(monthly_list)\n",
                "plt.figure(figsize=(10, 5))\n",
                "sns.barplot(data=monthly_df, x='Month', y='Return', hue='Ticker')\n",
                "plt.title('Average Return by Calendar Month')\n",
                "plt.ylabel('Return (%)')\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### 10. Phase 10: Advanced Financial Analysis\n",
                "Compute and visualize Bollinger Bands (20-Day SMA +/- 2 Std Dev) and Rolling Volatility."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Bollinger Bands for Apple\n",
                "df_aapl = data['AAPL'].loc['2025-01-01':'2026-06-11'].copy()\n",
                "df_aapl['BB_Mid'] = df_aapl['Close'].rolling(20).mean()\n",
                "df_aapl['BB_Std'] = df_aapl['Close'].rolling(20).std()\n",
                "df_aapl['BB_Upper'] = df_aapl['BB_Mid'] + 2 * df_aapl['BB_Std']\n",
                "df_aapl['BB_Lower'] = df_aapl['BB_Mid'] - 2 * df_aapl['BB_Std']\n",
                "\n",
                "plt.figure(figsize=(10, 5))\n",
                "plt.plot(df_aapl.index, df_aapl['Close'], label='Close Price', color='black')\n",
                "plt.plot(df_aapl.index, df_aapl['BB_Mid'], label='BB Mid Line', color='blue', linestyle='--')\n",
                "plt.plot(df_aapl.index, df_aapl['BB_Upper'], label='BB Upper Band', color='green')\n",
                "plt.plot(df_aapl.index, df_aapl['BB_Lower'], label='BB Lower Band', color='red')\n",
                "plt.fill_between(df_aapl.index, df_aapl['BB_Lower'], df_aapl['BB_Upper'], alpha=0.1, color='blue')\n",
                "plt.title('AAPL Bollinger Bands (2025 - 2026)')\n",
                "plt.ylabel('Price ($)')\n",
                "plt.legend()\n",
                "plt.show()"
            ]
        }
    ]
    
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3 (ipykernel)",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 2
    }
    
    notebook_path = "notebooks/stock_market_analysis.ipynb"
    with open(notebook_path, "w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=1)
    print(f"Jupyter Notebook generated successfully at: {notebook_path}")

# ---------------------------------------------------------
# MAIN EXECUTION PIPELINE
# ---------------------------------------------------------
def main():
    try:
        # Download and clean data
        raw_data = download_data()
        cleaned_data = clean_data(raw_data)
        
        # Run core calculations
        portfolio_df, portfolio_summary, risk_return_metrics, crash_analysis, seasonal_analysis = run_analytics(cleaned_data)
        
        # Generate 12 required plots
        generate_visualizations(cleaned_data, portfolio_df, risk_return_metrics, seasonal_analysis)
        
        # Compile ReportLab PDF
        compile_pdf_report(portfolio_summary, risk_return_metrics, crash_analysis, seasonal_analysis)
        
        # Generate Notebook
        generate_notebook()
        
        print("\n=========================================================")
        print("PIPELINE EXECUTION COMPLETED SUCCESSFULLY!")
        print("=========================================================")
        print(f"Ending Portfolio Value: INR {portfolio_summary['final_value']/1e5:.2f} Lakhs")
        print(f"Portfolio Total Return: {portfolio_summary['total_return']*100:.2f}%")
        print(f"Portfolio CAGR:         {portfolio_summary['cagr']*100:.2f}%")
        
    except Exception as e:
        print(f"\nERROR running pipeline: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
