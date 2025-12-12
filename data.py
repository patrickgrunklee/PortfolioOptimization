"""
Downloads stock data needed for the portfolio model
"""

import yfinance as yf
import pandas as pd
import numpy as np
import requests
import io

START_DATE = '2015-01-01'
END_DATE = '2025-12-01'
OUTPUT_DIR = './'

def get_sp500_tickers():
    """Retrieves the S&P 500 stock tickers from Wikipedia."""
    print('getting sp500 tickers')
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    headers = {"User-Agent": "Mozilla/5.0"}
    html = requests.get(url, headers=headers).text

    tables = pd.read_html(io.StringIO(html))

    sp500_table = None
    for t in tables:
        if 'Symbol' in t.columns:
            sp500_table = t
            break
    if sp500_table is None:
        raise ValueError("No Column Exists")
    df = sp500_table.copy()
    df["Symbol"] = df["Symbol"].str.replace(".", "-", regex=False)
    items = ["Symbol", "Security", "GICS Sector"]
    return df[items].rename(columns={"Symbol": "Ticker"})

# sp500_tickers = get_sp500_tickers()

def download_monthly_prices(tickers):
    """Downloads the monthly prices in the ticker list for 
        each of the training and testing months
    """
    print('starting monthly price download')
    data = yf.download(
        tickers,
        start=START_DATE,
        end=END_DATE,
        interval='1mo',
        progress=True)
    prices = data['Close']
    return prices

def download_shares_outstanding(tickers):
    """Downloads the shares outstaning (current) of each sp500 company
        *note this is not necessairly accurate becuase histroical stock splits, etc might have occured    
    """
    print('downloading shares oustanding')
    shares_data = []
    for i in tickers:
        stock = yf.Ticker(i)
        shares_curr = stock.info.get('sharesOutstanding',None)
        shares_data.append({'Ticker': i, 'SharesOutstanding': shares_curr})
    df = pd.DataFrame(shares_data)
    return df

def download_pe_ratios(tickers):
    """Downloads the P/E ratios (current) for each stock"""
    pe_data = []
    for ticker in tickers:
        try:
            stock = yf.Ticker(ticker)
            pe = stock.info.get('trailingPE', None)
            pe_data.append({'Ticker': ticker, 'PE_Ratio': pe})
        except:
            pe_data.append({'Ticker': ticker, 'PE_Ratio': None})
    df = pd.DataFrame(pe_data)
    return df

def calculate_metrics(results_df, name, AUM=1_000_000):
    """calculates the perfomrace metrics to compares the 
    two different models of phase 1 and phase 2"""

    total_return = (results_df['portfolio_values'].iloc[-1] / AUM) - 1
    num_months = len(results_df)
    annalized_return = ((results_df['portfolio_values'].iloc[-1] / AUM)**(12 / num_months)) - 1

    monthly_returns = pd.Series(results_df['monthly_returns'])
    monthly_volume = monthly_returns.std()
    annulized_volume = monthly_volume * np.sqrt(12)

    sharpe = annalized_return / annulized_volume

    portfolio_values = results_df['portfolio_values'].values
    cumulative_max = np.maximum.accumulate(portfolio_values)
    drawdowns = (portfolio_values - cumulative_max) / cumulative_max
    max_drawdown = drawdowns.min()

    win_rate = (monthly_returns > 0).sum() / len(monthly_returns)

    return {
        'Model': name,
        'Total Return': total_return,
        'Annualized Return': annalized_return,
        'Annualized Volatility': annulized_volume,
        'Sharpe Ratio': sharpe ,
        'Max Drawdown': max_drawdown,
        'Win Rate': win_rate,
        'Final Value': results_df['portfolio_values'].iloc[-1]
    }

if __name__ == '__main__':
    # Get ticker list
    sp500df = get_sp500_tickers()
    sp500_tickers = sp500df['Ticker'].tolist()

    # Get monthly prices
    prices = download_monthly_prices(sp500_tickers)
    prices.to_csv(OUTPUT_DIR + 'sp500_monthly_prices.csv')

    # Get shares outstanding
    shares = download_shares_outstanding(sp500_tickers)
    shares.to_csv(OUTPUT_DIR + 'sp500_shares_outstanding.csv', index=False)

    # Save Ticker list
    sp500df.to_csv(OUTPUT_DIR + 'sp500_tickers.csv', index=False)

    pe_ratios = download_pe_ratios(sp500_tickers)
    pe_ratios.to_csv(OUTPUT_DIR + 'sp500_pe_ratios.csv', index=False)

    print('complete')