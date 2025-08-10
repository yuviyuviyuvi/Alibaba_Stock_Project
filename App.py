from flask import Flask, render_template
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy import stats
from statsmodels.tsa.arima.model import ARIMA
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import os

# Create a Flask application
app = Flask(__name__)

# --- Data Loading and Preparation ---
# NOTE: Replace "E:\Ali_Baba_Stock_Data.csv" with the actual path to your CSV file.
# For this example, I'll assume the CSV is in the same directory as the app.
try:
    df = pd.read_csv("Ali_Baba_Stock_Data.csv")
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date')
except FileNotFoundError:
    # Create a dummy dataframe if the file is not found, so the app can still run.
    print("Warning: 'Ali_Baba_Stock_Data.csv' not found. Using dummy data.")
    dates = pd.to_datetime(pd.date_range(start='2020-01-01', periods=365, freq='D'))
    data = {
        'Date': dates,
        'Open': np.random.uniform(150, 250, 365),
        'High': np.random.uniform(155, 255, 365),
        'Low': np.random.uniform(145, 245, 365),
        'Close': np.random.uniform(150, 250, 365),
        'Adj Close': np.random.uniform(150, 250, 365),
        'Volume': np.random.randint(1000000, 50000000, 365)
    }
    df = pd.DataFrame(data)


# --- Plotting Functions ---
# Each function will generate and save a plot.

def plot_stock_price_trend():
    """Time Series Plot of Stock Prices"""
    plt.figure(figsize=(14, 6))
    plt.plot(df['Date'], df['Close'], label='Close Price', color='blue')
    plt.plot(df['Date'], df['Adj Close'], label='Adjusted Close Price', color='orange', linestyle='--')
    plt.title("Alibaba Stock Price Trend")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('static/stock_price_trend.png')
    plt.close()

def plot_moving_averages():
    """Moving Averages (SMA/EMA)"""
    df['SMA_10'] = df['Close'].rolling(window=10).mean()
    df['SMA_50'] = df['Close'].rolling(window=50).mean()
    df['SMA_200'] = df['Close'].rolling(window=200).mean()
    plt.figure(figsize=(14, 6))
    plt.plot(df['Date'], df['Close'], label='Close', alpha=0.5)
    plt.plot(df['Date'], df['SMA_10'], label='SMA 10', linestyle='--')
    plt.plot(df['Date'], df['SMA_50'], label='SMA 50', linestyle='--')
    plt.plot(df['Date'], df['SMA_200'], label='SMA 200', linestyle='--')
    plt.title("Moving Averages - Alibaba Stock")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('static/moving_averages.png')
    plt.close()

def plot_daily_returns():
    """Daily Returns Calculation"""
    df['Daily Return'] = df['Close'].pct_change()
    plt.figure(figsize=(12, 5))
    df['Daily Return'].plot(label='Daily Return', color='purple')
    plt.title("Daily Returns of Alibaba Stock")
    plt.xlabel("Date")
    plt.ylabel("Return")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('static/daily_returns.png')
    plt.close()

def plot_cumulative_returns():
    """Cumulative Returns"""
    df['Cumulative Return'] = (1 + df.get('Daily Return', 0)).cumprod()
    plt.figure(figsize=(12, 5))
    df['Cumulative Return'].plot(color='green')
    plt.title("Cumulative Return of Alibaba Stock")
    plt.xlabel("Date")
    plt.ylabel("Cumulative Return")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('static/cumulative_returns.png')
    plt.close()

def plot_rolling_volatility():
    """Rolling Volatility"""
    df['Rolling Volatility (20d)'] = df.get('Daily Return', 0).rolling(window=20).std()
    plt.figure(figsize=(12, 6))
    plt.plot(df['Date'], df['Rolling Volatility (20d)'], label='20-Day Rolling Volatility', color='orange')
    plt.title('20-Day Rolling Volatility')
    plt.xlabel('Date')
    plt.ylabel('Volatility')
    plt.legend()
    plt.grid(True)
    plt.savefig('static/rolling_volatility.png')
    plt.close()

def plot_price_range():
    """Price Range Analysis"""
    df['Price Range'] = df['High'] - df['Low']
    plt.figure(figsize=(12, 6))
    plt.plot(df['Date'], df['Price Range'], label='Daily Price Range (High - Low)', color='green')
    plt.title('Daily Price Range (Intraday Volatility)')
    plt.xlabel('Date')
    plt.ylabel('Price Range')
    plt.legend()
    plt.grid(True)
    plt.savefig('static/price_range.png')
    plt.close()

def plot_drawdown():
    """Drawdown Analysis"""
    df['Running Max'] = df['Close'].cummax()
    df['Drawdown'] = (df['Close'] - df['Running Max']) / df['Running Max']
    plt.figure(figsize=(12, 6))
    plt.plot(df['Date'], df['Drawdown'], label='Drawdown', color='red')
    plt.title('Drawdown Over Time')
    plt.xlabel('Date')
    plt.ylabel('Drawdown (%)')
    plt.legend()
    plt.grid(True)
    plt.savefig('static/drawdown.png')
    plt.close()

def plot_correlation_matrix():
    """Correlation Matrix"""
    df_indexed = df.set_index('Date')
    corr_matrix = df_indexed.corr()
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f")
    plt.title("Correlation Matrix of Alibaba Stock Features")
    plt.tight_layout()
    plt.savefig('static/correlation_matrix.png')
    plt.close()

def plot_volume_trend():
    """Volume Trend Analysis"""
    fig, ax1 = plt.subplots(figsize=(14, 6))
    ax1.bar(df['Date'], df['Volume'], color='lightblue', label='Volume')
    ax1.set_ylabel('Volume', color='blue')
    ax1.tick_params(axis='y', labelcolor='blue')
    ax2 = ax1.twinx()
    ax2.plot(df['Date'], df['Adj Close'], color='red', label='Adj Close Price')
    ax2.set_ylabel('Adj Close Price', color='red')
    ax2.tick_params(axis='y', labelcolor='red')
    plt.title('Volume vs Adjusted Close Price Over Time')
    plt.xlabel('Date')
    plt.tight_layout()
    plt.savefig('static/volume_trend.png')
    plt.close()

def plot_vwap():
    """Volume-Weighted Average Price (VWAP)"""
    df['Price_x_Volume'] = df['Adj Close'] * df['Volume']
    df['VWAP_10D'] = df['Price_x_Volume'].rolling(window=10).sum() / df['Volume'].rolling(window=10).sum()
    plt.figure(figsize=(14, 6))
    plt.plot(df['Date'], df['Adj Close'], label='Adj Close', alpha=0.7)
    plt.plot(df['Date'], df['VWAP_10D'], label='10-Day VWAP', color='green')
    plt.title('Adj Close vs 10-Day VWAP')
    plt.xlabel('Date')
    plt.ylabel('Price')
    plt.legend()
    plt.tight_layout()
    plt.savefig('static/vwap.png')
    plt.close()

def plot_linear_regression():
    """Linear Regression Forecasting"""
    df['Date_ordinal'] = df['Date'].map(pd.Timestamp.toordinal)
    X = df[['Date_ordinal']]
    y = df['Adj Close']
    dates = df['Date']
    X_train, X_test, y_train, y_test, dates_train, dates_test = train_test_split(
        X, y, dates, shuffle=False, test_size=0.2
    )
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    plt.figure(figsize=(12, 6))
    plt.plot(df['Date'], df['Adj Close'], label='Actual Prices')
    plt.plot(dates_test, y_pred, color='red', label='Forecast')
    plt.xlabel('Date')
    plt.ylabel('Adj Close Price')
    plt.title('Linear Regression Forecast')
    plt.legend()
    plt.savefig('static/linear_regression.png')
    plt.close()
    
def plot_arima_forecast():
    """ARIMA Forecasting"""
    ts = df.set_index('Date')['Adj Close']
    # Using a smaller dataset for faster ARIMA fitting in a web context
    ts_short = ts.tail(365) 
    try:
        model = ARIMA(ts_short, order=(5, 1, 0))
        model_fit = model.fit()
        forecast = model_fit.forecast(steps=30)
        plt.figure(figsize=(12, 6))
        ts.plot(label='History')
        forecast.plot(label='Forecast', color='red')
        plt.title('ARIMA Forecast (on last 365 days)')
        plt.legend()
        plt.savefig('static/arima_forecast.png')
    except Exception as e:
        print(f"Could not generate ARIMA plot: {e}")
        # Create a placeholder image if ARIMA fails
        plt.figure(figsize=(12, 6))
        plt.text(0.5, 0.5, 'ARIMA model failed to converge.', ha='center', va='center', size=20)
        plt.savefig('static/arima_forecast.png')
    finally:
        plt.close()


# --- Flask Route ---
@app.route('/')
def index():
    """Main route to render the dashboard."""
    # Ensure the static directory exists
    if not os.path.exists('static'):
        os.makedirs('static')

    # Generate all plots
    plot_stock_price_trend()
    plot_moving_averages()
    plot_daily_returns()
    plot_cumulative_returns()
    plot_rolling_volatility()
    plot_price_range()
    plot_drawdown()
    plot_correlation_matrix()
    plot_volume_trend()
    plot_vwap()
    plot_linear_regression()
    plot_arima_forecast()

    # List of image filenames to pass to the template
    image_files = [
        'stock_price_trend.png',
        'moving_averages.png',
        'daily_returns.png',
        'cumulative_returns.png',
        'rolling_volatility.png',
        'price_range.png',
        'drawdown.png',
        'correlation_matrix.png',
        'volume_trend.png',
        'vwap.png',
        'linear_regression.png',
        'arima_forecast.png'
    ]

    return render_template('index.html', image_files=image_files)

# --- Run the App ---
if __name__ == '__main__':
    app.run(debug=True)
