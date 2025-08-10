import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from statsmodels.tsa.arima.model import ARIMA

# Set page configuration
st.set_page_config(page_title="Alibaba Stock Analysis Dashboard", layout="wide")

st.title("Alibaba Stock Analysis Dashboard")

# --- Data Loading and Preprocessing ---
@st.cache_data
def load_data(file_path):
    """Loads the stock data from a CSV file."""
    try:
        df = pd.read_csv(file_path)
        df['Date'] = pd.to_datetime(df['Date'])
        df = df.sort_values('Date')
        return df
    except FileNotFoundError:
        st.error(f"Error: The file '{file_path}' was not found. Please ensure the file path is correct.")
        return None

# Provide the path to your CSV file
file_path = "E:\\Ali_Baba_Stock_Data.csv"
df = load_data(file_path)

if df is not None:
    st.subheader("Dataset Overview")
    st.write(f"**Number of rows:** {df.shape[0]}")
    st.write(f"**Number of columns:** {df.shape[1]}")
    st.write("**Columns and Data Types:**")
    st.write(df.dtypes)
    st.write(f"**Date Range:** {df['Date'].min().date()} to {df['Date'].max().date()}")
    st.write("**Preview of Data:**")
    st.dataframe(df.head())
    st.markdown("---")
    # --- Sidebar Navigation ---
    st.sidebar.title("Analysis Sections")
    analysis_section = st.sidebar.radio(
        "Go to",
        (
            "Time Series Analysis",
            "Moving Averages",
            "Returns Analysis",
            "Volatility Analysis",
            "Statistical Analysis",
            "Seasonality Analysis",
            "Volume Analysis",
            "Forecasting",
        ),
    )

    # --- Time Series Analysis ---
    if analysis_section == "Time Series Analysis":
        st.header("Time Series Plot of Stock Prices")
        fig, ax = plt.subplots(figsize=(14, 6))
        ax.plot(df['Date'], df['Close'], label='Close Price', color='blue')
        ax.plot(df['Date'], df['Adj Close'], label='Adjusted Close Price', color='orange', linestyle='--')
        ax.set_title("Alibaba Stock Price Trend")
        ax.set_xlabel("Date")
        ax.set_ylabel("Price")
        ax.legend()
        ax.grid(True)
        plt.tight_layout()
        st.pyplot(fig)

    # --- Moving Averages ---
    elif analysis_section == "Moving Averages":
        st.header("Moving Averages (SMA/EMA)")
        # Simple Moving Averages
        df['SMA_10'] = df['Close'].rolling(window=10).mean()
        df['SMA_50'] = df['Close'].rolling(window=50).mean()
        df['SMA_200'] = df['Close'].rolling(window=200).mean()

        # Exponential Moving Averages
        df['EMA_10'] = df['Close'].ewm(span=10, adjust=False).mean()
        df['EMA_50'] = df['Close'].ewm(span=50, adjust=False).mean()
        df['EMA_200'] = df['Close'].ewm(span=200, adjust=False).mean()

        fig, ax = plt.subplots(figsize=(14, 6))
        ax.plot(df['Date'], df['Close'], label='Close', alpha=0.5)
        ax.plot(df['Date'], df['SMA_10'], label='SMA 10', linestyle='--')
        ax.plot(df['Date'], df['SMA_50'], label='SMA 50', linestyle='--')
        ax.plot(df['Date'], df['SMA_200'], label='SMA 200', linestyle='--')
        ax.set_title("Moving Averages - Alibaba Stock")
        ax.set_xlabel("Date")
        ax.set_ylabel("Price")
        ax.legend()
        ax.grid(True)
        plt.tight_layout()
        st.pyplot(fig)

    # --- Returns Analysis ---
    elif analysis_section == "Returns Analysis":
        st.header("Daily and Cumulative Returns")
        # Daily Returns
        df['Daily Return'] = df['Close'].pct_change()
        fig1, ax1 = plt.subplots(figsize=(12, 5))
        ax1.plot(df['Date'], df['Daily Return'], label='Daily Return', color='purple')
        ax1.set_title("Daily Returns of Alibaba Stock")
        ax1.set_xlabel("Date")
        ax1.set_ylabel("Return")
        ax1.grid(True)
        plt.tight_layout()
        st.pyplot(fig1)

        # Cumulative Returns
        df['Cumulative Return'] = (1 + df['Daily Return']).cumprod()
        fig2, ax2 = plt.subplots(figsize=(12, 5))
        ax2.plot(df['Date'], df['Cumulative Return'], color='green')
        ax2.set_title("Cumulative Return of Alibaba Stock")
        ax2.set_xlabel("Date")
        ax2.set_ylabel("Cumulative Return")
        ax2.grid(True)
        plt.tight_layout()
        st.pyplot(fig2)

    # --- Volatility Analysis ---
    elif analysis_section == "Volatility Analysis":
        st.header("Volatility Analysis")
        # Rolling Volatility
        df['Daily Return'] = df['Close'].pct_change()
        df['Rolling Volatility (20d)'] = df['Daily Return'].rolling(window=20).std()
        fig1, ax1 = plt.subplots(figsize=(12, 6))
        ax1.plot(df['Date'], df['Rolling Volatility (20d)'], label='20-Day Rolling Volatility', color='orange')
        ax1.set_title('20-Day Rolling Volatility')
        ax1.set_xlabel('Date')
        ax1.set_ylabel('Volatility')
        ax1.legend()
        ax1.grid(True)
        st.pyplot(fig1)

        # Price Range Analysis
        df['Price Range'] = df['High'] - df['Low']
        fig2, ax2 = plt.subplots(figsize=(12, 6))
        ax2.plot(df['Date'], df['Price Range'], label='Daily Price Range (High - Low)', color='green')
        ax2.set_title('Daily Price Range (Intraday Volatility)')
        ax2.set_xlabel('Date')
        ax2.set_ylabel('Price Range')
        ax2.legend()
        ax2.grid(True)
        st.pyplot(fig2)

        # Drawdown Analysis
        df['Running Max'] = df['Close'].cummax()
        df['Drawdown'] = (df['Close'] - df['Running Max']) / df['Running Max']
        fig3, ax3 = plt.subplots(figsize=(12, 6))
        ax3.plot(df['Date'], df['Drawdown'], label='Drawdown', color='red')
        ax3.set_title('Drawdown Over Time')
        ax3.set_xlabel('Date')
        ax3.set_ylabel('Drawdown (%)')
        ax3.legend()
        ax3.grid(True)
        st.pyplot(fig3)

    # --- Statistical Analysis ---
    elif analysis_section == "Statistical Analysis":
        st.header("Statistical Analysis")
        st.subheader("Correlation Matrix")
        corr_matrix = df.corr()
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', ax=ax)
        st.pyplot(fig)

        st.subheader("Descriptive Statistics")
        desc_stats = df.describe().T
        desc_stats['median'] = df.median(numeric_only=True)
        st.write(desc_stats[['mean', 'median', 'min', 'max', 'std']])

        st.subheader("Outlier Detection")
        # Z-Score
        st.write("Outliers Detected Using Z-Score (threshold > 3)")
        z_scores = np.abs(stats.zscore(df.select_dtypes(include=np.number)))
        outliers_z = (z_scores > 3)
        outlier_rows_z = df[outliers_z.any(axis=1)]
        st.write(f"Number of outlier rows (Z-Score): {outlier_rows_z.shape[0]}")
        st.write(outlier_rows_z.head())

        # IQR
        st.write("Outliers Detected Using IQR")
        Q1 = df.select_dtypes(include=np.number).quantile(0.25)
        Q3 = df.select_dtypes(include=np.number).quantile(0.75)
        IQR = Q3 - Q1
        outlier_rows_iqr = df[((df.select_dtypes(include=np.number) < (Q1 - 1.5 * IQR)) | (df.select_dtypes(include=np.number) > (Q3 + 1.5 * IQR))).any(axis=1)]
        st.write(f"Number of outlier rows (IQR): {outlier_rows_iqr.shape[0]}")
        st.write(outlier_rows_iqr.head())

    # --- Seasonality Analysis ---
    elif analysis_section == "Seasonality Analysis":
        st.header("Seasonality Analysis")
        df_seasonal = df.set_index('Date')
        # Monthly
        st.subheader("Monthly Average Close Price")
        monthly_data = df_seasonal['Close'].resample('M').mean()
        fig1, ax1 = plt.subplots(figsize=(12, 6))
        ax1.plot(monthly_data, color='green', label='Monthly Avg Close')
        ax1.set_title("Monthly Average Close Price")
        ax1.set_xlabel("Date")
        ax1.set_ylabel("Close Price")
        ax1.legend()
        ax1.grid(True)
        st.pyplot(fig1)

        # Day of the Week
        st.subheader("Average Daily Return by Day of the Week")
        df_seasonal['Daily Return'] = df_seasonal['Close'].pct_change()
        df_seasonal['DayOfWeek'] = df_seasonal.index.dayofweek
        weekday_seasonality = df_seasonal.groupby('DayOfWeek')['Daily Return'].mean()
        days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
        fig2, ax2 = plt.subplots(figsize=(8, 5))
        ax2.bar([days[i] for i in weekday_seasonality.index], weekday_seasonality, color='orange')
        ax2.set_title("Average Daily Return by Day of the Week")
        ax2.set_xlabel("Day")
        ax2.set_ylabel("Average Return")
        ax2.grid(True)
        st.pyplot(fig2)

    # --- Volume Analysis ---
    elif analysis_section == "Volume Analysis":
        st.header("Volume Analysis")
        # Volume Trend
        st.subheader("Volume vs. Adjusted Close Price")
        fig, ax1 = plt.subplots(figsize=(14, 6))
        ax1.bar(df['Date'], df['Volume'], color='lightblue', label='Volume')
        ax1.set_ylabel('Volume', color='blue')
        ax1.tick_params(axis='y', labelcolor='blue')
        ax2 = ax1.twinx()
        ax2.plot(df['Date'], df['Adj Close'], color='red', label='Adj Close Price')
        ax2.set_ylabel('Adj Close Price', color='red')
        ax2.tick_params(axis='y', labelcolor='red')
        st.pyplot(fig)

        # VWAP
        st.subheader("Volume-Weighted Average Price (VWAP)")
        df['Price_x_Volume'] = df['Adj Close'] * df['Volume']
        vwap = df['Price_x_Volume'].sum() / df['Volume'].sum()
        st.write(f"**Overall VWAP (Volume Weighted Average Price):** {vwap:.2f}")

        st.subheader("10-Day Rolling VWAP")
        df['VWAP_10D'] = df['Price_x_Volume'].rolling(window=10).sum() / df['Volume'].rolling(window=10).sum()
        fig2, ax_vwap = plt.subplots(figsize=(14, 6))
        ax_vwap.plot(df['Date'], df['Adj Close'], label='Adj Close', alpha=0.7)
        ax_vwap.plot(df['Date'], df['VWAP_10D'], label='10-Day VWAP', color='green')
        ax_vwap.set_title('Adj Close vs 10-Day VWAP')
        ax_vwap.set_xlabel('Date')
        ax_vwap.set_ylabel('Price')
        ax_vwap.legend()
        plt.tight_layout()
        st.pyplot(fig2)

    # --- Forecasting ---
    elif analysis_section == "Forecasting":
        st.header("Forecasting Models")

        # Linear Regression
        st.subheader("Linear Regression Forecast")
        df['Date_ordinal'] = df['Date'].map(pd.Timestamp.toordinal)
        X = df[['Date_ordinal']]
        y = df['Adj Close']
        X_train, X_test, y_train, y_test = train_test_split(X, y, shuffle=False, test_size=0.2)
        model_lr = LinearRegression()
        model_lr.fit(X_train, y_train)
        y_pred_lr = model_lr.predict(X_test)
        mse_lr = mean_squared_error(y_test, y_pred_lr)
        st.write(f'**Linear Regression Mean Squared Error:** {mse_lr:.2f}')

        fig_lr, ax_lr = plt.subplots(figsize=(12, 6))
        ax_lr.plot(df['Date'], df['Adj Close'], label='Actual Prices')
        # To plot the forecast correctly, we need the dates for the test set
        test_dates = df['Date'].iloc[len(X_train):]
        ax_lr.plot(test_dates, y_pred_lr, color='red', label='Forecast')
        ax_lr.set_xlabel('Date')
        ax_lr.set_ylabel('Adj Close Price')
        ax_lr.set_title('Linear Regression Forecast')
        ax_lr.legend()
        st.pyplot(fig_lr)

        # ARIMA
        st.subheader("ARIMA Forecast")
        with st.spinner('Fitting ARIMA model and forecasting... This may take a moment.'):
            ts = df.set_index('Date')['Adj Close']
            model_arima = ARIMA(ts, order=(5, 1, 0))
            model_fit_arima = model_arima.fit()
            forecast_arima = model_fit_arima.forecast(steps=30)

            fig_arima, ax_arima = plt.subplots(figsize=(12, 6))
            ts.plot(label='History', ax=ax_arima)
            forecast_arima.plot(label='Forecast', color='red', ax=ax_arima)
            ax_arima.set_title('ARIMA Forecast (30 days)')
            ax_arima.legend()
            st.pyplot(fig_arima)