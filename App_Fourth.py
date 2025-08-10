import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from statsmodels.tsa.arima.model import ARIMA
import warnings
warnings.filterwarnings('ignore')

# Set page config
st.set_page_config(page_title="Alibaba Stock Analysis Dashboard", layout="wide")

# Title
st.title("📈 Alibaba Stock Analysis Dashboard")

# File upload
uploaded_file = st.file_uploader("Upload your Alibaba stock CSV file", type=['csv'])

if uploaded_file is not None:
    # Load data
    df = pd.read_csv(uploaded_file)
    
    # Display first 5 rows
    st.subheader("📊 Data Overview")
    st.write("First 5 rows of the dataset:")
    st.dataframe(df.head())
    
    # Sidebar for navigation
    st.sidebar.title("Navigation")
    analysis_type = st.sidebar.selectbox(
        "Choose Analysis Type:",
        ["Stock Price Trends", "Moving Averages", "Returns Analysis", "Volatility Analysis", 
         "Statistical Analysis", "Time Series Analysis", "Volume Analysis", "Forecasting"]
    )
    
    # Prepare data
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date')
    
    if analysis_type == "Stock Price Trends":
        st.subheader("📈 Stock Price Trends")
        
        # Time Series Plot of Stock Prices
        fig, ax = plt.subplots(figsize=(14,6))
        ax.plot(df['Close'], label='Close Price', color='blue')
        ax.plot(df['Adj Close'], label='Adjusted Close Price', color='orange', linestyle='--')
        ax.set_title("Alibaba Stock Price Trend")
        ax.set_xlabel("Date")
        ax.set_ylabel("Price")
        ax.legend()
        ax.grid(True)
        plt.tight_layout()
        st.pyplot(fig)
    
    elif analysis_type == "Moving Averages":
        st.subheader("📊 Moving Averages Analysis")
        
        # Simple Moving Averages
        df['SMA_10'] = df['Close'].rolling(window=10).mean()
        df['SMA_50'] = df['Close'].rolling(window=50).mean()
        df['SMA_200'] = df['Close'].rolling(window=200).mean()

        # Exponential Moving Averages
        df['EMA_10'] = df['Close'].ewm(span=10, adjust=False).mean()
        df['EMA_50'] = df['Close'].ewm(span=50, adjust=False).mean()
        df['EMA_200'] = df['Close'].ewm(span=200, adjust=False).mean()

        # Plotting
        fig, ax = plt.subplots(figsize=(14,6))
        ax.plot(df['Close'], label='Close', alpha=0.5)
        ax.plot(df['SMA_10'], label='SMA 10', linestyle='--')
        ax.plot(df['SMA_50'], label='SMA 50', linestyle='--')
        ax.plot(df['SMA_200'], label='SMA 200', linestyle='--')
        ax.set_title("Moving Averages - Alibaba Stock")
        ax.set_xlabel("Date")
        ax.set_ylabel("Price")
        ax.legend()
        ax.grid(True)
        plt.tight_layout()
        st.pyplot(fig)
    
    elif analysis_type == "Returns Analysis":
        st.subheader("💰 Returns Analysis")
        
        # Daily Returns Calculation
        df['Daily Return'] = df['Close'].pct_change()

        col1, col2 = st.columns(2)
        
        with col1:
            # Plotting daily returns
            fig, ax = plt.subplots(figsize=(12,5))
            df['Daily Return'].plot(ax=ax, label='Daily Return', color='purple')
            ax.set_title("Daily Returns of Alibaba Stock")
            ax.set_xlabel("Date")
            ax.set_ylabel("Return")
            ax.grid(True)
            plt.tight_layout()
            st.pyplot(fig)
        
        with col2:
            # Cumulative Returns
            df['Cumulative Return'] = (1 + df['Daily Return']).cumprod()

            # Plotting cumulative returns
            fig, ax = plt.subplots(figsize=(12,5))
            df['Cumulative Return'].plot(ax=ax, color='green')
            ax.set_title("Cumulative Return of Alibaba Stock")
            ax.set_xlabel("Date")
            ax.set_ylabel("Cumulative Return")
            ax.grid(True)
            plt.tight_layout()
            st.pyplot(fig)
    
    elif analysis_type == "Volatility Analysis":
        st.subheader("📉 Volatility Analysis")
        
        # Ensure proper data preparation
        df['Date'] = pd.to_datetime(df['Date'])
        df = df.sort_values('Date')
        df['Daily Return'] = df['Close'].pct_change()

        col1, col2, col3 = st.columns(3)
        
        with col1:
            # Rolling Volatility (20-day standard deviation of daily returns)
            df['Rolling Volatility (20d)'] = df['Daily Return'].rolling(window=20).std()

            # Plot
            fig, ax = plt.subplots(figsize=(12,6))
            ax.plot(df['Date'], df['Rolling Volatility (20d)'], label='20-Day Rolling Volatility', color='orange')
            ax.set_title('20-Day Rolling Volatility')
            ax.set_xlabel('Date')
            ax.set_ylabel('Volatility')
            ax.legend()
            ax.grid(True)
            st.pyplot(fig)
        
        with col2:
            # Price Range Analysis (High - Low)
            df['Price Range'] = df['High'] - df['Low']

            # Plot
            fig, ax = plt.subplots(figsize=(12,6))
            ax.plot(df['Date'], df['Price Range'], label='Daily Price Range (High - Low)', color='green')
            ax.set_title('Daily Price Range (Intraday Volatility)')
            ax.set_xlabel('Date')
            ax.set_ylabel('Price Range')
            ax.legend()
            ax.grid(True)
            st.pyplot(fig)
        
        with col3:
            # Drawdown Analysis (Peak-to-Trough Decline)
            df['Running Max'] = df['Close'].cummax()
            df['Drawdown'] = (df['Close'] - df['Running Max']) / df['Running Max']

            # Plot
            fig, ax = plt.subplots(figsize=(12,6))
            ax.plot(df['Date'], df['Drawdown'], label='Drawdown', color='red')
            ax.set_title('Drawdown Over Time')
            ax.set_xlabel('Date')
            ax.set_ylabel('Drawdown (%)')
            ax.legend()
            ax.grid(True)
            st.pyplot(fig)
    
    elif analysis_type == "Statistical Analysis":
        st.subheader("📊 Statistical Analysis")
        
        # Set Date as index for correlation analysis
        df_temp = df.copy()
        df_temp['Date'] = pd.to_datetime(df_temp['Date'])
        df_temp.set_index('Date', inplace=True)

        col1, col2 = st.columns(2)
        
        with col1:
            # Correlation Matrix
            corr_matrix = df_temp.select_dtypes(include=np.number).corr()
            fig, ax = plt.subplots(figsize=(8, 6))
            sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', ax=ax)
            ax.set_title("Correlation Matrix of Alibaba Stock Features")
            st.pyplot(fig)
        
        with col2:
            # Descriptive Statistics
            desc_stats = df_temp.select_dtypes(include=np.number).describe().T
            desc_stats['median'] = df_temp.select_dtypes(include=np.number).median()
            st.write("🔢 Descriptive Statistics:")
            st.dataframe(desc_stats[['mean', 'median', 'min', 'max', 'std']])

        # Outlier Detection
        st.subheader("🚨 Outlier Detection")
        
        col3, col4 = st.columns(2)
        
        with col3:
            # Using Z-Score Method
            numeric_cols = df_temp.select_dtypes(include=np.number)
            z_scores = np.abs(stats.zscore(numeric_cols.dropna()))
            outliers_z = (z_scores > 3)
            outlier_rows_z = df_temp[outliers_z.any(axis=1)]
            st.write(f"📌 Number of outlier rows (Z-Score): {outlier_rows_z.shape[0]}")
            if not outlier_rows_z.empty:
                st.dataframe(outlier_rows_z.head())
        
        with col4:
            # Using IQR Method
            Q1 = numeric_cols.quantile(0.25)
            Q3 = numeric_cols.quantile(0.75)
            IQR = Q3 - Q1
            outlier_condition = ((numeric_cols < (Q1 - 1.5 * IQR)) | (numeric_cols > (Q3 + 1.5 * IQR)))
            outlier_rows_iqr = df_temp[outlier_condition.any(axis=1)]
            st.write(f"📌 Number of outlier rows (IQR): {outlier_rows_iqr.shape[0]}")
            if not outlier_rows_iqr.empty:
                st.dataframe(outlier_rows_iqr.head())
    
    elif analysis_type == "Time Series Analysis":
        st.subheader("📆 Time Series Analysis")
        
        # Prepare data
        df['Date'] = pd.to_datetime(df['Date'])
        df_indexed = df.set_index('Date')

        col1, col2 = st.columns(2)
        
        with col1:
            # Weekly Resampling
            weekly_data = df_indexed['Close'].resample('W').mean()
            fig, ax = plt.subplots(figsize=(12, 6))
            ax.plot(weekly_data, label='Weekly Avg Close')
            ax.set_title("Weekly Average Close Price")
            ax.set_xlabel("Date")
            ax.set_ylabel("Close Price")
            ax.legend()
            ax.grid(True)
            st.pyplot(fig)
        
        with col2:
            # Monthly Resampling
            monthly_data = df_indexed['Close'].resample('M').mean()
            fig, ax = plt.subplots(figsize=(12, 6))
            ax.plot(monthly_data, color='green', label='Monthly Avg Close')
            ax.set_title("Monthly Average Close Price")
            ax.set_xlabel("Date")
            ax.set_ylabel("Close Price")
            ax.legend()
            ax.grid(True)
            st.pyplot(fig)

        # Seasonality Analysis
        st.subheader("📊 Seasonality Analysis")
        
        df_indexed['Daily Return'] = df_indexed['Close'].pct_change()
        df_indexed['Month'] = df_indexed.index.month
        df_indexed['DayOfWeek'] = df_indexed.index.dayofweek

        col3, col4 = st.columns(2)
        
        with col3:
            # Monthly seasonality
            monthly_seasonality = df_indexed.groupby('Month')['Daily Return'].mean()
            fig, ax = plt.subplots(figsize=(10, 5))
            monthly_seasonality.plot(kind='bar', ax=ax, color='skyblue')
            ax.set_title("Average Daily Return by Month")
            ax.set_xlabel("Month")
            ax.set_ylabel("Average Return")
            ax.grid(True)
            st.pyplot(fig)
        
        with col4:
            # Day of the Week Seasonality
            weekday_seasonality = df_indexed.groupby('DayOfWeek')['Daily Return'].mean()
            days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.bar(days[:len(weekday_seasonality)], weekday_seasonality, color='orange')
            ax.set_title("Average Daily Return by Day of the Week")
            ax.set_xlabel("Day")
            ax.set_ylabel("Average Return")
            ax.grid(True)
            st.pyplot(fig)
    
    elif analysis_type == "Volume Analysis":
        st.subheader("📊 Volume Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Volume Trend Analysis
            fig, ax1 = plt.subplots(figsize=(14, 6))

            # Volume on primary axis
            ax1.bar(df['Date'], df['Volume'], color='lightblue', alpha=0.7, label='Volume')
            ax1.set_ylabel('Volume', color='blue')
            ax1.tick_params(axis='y', labelcolor='blue')

            # Create secondary axis for Adj Close price
            ax2 = ax1.twinx()
            ax2.plot(df['Date'], df['Adj Close'], color='red', label='Adj Close Price')
            ax2.set_ylabel('Adj Close Price', color='red')
            ax2.tick_params(axis='y', labelcolor='red')

            plt.title('Volume vs Adjusted Close Price Over Time')
            plt.xlabel('Date')
            plt.tight_layout()
            st.pyplot(fig)
        
        with col2:
            # Volume-Weighted Average Price (VWAP)
            df['Price_x_Volume'] = df['Adj Close'] * df['Volume']
            vwap = df['Price_x_Volume'].sum() / df['Volume'].sum()
            st.metric("VWAP (Volume Weighted Average Price)", f"${vwap:.2f}")

            # Rolling VWAP (10-day)
            df['VWAP_10D'] = df['Price_x_Volume'].rolling(window=10).sum() / df['Volume'].rolling(window=10).sum()

            # Plotting VWAP and Adj Close
            fig, ax = plt.subplots(figsize=(14,6))
            ax.plot(df['Date'], df['Adj Close'], label='Adj Close', alpha=0.7)
            ax.plot(df['Date'], df['VWAP_10D'], label='10-Day VWAP', color='green')
            ax.set_title('Adj Close vs 10-Day VWAP')
            ax.set_xlabel('Date')
            ax.set_ylabel('Price')
            ax.legend()
            plt.tight_layout()
            st.pyplot(fig)
    
    elif analysis_type == "Forecasting":
        st.subheader("🔮 Stock Price Forecasting")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Linear Regression Forecasting")
            
            # Convert 'Date' to datetime and sort
            df['Date'] = pd.to_datetime(df['Date'])
            df = df.sort_values('Date')

            # Use 'Adj Close' as target
            df['Date_ordinal'] = df['Date'].map(pd.Timestamp.toordinal)

            X = df[['Date_ordinal']].dropna()
            y = df['Adj Close'].dropna()

            # Ensure X and y have the same length
            min_len = min(len(X), len(y))
            X = X.iloc[:min_len]
            y = y.iloc[:min_len]

            # Train-test split
            X_train, X_test, y_train, y_test = train_test_split(X, y, shuffle=False, test_size=0.2)

            # Fit Linear Regression
            model = LinearRegression()
            model.fit(X_train, y_train)

            # Predict
            y_pred = model.predict(X_test)

            # Evaluate
            mse = mean_squared_error(y_test, y_pred)
            st.metric("Mean Squared Error", f"{mse:.2f}")

            # Plot
            fig, ax = plt.subplots(figsize=(12, 6))
            ax.plot(df['Date'].iloc[:min_len], y, label='Actual Prices', alpha=0.7)
            
            # Create dates for predictions
            test_dates = df['Date'].iloc[X_test.index]
            ax.plot(test_dates, y_pred, color='red', label='Forecast', linewidth=2)
            ax.set_xlabel('Date')
            ax.set_ylabel('Adj Close Price')
            ax.set_title('Linear Regression Forecast')
            ax.legend()
            plt.tight_layout()
            st.pyplot(fig)
        
        with col2:
            st.subheader("ARIMA Forecasting")
            
            try:
                # Use only 'Adj Close' and set date as index
                ts = df.set_index('Date')['Adj Close'].dropna()

                # Fit ARIMA model (start simple with ARIMA(5,1,0))
                model = ARIMA(ts, order=(5, 1, 0))
                model_fit = model.fit()

                # Forecast next 30 days
                forecast = model_fit.forecast(steps=30)
                
                # Create forecast dates
                last_date = ts.index[-1]
                forecast_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=30, freq='D')
                forecast_series = pd.Series(forecast, index=forecast_dates)

                # Plot
                fig, ax = plt.subplots(figsize=(12, 6))
                ts.plot(ax=ax, label='History', alpha=0.7)
                forecast_series.plot(ax=ax, label='Forecast', color='red', linewidth=2)
                ax.set_title('ARIMA Forecast')
                ax.legend()
                plt.tight_layout()
                st.pyplot(fig)
                
                # Display forecast statistics
                st.write("📈 30-Day Forecast Summary:")
                st.write(f"Average Forecast Price: ${forecast.mean():.2f}")
                st.write(f"Min Forecast Price: ${forecast.min():.2f}")
                st.write(f"Max Forecast Price: ${forecast.max():.2f}")
                
            except Exception as e:
                st.error(f"ARIMA model failed to fit: {str(e)}")
                st.write("This might be due to insufficient data or data characteristics. Try with a larger dataset.")

else:
    st.info("👆 Please upload a CSV file to begin the analysis")
    st.markdown("""
    ### Expected CSV Format:
    Your CSV file should contain the following columns:
    - **Date**: Date column
    - **Open**: Opening price
    - **High**: Highest price
    - **Low**: Lowest price  
    - **Close**: Closing price
    - **Adj Close**: Adjusted closing price
    - **Volume**: Trading volume
    """)