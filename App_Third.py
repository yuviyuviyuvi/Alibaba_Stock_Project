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

# Configure Streamlit page
st.set_page_config(
    page_title="Alibaba Stock Analysis Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #FF6B35;
        text-align: center;
        margin-bottom: 2rem;
    }
    .section-header {
        font-size: 1.5rem;
        color: #2E86AB;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    """Load and preprocess the data"""
    # For demo purposes, create sample data
    # In real use, replace this with: df = pd.read_csv("your_file_path.csv")
    np.random.seed(42)
    dates = pd.date_range(start='2020-01-01', end='2024-01-01', freq='D')
    n = len(dates)
    
    # Generate realistic stock data
    price_trend = np.linspace(80, 120, n) + np.random.normal(0, 5, n)
    daily_volatility = np.random.normal(0, 2, n)
    
    df = pd.DataFrame({
        'Date': dates,
        'Open': price_trend + np.random.normal(0, 1, n),
        'High': price_trend + abs(np.random.normal(2, 1, n)),
        'Low': price_trend - abs(np.random.normal(2, 1, n)),
        'Close': price_trend + daily_volatility,
        'Adj Close': price_trend + daily_volatility * 0.95,
        'Volume': np.random.uniform(10000000, 50000000, n)
    })
    
    # Ensure High >= Low and other realistic constraints
    df['High'] = np.maximum(df['High'], df[['Open', 'Close']].max(axis=1))
    df['Low'] = np.minimum(df['Low'], df[['Open', 'Close']].min(axis=1))
    
    return df

def calculate_technical_indicators(df):
    """Calculate technical indicators"""
    # Moving Averages
    df['SMA_10'] = df['Close'].rolling(window=10).mean()
    df['SMA_50'] = df['Close'].rolling(window=50).mean()
    df['SMA_200'] = df['Close'].rolling(window=200).mean()
    
    df['EMA_10'] = df['Close'].ewm(span=10, adjust=False).mean()
    df['EMA_50'] = df['Close'].ewm(span=50, adjust=False).mean()
    df['EMA_200'] = df['Close'].ewm(span=200, adjust=False).mean()
    
    # Returns
    df['Daily Return'] = df['Close'].pct_change()
    df['Cumulative Return'] = (1 + df['Daily Return']).cumprod()
    
    # Volatility
    df['Rolling Volatility (20d)'] = df['Daily Return'].rolling(window=20).std()
    df['Price Range'] = df['High'] - df['Low']
    
    # Drawdown
    df['Running Max'] = df['Close'].cummax()
    df['Drawdown'] = (df['Close'] - df['Running Max']) / df['Running Max']
    
    # VWAP
    df['Price_x_Volume'] = df['Adj Close'] * df['Volume']
    df['VWAP_10D'] = df['Price_x_Volume'].rolling(window=10).sum() / df['Volume'].rolling(window=10).sum()
    
    return df

def main():
    st.markdown('<h1 class="main-header">📈 Alibaba Stock Analysis Dashboard</h1>', unsafe_allow_html=True)
    
    # Load data
    df = load_data()
    df = calculate_technical_indicators(df)
    
    # Sidebar for navigation
    st.sidebar.title("Navigation")
    analysis_type = st.sidebar.selectbox(
        "Select Analysis Type",
        ["Overview", "Price Analysis", "Technical Indicators", "Risk Analysis", 
         "Volume Analysis", "Statistical Analysis", "Forecasting", "Seasonality"]
    )
    
    # Date range selector
    st.sidebar.subheader("Date Range")
    start_date = st.sidebar.date_input("Start Date", df['Date'].min())
    end_date = st.sidebar.date_input("End Date", df['Date'].max())
    
    # Filter data based on date range
    mask = (df['Date'] >= pd.Timestamp(start_date)) & (df['Date'] <= pd.Timestamp(end_date))
    filtered_df = df.loc[mask].copy()
    
    if analysis_type == "Overview":
        show_overview(filtered_df)
    elif analysis_type == "Price Analysis":
        show_price_analysis(filtered_df)
    elif analysis_type == "Technical Indicators":
        show_technical_indicators(filtered_df)
    elif analysis_type == "Risk Analysis":
        show_risk_analysis(filtered_df)
    elif analysis_type == "Volume Analysis":
        show_volume_analysis(filtered_df)
    elif analysis_type == "Statistical Analysis":
        show_statistical_analysis(filtered_df)
    elif analysis_type == "Forecasting":
        show_forecasting(filtered_df)
    elif analysis_type == "Seasonality":
        show_seasonality_analysis(filtered_df)

def show_overview(df):
    st.markdown('<h2 class="section-header">📊 Overview</h2>', unsafe_allow_html=True)
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        current_price = df['Close'].iloc[-1]
        st.metric("Current Price", f"${current_price:.2f}")
    
    with col2:
        price_change = df['Close'].iloc[-1] - df['Close'].iloc[-2]
        st.metric("Daily Change", f"${price_change:.2f}", f"{price_change:.2f}")
    
    with col3:
        total_return = ((df['Close'].iloc[-1] / df['Close'].iloc[0]) - 1) * 100
        st.metric("Total Return", f"{total_return:.2f}%")
    
    with col4:
        avg_volume = df['Volume'].mean()
        st.metric("Avg Volume", f"{avg_volume:,.0f}")
    
    # Display data table
    st.subheader("Recent Data")
    st.dataframe(df[['Date', 'Open', 'High', 'Low', 'Close', 'Volume']].tail(10))

def show_price_analysis(df):
    st.markdown('<h2 class="section-header">💹 Price Analysis</h2>', unsafe_allow_html=True)
    
    # Price trend chart
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(df['Date'], df['Close'], label='Close Price', color='blue')
    ax.plot(df['Date'], df['Adj Close'], label='Adjusted Close Price', color='orange', linestyle='--')
    ax.set_title("Alibaba Stock Price Trend")
    ax.set_xlabel("Date")
    ax.set_ylabel("Price")
    ax.legend()
    ax.grid(True)
    plt.xticks(rotation=45)
    plt.tight_layout()
    st.pyplot(fig)
    
    # Daily Returns
    st.subheader("Daily Returns")
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(df['Date'], df['Daily Return'], label='Daily Return', color='purple')
    ax.set_title("Daily Returns of Alibaba Stock")
    ax.set_xlabel("Date")
    ax.set_ylabel("Return")
    ax.grid(True)
    plt.xticks(rotation=45)
    plt.tight_layout()
    st.pyplot(fig)
    
    # Cumulative Returns
    st.subheader("Cumulative Returns")
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(df['Date'], df['Cumulative Return'], color='green')
    ax.set_title("Cumulative Return of Alibaba Stock")
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative Return")
    ax.grid(True)
    plt.xticks(rotation=45)
    plt.tight_layout()
    st.pyplot(fig)

def show_technical_indicators(df):
    st.markdown('<h2 class="section-header">🔧 Technical Indicators</h2>', unsafe_allow_html=True)
    
    # Moving Averages
    indicator_type = st.selectbox("Select Indicator Type", ["Simple Moving Average", "Exponential Moving Average"])
    
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(df['Date'], df['Close'], label='Close', alpha=0.7)
    
    if indicator_type == "Simple Moving Average":
        ax.plot(df['Date'], df['SMA_10'], label='SMA 10', linestyle='--')
        ax.plot(df['Date'], df['SMA_50'], label='SMA 50', linestyle='--')
        ax.plot(df['Date'], df['SMA_200'], label='SMA 200', linestyle='--')
        ax.set_title("Simple Moving Averages - Alibaba Stock")
    else:
        ax.plot(df['Date'], df['EMA_10'], label='EMA 10', linestyle='--')
        ax.plot(df['Date'], df['EMA_50'], label='EMA 50', linestyle='--')
        ax.plot(df['Date'], df['EMA_200'], label='EMA 200', linestyle='--')
        ax.set_title("Exponential Moving Averages - Alibaba Stock")
    
    ax.set_xlabel("Date")
    ax.set_ylabel("Price")
    ax.legend()
    ax.grid(True)
    plt.xticks(rotation=45)
    plt.tight_layout()
    st.pyplot(fig)

def show_risk_analysis(df):
    st.markdown('<h2 class="section-header">⚠️ Risk Analysis</h2>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Rolling Volatility (20-day)")
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(df['Date'], df['Rolling Volatility (20d)'], label='20-Day Rolling Volatility', color='orange')
        ax.set_title('20-Day Rolling Volatility')
        ax.set_xlabel('Date')
        ax.set_ylabel('Volatility')
        ax.legend()
        ax.grid(True)
        plt.xticks(rotation=45)
        plt.tight_layout()
        st.pyplot(fig)
    
    with col2:
        st.subheader("Daily Price Range")
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(df['Date'], df['Price Range'], label='Daily Price Range (High - Low)', color='green')
        ax.set_title('Daily Price Range (Intraday Volatility)')
        ax.set_xlabel('Date')
        ax.set_ylabel('Price Range')
        ax.legend()
        ax.grid(True)
        plt.xticks(rotation=45)
        plt.tight_layout()
        st.pyplot(fig)
    
    # Drawdown Analysis
    st.subheader("Drawdown Analysis")
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(df['Date'], df['Drawdown'], label='Drawdown', color='red')
    ax.set_title('Drawdown Over Time')
    ax.set_xlabel('Date')
    ax.set_ylabel('Drawdown (%)')
    ax.legend()
    ax.grid(True)
    plt.xticks(rotation=45)
    plt.tight_layout()
    st.pyplot(fig)

def show_volume_analysis(df):
    st.markdown('<h2 class="section-header">📊 Volume Analysis</h2>', unsafe_allow_html=True)
    
    # Volume vs Price
    fig, ax1 = plt.subplots(figsize=(14, 6))
    
    ax1.bar(df['Date'], df['Volume'], color='lightblue', alpha=0.6, label='Volume')
    ax1.set_ylabel('Volume', color='blue')
    ax1.tick_params(axis='y', labelcolor='blue')
    
    ax2 = ax1.twinx()
    ax2.plot(df['Date'], df['Adj Close'], color='red', label='Adj Close Price')
    ax2.set_ylabel('Adj Close Price', color='red')
    ax2.tick_params(axis='y', labelcolor='red')
    
    plt.title('Volume vs Adjusted Close Price Over Time')
    plt.xlabel('Date')
    plt.xticks(rotation=45)
    plt.tight_layout()
    st.pyplot(fig)
    
    # VWAP Analysis
    st.subheader("Volume Weighted Average Price (VWAP)")
    vwap = (df['Price_x_Volume'].sum() / df['Volume'].sum())
    st.metric("Overall VWAP", f"${vwap:.2f}")
    
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(df['Date'], df['Adj Close'], label='Adj Close', alpha=0.7)
    ax.plot(df['Date'], df['VWAP_10D'], label='10-Day VWAP', color='green')
    ax.set_title('Adj Close vs 10-Day VWAP')
    ax.set_xlabel('Date')
    ax.set_ylabel('Price')
    ax.legend()
    ax.grid(True)
    plt.xticks(rotation=45)
    plt.tight_layout()
    st.pyplot(fig)

def show_statistical_analysis(df):
    st.markdown('<h2 class="section-header">📈 Statistical Analysis</h2>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Descriptive Statistics")
        numeric_cols = ['Open', 'High', 'Low', 'Close', 'Volume', 'Daily Return']
        desc_stats = df[numeric_cols].describe()
        st.dataframe(desc_stats)
    
    with col2:
        st.subheader("Correlation Matrix")
        numeric_df = df[numeric_cols].dropna()
        corr_matrix = numeric_df.corr()
        
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', ax=ax)
        ax.set_title("Correlation Matrix of Alibaba Stock Features")
        st.pyplot(fig)
    
    # Outlier Detection
    st.subheader("Outlier Detection")
    z_scores = np.abs(stats.zscore(df[numeric_cols].dropna()))
    outliers_z = (z_scores > 3).any(axis=1)
    num_outliers = outliers_z.sum()
    st.write(f"Number of outlier rows (Z-Score > 3): {num_outliers}")

def show_forecasting(df):
    st.markdown('<h2 class="section-header">🔮 Forecasting</h2>', unsafe_allow_html=True)
    
    forecast_method = st.selectbox("Select Forecasting Method", ["Linear Regression", "ARIMA"])
    
    if forecast_method == "Linear Regression":
        st.subheader("Linear Regression Forecast")
        
        # Prepare data
        df_clean = df.dropna().copy()
        df_clean['Date_ordinal'] = df_clean['Date'].map(pd.Timestamp.toordinal)
        
        X = df_clean[['Date_ordinal']]
        y = df_clean['Adj Close']
        
        # Train-test split
        split_point = int(len(df_clean) * 0.8)
        X_train, X_test = X[:split_point], X[split_point:]
        y_train, y_test = y[:split_point], y[split_point:]
        
        # Fit model
        model = LinearRegression()
        model.fit(X_train, y_train)
        
        # Predict
        y_pred = model.predict(X_test)
        
        # Calculate MSE
        mse = mean_squared_error(y_test, y_pred)
        st.metric("Mean Squared Error", f"{mse:.2f}")
        
        # Plot
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(df_clean['Date'], df_clean['Adj Close'], label='Actual Prices', alpha=0.7)
        test_dates = df_clean['Date'].iloc[split_point:]
        ax.plot(test_dates, y_pred, color='red', label='Forecast', linewidth=2)
        ax.set_xlabel('Date')
        ax.set_ylabel('Adj Close Price')
        ax.set_title('Linear Regression Forecast')
        ax.legend()
        ax.grid(True)
        plt.xticks(rotation=45)
        plt.tight_layout()
        st.pyplot(fig)
    
    else:  # ARIMA
        st.subheader("ARIMA Forecast")
        
        try:
            # Prepare time series
            ts = df.set_index('Date')['Adj Close'].dropna()
            
            # Fit ARIMA model
            model = ARIMA(ts, order=(5, 1, 0))
            model_fit = model.fit()
            
            # Forecast
            forecast_steps = st.slider("Forecast Days", 10, 60, 30)
            forecast = model_fit.forecast(steps=forecast_steps)
            
            # Create future dates
            last_date = ts.index[-1]
            future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=forecast_steps, freq='D')
            
            # Plot
            fig, ax = plt.subplots(figsize=(12, 6))
            ax.plot(ts.index, ts.values, label='Historical', alpha=0.7)
            ax.plot(future_dates, forecast, label='Forecast', color='red', linewidth=2)
            ax.set_title('ARIMA Forecast')
            ax.set_xlabel('Date')
            ax.set_ylabel('Price')
            ax.legend()
            ax.grid(True)
            plt.xticks(rotation=45)
            plt.tight_layout()
            st.pyplot(fig)
            
        except Exception as e:
            st.error(f"Error in ARIMA modeling: {str(e)}")
            st.info("ARIMA modeling requires sufficient data points and may fail with certain data patterns.")

def show_seasonality_analysis(df):
    st.markdown('<h2 class="section-header">🗓️ Seasonality Analysis</h2>', unsafe_allow_html=True)
    
    # Prepare data
    df_seasonal = df.copy()
    df_seasonal['Month'] = df_seasonal['Date'].dt.month
    df_seasonal['DayOfWeek'] = df_seasonal['Date'].dt.dayofweek
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Monthly Seasonality")
        monthly_returns = df_seasonal.groupby('Month')['Daily Return'].mean()
        
        fig, ax = plt.subplots(figsize=(10, 5))
        monthly_returns.plot(kind='bar', ax=ax, color='skyblue')
        ax.set_title("Average Daily Return by Month")
        ax.set_xlabel("Month")
        ax.set_ylabel("Average Return")
        ax.grid(True)
        plt.xticks(rotation=45)
        plt.tight_layout()
        st.pyplot(fig)
    
    with col2:
        st.subheader("Day of Week Seasonality")
        weekday_returns = df_seasonal.groupby('DayOfWeek')['Daily Return'].mean()
        
        days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(range(len(weekday_returns)), weekday_returns, color='orange')
        ax.set_xticks(range(len(weekday_returns)))
        ax.set_xticklabels([days[i] for i in weekday_returns.index])
        ax.set_title("Average Daily Return by Day of the Week")
        ax.set_xlabel("Day")
        ax.set_ylabel("Average Return")
        ax.grid(True)
        plt.tight_layout()
        st.pyplot(fig)
    
    # Weekly and Monthly resampling
    st.subheader("Resampled Data")
    
    resample_type = st.selectbox("Select Resampling", ["Weekly", "Monthly"])
    
    if resample_type == "Weekly":
        resampled_data = df.set_index('Date')['Close'].resample('W').mean()
        title = "Weekly Average Close Price"
    else:
        resampled_data = df.set_index('Date')['Close'].resample('M').mean()
        title = "Monthly Average Close Price"
    
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(resampled_data.index, resampled_data.values, label=f'{resample_type} Avg Close')
    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel("Close Price")
    ax.legend()
    ax.grid(True)
    plt.xticks(rotation=45)
    plt.tight_layout()
    st.pyplot(fig)

if __name__ == "__main__":
    main()