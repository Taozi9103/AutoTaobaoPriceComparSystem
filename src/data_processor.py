import pandas as pd
import numpy as np
from scipy import stats
from sklearn.preprocessing import StandardScaler


class DataProcessor:
    def __init__(self):
        self.scaler = StandardScaler()
    
    def calculate_returns(self, price_data, periods=[1, 5, 20, 60, 252]):
        returns = pd.DataFrame(index=price_data.index)
        for period in periods:
            returns[f'return_{period}d'] = price_data.pct_change(period)
        return returns
    
    def calculate_volatility(self, price_data, window=20):
        returns = price_data.pct_change().dropna()
        volatility = returns.rolling(window=window).std() * np.sqrt(252)
        return volatility
    
    def calculate_sharpe_ratio(self, price_data, risk_free_rate=0.03, window=252):
        returns = price_data.pct_change().dropna()
        excess_returns = returns - risk_free_rate / 252
        rolling_sharpe = excess_returns.rolling(window=window).mean() / excess_returns.rolling(window=window).std() * np.sqrt(252)
        return rolling_sharpe
    
    def calculate_max_drawdown(self, price_data):
        cumulative = (1 + price_data.pct_change()).cumprod()
        running_max = cumulative.cummax()
        drawdown = (cumulative - running_max) / running_max
        max_drawdown = drawdown.min()
        return max_drawdown, drawdown
    
    def calculate_moving_averages(self, price_data, windows=[5, 20, 60]):
        ma_data = pd.DataFrame(index=price_data.index)
        ma_data['price'] = price_data
        for window in windows:
            ma_data[f'MA{window}'] = price_data.rolling(window=window).mean()
        return ma_data
    
    def calculate_rsi(self, price_data, window=14):
        delta = price_data.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    def calculate_momentum(self, price_data, periods=[20, 60]):
        momentum = pd.DataFrame(index=price_data.index)
        for period in periods:
            momentum[f'momentum_{period}d'] = price_data / price_data.shift(period) - 1
        return momentum
    
    def clean_data(self, df):
        df_clean = df.copy()
        df_clean = df_clean.replace([np.inf, -np.inf], np.nan)
        df_clean = df_clean.fillna(method='ffill').fillna(method='bfill')
        return df_clean
    
    def remove_outliers(self, df, method='iqr', threshold=1.5):
        df_clean = df.copy()
        if method == 'iqr':
            Q1 = df_clean.quantile(0.25)
            Q3 = df_clean.quantile(0.75)
            IQR = Q3 - Q1
            df_clean = df_clean[~((df_clean < (Q1 - threshold * IQR)) | 
                                  (df_clean > (Q3 + threshold * IQR))).any(axis=1)]
        elif method == 'zscore':
            z_scores = np.abs(stats.zscore(df_clean))
            df_clean = df_clean[(z_scores < threshold).all(axis=1)]
        return df_clean
    
    def normalize_data(self, df, method='standard'):
        df_normalized = df.copy()
        if method == 'standard':
            df_normalized = pd.DataFrame(
                self.scaler.fit_transform(df_normalized),
                columns=df_normalized.columns,
                index=df_normalized.index
            )
        elif method == 'minmax':
            df_normalized = (df_normalized - df_normalized.min()) / (df_normalized.max() - df_normalized.min())
        return df_normalized
    
    def align_dataframes(self, dfs, how='inner'):
        aligned_df = pd.concat(dfs, axis=1, join=how)
        return aligned_df
    
    def calculate_fund_metrics(self, fund_data):
        if fund_data.empty or 'value' not in fund_data.columns:
            return pd.Series()
        
        metrics = {}
        prices = fund_data['value']
        
        returns = prices.pct_change().dropna()
        metrics['annual_return'] = (1 + returns.mean()) ** 252 - 1
        metrics['annual_volatility'] = returns.std() * np.sqrt(252)
        metrics['sharpe_ratio'] = metrics['annual_return'] / metrics['annual_volatility'] if metrics['annual_volatility'] != 0 else 0
        
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.cummax()
        drawdown = (cumulative - running_max) / running_max
        metrics['max_drawdown'] = drawdown.min()
        
        if len(returns) >= 252:
            metrics['return_1y'] = prices.iloc[-1] / prices.iloc[-252] - 1
        if len(returns) >= 60:
            metrics['return_3m'] = prices.iloc[-1] / prices.iloc[-60] - 1
        if len(returns) >= 20:
            metrics['return_1m'] = prices.iloc[-1] / prices.iloc[-20] - 1
        
        metrics['current_price'] = prices.iloc[-1]
        metrics['data_points'] = len(prices)
        
        return pd.Series(metrics)
