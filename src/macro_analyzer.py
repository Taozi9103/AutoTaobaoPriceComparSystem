import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from statsmodels.tsa.arima.model import ARIMA
from scipy import stats
import warnings
warnings.filterwarnings('ignore')


class MacroAnalyzer:
    def __init__(self):
        self.regime = 'unknown'
    
    def analyze_market_regime(self, macro_data):
        if macro_data.empty or len(macro_data) < 60:
            return 'unknown'
        
        latest = macro_data.iloc[-1]
        month_ago = macro_data.iloc[-20] if len(macro_data) > 20 else macro_data.iloc[0]
        
        sp500_trend = (latest.get('SP500', 0) - month_ago.get('SP500', 0)) / month_ago.get('SP500', 1) if month_ago.get('SP500', 0) != 0 else 0
        vix_level = latest.get('VIX', 20)
        rate_level = latest.get('10Y_Treasury', 3)
        
        if sp500_trend > 0.05 and vix_level < 25:
            regime = 'bullish'
        elif sp500_trend < -0.05 or vix_level > 30:
            regime = 'bearish'
        elif rate_level > 4:
            regime = 'inflationary'
        else:
            regime = 'neutral'
        
        self.regime = regime
        return regime
    
    def calculate_macro_momentum(self, macro_data, window=20):
        momentum = {}
        for col in macro_data.columns:
            if len(macro_data) > window:
                momentum[f'{col}_momentum'] = macro_data[col].iloc[-1] / macro_data[col].iloc[-window] - 1
        return pd.Series(momentum)
    
    def calculate_correlations(self, macro_data, fund_returns):
        if macro_data.empty or fund_returns.empty:
            return pd.DataFrame()
        
        macro_returns = macro_data.pct_change().dropna()
        aligned = pd.concat([macro_returns, fund_returns], axis=1, join='inner')
        
        if len(aligned) < 30:
            return pd.DataFrame()
        
        correlations = aligned.corr()
        return correlations
    
    def factor_analysis(self, macro_data, fund_prices):
        if macro_data.empty or fund_prices.empty:
            return None
        
        macro_returns = macro_data.pct_change().dropna()
        fund_returns = fund_prices.pct_change().dropna()
        
        aligned = pd.concat([macro_returns, fund_returns], axis=1, join='inner').dropna()
        
        if len(aligned) < 60:
            return None
        
        X = aligned[macro_data.columns]
        y = aligned[fund_prices.name if hasattr(fund_prices, 'name') else 'fund']
        
        model = LinearRegression()
        model.fit(X, y)
        
        factor_exposures = pd.Series(model.coef_, index=X.columns)
        r_squared = model.score(X, y)
        
        return {
            'exposures': factor_exposures,
            'r_squared': r_squared,
            'intercept': model.intercept_
        }
    
    def regime_based_allocation(self, regime=None):
        if regime is None:
            regime = self.regime
        
        allocations = {
            'bullish': {'equity': 0.7, 'bond': 0.2, 'gold': 0.1, 'cash': 0.0},
            'bearish': {'equity': 0.3, 'bond': 0.4, 'gold': 0.2, 'cash': 0.1},
            'inflationary': {'equity': 0.4, 'bond': 0.2, 'gold': 0.3, 'cash': 0.1},
            'neutral': {'equity': 0.5, 'bond': 0.3, 'gold': 0.1, 'cash': 0.1},
            'unknown': {'equity': 0.5, 'bond': 0.3, 'gold': 0.1, 'cash': 0.1}
        }
        
        return allocations.get(regime, allocations['unknown'])
    
    def get_regime_fund_preferences(self, regime=None):
        if regime is None:
            regime = self.regime
        
        preferences = {
            'bullish': {
                'preferred_types': ['股票型', '混合型', '指数型'],
                'avoid_types': ['债券型', '货币型'],
                'risk_tolerance': 'high',
                'preferred_sectors': ['科技', '消费', '周期']
            },
            'bearish': {
                'preferred_types': ['债券型', '混合型', '货币型'],
                'avoid_types': ['股票型'],
                'risk_tolerance': 'low',
                'preferred_sectors': ['防御', '公用事业', '消费必需']
            },
            'inflationary': {
                'preferred_types': ['混合型', '商品类', '指数型'],
                'avoid_types': ['债券型'],
                'risk_tolerance': 'medium',
                'preferred_sectors': ['资源', '能源', '抗通胀']
            },
            'neutral': {
                'preferred_types': ['混合型', '股票型', '债券型'],
                'avoid_types': [],
                'risk_tolerance': 'medium',
                'preferred_sectors': ['均衡配置']
            },
            'unknown': {
                'preferred_types': ['混合型'],
                'avoid_types': [],
                'risk_tolerance': 'medium',
                'preferred_sectors': ['均衡配置']
            }
        }
        
        return preferences.get(regime, preferences['unknown'])
    
    def economic_indicator_analysis(self, macro_data):
        if macro_data.empty:
            return {}
        
        analysis = {}
        latest = macro_data.iloc[-1]
        
        if 'VIX' in macro_data.columns:
            vix = latest['VIX']
            if vix < 20:
                analysis['vix_signal'] = 'low_fear'
            elif vix > 30:
                analysis['vix_signal'] = 'high_fear'
            else:
                analysis['vix_signal'] = 'neutral'
        
        if '10Y_Treasury' in macro_data.columns:
            rate = latest['10Y_Treasury']
            if rate > 4:
                analysis['rate_signal'] = 'high_rates'
            elif rate < 2:
                analysis['rate_signal'] = 'low_rates'
            else:
                analysis['rate_signal'] = 'moderate_rates'
        
        if 'SP500' in macro_data.columns and len(macro_data) > 60:
            ma_60 = macro_data['SP500'].rolling(60).mean().iloc[-1]
            current = latest['SP500']
            if current > ma_60:
                analysis['trend_signal'] = 'uptrend'
            else:
                analysis['trend_signal'] = 'downtrend'
        
        return analysis
    
    def forecast_macro_trend(self, macro_data, periods=30):
        if macro_data.empty or len(macro_data) < 100:
            return None
        
        forecasts = {}
        for col in macro_data.columns:
            try:
                series = macro_data[col].dropna()
                if len(series) > 60:
                    model = ARIMA(series, order=(1, 1, 1))
                    model_fit = model.fit()
                    forecast = model_fit.forecast(steps=periods)
                    forecasts[col] = forecast
            except:
                continue
        
        return pd.DataFrame(forecasts)
