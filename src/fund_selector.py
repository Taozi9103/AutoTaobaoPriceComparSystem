import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from .data_processor import DataProcessor


class FundSelector:
    def __init__(self):
        self.processor = DataProcessor()
        self.scaler = MinMaxScaler()
    
    def score_fund(self, fund_metrics, regime_preferences=None):
        if fund_metrics.empty:
            return 0
        
        score = 0
        weights = {
            'sharpe_ratio': 0.25,
            'annual_return': 0.25,
            'max_drawdown': 0.2,
            'return_3m': 0.15,
            'return_1m': 0.15
        }
        
        if 'sharpe_ratio' in fund_metrics:
            score += fund_metrics['sharpe_ratio'] * weights['sharpe_ratio']
        if 'annual_return' in fund_metrics:
            score += max(0, fund_metrics['annual_return']) * weights['annual_return']
        if 'max_drawdown' in fund_metrics:
            score += max(0, -fund_metrics['max_drawdown']) * weights['max_drawdown']
        if 'return_3m' in fund_metrics:
            score += max(0, fund_metrics['return_3m']) * weights['return_3m']
        if 'return_1m' in fund_metrics:
            score += max(0, fund_metrics['return_1m']) * weights['return_1m']
        
        return score
    
    def rank_funds(self, funds_data):
        if not funds_data:
            return pd.DataFrame()
        
        fund_scores = []
        for fund_code, fund_data, fund_name in funds_data:
            metrics = self.processor.calculate_fund_metrics(fund_data)
            if not metrics.empty:
                score = self.score_fund(metrics)
                fund_scores.append({
                    'fund_code': fund_code,
                    'fund_name': fund_name,
                    'score': score,
                    **metrics.to_dict()
                })
        
        df = pd.DataFrame(fund_scores)
        if not df.empty:
            df = df.sort_values('score', ascending=False).reset_index(drop=True)
            df['rank'] = df.index + 1
        
        return df
    
    def macro_regime_adjustment(self, fund_rankings, regime_preferences):
        if fund_rankings.empty or not regime_preferences:
            return fund_rankings
        
        adjusted = fund_rankings.copy()
        risk_tolerance = regime_preferences.get('risk_tolerance', 'medium')
        
        if risk_tolerance == 'high':
            adjusted['adjusted_score'] = adjusted['score'] * 1.2 + adjusted['annual_return'] * 0.5
        elif risk_tolerance == 'low':
            adjusted['adjusted_score'] = adjusted['score'] * 0.8 - adjusted['annual_volatility'] * 0.3
        else:
            adjusted['adjusted_score'] = adjusted['score']
        
        adjusted = adjusted.sort_values('adjusted_score', ascending=False).reset_index(drop=True)
        adjusted['adjusted_rank'] = adjusted.index + 1
        return adjusted
    
    def select_top_funds(self, fund_rankings, top_n=5, regime_preferences=None):
        if fund_rankings.empty:
            return pd.DataFrame()
        
        if regime_preferences:
            adjusted = self.macro_regime_adjustment(fund_rankings, regime_preferences)
            return adjusted.head(top_n)
        else:
            return fund_rankings.head(top_n)
    
    def build_portfolio(self, selected_funds, allocation_strategy=None):
        if selected_funds.empty:
            return {}
        
        n = len(selected_funds)
        allocation_strategy = allocation_strategy or 'equal_weight'
        
        portfolio = {}
        
        if allocation_strategy == 'equal_weight':
            weight = 1.0 / n
            for _, fund in selected_funds.iterrows():
                portfolio[fund['fund_code']] = {
                    'name': fund['fund_name'],
                    'weight': weight,
                    'score': fund.get('score', 0)
                }
        
        elif allocation_strategy == 'score_weighted':
            total_score = selected_funds['score'].sum()
            for _, fund in selected_funds.iterrows():
                weight = fund['score'] / total_score if total_score != 0 else 1.0 / n
                portfolio[fund['fund_code']] = {
                    'name': fund['fund_name'],
                    'weight': weight,
                    'score': fund['score']
                }
        
        return portfolio
    
    def calculate_portfolio_metrics(self, portfolio, funds_data_dict):
        if not portfolio or not funds_data_dict:
            return {}
        
        portfolio_returns = []
        for fund_code, info in portfolio.items():
            if fund_code in funds_data_dict:
                fund_data = funds_data_dict[fund_code]
                if not fund_data.empty and 'value' in fund_data.columns:
                    returns = fund_data['value'].pct_change().dropna()
                    weighted_returns = returns * info['weight']
                    portfolio_returns.append(weighted_returns)
        
        if portfolio_returns:
            combined_returns = pd.concat(portfolio_returns, axis=1).sum(axis=1)
            
            metrics = {
                'annual_return': (1 + combined_returns.mean()) ** 252 - 1,
                'annual_volatility': combined_returns.std() * np.sqrt(252),
                'max_drawdown': self._calculate_max_drawdown(combined_returns)
            }
            metrics['sharpe_ratio'] = metrics['annual_return'] / metrics['annual_volatility'] if metrics['annual_volatility'] != 0 else 0
            return metrics
        
        return {}
    
    def _calculate_max_drawdown(self, returns):
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.cummax()
        drawdown = (cumulative - running_max) / running_max
        return drawdown.min()
    
    def comprehensive_fund_filter(self, fund_metrics, min_data_points=60):
        if fund_metrics.empty:
            return False
        
        if fund_metrics.get('data_points', 0) < min_data_points:
            return False
        
        if 'annual_volatility' in fund_metrics:
            if fund_metrics['annual_volatility'] > 0.5:
                return False
        
        if 'max_drawdown' in fund_metrics:
            if fund_metrics['max_drawdown'] < -0.5:
                return False
        
        return True
    
    def multi_criteria_selection(self, funds_data, regime_preferences=None):
        if not funds_data:
            return pd.DataFrame()
        
        valid_funds = []
        for fund_code, fund_data, fund_name in funds_data:
            metrics = self.processor.calculate_fund_metrics(fund_data)
            if not metrics.empty and self.comprehensive_fund_filter(metrics):
                valid_funds.append((fund_code, fund_data, fund_name, metrics))
        
        if not valid_funds:
            return pd.DataFrame()
        
        criteria = {
            'return': {},
            'risk': {},
            'risk_adjusted': {}
        }
        
        for fund_code, _, fund_name, metrics in valid_funds:
            criteria['return'][fund_code] = metrics.get('annual_return', 0)
            criteria['risk'][fund_code] = -metrics.get('max_drawdown', 0)
            criteria['risk_adjusted'][fund_code] = metrics.get('sharpe_ratio', 0)
        
        rankings = []
        for fund_code, _, fund_name, metrics in valid_funds:
            return_rank = sorted(criteria['return'].items(), key=lambda x: -x[1]).index((fund_code, criteria['return'][fund_code]))
            risk_rank = sorted(criteria['risk'].items(), key=lambda x: -x[1]).index((fund_code, criteria['risk'][fund_code]))
            ra_rank = sorted(criteria['risk_adjusted'].items(), key=lambda x: -x[1]).index((fund_code, criteria['risk_adjusted'][fund_code]))
            
            total_rank = (return_rank + risk_rank + ra_rank) / 3
            
            rankings.append({
                'fund_code': fund_code,
                'fund_name': fund_name,
                'total_rank': total_rank,
                **metrics.to_dict()
            })
        
        df = pd.DataFrame(rankings).sort_values('total_rank').reset_index(drop=True)
        df['rank'] = df.index + 1
        return df
