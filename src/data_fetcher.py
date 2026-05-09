import pandas as pd
import numpy as np
import yfinance as yf
import akshare as ak
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')


class DataFetcher:
    def __init__(self):
        self.today = datetime.today()
    
    def get_macro_economic_data(self, start_date=None, end_date=None):
        if start_date is None:
            start_date = (self.today - timedelta(days=365*5)).strftime('%Y-%m-%d')
        if end_date is None:
            end_date = self.today.strftime('%Y-%m-%d')
        
        macro_data = {}
        
        try:
            us_10y = yf.download('^TNX', start=start_date, end=end_date, progress=False)
            macro_data['10Y_Treasury'] = us_10y['Close']
        except Exception as e:
            print(f"获取美国10年期国债收益率失败: {e}")
        
        try:
            sp500 = yf.download('^GSPC', start=start_date, end=end_date, progress=False)
            macro_data['SP500'] = sp500['Close']
        except Exception as e:
            print(f"获取标普500指数失败: {e}")
        
        try:
            usd_cny = yf.download('CNY=X', start=start_date, end=end_date, progress=False)
            macro_data['USD_CNY'] = usd_cny['Close']
        except Exception as e:
            print(f"获取美元兑人民币汇率失败: {e}")
        
        try:
            gold = yf.download('GC=F', start=start_date, end=end_date, progress=False)
            macro_data['Gold'] = gold['Close']
        except Exception as e:
            print(f"获取黄金价格失败: {e}")
        
        try:
            oil = yf.download('CL=F', start=start_date, end=end_date, progress=False)
            macro_data['Oil'] = oil['Close']
        except Exception as e:
            print(f"获取原油价格失败: {e}")
        
        try:
            vix = yf.download('^VIX', start=start_date, end=end_date, progress=False)
            macro_data['VIX'] = vix['Close']
        except Exception as e:
            print(f"获取VIX指数失败: {e}")
        
        df = pd.DataFrame(macro_data)
        df = df.fillna(method='ffill').fillna(method='bfill')
        return df
    
    def get_china_macro_data(self):
        try:
            cpi = ak.macro_china_cpi_monthly()
            ppi = ak.macro_china_ppi_monthly()
            m2 = ak.macro_china_m2_monthly()
            return {'cpi': cpi, 'ppi': ppi, 'm2': m2}
        except Exception as e:
            print(f"获取中国宏观数据失败: {e}")
            return {}
    
    def get_fund_list(self):
        try:
            fund_list = ak.fund_em_fund_name()
            return fund_list
        except Exception as e:
            print(f"获取基金列表失败: {e}")
            return pd.DataFrame()
    
    def get_fund_historical_data(self, fund_code, start_date=None, end_date=None):
        if start_date is None:
            start_date = (self.today - timedelta(days=365*3)).strftime('%Y%m%d')
        if end_date is None:
            end_date = self.today.strftime('%Y%m%d')
        
        try:
            fund_data = ak.fund_em_open_fund_info(fund=fund_code, indicator="累计净值走势")
            fund_data = fund_data.rename(columns={'净值日期': 'date', '累计净值': 'value'})
            fund_data['date'] = pd.to_datetime(fund_data['date'])
            fund_data = fund_data.set_index('date').sort_index()
            fund_data = fund_data.loc[start_date:end_date]
            return fund_data
        except Exception as e:
            print(f"获取基金{fund_code}历史数据失败: {e}")
            return pd.DataFrame()
    
    def get_index_data(self, index_ticker, start_date=None, end_date=None):
        if start_date is None:
            start_date = (self.today - timedelta(days=365*5)).strftime('%Y-%m-%d')
        if end_date is None:
            end_date = self.today.strftime('%Y-%m-%d')
        
        try:
            index_data = yf.download(index_ticker, start=start_date, end=end_date, progress=False)
            return index_data['Close']
        except Exception as e:
            print(f"获取指数{index_ticker}数据失败: {e}")
            return pd.Series()
    
    def get_sample_funds(self, num_funds=10):
        sample_funds = [
            ('000001', '华夏成长混合'),
            ('000002', '华夏成长混合C'),
            ('161725', '招商中证白酒指数(LOF)A'),
            ('007339', '易方达消费精选股票'),
            ('005827', '易方达蓝筹精选混合'),
            ('161005', '富国天惠成长混合(LOF)A'),
            ('001938', '中欧时代先锋股票A'),
            ('320007', '诺安成长混合'),
            ('008286', '易方达研究精选股票'),
            ('001410', '兴全灵活配置混合'),
        ]
        return sample_funds[:num_funds]
