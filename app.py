import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.data_fetcher import DataFetcher
from src.data_processor import DataProcessor
from src.macro_analyzer import MacroAnalyzer
from src.fund_selector import FundSelector


st.set_page_config(page_title="宏观量化基金选择系统", layout="wide")
st.title("宏观量化基金选择系统")


@st.cache_resource
def get_instances():
    return DataFetcher(), DataProcessor(), MacroAnalyzer(), FundSelector()


fetcher, processor, analyzer, selector = get_instances()


st.sidebar.header("控制面板")
num_funds = st.sidebar.slider("选择基金数量", min_value=3, max_value=20, value=10)
top_n = st.sidebar.slider("选择Top N基金", min_value=1, max_value=10, value=5)
allocation_strategy = st.sidebar.selectbox(
    "资产配置策略",
    ["equal_weight", "score_weighted"],
    index=0
)


st.header("1. 宏观经济数据分析")
with st.spinner("正在获取宏观经济数据..."):
    try:
        macro_data = fetcher.get_macro_economic_data()
        
        if not macro_data.empty:
            regime = analyzer.analyze_market_regime(macro_data)
            regime_colors = {
                'bullish': 'green',
                'bearish': 'red',
                'inflationary': 'orange',
                'neutral': 'blue',
                'unknown': 'gray'
            }
            st.markdown(f"### 当前市场状态: <span style='color:{regime_colors.get(regime, 'black')}; font-size:24px;'>{regime.upper()}</span>", unsafe_allow_html=True)
            
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("宏观经济指标走势")
                fig = go.Figure()
                for col in macro_data.columns:
                    normalized = (macro_data[col] - macro_data[col].mean()) / macro_data[col].std()
                    fig.add_trace(go.Scatter(x=macro_data.index, y=normalized, name=col))
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                st.subheader("最新宏观指标")
                latest_macro = macro_data.iloc[-1:].T
                latest_macro.columns = ['值']
                st.dataframe(latest_macro, use_container_width=True)
            
            indicator_analysis = analyzer.economic_indicator_analysis(macro_data)
            if indicator_analysis:
                st.subheader("指标信号分析")
                for key, value in indicator_analysis.items():
                    st.write(f"- {key}: {value}")
        else:
            st.warning("无法获取宏观经济数据")
    except Exception as e:
        st.error(f"获取宏观数据时出错: {str(e)}")


st.header("2. 基金分析与排名")
with st.spinner("正在分析基金数据..."):
    sample_funds = fetcher.get_sample_funds(num_funds)
    funds_data = []
    funds_data_dict = {}
    
    for fund_code, fund_name in sample_funds:
        try:
            fund_data = fetcher.get_fund_historical_data(fund_code)
            if not fund_data.empty:
                funds_data.append((fund_code, fund_data, fund_name))
                funds_data_dict[fund_code] = fund_data
        except Exception as e:
            st.warning(f"获取基金 {fund_name} 数据失败: {str(e)}")
    
    if funds_data:
        regime_preferences = analyzer.get_regime_fund_preferences(regime)
        
        fund_rankings = selector.rank_funds(funds_data)
        
        if not fund_rankings.empty:
            st.subheader("基金排名")
            display_cols = ['rank', 'fund_code', 'fund_name', 'score', 'annual_return', 
                           'annual_volatility', 'sharpe_ratio', 'max_drawdown']
            display_df = fund_rankings[[col for col in display_cols if col in fund_rankings.columns]].copy()
            
            for col in ['annual_return', 'annual_volatility', 'max_drawdown']:
                if col in display_df.columns:
                    display_df[col] = display_df[col].apply(lambda x: f"{x:.2%}" if pd.notna(x) else x)
            for col in ['sharpe_ratio', 'score']:
                if col in display_df.columns:
                    display_df[col] = display_df[col].apply(lambda x: f"{x:.4f}" if pd.notna(x) else x)
            
            st.dataframe(display_df, use_container_width=True)
            
            selected_funds = selector.select_top_funds(fund_rankings, top_n, regime_preferences)
            
            st.subheader(f"Top {top_n} 精选基金")
            selected_display = selected_funds.copy()
            for col in ['annual_return', 'annual_volatility', 'max_drawdown']:
                if col in selected_display.columns:
                    selected_display[col] = selected_display[col].apply(lambda x: f"{x:.2%}" if pd.notna(x) else x)
            st.dataframe(selected_display, use_container_width=True)
            
            st.header("3. 投资组合构建")
            
            portfolio = selector.build_portfolio(selected_funds, allocation_strategy)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("投资组合配置")
                portfolio_df = pd.DataFrame.from_dict(portfolio, orient='index')
                portfolio_df = portfolio_df.reset_index().rename(columns={'index': 'fund_code'})
                portfolio_df['weight'] = portfolio_df['weight'].apply(lambda x: f"{x:.2%}")
                st.dataframe(portfolio_df, use_container_width=True)
            
            with col2:
                st.subheader("资产配置饼图")
                fig = px.pie(portfolio_df, values='weight', names='name', title='基金权重分配')
                st.plotly_chart(fig, use_container_width=True)
            
            portfolio_metrics = selector.calculate_portfolio_metrics(portfolio, funds_data_dict)
            if portfolio_metrics:
                st.subheader("投资组合表现指标")
                metrics_df = pd.DataFrame.from_dict(portfolio_metrics, orient='index', columns=['值'])
                for idx in metrics_df.index:
                    if 'return' in idx or 'drawdown' in idx or 'volatility' in idx:
                        metrics_df.loc[idx, '值'] = f"{metrics_df.loc[idx, '值']:.2%}"
                    elif 'sharpe' in idx:
                        metrics_df.loc[idx, '值'] = f"{metrics_df.loc[idx, '值']:.4f}"
                st.dataframe(metrics_df, use_container_width=True)
            
            st.header("4. 基金净值走势")
            fig = go.Figure()
            for fund_code, fund_data, fund_name in funds_data[:top_n]:
                if 'value' in fund_data.columns:
                    normalized = fund_data['value'] / fund_data['value'].iloc[0] * 100
                    fig.add_trace(go.Scatter(x=fund_data.index, y=normalized, name=fund_name))
            fig.update_layout(title='基金净值走势 (归一化)', height=500, yaxis_title='净值 (起始=100)')
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.error("无法获取基金数据")


st.header("5. 市场配置建议")
if 'regime' in locals():
    allocation = analyzer.regime_based_allocation(regime)
    preferences = analyzer.get_regime_fund_preferences(regime)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("大类资产配置建议")
        allocation_df = pd.DataFrame.from_dict(allocation, orient='index', columns=['权重'])
        allocation_df['权重'] = allocation_df['权重'].apply(lambda x: f"{x:.0%}")
        st.dataframe(allocation_df, use_container_width=True)
        
        fig = px.pie(values=list(allocation.values()), names=list(allocation.keys()), 
                    title='资产配置建议')
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("基金类型偏好")
        st.write(f"**风险偏好**: {preferences.get('risk_tolerance', 'medium')}")
        st.write(f"**推荐类型**: {', '.join(preferences.get('preferred_types', []))}")
        if preferences.get('avoid_types'):
            st.write(f"**避免类型**: {', '.join(preferences.get('avoid_types', []))}")
        st.write(f"**推荐板块**: {', '.join(preferences.get('preferred_sectors', []))}")


st.sidebar.markdown("---")
st.sidebar.markdown("### 关于")
st.sidebar.info("""
本系统基于宏观量化分析进行基金选择:
1. 分析宏观经济状态
2. 评估基金表现指标
3. 根据市场状态调整选择
4. 构建优化投资组合
""")
