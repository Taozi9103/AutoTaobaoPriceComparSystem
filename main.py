#!/usr/bin/env python3
"""
宏观量化基金选择系统 - 主程序入口
"""

import pandas as pd
import numpy as np
from src.data_fetcher import DataFetcher
from src.data_processor import DataProcessor
from src.macro_analyzer import MacroAnalyzer
from src.fund_selector import FundSelector


def main():
    print("=" * 60)
    print("宏观量化基金选择系统")
    print("=" * 60)
    
    fetcher = DataFetcher()
    processor = DataProcessor()
    analyzer = MacroAnalyzer()
    selector = FundSelector()
    
    print("\n1. 获取宏观经济数据...")
    macro_data = fetcher.get_macro_economic_data()
    
    if not macro_data.empty:
        print(f"   ✓ 获取到 {len(macro_data)} 条宏观数据")
        
        regime = analyzer.analyze_market_regime(macro_data)
        print(f"\n2. 当前市场状态: {regime.upper()}")
        
        print("\n3. 最新宏观指标:")
        latest = macro_data.iloc[-1]
        for col, val in latest.items():
            print(f"   {col}: {val:.4f}")
        
        indicator_analysis = analyzer.economic_indicator_analysis(macro_data)
        if indicator_analysis:
            print("\n4. 指标信号分析:")
            for key, value in indicator_analysis.items():
                print(f"   {key}: {value}")
        
        allocation = analyzer.regime_based_allocation(regime)
        print("\n5. 大类资产配置建议:")
        for asset, weight in allocation.items():
            print(f"   {asset}: {weight:.0%}")
        
        preferences = analyzer.get_regime_fund_preferences(regime)
        print("\n6. 基金投资偏好:")
        print(f"   风险偏好: {preferences['risk_tolerance']}")
        print(f"   推荐类型: {', '.join(preferences['preferred_types'])}")
        if preferences['avoid_types']:
            print(f"   避免类型: {', '.join(preferences['avoid_types'])}")
        print(f"   推荐板块: {', '.join(preferences['preferred_sectors'])}")
        
        print("\n7. 分析样本基金...")
        sample_funds = fetcher.get_sample_funds(10)
        funds_data = []
        funds_data_dict = {}
        
        for fund_code, fund_name in sample_funds:
            fund_data = fetcher.get_fund_historical_data(fund_code)
            if not fund_data.empty:
                funds_data.append((fund_code, fund_data, fund_name))
                funds_data_dict[fund_code] = fund_data
                print(f"   ✓ {fund_name} ({fund_code})")
        
        if funds_data:
            print(f"\n8. 评估 {len(funds_data)} 只基金...")
            
            fund_rankings = selector.rank_funds(funds_data)
            
            if not fund_rankings.empty:
                print("\n9. 基金排名:")
                display_cols = ['rank', 'fund_code', 'fund_name', 'score', 
                               'annual_return', 'sharpe_ratio', 'max_drawdown']
                display_df = fund_rankings[[col for col in display_cols if col in fund_rankings.columns]].head(10)
                
                for idx, row in display_df.iterrows():
                    print(f"   {row['rank']}. {row['fund_name']} ({row['fund_code']})")
                    print(f"      得分: {row.get('score', 0):.4f}, "
                          f"年化收益: {row.get('annual_return', 0):.2%}, "
                          f"夏普比率: {row.get('sharpe_ratio', 0):.4f}, "
                          f"最大回撤: {row.get('max_drawdown', 0):.2%}")
                
                top_n = 5
                selected_funds = selector.select_top_funds(fund_rankings, top_n, preferences)
                
                print(f"\n10. Top {top_n} 精选基金:")
                for idx, row in selected_funds.iterrows():
                    print(f"   {idx + 1}. {row['fund_name']} ({row['fund_code']})")
                
                print(f"\n11. 构建投资组合...")
                portfolio = selector.build_portfolio(selected_funds, 'equal_weight')
                
                print("\n    投资组合配置:")
                for fund_code, info in portfolio.items():
                    print(f"       {info['name']}: {info['weight']:.2%}")
                
                portfolio_metrics = selector.calculate_portfolio_metrics(portfolio, funds_data_dict)
                if portfolio_metrics:
                    print("\n12. 投资组合表现:")
                    for metric, value in portfolio_metrics.items():
                        if 'return' in metric or 'drawdown' in metric or 'volatility' in metric:
                            print(f"    {metric}: {value:.2%}")
                        else:
                            print(f"    {metric}: {value:.4f}")
        else:
            print("   ✗ 无法获取基金数据")
    else:
        print("   ✗ 无法获取宏观经济数据")
    
    print("\n" + "=" * 60)
    print("分析完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
