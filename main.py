import pandas as pd
import argparse
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from datetime import datetime, timedelta
from strategy import BaseStrategy
# from strategys.ma_crossover_strategy import MACrossoverStrategy
from strategys.nn_strategy import NNStrategy
from data_adapter import DataAdapter
from trading_engine import TradingEngine
import time
import json
from strategys.upper_shadow_strategy import UpperShadowStrategy
from strategys.spread_arbitrage_strategy import SpreadArbitrageStrategy

def main():
    import asyncio
    import sys
    if sys.platform == 'win32':
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='Cryptocurrency Trading System')
    config_path = r'config.json'
    args, _ = parser.parse_known_args()
    
    # 加载配置文件
    with open(config_path, encoding='utf-8') as f:
        config = json.load(f)

    # 创建主解析器
    parser = argparse.ArgumentParser(description='Cryptocurrency Trading System')
    parser.add_argument('--mode', choices=['backtest', 'live', 'qtest'], help='运行模式')
    parser.add_argument('--strategy', choices=['nn', 'upper_shadow', 'spread_arbitrage'], 
                       default='nn', help='策略类型')
    parser.add_argument('--symbol', help='交易品种（单币种策略）')
    parser.add_argument('--symbol1', help='第一个交易对（套利策略）')
    parser.add_argument('--symbol2', help='第二个交易对（套利策略）')
    parser.add_argument('--timeframe', help='K线周期')
    parser.add_argument('--data_source', choices=['local', 'binance'], help='数据源')
    parser.add_argument('--data_path', help='本地数据路径')
    parser.add_argument('--api_key', help='Binance API密钥（实盘交易必需）')
    parser.add_argument('--api_secret', help='Binance API密钥（实盘交易必需）')
    parser.add_argument('--capital', type=float, help='初始资金')
    
    # 使用配置文件中的值作为默认值
    args = parser.parse_args(namespace=argparse.Namespace(**config))
    
    # 参数验证
    if not args.mode:
        raise ValueError("必须指定运行模式（--mode）")

    if args.mode == 'live':
        args.data_source = 'binance'  # 实时数据来源
    
    # 创建数据适配器
    data_adapter = DataAdapter(
        source=args.data_source,
        path=args.data_path,
        api_key=args.api_key,
        api_secret=args.api_secret,
        mode=args.mode
    )
    
    # 根据策略类型创建策略实例
    if args.strategy == 'nn':
        # NN策略配置 - 参数直接定义在策略类中
        strategy = NNStrategy({
            'symbol': args.symbol,
            'timeframe': args.timeframe,
            'data_source': args.data_source,
            'data_path': args.data_path,
            'mode': args.mode
        }, data_adapter)
        
    elif args.strategy == 'upper_shadow':
        # 上影线策略配置 - 参数直接定义在策略类中
        strategy = UpperShadowStrategy(
            config={
                'symbol': args.symbol,
                'timeframe': args.timeframe,
                'params': {  # 参数直接定义在策略类中
                    'upper_shadow_ratio': 3.0,
                    'lower_shadow_ratio': 0.3,
                    'entry_multiplier': 0.5,
                    'tp_multiplier': 0.5,
                    'sl_multiplier': 1.5,
                    'holding_hours': 100
                }
            }, 
            data_adapter=data_adapter
        )
        
    elif args.strategy == 'spread_arbitrage':
        # 价差套利策略配置 - 参数直接定义在策略类中
        # 确定交易对
        symbol1 = args.symbol1 if args.symbol1 else args.symbol
        symbol2 = args.symbol2 if args.symbol2 else 'ETHUSDT'
        
        strategy = SpreadArbitrageStrategy({
            'symbol1': symbol1,
            'symbol2': symbol2,
            'timeframe': args.timeframe,
            'params': {  # 参数直接定义在策略类中
                'ma_period': 20,           # 均线周期
                'entry_threshold': 1.0,    # 入场阈值（1个标准差）
                'exit_threshold': 3.0,     # 离场阈值（3个标准差）
                'max_holding_hours': 24    # 最大持仓时间（小时）
            }
        })
        
        print(f"[主程序] 使用价差套利策略: {symbol1} vs {symbol2}")
    
    # 创建交易引擎
    engine = TradingEngine(
        strategy=strategy,
        data_adapter=data_adapter,
        mode=args.mode,
        capital=args.capital
    )
    
    if args.mode == 'backtest':
        # 回测配置
        end_date = '2025-08-01'
        start_date = '2025-05-01'
        
        print(f"开始回测 - 策略: {args.strategy}, 品种: {args.symbol}")
        
        # 运行回测
        report = engine.run_backtest(start_date, end_date)
        
    elif args.mode == 'live':
        if not args.api_key or not args.api_secret:
            raise ValueError("实盘交易需要API密钥和密钥")
        
        print(f"开始实盘交易 - 策略: {args.strategy}, 品种: {args.symbol}")
        engine.run_live(args.api_key, args.api_secret)
        
        try:
            # 保持程序运行
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\n停止交易...")
            engine.stop()      
            
    elif args.mode == 'qtest':
        # 实时回测配置
        start_date = datetime(2025, 1, 1)
        end_date = datetime(2025, 12, 31)
        
        print(f"开始实时回测 - 策略: {args.strategy}, 品种: {args.symbol}")
        report = engine.run_qtest(start_date, end_date)

if __name__ == "__main__":
    main()