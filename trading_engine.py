import pandas as pd
import numpy as np
import time
from binance.ws.streams import BinanceSocketManager
from binance import ThreadedWebsocketManager
from binance.client import Client
from threading import Thread
import logging
import os
from datetime import datetime  # 添加这行
import asyncio
from threading import Event  # 新增事件控制
from datetime import timedelta
from report_generate import generate_summary_report
def calculate_shadow_indicators(df):
    """计算影线相关指标"""
    df['body_size'] = (df['close'] - df['open']).abs()
    df['upper_shadow'] = df['high'] - df[['open', 'close']].max(axis=1)
    df['lower_shadow'] = df[['open', 'close']].min(axis=1) - df['low']
    return df
def process_kline_data(klines):
    df = pd.DataFrame(klines, columns=[
        'timestamp', 'open', 'high', 'low', 'close', 'volume',
        'close_time', 'quote_volume', 'trades',
        'taker_buy_base', 'taker_buy_quote', 'ignore'
    ])
    # 修复：将volume加入数值类型转换
    numeric_cols = ['open', 'high', 'low', 'close', 'volume']
    df[numeric_cols] = df[numeric_cols].astype(float)
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    df = df.set_index('timestamp')
    return calculate_shadow_indicators(df)
    
class TradingEngine:
    MODE_BACKTEST = 'backtest'
    MODE_LIVE = 'live'
    MODE_QTEST = 'qtest'  # 新增qtest模式
    
    def __init__(self, strategy, data_adapter, mode, capital=10000, trade_fee=0.0002):
        """
        交易引擎初始化
        :param strategy: 交易策略实例
        :param data_adapter: 数据适配器
        :param mode: 运行模式 ('backtest' or 'live')
        :param capital: 初始资金
        :param trade_fee: 交易手续费率
        """
        self.strategy = strategy
        self.data_adapter = data_adapter
        self.mode = mode
        self.capital = capital
        self.trade_fee = trade_fee
        self.position = 0  # 当前持仓数量
        self.firstPosition = 0
        self.positions = []  # 持仓记录
        self.trades = []  # 交易记录
        self.performance = {}  # 性能指标
        self.running = False
        self.entry_price = 0  # 记录入场价格
        self.position_type = None  # 记录仓位类型(做多/做空)
        # 实盘交易相关
        self.binance_client = None
        self.ws_manager = None
        self.backtest_start = None

        # 套利策略相关
        self.arbitrage_pairs = []  # 套利对列表
        self.spread_history = []  # 价差历史记录
        self.positions_record = []  # 新增：持仓记录列表
        
        # 日志配置
        logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
        self.logger = logging.getLogger('TradingEngine')
        self.initial_capital = capital  # 新增初始化属性
        self.total_profit = 0.0  # 新增总利润跟踪
        self.entry_time = None  # 新增入场时间跟踪
        self.holding_hours = 100  # 新增持仓时长配置
    
        # 在TradingEngine类中添加新方法
    def run_qtest(self, start_date, end_date):
        """实时回测（从交易所获取历史数据）- 支持多币种套利"""
        # 强制使用交易所数据源
        self.data_adapter.source = 'binance'
        
        # 获取多币种历史数据
        symbols = ['SOLUSDT', 'BTCUSDT', 'ETHUSDT', 'DOGEUSDT']
        multi_data = {}
        
        for symbol in symbols:
            data = self.data_adapter.load_data(
                symbol,
                self.strategy.timeframe,
                start_date,
                end_date
            )
            multi_data[symbol] = data
        
        # 验证数据日期范围
        data_start = min(df.index.min() for df in multi_data.values())
        data_end = max(df.index.max() for df in multi_data.values())
        print(f"已获取多币种数据，期望截止时间：{end_date}，实际截止时间：{data_end}")
        
        # 运行多币种回测逻辑
        self._run_multi_backtest_core(multi_data, start_date, end_date)
        return self._generate_arbitrage_report()

    def _run_multi_backtest_core(self, multi_data, start_date, end_date):
        """多币种回测核心逻辑"""
        print(f"Starting multi-currency backtest from {start_date} to {end_date}")
        
        # 清空历史记录
        self.positions = {}
        self.trades = []
        self.spread_history = []
        
        # 获取所有币种的时间索引交集
        common_index = None
        for symbol, data in multi_data.items():
            if common_index is None:
                common_index = data.index
            else:
                common_index = common_index.intersection(data.index)
        
        # 初始化窗口
        init_window = 72
        for i in range(init_window, len(common_index)):
            current_time = common_index[i]
            
            # 准备当前时间点的多币种数据
            current_multi_data = {}
            for symbol, data in multi_data.items():
                window_start = max(0, i - init_window)
                current_data = data.iloc[window_start:i]
                current_multi_data[symbol] = current_data
            
            # 转换为北京时间
            current_time = current_time.tz_localize('UTC').tz_convert('Asia/Shanghai').tz_localize(None)
            
            print("="*80)
            print(f"[多币种回测] 当前处理时间: {current_time}")
            
            # 更新策略数据（传入多币种数据）
            self.strategy.update_multi_data(current_multi_data)

            # 关键修复：调用calculate_signals生成新信号
            self.strategy.calculate_signals()
            
            # 获取套利信号（支持多币种）
            arbitrage_signals = self.strategy.get_arbitrage_signals()
            
            # 获取当前K线数据
            current_klines = {}
            for symbol, data in multi_data.items():
                current_klines[symbol] = data.iloc[i]
            print(f"arbitrage_signals: {arbitrage_signals}")
            # 执行套利交易
            if arbitrage_signals:
                self._execute_arbitrage_trade(arbitrage_signals, current_time, current_klines)
            
            # 记录持仓和价差
            self._record_positions(current_time, multi_data)
        
        # 保存回测时间
        self.backtest_start = start_date
        self.backtest_end = end_date

    def _execute_arbitrage_trade(self, arbitrage_signals, current_time, current_klines):
        """执行套利交易（支持多币种同时交易）"""
        count = 0
        for signal in arbitrage_signals:
            symbol = None
            if count == 0:
                symbol = signal.get('symbol', self.strategy.symbol1)
            else:
                symbol = signal.get('symbol', self.strategy.symbol2)
            signal_type = signal.get('signal', 'HOLD')
            price = signal.get('price', 0)
            take_profit = signal.get('take_profit', 0)
            stop_loss = signal.get('stop_loss', 0)
            money = 10000
            quantity = money / price
            # 获取当前币种的K线数据
            current_kline = current_klines.get(symbol, {})
            if current_kline is None or (hasattr(current_kline, 'empty') and current_kline.empty):
                continue
                
            current_high = current_kline.get('high', price)
            current_low = current_kline.get('low', price)
            current_price = current_kline.get('open', price)
            
            # 价格验证
            def is_price_valid(signal_price, signal_type):
                if signal_type in ['做多', '做空']:
                    return current_low <= signal_price <= current_high
                return False
            
            # 获取当前币种的持仓
            current_position = self.positions.get(symbol, 0)
            
            # 新增：处理平仓信号
            if signal_type == '平仓':
                if current_position != 0:
                    # 根据持仓方向平仓
                    if current_position > 0:
                        self._close_position(symbol, '策略平仓（做多）', current_price, current_time)
                    elif current_position < 0:
                        self._close_position(symbol, '策略平仓（做空）', current_price, current_time)
                continue  # 平仓信号处理完毕，跳过后续逻辑
            
            # 处理平仓逻辑（原有逻辑，基于信号变化）
            if current_position != 0:
                if current_position > 0 and signal_type != '做多':
                    self._close_position(symbol, '做多信号改变平仓', current_price, current_time)
                elif current_position < 0 and signal_type != '做空':
                    self._close_position(symbol, '做空信号改变平仓', current_price, current_time)
            
            # 处理开仓逻辑
            if signal_type == '做多' and (current_position <= 0):
                if is_price_valid(price, '做多'):
                    self._open_position(symbol, '做多', price, quantity, take_profit, stop_loss, current_time)
            
            elif signal_type == '做空' and (current_position >= 0):
                if is_price_valid(price, '做空'):
                    self._open_position(symbol, '做空', price, -quantity, take_profit, stop_loss, current_time)

    def run_backtest(self, start, end):
        """运行回测"""
        if self.mode != self.MODE_BACKTEST:
            raise RuntimeError("Engine not in backtest mode")
        self.backtest_start = start
        # 加载历史数据
        data = self.data_adapter.load_data(
            self.strategy.symbol,
            self.strategy.timeframe,
            start,
            end
        )
        
        self.logger.info(f"Starting backtest from {start} to {end} with {len(data)} data points")
        
        # 向量化回测
        for i in range(len(data)):
            # 更新策略数据
            current_data = data.iloc[:i+1]
            current_time = data.index[i]
            self.strategy.update_data(current_data)
            # 获取最新信号
            signal = self.strategy.get_latest_signal()
            if not signal:
                continue
            df = df[:-1] if self.mode == 'live' else df  # 第218行附近
            # 执行交易
            self._execute_trade(signal, current_time)
            # 记录持仓
            self.positions.append({
                'timestamp': signal['timestamp'],
                'price': signal['price'],
                'position': self.position,
                'capital': self.capital
            })
        
        # 生成报告
        # 在运行回测时保存结束时间
        self.backtest_end = end  # 新增代码
        self._generate_report()
        return self.performance
    
    def run_live(self, api_key, api_secret):
        """运行实盘交易（改用REST API轮询）"""
        if self.mode != self.MODE_LIVE:
            raise RuntimeError("Engine not in live mode")
        
        # 初始化期货客户端
        self.binance_client = Client(
            api_key,
            api_secret,
            testnet=False,
            tld='com'
        )
        
        # 创建停止事件
        self.stop_event = Event()
        
        # 启动轮询线程
        self.polling_thread = Thread(target=self._polling_worker)
        self.polling_thread.start()
        
        self.running = True
        self.logger.info("Live trading started (REST API mode)")

    def _polling_worker(self):
        """轮询工作线程（使用winMoney的分页获取逻辑）"""
        while not self.stop_event.is_set():
            try:
                symbol = self.strategy.symbol + "USDT"
                interval = self.strategy.timeframe
                print(f"symbol is ===>{symbol}")
                # 计算时间范围（获取最近3天数据）
                end_dt = datetime.now()
                start_dt = end_dt - timedelta(days=5)
                end_ts = int(end_dt.timestamp() * 1000)
                start_ts = int(start_dt.timestamp() * 1000)
                # 检查持仓时间
                if self.position != 0:
                    time_elapsed = datetime.now() - self.entry_time
                    if time_elapsed.total_seconds() >= self.holding_hours * 3600:
                        self._close_position('时间平仓', self.strategy.data['close'].iloc[-1], datetime.now())
                # 分页获取K线数据（与winMoney.py保持一致）
                klines = []
                btc_klines = []
                eth_klines = []
                while True:
                    chunk = self.binance_client.futures_klines(
                        symbol=symbol,
                        interval=interval,
                        startTime=start_ts,
                        endTime=end_ts,
                        limit=500
                    )

                    if not chunk:
                        break
                    klines.extend(chunk)
                
                    # 修改数据获取后的处理逻辑（约218行附近）
                    df = process_kline_data(klines)
                    df = df[:-1] if self.mode == 'live' else df  # 实盘模式排除最新未闭合K线
                    df = df[-200:]  # 保留最近200根K线

          
                    btc_chunk = self.binance_client.futures_klines(
                        symbol='BTCUSDT',
                        interval=interval,
                        startTime=start_ts,
                        endTime=end_ts,
                        limit=500
                    )
                    if not btc_chunk:
                        break
                    btc_klines.extend(btc_chunk)
                    # 主数据长度: 71 | BTC数据长度: 71

                    # 修改数据获取后的处理逻辑（约218行附近）
                    btc_df = process_kline_data(btc_klines)
                    btc_df = btc_df[:-1] if self.mode == 'live' else btc_df  # 实盘模式排除最新未闭合K线
                    btc_df = btc_df[-200:]  # 保留最近200根K线
                   # 合并数据并验证（关键修改）
                    df = df.join(btc_df[['close']].rename(columns={'close':'btc_close'}), how='left')
                    print("\n[数据合并验证]")
                    # 新增时间戳验证逻辑
                    valid_timestamp = (
                        not df.empty 
                        and not btc_df.empty 
                        and df.index[0] == btc_df.index[0] 
                        and df.index[-1] == btc_df.index[-1]
                    )
                    print(f"主数据首尾时间: {df.index[0]} - {df.index[-1]}")
                    print(f"BTC数据首尾时间: {btc_df.index[0]} - {btc_df.index[-1]}")
                    
                    if not valid_timestamp:
                        self.logger.error("BTC数据与主数据时间戳不匹配，重新获取数据")
                        klines = []  # 清空已获取数据
                        btc_klines = []
                        continue  # 跳过后续处理，重新获取数据

                    
                    print("1111111111111111111111111111")
                    eth_chunk = self.binance_client.futures_klines(
                        symbol='ETHUSDT',
                        interval=interval,
                        startTime=start_ts,
                        endTime=end_ts,
                        limit=500
                    )
                    if not eth_chunk:
                        print("ETH获取数据失败")
                        break
                    eth_klines.extend(eth_chunk)
                    print("22222222222222222222222222222222")
                    start_ts = chunk[-1][0] + 1  # 更新起始时间为最后一条K线时间+1ms
                    if start_ts >= end_ts:
                        break
                    # 主数据长度: 71 | eth数据长度: 71
                    print("33333333333333333333333333333333")
                    # 修改数据获取后的处理逻辑（约218行附近）
                    eth_df = process_kline_data(eth_klines)
                    eth_df = eth_df[:-1] if self.mode == 'live' else eth_df  # 实盘模式排除最新未闭合K线
                    eth_df = eth_df[-200:]  # 保留最近200根K线
                    print("33333333333333333333333333333333")
                   # 合并数据并验证（关键修改）
                    df = df.join(eth_df[['close']].rename(columns={'close':'eth_close'}), how='left')
                    print("\n[数据合并验证]")
                    print(f"主数据长度: {len(df)} | eth数据长度: {len(eth_df)}")
                    print(f"合并后缺失值数量: {df['eth_close'].isnull().sum()}")
                    # 新增时间戳验证逻辑
                    valid_timestamp = (
                        not df.empty 
                        and not eth_df.empty 
                        and df.index[0] == eth_df.index[0] 
                        and df.index[-1] == eth_df.index[-1]
                    )
                    print(f"主数据首尾时间: {df.index[0]} - {df.index[-1]}")
                    print(f"eth数据首尾时间: {eth_df.index[0]} - {eth_df.index[-1]}")
                    if not valid_timestamp:
                        self.logger.error("eth数据与主数据时间戳不匹配，重新获取数据")
                        klines = []  # 清空已获取数据
                        eth_klines = []
                        continue  # 跳过后续处理，重新获取数据

                    # 更新策略数据（保持原有逻辑）
                    self.strategy.update_data(df)
                
                # 获取信号（后续逻辑保持不变）

                signal = self.strategy.get_latest_signal()
                print(f"最新信号: {signal}")
                if signal:
                    self._execute_real_trade(signal)
                print(f"当前时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
                # 间隔与策略周期一致（例如1小时策略间隔3600秒）
                self.stop_event.wait(5)

            except Exception as e:
                self.logger.error(f"数据获取异常: {str(e)}")
                time.sleep(10)
    
    def _process_klines(self, klines):
        # 原始处理逻辑
        df = pd.DataFrame(klines, columns=[
            'timestamp', 'open', 'high', 'low', 'close', 'volume',
            'close_time', 'quote_volume', 'trades',
            'taker_buy_base', 'taker_buy_quote', 'ignore'
        ])
        
        # 新增精确时间处理
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms', utc=True)
        df['timestamp'] = df['timestamp'].dt.tz_convert('Asia/Shanghai')  # 统一时区
        
        # 新增精度处理（币安返回字符串需要精确转换）
        numeric_cols = ['open', 'high', 'low', 'close']
        df[numeric_cols] = df[numeric_cols].apply(lambda x: x.astype('decimal.Decimal'))
        df[numeric_cols] = df[numeric_cols].astype('float64').round(4)  # 保留4位小数
        
        return df

    def stop(self):
        """停止交易引擎"""
        if self.mode == self.MODE_LIVE and self.running:
            self.stop_event.set()
            self.polling_thread.join()
            self.running = False
            self.logger.info("Live trading stopped")

    def _execute_trade(self, signal_info, current_time, current_kline):
        """在回测中执行多空交易"""
        current_timestamp = self.strategy.data.index[-1]
        price = signal_info['price']
        take_profit = signal_info.get('take_profit', 0)
        stop_loss = signal_info.get('stop_loss', 0)
        signal_type = signal_info.get('signal', 'HOLD')
        # print(f"current_timestamp is ==>{current_timestamp},  signal_info['signal'] is ==>{signal_info['signal']}, price is =>{price}, take_profit is =>{take_profit}, stop_loss is =>{stop_loss}, signal_type is =>{signal_type}")
        # 正确方式：使用最后一条数据
        # 获取策略数据中的最新K线（原代码使用iloc[-1]）
        current_high = current_kline['high']
        current_low = current_kline['low']
        current_price = current_kline['open']

        # 新增价格验证逻辑
        def is_price_valid(signal_price, signal_type):
            """验证信号价格是否在当前K线范围内"""
            print(f"|验证价格是否在当前K线范围内|, entry_price is ==>{signal_price}, current_price is ===>{current_price}, current_low is ===>{current_low}, current_high is ===>{current_high}")
            if signal_type == '做多':
                return current_low <= signal_price <= current_high
            elif signal_type == '做空':
                return current_low <= signal_price <= current_high
            return False
        # 初始化加仓计数器
        if not hasattr(self, 'max_added'):
            self.max_added = 0

        # 计算价格接近止损的程度
        # self.near_stop_loss = False
        # 检查持仓的止盈止损
        # if self.position != 0:
        #     if self.position > 0:  # 多仓
        #         if current_low <= self.stop_loss:
        #             self._close_position('做多止损', self.stop_loss, current_time)
        #             if self.max_added < 2:
        #                 self.near_stop_loss = True
        #         elif current_high >= self.take_profit:
        #             self._close_position('做多止盈', self.take_profit, current_time)
        #     elif self.position < 0:  # 空仓
        #         if current_high >= self.stop_loss:
        #             self._close_position('做空止损', self.stop_loss, current_time)
        #             if self.max_added < 2:
        #                 self.near_stop_loss = True
        #         elif current_low <= self.take_profit:
        #             print(f"current_low is ==>{current_low}, self.take_profit is ==>{self.take_profit}")
        #             self._close_position('做空止盈', self.take_profit, current_time)

        # 在现有止盈止损检查前添加方向冲突平仓逻辑
        # # 处理新信号
        #  # 新增持仓方向检查
        # if self.position != 0:
        #     current_side = 'LONG' if self.position > 0 else 'SHORT'
        #     signal_side = 'LONG' if signal_info['signal'] == '做多' else 'SHORT'
            
        #     if current_side == signal_side:
        #         self.logger.info(f"已有{current_side}仓位，跳过{signal_side}开仓")
        #         return
        # 新增持仓时间检查
        # if self.position != 0 and self.entry_time is not None:
        #     hours_held = (current_time - self.entry_time).total_seconds() / 3600
        #     if hours_held >= self.holding_hours:
        #         if self.position > 0:
        #             self._close_position('做多超时平仓', current_price, current_time)
        #         else:
        #             self._close_position('做空超时平仓', current_price, current_time)
        if signal_info['signal'] == '减仓':
            if self.position > 0:
                close_qty = abs(self.firstPosition) * 1
                self._close_position('做多信号改变减仓', current_price, current_time, close_quantity=close_qty)  # 添加关键字参数
                return 
            elif self.position < 0:
                close_qty = abs(self.firstPosition) * 1
                self._close_position('做空信号改变减仓', current_price, current_time, close_quantity=close_qty)  # 添加关键字参数
                return

        # # 修改开仓逻辑（添加加仓类型）
        # if '加仓' in signal_info['signal']:
        #     self._close_position('风险加仓', current_price, current_time, close_qty)

        if self.position != 0:
            if self.position > 0 and signal_info['signal'] != '做多':
                self._close_position('做多信号改变平仓', current_price, current_time)
            if self.position < 0 and signal_info['signal'] != '做空':
                self._close_position('做空信号改变平仓', current_price, current_time)
    
        self.near_stop_loss  = False
        if signal_info['signal'] == '做多' and (self.position <= 0 or self.near_stop_loss):
            entry_price = signal_info['price'] * (1 - 0)
            print(f"signal_info['price'] is ====>{signal_info['price']}")
            if is_price_valid(entry_price, '做多'):
                self.holding_hours = signal_info.get('holding_time', 100)  # 从信号获取持仓时间
                self.entry_time = current_time  # 记录入场时间
                # 记录止损止盈价格（示例：3%止盈，2%止损）

                self.take_profit = take_profit
                self.stop_loss = stop_loss
                
                # 开多仓逻辑
                available_capital = 10000  # 使用动态资金
                fee = available_capital * 0.0002
                quantity = (available_capital - fee) / entry_price
                if (self.near_stop_loss):
                    self._open_position(
                        trade_type='做多加仓',
                        price=entry_price,
                        quantity=quantity * 2,
                        take_profit=self.take_profit,
                        stop_loss=self.stop_loss,
                        timestamp=current_time
                    )
                else:
                    self._open_position(
                        trade_type='做多',
                        price=entry_price,
                        quantity=quantity,
                        take_profit=self.take_profit,
                        stop_loss=self.stop_loss,
                        timestamp=current_time
                    )
        elif signal_info['signal'] == '做空' and (self.position >= 0 or self.near_stop_loss):
            entry_price = signal_info['price'] * (1 + 0)
            print(f"signal_info['price'] is ====>{signal_info['price']}")
            if is_price_valid(entry_price, '做空'):
                self.take_profit = take_profit
                self.stop_loss = stop_loss
                self.holding_hours = signal_info.get('holding_time', 100)  # 从信号获取持仓时间
                self.entry_time = current_time  # 记录入场时间
                # 开空仓逻辑
                available_capital = self.initial_capital * 1.0
                fee = available_capital * 0.0002
                quantity = (available_capital - fee) / entry_price
                if (self.near_stop_loss):
                    self._open_position(
                        trade_type='做空加仓',
                        price=entry_price,
                        quantity=-quantity * 2,
                        take_profit=self.take_profit,
                        stop_loss=self.stop_loss,
                        timestamp=current_time
                    )
                else:
                    self._open_position(
                    trade_type='做空',
                    price=entry_price,
                    quantity=-quantity,
                    take_profit=self.take_profit,
                    stop_loss=self.stop_loss,
                    timestamp=current_time
                )

    def _open_position(self, symbol, trade_type, price, quantity, take_profit, stop_loss, timestamp):
        """统一处理开仓逻辑（支持多币种）"""
        print(f"\n=== {symbol} {trade_type}开仓 ===")
        print(f"时间: {timestamp.strftime('%Y-%m-%d %H:%M')}")
        print(f"合约: {symbol}")
        print(f"方向: {trade_type} | 价格: {price:.4f}")
        print(f"数量: {abs(quantity):.4f} | 止盈: {take_profit:.4f} | 止损: {stop_loss:.4f}")
        
        # 计算手续费
        fee = price * abs(quantity) * self.trade_fee
        
        # 记录交易
        trade_record = {
            'timestamp': timestamp,
            'symbol': symbol,
            '类型': trade_type,
            '价格': price,
            '数量': abs(quantity),
            '止盈价': take_profit,
            '止损价': stop_loss,
            '收益': None,
            '手续费': fee,
            '方向': 'LONG' if quantity > 0 else 'SHORT'
        }
        self.trades.append(trade_record)
        
        # 更新持仓
        if symbol not in self.positions:
            self.positions[symbol] = 0
        self.positions[symbol] += quantity

    def _close_position(self, symbol, close_type, price, timestamp, close_quantity=None):
        """统一处理平仓逻辑（支持多币种）"""
        if symbol not in self.positions or self.positions[symbol] == 0:
            return
            
        current_position = self.positions[symbol]
        close_quantity = abs(current_position) if close_quantity is None else min(abs(current_position), abs(close_quantity))
        
        print(f"\n=== {symbol} 平仓操作 ===")
        print(f"时间: {timestamp.strftime('%Y-%m-%d %H:%M')}")
        print(f"类型: {close_type} | 价格: {price:.4f}")
        
        # 计算收益
        entry_price = self._get_average_entry_price(symbol)
        if entry_price is None:
            return
            
        fee = close_quantity * price * self.trade_fee
        if current_position > 0:  # 多仓平仓
            profit = (price - entry_price) * close_quantity - fee
        else:  # 空仓平仓
            profit = (entry_price - price) * close_quantity - fee
        
        # 记录交易
        trade_record = {
            'timestamp': timestamp,
            'symbol': symbol,
            '类型': close_type,
            '价格': price,
            '数量': close_quantity,
            '收益': profit,
            '手续费': fee,
            '方向': 'CLOSE_LONG' if current_position > 0 else 'CLOSE_SHORT'
        }
        self.trades.append(trade_record)
        
        # 更新持仓和资金
        self.positions[symbol] -= (close_quantity if current_position > 0 else -close_quantity)
        self.capital += profit
        self.total_profit += profit

    def _get_average_entry_price(self, symbol):
        """获取平均入场价格"""
        if symbol not in self.positions or self.positions[symbol] == 0:
            return None
            
        # 简化实现：返回最近一次开仓价格
        symbol_trades = [t for t in self.trades if t['symbol'] == symbol and t['收益'] is None]
        if symbol_trades:
            return symbol_trades[-1]['价格']
        return None

    def _record_positions(self, timestamp, multi_data):
        """记录持仓和价差"""
        # 记录各币种持仓
        for symbol, position in self.positions.items():
            if position != 0:
                price = multi_data[symbol].loc[timestamp]['close'] if timestamp in multi_data[symbol].index else 0
                self.positions_record.append({
                    'timestamp': timestamp,
                    'symbol': symbol,
                    'position': position,
                    'price': price,
                    'capital': self.capital
                })
        
        # 记录套利价差（如果有套利对）
        if len(self.positions) >= 2:
            # 计算当前套利组合的价值
            portfolio_value = self.capital
            for symbol, position in self.positions.items():
                if symbol in multi_data and timestamp in multi_data[symbol].index:
                    price = multi_data[symbol].loc[timestamp]['close']
                    portfolio_value += position * price
            
            self.spread_history.append({
                'timestamp': timestamp,
                'portfolio_value': portfolio_value,
                'net_exposure': sum(abs(pos) for pos in self.positions.values())
            })

    def _generate_arbitrage_report(self):
        """生成套利策略报告 - 集成可视化收益曲线和指标计算"""
        if not self.trades:
            return {'error': 'No trades recorded'}
        
        # 创建交易DataFrame并确保格式兼容
        trades_df = pd.DataFrame(self.trades)
        
        # 确保有timestamp列（generate_summary_report需要）
        if 'timestamp' not in trades_df.columns:
            # 如果没有timestamp，使用交易记录中的时间字段
            time_col = next((col for col in trades_df.columns if 'time' in col.lower()), None)
            if time_col:
                trades_df['timestamp'] = trades_df[time_col]
            else:
                # 如果没有时间字段，创建默认时间序列
                trades_df['timestamp'] = pd.date_range(start=self.backtest_start, periods=len(trades_df), freq='H')
        
        # 确保有收益列（generate_summary_report需要）
        if '收益' not in trades_df.columns:
            # 如果没有收益列，尝试从其他列计算
            profit_col = next((col for col in trades_df.columns if 'profit' in col.lower() or 'pnl' in col.lower()), None)
            if profit_col:
                trades_df['收益'] = trades_df[profit_col]
            else:
                # 如果没有收益数据，使用默认值
                trades_df['收益'] = 0
        
        # 生成与generate_summary_report兼容的交易文件
        os.makedirs("回测报告", exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        trades_file = f"回测报告/arbitrage_trades_{timestamp}.xlsx"
        
        # 保存交易明细（generate_summary_report需要的格式）
        with pd.ExcelWriter(trades_file, engine='openpyxl') as writer:
            trades_df.to_excel(writer, sheet_name='交易明细', index=False)
        
        # 调用generate_summary_report生成可视化报告和指标
        summary_report_path = generate_summary_report(trades_file)
        
        # 原有的套利分析功能
        symbol_stats = {}
        for symbol in set(trades_df.get('symbol', ['套利组合'])):
            symbol_trades = trades_df[trades_df['symbol'] == symbol] if 'symbol' in trades_df.columns else trades_df
            profitable_trades = symbol_trades[symbol_trades['收益'] > 0]
            loss_trades = symbol_trades[symbol_trades['收益'] < 0]
            
            symbol_stats[symbol] = {
                '总交易次数': len(symbol_trades),
                '盈利交易次数': len(profitable_trades),
                '亏损交易次数': len(loss_trades),
                '胜率': len(profitable_trades) / len(symbol_trades) if len(symbol_trades) > 0 else 0,
                '总收益': symbol_trades['收益'].sum(),
                '平均收益': symbol_trades['收益'].mean(),
                '最大盈利': symbol_trades['收益'].max(),
                '最大亏损': symbol_trades['收益'].min()
            }
        
        # 套利组合分析
        portfolio_return = (self.capital - self.initial_capital) / self.initial_capital
        total_trades = len(trades_df)
        win_rate = len(trades_df[trades_df['收益'] > 0]) / total_trades if total_trades > 0 else 0
        
        # 生成详细的套利报告
        detailed_report_path = f"回测报告/arbitrage_detailed_report_{timestamp}.xlsx"
        
        with pd.ExcelWriter(detailed_report_path, engine='openpyxl') as writer:
            # 交易明细
            trades_df.to_excel(writer, sheet_name='交易明细', index=False)
            
            # 币种统计
            if symbol_stats:
                stats_df = pd.DataFrame(symbol_stats).T
                stats_df.to_excel(writer, sheet_name='币种统计')
            
            # 套利组合汇总
            summary_data = {
                '指标': ['初始资金', '最终资金', '总收益率', '总交易次数', '胜率', '套利对数量'],
                '数值': [
                    self.initial_capital,
                    self.capital,
                    portfolio_return * 100,
                    total_trades,
                    win_rate * 100,
                    len(symbol_stats)
                ]
            }
            pd.DataFrame(summary_data).to_excel(writer, sheet_name='组合汇总', index=False)
            
            # 价差历史（如果有）
            if self.spread_history:
                spread_df = pd.DataFrame(self.spread_history)
                spread_df.to_excel(writer, sheet_name='价差历史', index=False)
        
        self.performance = {
            'start_date': self.backtest_start,
            'end_date': self.backtest_end,
            'final_equity': self.capital,
            'total_return': portfolio_return,
            'win_rate': win_rate,
            'symbol_stats': symbol_stats,
            'trades_file': trades_file,
            'summary_report_path': summary_report_path,
            'detailed_report_path': os.path.abspath(detailed_report_path),
            'visualization_chart': summary_report_path.replace('.xlsx', '_chart.png') if summary_report_path else None
        }
        
        print(f"\n套利回测报告已生成:")
        print(f"- 交易明细文件: {trades_file}")
        print(f"- 可视化报告: {summary_report_path}")
        print(f"- 详细套利分析: {detailed_report_path}")
        print(f"- 收益曲线图表: {self.performance['visualization_chart']}")
        
        return self.performance
    
    def _calculate_quantity(self, signal_info):
        """计算交易数量"""
        price = signal_info.get('price', 1)
        available_capital = self.capital * 0.1  # 使用10%资金
        fee = available_capital * self.trade_fee
        return (available_capital - fee) / price

    def _execute_real_trade(self, signal_info):
        """实盘交易执行（完整版）"""
        try:
            from trade_controller import place_order,close_existing_position, has_pending_limit_orders
            ticker = self.binance_client.futures_symbol_ticker(symbol=self.strategy.symbol + "USDT")
            current_price = float(ticker['price'])
            price = current_price
            # 根据方向调整挂单价格
            if signal_info['signal'] == '做多':
                price = signal_info['price'] * 0.999  # 当前价下方0.1%挂单
            elif signal_info['signal'] == '做空':
                price = signal_info['price'] * 1.001  # 当前价上方0.1%挂单
            else:
                price = signal_info['price']
            signal_type = signal_info.get('signal_type', 'manual')  # 新增信号类型字段
            # 添加持仓时间记录
            self.entry_time = datetime.now()  # 记录入场时间
            self.holding_hours = signal_info.get('holding_time', 100)  # 默认2小时
            symbol = self.strategy.symbol + "USDT"
            # 从策略中获取止损止盈参数

            # 添加交易开始日志
            self.logger.info(f"开始处理交易信号 | 类型: {signal_info['signal']} | 价格: {price:.4f}")
            # 获取账户余额
            try:
                positions = self.binance_client.futures_position_information()
                symbol = self.strategy.symbol + "USDT"
                position_amt = next(
                    (float(p['positionAmt']) for p in positions if p['symbol'] == symbol), 
                    0.0
                )
                # 更新本地持仓状态
                self.position = position_amt
                self.logger.info(f"持仓更新 | {symbol} 当前仓位: {position_amt}")
            except Exception as e:
                self.logger.error(f"持仓查询失败: {str(e)}")
                return
            # 检查持仓方向与信号是否冲突
            if self.position != 0:
                current_side = 'NONE'
                if self.position > 0:
                    current_side = 'LONG'
                if self.position < 0:
                    current_side = 'SHORT'
                # 方向冲突时先平仓
                if (current_side == 'LONG' and signal_info['signal'] != '做多') or \
                   (current_side == 'SHORT' and signal_info['signal'] != '做空'):
                    
                    # 平仓逻辑
                    close_success = close_existing_position(
                        symbol=symbol
                    )
                    if close_success:
                        self.position = 0
                        self.logger.info(f"冲突仓位已平仓 | {symbol} {self.position}")
                    else:
                        self.logger.warning("平仓失败，跳过本次交易")
                        return
                else:
                    return
            balance = self.binance_client.futures_account_balance()
            usdt_balance = float([b for b in balance if b['asset'] == 'USDT'][0]['balance'])
            
            # 计算下单数量（使用账户余额的30%）
            quantity = (8700) / price
            
            # 获取交易精度
            exchange_info = self.binance_client.futures_exchange_info()
            symbol_info = next(s for s in exchange_info['symbols'] if s['symbol'] == symbol)
            
            # 修改后的精度获取逻辑
            lot_size_filter = next(f for f in symbol_info['filters'] if f['filterType'] == 'LOT_SIZE')
            price_filter = next(f for f in symbol_info['filters'] if f['filterType'] == 'PRICE_FILTER')
            step_size = float(lot_size_filter['stepSize'])
            tick_size = float(price_filter['tickSize'])
            
            # 调整数量精度
            quantity = quantity - (quantity % step_size)
            quantity = round(quantity, 8)
            
            # 调整价格精度
            price = round(price - (price % tick_size), 8)
            take_profit = signal_info.get('take_profit', 0)
            stop_loss = signal_info.get('stop_loss', 0)
            stop_loss = round(stop_loss - (stop_loss % tick_size), 8)
            take_profit = round(take_profit - (take_profit % tick_size), 8)

            # 确定交易方向
            if signal_info['signal'] == '做多':
                side = 'BUY'
            elif signal_info['signal'] == '做空':
                side = 'SELL'
            else:
                print("HOLD 信号")
                return
            # 修改后的限价单检查逻辑
            if has_pending_limit_orders(symbol):
                now = datetime.now()
                current_hour = now.hour
                current_minute = now.minute
                
                # 每小时只触发一次，且在2分或4分时执行
                if current_minute in [2, 4] and current_hour != getattr(self, 'last_cleanup_hour', -1):
                    self.logger.warning(f"存在未成交限价单，执行强制平仓 | {symbol} (当前时间: {now.strftime('%H:%M')})")
                    close_existing_position(symbol)
                    self.last_cleanup_hour = current_hour  # 记录最后一次清理的小时
                    return
                else:
                    self.logger.warning(f"存在未成交限价单（已在本小时处理过） | {symbol}")
                    return
            success = place_order(
                symbol=symbol,
                side=side,
                quantity=quantity,
                price=price,
                stop_loss=stop_loss,
                take_profit=take_profit
            )

            if success:
                self.logger.info(f"订单提交成功 | {symbol} {side} {quantity}@{price}")
                # 更新本地持仓状态
                self.position = quantity if side == 'BUY' else -quantity
                self.entry_price = price
                self.trades.append({
                    'timestamp': datetime.now(),
                    '类型': '实盘-' + signal_info['signal'],
                    '价格': price,
                    '数量': quantity,
                    '止盈价': take_profit,
                    '止损价': stop_loss,
                    '信号来源': signal_type,
                    '持仓时间配置': self.holding_hours
                })
            else:
                self.logger.warning("订单提交失败")

        except Exception as e:
            self.logger.error(f"交易执行失败：{str(e)}", exc_info=True)
            # 失败后取消所有未完成订单
    
    def real_generate_report(self):
        """生成统一格式的回测报告"""
        if not self.positions:
            self.performance = {'error': 'No positions recorded'}
            return self.performance
        
        # 生成报告路径（使用回测时间范围）
        report_name = f"{self.backtest_start.strftime('%Y%m%d')}-{self.backtest_end.strftime('%Y%m%d')}_report.xlsx"
        report_path = os.path.join("回测报告", report_name)
        
        # 保存交易记录和持仓记录
        with pd.ExcelWriter(report_path, engine='openpyxl') as writer:
            pd.DataFrame(self.trades).to_excel(writer, sheet_name='交易明细', index=False)
            pd.DataFrame(self.positions).to_excel(writer, sheet_name='持仓记录', index=False)
        
        # 计算绩效指标（与常规回测保持一致）
        self.performance = {
            'start_date': self.backtest_start,
            'end_date': self.backtest_end,
            'final_equity': self.capital,
            'total_return': (self.capital - self.initial_capital) / self.initial_capital,
            'report_path': os.path.abspath(report_path)
        }
        return self.performance
    def _generate_report(self):
        """生成回测报告"""
        if not self.positions:
            self.performance = {'error': 'No positions recorded'}
            return

        # 生成报告路径（使用回测结束时间）
        report_path = "回测报告"
        os.makedirs(report_path, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        symbol = self.strategy.symbol.replace('/', '')
        trades_file = f"{report_path}/{symbol}_trades_{timestamp}.xlsx"
        print(f"数据已经保存到{symbol}_trades_{timestamp}.xlsx")
        # 仅保存交易明细
        with pd.ExcelWriter(trades_file, engine='openpyxl') as writer:
            trades_df = pd.DataFrame(self.trades)
            trades_df.to_excel(writer, sheet_name='交易明细', index=False)

        self.performance['report_file'] = trades_file
        generate_summary_report(trades_file)
        return self.performance