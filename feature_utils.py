import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import datetime
import json
plt.rcParams['font.sans-serif'] = ['SimHei']  # 设置中文字体
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
def calculate_rsi(series, period=14):
        """手动计算RSI指标"""
        delta = series.diff()
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)
        
        avg_gain = gain.rolling(period).mean()
        avg_loss = loss.rolling(period).mean()
        
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))
        return rsi

def calculate_atr(df, period=14):
    """手动计算ATR指标"""
    high = df['high']
    low = df['low']
    close = df['close']
    
    tr1 = high - low
    tr2 = (high - close.shift()).abs()
    tr3 = (low - close.shift()).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(period).mean()
    return atr

def calculate_macd(series, fast=12, slow=26, signal=9):
    """手动计算MACD指标"""
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd = ema_fast - ema_slow
    macd_signal = macd.ewm(span=signal, adjust=False).mean()
    return macd, macd_signal

def calculate_cci(high, low, close, period=20):
    """手动计算CCI指标"""
    tp = (high + low + close) / 3
    sma_tp = tp.rolling(period).mean()
    mad = tp.rolling(period).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    cci = (tp - sma_tp) / (0.015 * mad)
    return cci

def calculate_adx(high, low, close, period=14):
    """手动计算ADX指标"""
    # 转换输入为pandas Series
    high = pd.Series(high)
    low = pd.Series(low)
    close = pd.Series(close)
    
    # 计算方向运动
    up_move = high - high
    down_move = low - low
    
    # 将numpy数组转换为pandas Series
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0), index=high.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0), index=low.index)

    
    # 计算真实波幅
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low - close.shift()).abs()
    ], axis=1).max(axis=1)
    
    # 平滑处理
    plus_dm_smooth = plus_dm.rolling(period).sum()
    minus_dm_smooth = minus_dm.rolling(period).sum()
    tr_smooth = tr.rolling(period).sum()
    
    # 计算方向指数
    plus_di = 100 * (plus_dm_smooth / tr_smooth)
    minus_di = 100 * (minus_dm_smooth / tr_smooth)
    
    # 计算方向指数差值和和
    di_diff = (plus_di - minus_di).abs()
    di_sum = plus_di + minus_di
    
    # 计算ADX
    dx = 100 * (di_diff / di_sum)
    adx = dx.rolling(period).mean()
    return adx

def get_feature_columns():
    """统一管理所有特征列（与训练代码完全一致）"""
    return [
        'open', 'high', 'low', 'close', 'volume',
        'ma6', 'ma24', 'rsi_ma6',
        'atr', 'rsi', 'volume_ratio','macd_signal','macd',
        'price_change', 'price_change_abs', 'price_trend',
        'rsi_momentum', 'macd_histogram', 'distance_to_resistance', 'distance_to_support'
    ]

def get_feature_columns_input():
    """统一管理所有特征列（与训练代码完全一致）"""
    return [
        'ma6', 'ma24', 'rsi_ma6',
        'atr', 'rsi', 'volume_ratio','macd',
        'price_change', 'price_trend',
        'rsi_momentum', 'macd_histogram'
    ]

def generate_labels(data, future_window=4):
    """独立标签生成函数"""
    df = data.copy()
    # 使用未来窗口极值
    df['future_high'] = df['high'].rolling(future_window).max().shift(-future_window)
    df['future_low'] = df['low'].rolling(future_window).min().shift(-future_window)
    
    # 波动率阈值计算
    threshold_multiplier = 0.8
    threshold = df['atr'] / df['close'] * threshold_multiplier
    
    # 生成信号
    long_cond = df['future_high'] > df['close'] * (1 + threshold)
    short_cond = df['future_low'] < df['close'] * (1 - threshold)
    
    valid_signals = (long_cond | short_cond) & (df['future_high'].notnull())
    
    df['signal'] = 0
    df.loc[long_cond & valid_signals, 'signal'] = 1
    df.loc[short_cond & valid_signals, 'signal'] = 2

    # 生成止损止盈
    df['stop_loss'] = df['atr'].rolling(future_window).mean() * 1 / df['close']
    df['take_profit'] = df['atr'].rolling(future_window).mean() * 1.5 / df['close']
    
    return df[['signal', 'stop_loss', 'take_profit']]

def generate_labels_from_csv(df, future_window=4):
    """基于完整CSV数据生成标签（存储绝对收益率）"""
    labels = pd.DataFrame(index=df.index)
    
    # 计算未来价格变化
    future_close = df['close'].shift(-future_window)
    price_change = (future_close - df['close']) / df['close']
    
    # 生成信号（1: 做多，0: 做空）
    labels['signal'] = np.where(price_change > 0, 1, 0)
    
    # 存储绝对收益率
    labels['return_pct'] = np.abs(price_change)  # 修改为绝对值
    
    # 过滤无效数据
    valid_mask = (price_change != 0) & future_close.notnull()
    labels = labels[valid_mask]
    
    # 计算止损止盈（保持原有逻辑）
    labels['stop_loss'] = (df['close'] - df['low'].shift(-future_window).rolling(future_window).min()) / df['close']
    labels['take_profit'] = (df['high'].shift(-future_window).rolling(future_window).max() - df['close']) / df['close']
    
    return labels[['signal', 'stop_loss', 'take_profit', 'return_pct']].fillna(0)

def prepare_features(data, window_mode=False):

    # min_length = 72  # 与策略序列长度一致
    # if len(data) < min_length:
    #     raise ValueError(f"特征生成需要至少{min_length}根K线，当前输入: {len(data)}")
    """纯特征生成函数"""
    df = data.copy()
    df.index = pd.to_datetime(df.index)
    
    # === 技术指标计算 ===
    # 移动平均
    df['ma6'] = df['close'].rolling(6).mean()
    df['ma24'] = df['close'].rolling(24).mean()
    
    # 波动率特征
    df['atr'] = calculate_atr(df, 12)
    
    # 动量指标
    df['rsi'] = calculate_rsi(df['close'], 14)

    if window_mode:
        window_size = 24
        df['macd'] = df['close'].rolling(window=window_size, min_periods=window_size).apply(
            lambda x: calculate_macd(pd.Series(x))[0].iloc[-1]
        )
        df['macd_signal'] = df['close'].rolling(window=window_size, min_periods=window_size).apply(
            lambda x: calculate_macd(pd.Series(x))[1].iloc[-1]
        )
    else:
        macd, macd_signal = calculate_macd(df['close'])
        df['macd'] = macd
        df['macd_signal'] = macd_signal
    
    # 特征交叉
    df['rsi_ma6'] = df['rsi'] * df['ma6']
    # df['atr_macd'] = df['atr'] * df['macd']
    
    # 成交量特征
    df['volume_ratio'] = np.log(df['volume'] / df['volume'].rolling(6).mean() + 1e-6)
    

        # 价格变化特征
    df['price_change'] = df['close'].pct_change()
    df['price_change_abs'] = df['price_change'].abs()
    df['price_trend'] = df['price_change'].rolling(6).sum()

    # # 支撑阻力特征
    df['resistance_level'] = df['high'].rolling(24).max()
    df['support_level'] = df['low'].rolling(24).min()
    df['distance_to_resistance'] = (df['resistance_level'] - df['close']) / df['close']
    df['distance_to_support'] = (df['close'] - df['support_level']) / df['close']

    # # 动量确认特征
    df['rsi_momentum'] = df['rsi'] - df['rsi'].shift(3)
    df['macd_histogram'] = df['macd'] - df['macd_signal']

    return df[get_feature_columns()].dropna()  # 添加必要的原始列
    