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
        # K线形状特征
        'body_size', 'upper_shadow', 'lower_shadow', 
        'body_position', 'shadow_ratio', 'price_range',
        'hammer', 'hanging_man', 'doji', 'engulfing',
        'morning_star', 'evening_star', 'three_white_soldiers',
        'three_black_crows', 'piercing_line', 'dark_cloud_cover',
        'harami', 'inside_bar', 'outside_bar', 'marubozu',
        'spinning_top', 'tweezer_top', 'tweezer_bottom',
        'shooting_star', 'inverted_hammer', 'belt_hold'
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
    """纯特征生成函数"""
    df = data.copy()
    df.index = pd.to_datetime(df.index)
    
    # === K线形状特征计算 ===
    
    # 1. 基本K线形态特征
    df['body_size'] = (df['close'] - df['open']).abs() / df['close']  # 实体大小（相对）
    df['upper_shadow'] = (df['high'] - df[['open', 'close']].max(axis=1)) / df['close']  # 上影线比例
    df['lower_shadow'] = (df[['open', 'close']].min(axis=1) - df['low']) / df['close']  # 下影线比例
    df['body_position'] = (df['close'] - df['low']) / (df['high'] - df['low'] + 1e-6)  # 实体位置
    df['shadow_ratio'] = df['upper_shadow'] / (df['lower_shadow'] + 1e-6)  # 影线比例
    df['price_range'] = (df['high'] - df['low']) / df['close']  # 价格波动范围
    
    # 2. 单根K线形态识别
    # 锤子线
    df['hammer'] = ((df['lower_shadow'] > 2 * df['body_size']) & 
                   (df['upper_shadow'] < df['body_size'] * 0.3) &
                   (df['close'] > df['open'])).astype(int)
    
    # 上吊线
    df['hanging_man'] = ((df['lower_shadow'] > 2 * df['body_size']) & 
                        (df['upper_shadow'] < df['body_size'] * 0.3) &
                        (df['close'] < df['open'])).astype(int)
    
    # 十字星
    df['doji'] = (df['body_size'] < 0.001).astype(int)
    
    # 光头光脚阳线
    df['marubozu'] = ((df['upper_shadow'] < 0.001) & 
                     (df['lower_shadow'] < 0.001) &
                     (df['close'] > df['open'])).astype(int)
    
    # 纺锤线
    df['spinning_top'] = ((df['body_size'] < df['price_range'] * 0.3) &
                         (df['upper_shadow'] > df['body_size']) &
                         (df['lower_shadow'] > df['body_size'])).astype(int)
    
    # 射击之星
    df['shooting_star'] = ((df['upper_shadow'] > 2 * df['body_size']) &
                          (df['lower_shadow'] < df['body_size'] * 0.3) &
                          (df['close'] < df['open'])).astype(int)
    
    # 倒锤线
    df['inverted_hammer'] = ((df['upper_shadow'] > 2 * df['body_size']) &
                           (df['lower_shadow'] < df['body_size'] * 0.3) &
                           (df['close'] > df['open'])).astype(int)
    
    # 3. 多根K线组合形态（使用滚动窗口）
    # 吞没形态
    df['engulfing'] = ((df['close'] > df['open'].shift(1)) & 
                      (df['open'] < df['close'].shift(1)) &
                      (df['body_size'] > df['body_size'].shift(1) * 1.5)).astype(int)
    
    # 孕线形态
    df['harami'] = ((df['high'] < df['high'].shift(1)) &
                   (df['low'] > df['low'].shift(1)) &
                   (df['body_size'] < df['body_size'].shift(1) * 0.5)).astype(int)
    
    # 内部 bar
    df['inside_bar'] = ((df['high'] < df['high'].shift(1)) &
                       (df['low'] > df['low'].shift(1))).astype(int)
    
    # 外部 bar
    df['outside_bar'] = ((df['high'] > df['high'].shift(1)) &
                        (df['low'] < df['low'].shift(1))).astype(int)
    
    # 早晨之星（3根K线）
    df['morning_star'] = ((df['close'].shift(2) < df['open'].shift(2)) &  # 第一根阴线
                         (df['body_size'].shift(1) < df['body_size'].shift(2) * 0.3) &  # 第二根小实体
                         (df['close'] > df['open'].shift(2))).astype(int)  # 第三根阳线突破
    
    # 黄昏之星（3根K线）
    df['evening_star'] = ((df['close'].shift(2) > df['open'].shift(2)) &  # 第一根阳线
                         (df['body_size'].shift(1) < df['body_size'].shift(2) * 0.3) &  # 第二根小实体
                         (df['close'] < df['open'].shift(2))).astype(int)  # 第三根阴线突破
    
    # 三白兵
    df['three_white_soldiers'] = ((df['close'] > df['open']) &
                                 (df['close'].shift(1) > df['open'].shift(1)) &
                                 (df['close'].shift(2) > df['open'].shift(2)) &
                                 (df['close'] > df['close'].shift(1)) &
                                 (df['close'].shift(1) > df['close'].shift(2))).astype(int)
    
    # 三只乌鸦
    df['three_black_crows'] = ((df['close'] < df['open']) &
                              (df['close'].shift(1) < df['open'].shift(1)) &
                              (df['close'].shift(2) < df['open'].shift(2)) &
                              (df['close'] < df['close'].shift(1)) &
                              (df['close'].shift(1) < df['close'].shift(2))).astype(int)
    
    # 穿刺形态
    df['piercing_line'] = ((df['close'].shift(1) < df['open'].shift(1)) &  # 前一根阴线
                          (df['open'] < df['low'].shift(1)) &  # 开盘低于前低
                          (df['close'] > (df['open'].shift(1) + df['close'].shift(1)) / 2)).astype(int)  # 收盘超过前实体中点
    
    # 乌云盖顶
    df['dark_cloud_cover'] = ((df['close'].shift(1) > df['open'].shift(1)) &  # 前一根阳线
                             (df['open'] > df['high'].shift(1)) &  # 开盘高于前高
                             (df['close'] < (df['open'].shift(1) + df['close'].shift(1)) / 2)).astype(int)  # 收盘低于前实体中点
    
    # 镊子顶
    df['tweezer_top'] = ((df['high'] == df['high'].shift(1)) &
                        (df['close'] < df['open'])).astype(int)
    
    # 镊子底
    df['tweezer_bottom'] = ((df['low'] == df['low'].shift(1)) &
                           (df['close'] > df['open'])).astype(int)
    
    # 捉腰带线
    df['belt_hold'] = ((df['marubozu'] == 1) |  # 光头光脚
                      ((df['upper_shadow'] < 0.001) & (df['close'] > df['open'])) |  # 光头阳线
                      ((df['lower_shadow'] < 0.001) & (df['close'] < df['open']))).astype(int)  # 光脚阴线

    return df[get_feature_columns()].dropna()
    