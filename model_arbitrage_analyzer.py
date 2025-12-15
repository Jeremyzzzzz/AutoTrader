# -*- coding: utf-8 -*-
"""
加密货币相对强弱关系分析器
专注分析两个加密货币合约之间的强弱关系变化规律
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import os
from sklearn.linear_model import LinearRegression
# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号


class CryptoStrengthAnalyzer:
    """
    加密货币相对强弱关系分析器
    专注分析两个加密货币合约之间的强弱关系变化规律
    """
    
    def __init__(self, file1_path, file2_path, symbol1="BTC", symbol2="ETH", time_unit="15m", start_time=None):
        """
        初始化分析器
        
        Parameters:
        -----------
        file1_path : str
            第一个合约的Excel文件路径
        file2_path : str
            第二个合约的Excel文件路径
        symbol1 : str
            第一个合约的符号名称
        symbol2 : str
            第二个合约的符号名称
        time_unit : str
            数据时间单位，用于标签显示
        start_time : str or datetime, optional
            起始时间，格式为'YYYY-MM-DD HH:MM:SS'或datetime对象
        """
        self.file1_path = file1_path
        self.file2_path = file2_path
        self.symbol1 = symbol1
        self.symbol2 = symbol2
        self.time_unit = time_unit
        self.start_time = pd.to_datetime(start_time) if start_time else None
        self.data = None
        self.analysis_results = {}
        
        print(f"初始化分析器: {symbol1} vs {symbol2}")
        print(f"时间单位: {time_unit}")
        if self.start_time:
            print(f"起始时间: {self.start_time}")
    
    def load_data(self):
        """
        加载并预处理数据
        """
        print("正在加载数据...")
        
        try:
            # 加载第一个文件
            df1 = pd.read_excel(self.file1_path)
            df1['datetime'] = pd.to_datetime(df1['datetime'])
            
            # 如果设置了起始时间，过滤数据
            if self.start_time:
                df1 = df1[df1['datetime'] >= self.start_time]
            
            df1.set_index('datetime', inplace=True)
            df1 = df1[['open', 'high', 'low', 'close', 'volume']]
            df1.columns = [f'{self.symbol1}_{col}' for col in ['open', 'high', 'low', 'close', 'volume']]
            
            # 加载第二个文件
            df2 = pd.read_excel(self.file2_path)
            df2['datetime'] = pd.to_datetime(df2['datetime'])
            
            # 如果设置了起始时间，过滤数据
            if self.start_time:
                df2 = df2[df2['datetime'] >= self.start_time]
            
            df2.set_index('datetime', inplace=True)
            df2 = df2[['open', 'high', 'low', 'close', 'volume']]
            df2.columns = [f'{self.symbol2}_{col}' for col in ['open', 'high', 'low', 'close', 'volume']]
            
            # 合并数据，按时间对齐
            self.data = pd.concat([df1, df2], axis=1, join='inner')
            
            # 填充缺失值
            self.data = self.data.ffill().bfill().dropna()
            
            print(f"✓ 数据加载完成")
            print(f"  时间范围: {self.data.index.min()} 到 {self.data.index.max()}")
            print(f"  总数据点: {len(self.data)}")
            print(f"  列名: {list(self.data.columns)}")
            
            return self.data
            
        except Exception as e:
            print(f"✗ 数据加载失败: {e}")
            return None
    
    def calculate_relative_strength(self):
        """
        计算相对强度指标
        1. 价格比率 (Price Ratio)
        2. 对数价差 (Log Spread)
        3. 相对收益率差 (Return Differential)
        4. 相对强度指数 (Relative Strength Index)
        5. 涨跌幅同向概率指标
        6. 放大倍数指标 (基于96根K线的线性回归)
        """
        if self.data is None:
            self.load_data()
        
        data = self.data.copy()
        
        # 1. 价格比率: Symbol1 / Symbol2
        data['price_ratio'] = data[f'{self.symbol1}_close'] / data[f'{self.symbol2}_close']
        
        # 2. 对数价差: ln(Symbol1) - ln(Symbol2)
        data['log_spread'] = np.log(data[f'{self.symbol1}_close']) - np.log(data[f'{self.symbol2}_close'])
        
        # 3. 收益率计算
        data[f'{self.symbol1}_return'] = data[f'{self.symbol1}_close'].pct_change()
        data[f'{self.symbol2}_return'] = data[f'{self.symbol2}_close'].pct_change()
        
        # 4. 相对收益率差
        data['return_differential'] = data[f'{self.symbol1}_return'] - data[f'{self.symbol2}_return']
        
        # 5. 相对强度指标 (RSI风格)
        # 计算相对收益率的正负变化
        data['relative_gain'] = np.where(data['return_differential'] > 0, data['return_differential'], 0)
        data['relative_loss'] = np.where(data['return_differential'] < 0, abs(data['return_differential']), 0)
        
        # 计算平均增益和损失 (14周期)
        window = 14
        data['avg_gain'] = data['relative_gain'].rolling(window=window).mean()
        data['avg_loss'] = data['relative_loss'].rolling(window=window).mean()
        
        # 计算相对强弱 (RS) 和相对强度指数 (RSI)
        data['rs'] = data['avg_gain'] / data['avg_loss'].replace(0, np.nan)
        data['relative_strength_rsi'] = 100 - (100 / (1 + data['rs']))
        
        # 6. 移动平均线
        data['price_ratio_ma20'] = data['price_ratio'].rolling(window=20).mean()
        data['price_ratio_ma50'] = data['price_ratio'].rolling(window=50).mean()
        data['log_spread_ma20'] = data['log_spread'].rolling(window=20).mean()
        
        # 7. 布林带
        data['price_ratio_std20'] = data['price_ratio'].rolling(window=20).std()
        data['price_ratio_upper'] = data['price_ratio_ma20'] + 2 * data['price_ratio_std20']
        data['price_ratio_lower'] = data['price_ratio_ma20'] - 2 * data['price_ratio_std20']
        
        # 8. Z-score (标准化价差)
        data['log_spread_zscore'] = (data['log_spread'] - data['log_spread'].rolling(20).mean()) / data['log_spread'].rolling(20).std()
        
        # 9. 涨跌幅同向概率指标
        # 判断涨跌方向
        data[f'{self.symbol1}_direction'] = np.where(data[f'{self.symbol1}_return'] > 0, 1, 
                                                   np.where(data[f'{self.symbol1}_return'] < 0, -1, 0))
        data[f'{self.symbol2}_direction'] = np.where(data[f'{self.symbol2}_return'] > 0, 1, 
                                                   np.where(data[f'{self.symbol2}_return'] < 0, -1, 0))
        
        # 判断同向性
        data['same_direction'] = data[f'{self.symbol1}_direction'] == data[f'{self.symbol2}_direction']
        data['both_up'] = (data[f'{self.symbol1}_direction'] == 1) & (data[f'{self.symbol2}_direction'] == 1)
        data['both_down'] = (data[f'{self.symbol1}_direction'] == -1) & (data[f'{self.symbol2}_direction'] == -1)
        data['opposite_direction'] = data[f'{self.symbol1}_direction'] * data[f'{self.symbol2}_direction'] == -1
        data['one_flat'] = (data[f'{self.symbol1}_direction'] == 0) | (data[f'{self.symbol2}_direction'] == 0)
        
        # 计算滚动同向概率
        data['same_direction_prob_20'] = data['same_direction'].rolling(window=20).mean()
        data['same_direction_prob_50'] = data['same_direction'].rolling(window=50).mean()
        data['both_up_prob_20'] = data['both_up'].rolling(window=20).mean()
        data['both_down_prob_20'] = data['both_down'].rolling(window=20).mean()
        
        # 10. 放大倍数指标计算 (基于96根K线的线性回归)
        print("正在计算放大倍数指标...")
        amplification_factors = []
        strength_deviations = []
        expected_returns = []
        
        window_size = 96  # 96根K线窗口
        
        for i in range(window_size, len(data)):
            # 获取窗口内的数据
            btc_returns = data[f'{self.symbol2}_return'].iloc[i-window_size:i].values.reshape(-1, 1)
            coin_returns = data[f'{self.symbol1}_return'].iloc[i-window_size:i].values
            
            # 移除NaN值
            valid_idx = ~(np.isnan(btc_returns.flatten()) | np.isnan(coin_returns))
            btc_returns_valid = btc_returns[valid_idx]
            coin_returns_valid = coin_returns[valid_idx]
            
            if len(btc_returns_valid) < 10:  # 确保有足够的数据点
                amplification_factors.append(np.nan)
                strength_deviations.append(np.nan)
                expected_returns.append(np.nan)
                continue
            
            # 使用线性回归计算放大倍数 (beta系数)
            model = LinearRegression()
            model.fit(btc_returns_valid, coin_returns_valid)
            amplification_factor = model.coef_[0]
            
            # 计算当前周期的预期收益率和实际收益率
            current_btc_return = data[f'{self.symbol2}_return'].iloc[i]
            current_coin_return = data[f'{self.symbol1}_return'].iloc[i]
            
            # 预期收益率 = BTC收益率 * 放大倍数
            expected_return = current_btc_return * amplification_factor
            
            # 强弱偏差 = 实际收益率 - 预期收益率 (转换为百分比)
            strength_deviation = (current_coin_return - expected_return) * 100
            
            amplification_factors.append(amplification_factor)
            expected_returns.append(expected_return)
            strength_deviations.append(strength_deviation)
        
        # 填充前96个位置为NaN
        amplification_factors = [np.nan] * window_size + amplification_factors
        expected_returns = [np.nan] * window_size + expected_returns
        strength_deviations = [np.nan] * window_size + strength_deviations
        
        data['amplification_factor'] = amplification_factors
        data['expected_return'] = expected_returns
        data['strength_deviation'] = strength_deviations
        
        # 计算放大倍数的移动平均线
        data['amplification_factor_ma20'] = data['amplification_factor'].rolling(window=20).mean()
        data['amplification_factor_ma50'] = data['amplification_factor'].rolling(window=50).mean()
        
        # 计算强弱偏差的移动平均线
        data['strength_deviation_ma20'] = data['strength_deviation'].rolling(window=20).mean()
        
        self.data = data
        print("✓ 相对强度指标计算完成（含放大倍数指标）")
        
        return data
    
    def analyze_strength_relationship(self):
        """
        分析强弱关系模式
        """
        if self.data is None:
            self.calculate_relative_strength()
        
        data = self.data.copy()
        
        # 1. 基本统计
        basic_stats = {
            'price_ratio_mean': data['price_ratio'].mean(),
            'price_ratio_std': data['price_ratio'].std(),
            'price_ratio_min': data['price_ratio'].min(),
            'price_ratio_max': data['price_ratio'].max(),
            'log_spread_mean': data['log_spread'].mean(),
            'log_spread_std': data['log_spread'].std(),
            'return_differential_mean': data['return_differential'].mean(),
            'return_differential_std': data['return_differential'].std(),
        }
        
        # 2. 趋势分析
        # 计算价格比率的趋势（线性回归斜率）
        x = np.arange(len(data))
        y = data['price_ratio'].values
        slope = np.polyfit(x, y, 1)[0]
        
        # 判断长期趋势
        if slope > 0.0001:
            long_term_trend = f"{self.symbol1} 长期相对走强"
        elif slope < -0.0001:
            long_term_trend = f"{self.symbol2} 长期相对走强"
        else:
            long_term_trend = "无明显长期趋势"
        
        # 3. 强弱状态划分
        data['strength_status'] = np.where(
            data['relative_strength_rsi'] > 60, f'{self.symbol1}_强势',
            np.where(data['relative_strength_rsi'] < 40, f'{self.symbol2}_强势', '平衡')
        )
        
        # 4. 状态持续时间分析
        status_changes = (data['strength_status'] != data['strength_status'].shift(1))
        status_periods = []
        current_status = None
        start_idx = None
        
        for i in range(len(data)):
            if status_changes.iloc[i] or i == 0:
                if current_status is not None:
                    status_periods.append({
                        'status': current_status,
                        'duration': i - start_idx,
                        'start': data.index[start_idx],
                        'end': data.index[i-1]
                    })
                current_status = data['strength_status'].iloc[i]
                start_idx = i
        
        # 添加最后一个状态周期
        if current_status is not None:
            status_periods.append({
                'status': current_status,
                'duration': len(data) - start_idx,
                'start': data.index[start_idx],
                'end': data.index[-1]
            })
        
        # 4.1 状态持续时间统计分析
        status_duration_stats = {}
        all_statuses = [f'{self.symbol1}_强势', f'{self.symbol2}_强势', '平衡']
        
        for status in all_statuses:
            durations = [p['duration'] for p in status_periods if p['status'] == status]
            if durations:
                status_duration_stats[status] = {
                    'count': len(durations),
                    'total_duration': sum(durations),
                    'mean_duration': np.mean(durations),
                    'std_duration': np.std(durations),
                    'min_duration': min(durations),
                    'max_duration': max(durations),
                    'median_duration': np.median(durations),
                    'q25_duration': np.percentile(durations, 25),
                    'q75_duration': np.percentile(durations, 75),
                    'durations': durations  # 保留原始持续时间数据
                }
            else:
                status_duration_stats[status] = {
                    'count': 0,
                    'total_duration': 0,
                    'mean_duration': 0,
                    'std_duration': 0,
                    'min_duration': 0,
                    'max_duration': 0,
                    'median_duration': 0,
                    'q25_duration': 0,
                    'q75_duration': 0,
                    'durations': []
                }
        
        # 4.2 状态转换规律分析
        transition_patterns = []
        for i in range(1, len(status_periods)):
            prev_status = status_periods[i-1]['status']
            curr_status = status_periods[i]['status']
            prev_duration = status_periods[i-1]['duration']
            curr_duration = status_periods[i]['duration']
            
            transition_patterns.append({
                'from_status': prev_status,
                'to_status': curr_status,
                'from_duration': prev_duration,
                'to_duration': curr_duration,
                'transition_type': f"{prev_status} → {curr_status}"
            })
        
        # 4.3 状态持续时间分布分析
        # 按持续时间长度分类
        duration_categories = {
            '超短期(1-2周期)': [],
            '短期(3-5周期)': [],
            '中期(6-10周期)': [],
            '长期(11-20周期)': [],
            '超长期(20+周期)': []
        }
        
        for period in status_periods:
            duration = period['duration']
            if duration <= 2:
                duration_categories['超短期(1-2周期)'].append(period)
            elif duration <= 5:
                duration_categories['短期(3-5周期)'].append(period)
            elif duration <= 10:
                duration_categories['中期(6-10周期)'].append(period)
            elif duration <= 20:
                duration_categories['长期(11-20周期)'].append(period)
            else:
                duration_categories['超长期(20+周期)'].append(period)
        
        # 计算各类别的统计
        duration_category_stats = {}
        for category, periods in duration_categories.items():
            if periods:
                durations = [p['duration'] for p in periods]
                status_counts = {}
                for period in periods:
                    status = period['status']
                    status_counts[status] = status_counts.get(status, 0) + 1
                
                duration_category_stats[category] = {
                    'count': len(periods),
                    'mean_duration': np.mean(durations),
                    'status_distribution': status_counts,
                    'percentage': len(periods) / len(status_periods) * 100
                }
            else:
                duration_category_stats[category] = {
                    'count': 0,
                    'mean_duration': 0,
                    'status_distribution': {},
                    'percentage': 0
                }
        
        # 4.4 序列模式分析
        # 分析连续状态转换的模式
        sequence_patterns = []
        for i in range(len(status_periods) - 2):  # 分析3个连续状态
            pattern = [status_periods[i]['status'], status_periods[i+1]['status'], status_periods[i+2]['status']]
            sequence_patterns.append(' → '.join(pattern))
        
        # 统计最常见的序列模式
        from collections import Counter
        pattern_counter = Counter(sequence_patterns)
        top_patterns = pattern_counter.most_common(5)  # 取前5个最常见的模式
        
        # 5. 相关性分析
        corr_price = data[f'{self.symbol1}_close'].corr(data[f'{self.symbol2}_close'])
        corr_return = data[f'{self.symbol1}_return'].corr(data[f'{self.symbol2}_return'])
        
        # 6. 领先滞后分析（简单版）
        # 计算交叉相关系数
        max_lag = 10
        cross_corrs = []
        for lag in range(-max_lag, max_lag+1):
            if lag >= 0:
                corr = data[f'{self.symbol1}_return'].iloc[lag:].corr(
                    data[f'{self.symbol2}_return'].iloc[:-lag] if lag > 0 else data[f'{self.symbol2}_return']
                )
            else:
                corr = data[f'{self.symbol1}_return'].iloc[:lag].corr(
                    data[f'{self.symbol2}_return'].iloc[-lag:]
                )
            cross_corrs.append({'lag': lag, 'correlation': corr})
        
        # 找到最大相关性的滞后
        cross_corr_df = pd.DataFrame(cross_corrs)
        max_corr_row = cross_corr_df.loc[cross_corr_df['correlation'].abs().idxmax()]
        
        if max_corr_row['lag'] > 0:
            lead_lag = f"{self.symbol1} 领先 {self.symbol2} {abs(max_corr_row['lag'])}个周期"
        elif max_corr_row['lag'] < 0:
            lead_lag = f"{self.symbol2} 领先 {self.symbol1} {abs(max_corr_row['lag'])}个周期"
        else:
            lead_lag = "无明显领先滞后关系"
        
        # 7. 涨跌幅同向概率分析
        # 计算整体同向概率
        same_direction_prob = data['same_direction'].mean() * 100
        both_up_prob = data['both_up'].mean() * 100
        both_down_prob = data['both_down'].mean() * 100
        opposite_direction_prob = data['opposite_direction'].mean() * 100
        one_flat_prob = data['one_flat'].mean() * 100
        
        # 计算滚动同向概率的统计
        same_direction_prob_20_mean = data['same_direction_prob_20'].mean() * 100
        same_direction_prob_50_mean = data['same_direction_prob_50'].mean() * 100
        same_direction_prob_std = data['same_direction_prob_20'].std() * 100
        
         # 8. 交易信号统计和回测
        # 当Z-score超过±2时产生信号
        signals = []
        for i in range(1, len(data)):
            zscore = data['log_spread_zscore'].iloc[i]
            prev_zscore = data['log_spread_zscore'].iloc[i-1]
            
            if prev_zscore < 2 and zscore >= 2:
                signals.append({
                    'time': data.index[i],
                    'type': f'{self.symbol1}_超买_相对_{self.symbol2}',
                    'zscore': zscore
                })
            elif prev_zscore > -2 and zscore <= -2:
                signals.append({
                    'time': data.index[i],
                    'type': f'{self.symbol1}_超卖_相对_{self.symbol2}',
                    'zscore': zscore
                })
        
        # 执行回测
        signal_performance = self._backtest_signals(data)
        
        # 9. 放大倍数分析
        amplification_data = data['amplification_factor'].dropna()
        if len(amplification_data) > 0:
            amplification_analysis = {
                'mean': amplification_data.mean(),
                'std': amplification_data.std(),
                'min': amplification_data.min(),
                'max': amplification_data.max(),
                'median': amplification_data.median(),
                'ma20_mean': data['amplification_factor_ma20'].mean(),
                'ma50_mean': data['amplification_factor_ma50'].mean()
            }
        else:
            amplification_analysis = {}
        
        # 10. 强弱偏差分析
        deviation_data = data['strength_deviation'].dropna()
        if len(deviation_data) > 0:
            # 计算正负偏差比例
            positive_deviation_ratio = (deviation_data > 0).mean() * 100
            negative_deviation_ratio = (deviation_data < 0).mean() * 100
            
            # 计算强弱周期比例
            strong_period_ratio = (deviation_data > 0).mean() * 100
            weak_period_ratio = (deviation_data < 0).mean() * 100
            
            strength_deviation_analysis = {
                'mean': deviation_data.mean(),
                'std': deviation_data.std(),
                'positive_ratio': positive_deviation_ratio,
                'negative_ratio': negative_deviation_ratio,
                'strong_period_ratio': strong_period_ratio,
                'weak_period_ratio': weak_period_ratio,
                'ma20_mean': data['strength_deviation_ma20'].mean()
            }
        else:
            strength_deviation_analysis = {}
        
        # 汇总分析结果
        self.analysis_results = {
            'basic_stats': basic_stats,
            'long_term_trend': long_term_trend,
            'strength_status': {
                'status_counts': data['strength_status'].value_counts().to_dict(),
                'status_periods': status_periods,
                'duration_statistics': status_duration_stats,
                'transition_patterns': transition_patterns,
                'duration_category_stats': duration_category_stats,
                'top_sequence_patterns': top_patterns
            },
            'correlation_analysis': {
                'price_correlation': corr_price,
                'return_correlation': corr_return,
                'lead_lag_relationship': lead_lag,
                'max_cross_correlation': max_corr_row.to_dict()
            },
            'directional_probability_analysis': {
                'same_direction_prob': same_direction_prob,
                'both_up_prob': both_up_prob,
                'both_down_prob': both_down_prob,
                'opposite_direction_prob': opposite_direction_prob,
                'one_flat_prob': one_flat_prob,
                'same_direction_prob_20_mean': same_direction_prob_20_mean,
                'same_direction_prob_50_mean': same_direction_prob_50_mean,
                'same_direction_prob_std': same_direction_prob_std
            },
            'signal_analysis': {
                'total_signals': len(signals),
                'signals': signals,
                'buy_signals': len([s for s in signals if '超卖' in s['type']]),
                'sell_signals': len([s for s in signals if '超买' in s['type']]),
                'signal_performance': signal_performance  # 添加回测性能数据
            },
            'amplification_analysis': amplification_analysis,
            'strength_deviation_analysis': strength_deviation_analysis
        }
        
        print("✓ 强弱关系分析完成（含放大倍数分析）")
        return self.analysis_results
    
    def _backtest_signals(self, data):
        """
        简单回测交易信号
        """
        if 'log_spread_zscore' not in data.columns:
            return {}
        
        # 模拟交易
        positions = []
        current_position = None
        entry_price_ratio = None
        
        for i in range(len(data)):
            zscore = data['log_spread_zscore'].iloc[i]
            
            # 开仓信号
            if current_position is None:
                if zscore <= -2:  # Symbol1超卖，做多Symbol1/做空Symbol2
                    current_position = 'long_s1_short_s2'
                    entry_price_ratio = data['price_ratio'].iloc[i]
                    positions.append({
                        'entry_time': data.index[i],
                        'position': current_position,
                        'entry_ratio': entry_price_ratio,
                        'entry_zscore': zscore
                    })
                elif zscore >= 2:  # Symbol1超买，做空Symbol1/做多Symbol2
                    current_position = 'short_s1_long_s2'
                    entry_price_ratio = data['price_ratio'].iloc[i]
                    positions.append({
                        'entry_time': data.index[i],
                        'position': current_position,
                        'entry_ratio': entry_price_ratio,
                        'entry_zscore': zscore
                    })
            
            # 平仓信号
            elif current_position is not None:
                current_zscore = data['log_spread_zscore'].iloc[i]
                
                # 平仓条件：Z-score回归到0附近
                if current_position == 'long_s1_short_s2' and current_zscore >= 0:
                    positions[-1]['exit_time'] = data.index[i]
                    positions[-1]['exit_ratio'] = data['price_ratio'].iloc[i]
                    positions[-1]['exit_zscore'] = current_zscore
                    positions[-1]['pnl'] = (data['price_ratio'].iloc[i] - entry_price_ratio) / entry_price_ratio
                    current_position = None
                    
                elif current_position == 'short_s1_long_s2' and current_zscore <= 0:
                    positions[-1]['exit_time'] = data.index[i]
                    positions[-1]['exit_ratio'] = data['price_ratio'].iloc[i]
                    positions[-1]['exit_zscore'] = current_zscore
                    positions[-1]['pnl'] = (entry_price_ratio - data['price_ratio'].iloc[i]) / entry_price_ratio
                    current_position = None
        
        # 计算绩效
        if positions:
            positions_df = pd.DataFrame(positions)
            if 'pnl' in positions_df.columns:
                win_trades = positions_df[positions_df['pnl'] > 0]
                lose_trades = positions_df[positions_df['pnl'] <= 0]
                
                performance = {
                    'total_trades': len(positions_df),
                    'win_trades': len(win_trades),
                    'lose_trades': len(lose_trades),
                    'win_rate': len(win_trades) / len(positions_df) * 100 if len(positions_df) > 0 else 0,
                    'total_pnl': positions_df['pnl'].sum() * 100,  # 百分比
                    'avg_pnl': positions_df['pnl'].mean() * 100,
                    'max_pnl': positions_df['pnl'].max() * 100,
                    'min_pnl': positions_df['pnl'].min() * 100,
                    'sharpe_ratio': positions_df['pnl'].mean() / positions_df['pnl'].std() if positions_df['pnl'].std() > 0 else 0
                }
            else:
                performance = {'total_trades': len(positions_df), 'win_rate': 0}
        else:
            performance = {'total_trades': 0, 'win_rate': 0}
        
        return performance
    
    def visualize_analysis(self):
        """
        生成可视化图表
        """
        if self.data is None or len(self.analysis_results) == 0:
            print("请先运行分析")
            return
        
        data = self.data.copy()
        results = self.analysis_results
        
        # 创建大图
        fig = plt.figure(figsize=(20, 24))
        
        # 1. 价格比率和布林带
        ax1 = plt.subplot(5, 2, 1)
        ax1.plot(data.index, data['price_ratio'], label='价格比率', color='blue', alpha=0.7)
        ax1.plot(data.index, data['price_ratio_ma20'], label='20周期均线', color='red', alpha=0.8, linewidth=1.5)
        ax1.fill_between(data.index, data['price_ratio_upper'], data['price_ratio_lower'], 
                        alpha=0.2, color='gray', label='布林带(±2σ)')
        ax1.set_title(f'{self.symbol1}/{self.symbol2} 价格比率分析')
        ax1.set_ylabel('价格比率')
        ax1.legend(loc='upper left')
        ax1.grid(True, alpha=0.3)
        
        # 2. 对数价差和Z-score
        ax2 = plt.subplot(5, 2, 2)
        ax2.plot(data.index, data['log_spread'], label='对数价差', color='green', alpha=0.7)
        ax2.plot(data.index, data['log_spread_ma20'], label='20周期均线', color='orange', alpha=0.8, linewidth=1.5)
        ax2.set_title(f'{self.symbol1}/{self.symbol2} 对数价差')
        ax2.set_ylabel('对数价差')
        ax2.legend(loc='upper left')
        ax2.grid(True, alpha=0.3)
        
        ax2_twin = ax2.twinx()
        ax2_twin.plot(data.index, data['log_spread_zscore'], label='Z-score', color='purple', alpha=0.6, linewidth=1)
        ax2_twin.axhline(y=2, color='red', linestyle='--', alpha=0.5, label='+2σ')
        ax2_twin.axhline(y=-2, color='green', linestyle='--', alpha=0.5, label='-2σ')
        ax2_twin.axhline(y=0, color='black', linestyle='-', alpha=0.3)
        ax2_twin.set_ylabel('Z-score')
        ax2_twin.legend(loc='upper right')
        
        # 3. 相对强度RSI
        ax3 = plt.subplot(5, 2, 3)
        ax3.plot(data.index, data['relative_strength_rsi'], label='相对强度RSI', color='darkorange', linewidth=1.5)
        ax3.axhline(y=70, color='red', linestyle='--', alpha=0.5, label='超买线(70)')
        ax3.axhline(y=30, color='green', linestyle='--', alpha=0.5, label='超卖线(30)')
        ax3.axhline(y=50, color='gray', linestyle='-', alpha=0.3, label='中性线')
        ax3.fill_between(data.index, 30, 70, alpha=0.1, color='yellow')
        ax3.set_title(f'{self.symbol1} 相对 {self.symbol2} 的强度RSI')
        ax3.set_ylabel('RSI值')
        ax3.set_ylim(0, 100)
        ax3.legend(loc='upper left')
        ax3.grid(True, alpha=0.3)
        
        # 4. 涨跌幅同向概率
        ax4 = plt.subplot(5, 2, 4)
        ax4.plot(data.index, data['same_direction_prob_20'] * 100, label='20周期同向概率', color='blue', linewidth=1.5)
        ax4.plot(data.index, data['same_direction_prob_50'] * 100, label='50周期同向概率', color='red', linewidth=1.5, alpha=0.7)
        ax4.axhline(y=50, color='gray', linestyle='--', alpha=0.5, label='随机水平(50%)')
        ax4.set_title('涨跌幅同向概率分析')
        ax4.set_ylabel('同向概率 (%)')
        ax4.set_ylim(0, 100)
        ax4.legend(loc='upper left')
        ax4.grid(True, alpha=0.3)
        
        # 5. 强弱状态分布
        ax5 = plt.subplot(5, 2, 5)
        status_counts = results['strength_status']['status_counts']
        colors = ['green' if f'{self.symbol1}' in k else 'red' if f'{self.symbol2}' in k else 'gray' for k in status_counts.keys()]
        bars = ax5.bar(status_counts.keys(), status_counts.values(), color=colors, alpha=0.7)
        ax5.set_title('强弱状态分布')
        ax5.set_ylabel('出现次数')
        
        # 在柱子上添加数值
        for bar in bars:
            height = bar.get_height()
            ax5.text(bar.get_x() + bar.get_width()/2., height + max(status_counts.values())*0.01,
                    f'{height}', ha='center', va='bottom', fontsize=9)
        
        # 6. 涨跌幅方向分布
        ax6 = plt.subplot(5, 2, 6)
        direction_probs = results['directional_probability_analysis']
        direction_labels = ['同向', '同涨', '同跌', '异向', '一方平盘']
        direction_values = [
            direction_probs['same_direction_prob'],
            direction_probs['both_up_prob'],
            direction_probs['both_down_prob'],
            direction_probs['opposite_direction_prob'],
            direction_probs['one_flat_prob']
        ]
        colors = ['blue', 'green', 'red', 'orange', 'gray']
        bars = ax6.bar(direction_labels, direction_values, color=colors, alpha=0.7)
        ax6.set_title('涨跌幅方向分布')
        ax6.set_ylabel('概率 (%)')
        
        # 在柱子上添加数值
        for bar in bars:
            height = bar.get_height()
            ax6.text(bar.get_x() + bar.get_width()/2., height + 1,
                    f'{height:.1f}%', ha='center', va='bottom', fontsize=9)
        
        # 7. 收益率差分布
        ax7 = plt.subplot(5, 2, 7)
        ax7.hist(data['return_differential'].dropna(), bins=100, alpha=0.7, color='skyblue', edgecolor='black')
        ax7.axvline(x=0, color='red', linestyle='--', alpha=0.7)
        ax7.set_title(f'{self.symbol1} - {self.symbol2} 收益率差分布')
        ax7.set_xlabel('收益率差')
        ax7.set_ylabel('频率')
        ax7.grid(True, alpha=0.3)
        
        # 8. 价格比率分布
        ax8 = plt.subplot(5, 2, 8)
        ax8.hist(data['price_ratio'].dropna(), bins=100, alpha=0.7, color='lightgreen', edgecolor='black')
        mean_ratio = data['price_ratio'].mean()
        ax8.axvline(x=mean_ratio, color='red', linestyle='--', alpha=0.7, label=f'均值: {mean_ratio:.4f}')
        ax8.set_title('价格比率分布')
        ax8.set_xlabel('价格比率')
        ax8.set_ylabel('频率')
        ax8.legend()
        ax8.grid(True, alpha=0.3)
        
        # 9. 滚动相关性
        ax9 = plt.subplot(5, 2, 9)
        rolling_corr = data[f'{self.symbol1}_return'].rolling(window=50).corr(data[f'{self.symbol2}_return'])
        ax9.plot(data.index, rolling_corr, label='50周期滚动相关性', color='purple', linewidth=1.5)
        ax9.axhline(y=0.7, color='green', linestyle='--', alpha=0.5, label='强相关(>0.7)')
        ax9.axhline(y=0.3, color='orange', linestyle='--', alpha=0.5, label='中等相关(>0.3)')
        ax9.axhline(y=0, color='black', linestyle='-', alpha=0.3)
        ax9.set_title('滚动相关性分析')
        ax9.set_ylabel('相关性系数')
        ax9.set_ylim(-1, 1)
        ax9.legend(loc='upper left')
        ax9.grid(True, alpha=0.3)
        
        # 10. 信号标记
        ax10 = plt.subplot(5, 2, 10)
        
        # 找出信号点
        buy_signals = []
        sell_signals = []
        
        for i in range(1, len(data)):
            zscore = data['log_spread_zscore'].iloc[i]
            prev_zscore = data['log_spread_zscore'].iloc[i-1]
            
            if prev_zscore > -2 and zscore <= -2:
                buy_signals.append((data.index[i], data['price_ratio'].iloc[i]))
            elif prev_zscore < 2 and zscore >= 2:
                sell_signals.append((data.index[i], data['price_ratio'].iloc[i]))
        
        # 绘制价格比率和信号
        ax10.plot(data.index, data['price_ratio'], label='价格比率', color='blue', alpha=0.5, linewidth=1)
        
        if buy_signals:
            buy_times, buy_ratios = zip(*buy_signals)
            ax10.scatter(buy_times, buy_ratios, color='green', s=50, marker='^', 
                       label=f'{self.symbol1}超买信号', alpha=0.7)
        
        if sell_signals:
            sell_times, sell_ratios = zip(*sell_signals)
            ax10.scatter(sell_times, sell_ratios, color='red', s=50, marker='v', 
                       label=f'{self.symbol1}超卖信号', alpha=0.7)
        
        ax10.set_title('交易信号标记')
        ax10.set_ylabel('价格比率')
        ax10.legend(loc='upper left')
        ax10.grid(True, alpha=0.3)
        
        plt.suptitle(f'{self.symbol1} vs {self.symbol2} 相对强弱关系全面分析（含涨跌幅同向概率）', fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.show()
        
        # 打印分析摘要
        self._print_analysis_summary(results)
        
        return fig
    
    def _print_analysis_summary(self, results):
        """
        打印分析摘要，包含状态持续时间统计
        """
        if not hasattr(self, 'analysis_results') or self.analysis_results is None:
            print("尚未进行分析，请先运行 analyze_strength_relationship()")
            return
        
        print("=" * 80)
        print(f" {self.symbol1} vs {self.symbol2} 相对强弱关系分析摘要 ")
        print("=" * 80)
        
        # 基本统计
        print("\n1. 基本统计:")
        basic_stats = self.analysis_results['basic_stats']
        print(f"   价格比率均值: {basic_stats['price_ratio_mean']:.6f}")
        print(f"   价格比率标准差: {basic_stats['price_ratio_std']:.6f}")
        print(f"   对数价差均值: {basic_stats['log_spread_mean']:.6f}")
        print(f"   收益率差均值: {basic_stats['return_differential_mean']:.6f}")
        
        # 趋势分析
        print(f"\n2. 趋势分析:")
        print(f"   {self.analysis_results['long_term_trend']}")
        
        # 相关性分析
        corr_analysis = self.analysis_results['correlation_analysis']
        print(f"\n3. 相关性分析:")
        print(f"   价格相关性: {corr_analysis['price_correlation']:.4f}")
        print(f"   收益率相关性: {corr_analysis['return_correlation']:.4f}")
        print(f"   {corr_analysis['lead_lag_relationship']}")
        
        # 涨跌幅同向概率分析
        dir_prob = self.analysis_results['directional_probability_analysis']
        print(f"\n4. 涨跌幅同向概率分析:")
        print(f"   同向概率: {dir_prob['same_direction_prob']:.1f}%")
        print(f"   同涨概率: {dir_prob['both_up_prob']:.1f}%")
        print(f"   同跌概率: {dir_prob['both_down_prob']:.1f}%")
        print(f"   异向概率: {dir_prob['opposite_direction_prob']:.1f}%")
        
        # 强弱状态分布
        status_counts = self.analysis_results['strength_status']['status_counts']
        print(f"\n5. 强弱状态分布:")
        total_count = sum(status_counts.values())
        for status, count in status_counts.items():
            percentage = (count / total_count) * 100
            print(f"   {status}: {count}次 ({percentage:.1f}%)")
        
        # 状态持续时间统计
        duration_stats = self.analysis_results['strength_status']['duration_statistics']
        print(f"\n6. 状态持续时间统计:")
        for status, stats in duration_stats.items():
            if stats['count'] > 0:
                print(f"   {status}:")
                print(f"     出现次数: {stats['count']}次")
                print(f"     平均持续时间: {stats['mean_duration']:.1f}周期")
                print(f"     持续时间标准差: {stats['std_duration']:.1f}")
                print(f"     最短持续时间: {stats['min_duration']}周期")
                print(f"     最长持续时间: {stats['max_duration']}周期")
                print(f"     中位数持续时间: {stats['median_duration']:.1f}周期")
                print(f"     25%分位数: {stats['q25_duration']:.1f}周期")
                print(f"     75%分位数: {stats['q75_duration']:.1f}周期")
        
        # 持续时间类别分布
        category_stats = self.analysis_results['strength_status']['duration_category_stats']
        print(f"\n7. 持续时间类别分布:")
        for category, stats in category_stats.items():
            if stats['count'] > 0:
                print(f"   {category}: {stats['count']}次 ({stats['percentage']:.1f}%)")
                if stats['status_distribution']:
                    dist_str = ", ".join([f"{k}:{v}" for k, v in stats['status_distribution'].items()])
                    print(f"     状态分布: {dist_str}")
        
        # 最常见的序列模式
        top_patterns = self.analysis_results['strength_status']['top_sequence_patterns']
        if top_patterns:
            print(f"\n8. 最常见的状态序列模式:")
            for pattern, count in top_patterns:
                print(f"   {pattern}: {count}次")
        
        # 交易信号统计
        signal_analysis = self.analysis_results['signal_analysis']
        print(f"\n9. 交易信号统计:")
        print(f"   总信号数: {signal_analysis['total_signals']}")
        print(f"   买入信号 ({self.symbol1}超卖): {signal_analysis['buy_signals']}")
        print(f"   卖出信号 ({self.symbol1}超买): {signal_analysis['sell_signals']}")
        
        # 放大倍数分析
        if 'amplification_analysis' in self.analysis_results and self.analysis_results['amplification_analysis']:
            amp_analysis = self.analysis_results['amplification_analysis']
            print(f"\n10. 放大倍数分析:")
            print(f"   均值: {amp_analysis['mean']:.4f}")
            print(f"   标准差: {amp_analysis['std']:.4f}")
            print(f"   最小值: {amp_analysis['min']:.4f}")
            print(f"   最大值: {amp_analysis['max']:.4f}")
            print(f"   中位数: {amp_analysis['median']:.4f}")
            print(f"   20周期均线: {amp_analysis['ma20_mean']:.4f}")
            print(f"   50周期均线: {amp_analysis['ma50_mean']:.4f}")
        
        # 强弱偏差分析
        if 'strength_deviation_analysis' in self.analysis_results and self.analysis_results['strength_deviation_analysis']:
            dev_analysis = self.analysis_results['strength_deviation_analysis']
            print(f"\n11. 强弱偏差分析:")
            print(f"   均值: {dev_analysis['mean']:.4f}%")
            print(f"   标准差: {dev_analysis['std']:.4f}%")
            print(f"   正偏差比例: {dev_analysis['positive_ratio']:.1f}%")
            print(f"   负偏差比例: {dev_analysis['negative_ratio']:.1f}%")
            print(f"   强势周期比例: {dev_analysis['strong_period_ratio']:.1f}%")
            print(f"   弱势周期比例: {dev_analysis['weak_period_ratio']:.1f}%")
            print(f"   20周期均线: {dev_analysis['ma20_mean']:.4f}%")
        
        print("=" * 80)
    
    def generate_detailed_report(self, output_path=None):
        """
        生成详细分析报告（Excel格式）
        """
        if self.data is None or len(self.analysis_results) == 0:
            print("请先运行分析")
            return
        
        if output_path is None:
            output_path = f"{self.symbol1}_{self.symbol2}_强弱关系分析报告.xlsx"
        
        try:
            with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
                # 1. 基本统计数据
                basic_stats_df = pd.DataFrame([self.analysis_results['basic_stats']])
                basic_stats_df.to_excel(writer, sheet_name='基本统计', index=False)
                
                # 2. 趋势分析
                trend_df = pd.DataFrame([{'long_term_trend': self.analysis_results['long_term_trend']}])
                trend_df.to_excel(writer, sheet_name='趋势分析', index=False)
                
                # 3. 强弱状态
                if 'status_periods' in self.analysis_results['strength_status']:
                    status_df = pd.DataFrame(self.analysis_results['strength_status']['status_periods'])
                    if not status_df.empty:
                        status_df.to_excel(writer, sheet_name='强弱状态记录', index=False)
                
                # 4. 相关性分析
                corr_df = pd.DataFrame([self.analysis_results['correlation_analysis']])
                corr_df.to_excel(writer, sheet_name='相关性分析', index=False)
                
                # 5. 同向概率分析
                direction_df = pd.DataFrame([self.analysis_results['directional_probability_analysis']])
                direction_df.to_excel(writer, sheet_name='同向概率分析', index=False)
                
                # 6. 信号分析
                if 'signal_performance' in self.analysis_results['signal_analysis']:
                    signal_df = pd.DataFrame([self.analysis_results['signal_analysis']['signal_performance']])
                    signal_df.to_excel(writer, sheet_name='信号回测', index=False)
                
                # 7. 放大倍数分析
                if 'amplification_analysis' in self.analysis_results and self.analysis_results['amplification_analysis']:
                    amp_df = pd.DataFrame([self.analysis_results['amplification_analysis']])
                    amp_df.to_excel(writer, sheet_name='放大倍数分析', index=False)
                
                # 8. 强弱偏差分析
                if 'strength_deviation_analysis' in self.analysis_results and self.analysis_results['strength_deviation_analysis']:
                    dev_df = pd.DataFrame([self.analysis_results['strength_deviation_analysis']])
                    dev_df.to_excel(writer, sheet_name='强弱偏差分析', index=False)
                
                # 9. 原始数据（前1000行）
                self.data.head(1000).to_excel(writer, sheet_name='数据样本')
            
            print(f"✓ 详细报告已保存至: {output_path}")
            return output_path
            
        except Exception as e:
            print(f"生成报告时出错: {e}")
            # 创建至少一个可见的工作表
            with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
                # 创建基本统计表
                basic_stats_df = pd.DataFrame([{'error': str(e), 'message': '报告生成失败，请检查分析结果结构'}])
                basic_stats_df.to_excel(writer, sheet_name='错误信息', index=False)
                
                # 创建数据样本表
                if self.data is not None:
                    self.data.head(100).to_excel(writer, sheet_name='数据样本')
            
            print(f"✓ 错误报告已保存至: {output_path}")
            return output_path
    
    def run_comprehensive_analysis(self):
        """
        执行全面分析
        """
        print("="*80)
        print(f"开始 {self.symbol1} vs {self.symbol2} 全面分析")
        print("="*80)
        
        # 1. 加载数据
        self.load_data()
        
        # 2. 计算相对强度指标
        self.calculate_relative_strength()
        
        # 3. 分析强弱关系
        results = self.analyze_strength_relationship()
        
        # 4. 可视化
        self.visualize_analysis()
        
        # 5. 生成报告
        report_path = self.generate_detailed_report()
        
        print("\n" + "="*80)
        print("分析完成！")
        print("="*80)
        
        return results, self.data


# 使用示例
def main():
    """
    主函数 - 使用示例
    请根据实际情况修改文件路径
    """
    # 文件路径 - 修改为你的实际文件路径
    file1_path = r"C:\Users\mazhao\Desktop\MAutoTrader\回测结果训练集\BTC_USDT_USDT\BTC_USDT_USDT_15m.xlsx"
    file2_path = r"C:\Users\mazhao\Desktop\MAutoTrader\回测结果训练集\ETH_USDT_USDT\ETH_USDT_USDT_15m.xlsx"
    
    # 创建分析器实例
    analyzer = CryptoStrengthAnalyzer(
        file1_path=file1_path,
        file2_path=file2_path,
        symbol1="BTC",
        symbol2="ETH",
        time_unit="15m",
        start_time="2022-01-01 00:00:00"  # 从2020年7月10日09:00开始分析
    )
    
    # 执行全面分析
    results, data = analyzer.run_comprehensive_analysis()
    
    # 可以进一步访问分析结果
    print("\n关键分析结果:")
    print(f"1. 长期趋势: {results['trend_analysis']['long_term_trend']}")
    print(f"2. 价格相关性: {results['correlation_analysis']['price_correlation']:.4f}")
    print(f"3. {results['correlation_analysis']['lead_lag_relationship']}")
    
    # 返回分析结果和数据
    return analyzer, results, data


# 高级分析功能（可选）
class AdvancedStrengthAnalyzer(CryptoStrengthAnalyzer):
    """
    高级相对强弱分析器
    增加更多统计分析功能
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
    
    def analyze_regime_switching(self):
        """
        分析强弱关系的状态转换
        使用马尔可夫链分析状态转换概率
        """
        if self.data is None:
            self.calculate_relative_strength()
        
        data = self.data.copy()
        
        # 定义状态
        data['regime'] = pd.cut(data['relative_strength_rsi'], 
                               bins=[0, 30, 40, 60, 70, 100],
                               labels=[f'{self.symbol2}_极强', f'{self.symbol2}_强', 
                                       '平衡', f'{self.symbol1}_强', f'{self.symbol1}_极强'])
        
        # 计算状态转移矩阵
        regimes = data['regime'].dropna()
        transition_counts = pd.crosstab(regimes.shift(-1), regimes, normalize='columns')
        
        # 计算平均持续时间
        regime_durations = []
        current_regime = None
        duration = 0
        
        for regime in regimes:
            if regime != current_regime:
                if current_regime is not None:
                    regime_durations.append({'regime': current_regime, 'duration': duration})
                current_regime = regime
                duration = 1
            else:
                duration += 1
        
        if current_regime is not None:
            regime_durations.append({'regime': current_regime, 'duration': duration})
        
        regime_stats = pd.DataFrame(regime_durations).groupby('regime')['duration'].agg(['mean', 'std', 'count'])
        
        return {
            'transition_matrix': transition_counts,
            'regime_statistics': regime_stats,
            'current_regime': regimes.iloc[-1] if len(regimes) > 0 else None
        }
    
    def find_optimal_trading_thresholds(self):
        """
        寻找最优交易阈值
        通过网格搜索寻找最佳的Z-score阈值
        """
        if self.data is None:
            self.calculate_relative_strength()
        
        data = self.data.copy()
        
        # 网格搜索参数
        entry_thresholds = np.arange(1.0, 3.0, 0.2)
        exit_thresholds = np.arange(0.0, 1.0, 0.2)
        
        results = []
        
        for entry in entry_thresholds:
            for exit in exit_thresholds:
                if exit >= entry:
                    continue
                
                # 模拟交易
                pnls = []
                position = None
                entry_price = None
                
                for i in range(len(data)):
                    zscore = data['log_spread_zscore'].iloc[i]
                    
                    if position is None:
                        if zscore <= -entry:  # 做多信号
                            position = 'long'
                            entry_price = data['price_ratio'].iloc[i]
                        elif zscore >= entry:  # 做空信号
                            position = 'short'
                            entry_price = data['price_ratio'].iloc[i]
                    
                    elif position is not None:
                        current_zscore = data['log_spread_zscore'].iloc[i]
                        
                        # 平仓条件
                        if position == 'long' and current_zscore >= -exit:
                            pnl = (data['price_ratio'].iloc[i] - entry_price) / entry_price
                            pnls.append(pnl)
                            position = None
                        elif position == 'short' and current_zscore <= exit:
                            pnl = (entry_price - data['price_ratio'].iloc[i]) / entry_price
                            pnls.append(pnl)
                            position = None
                
                # 计算绩效
                if pnls:
                    total_return = np.sum(pnls) * 100
                    win_rate = len([p for p in pnls if p > 0]) / len(pnls) * 100
                    sharpe = np.mean(pnls) / np.std(pnls) if np.std(pnls) > 0 else 0
                    
                    results.append({
                        'entry_threshold': entry,
                        'exit_threshold': exit,
                        'total_trades': len(pnls),
                        'total_return': total_return,
                        'win_rate': win_rate,
                        'sharpe_ratio': sharpe
                    })
        
        results_df = pd.DataFrame(results)
        
        if not results_df.empty:
            # 找到最佳参数
            best_by_return = results_df.loc[results_df['total_return'].idxmax()]
            best_by_sharpe = results_df.loc[results_df['sharpe_ratio'].idxmax()]
            
            return {
                'all_results': results_df,
                'best_by_return': best_by_return.to_dict(),
                'best_by_sharpe': best_by_sharpe.to_dict()
            }
        else:
            return {'all_results': pd.DataFrame(), 'best_by_return': {}, 'best_by_sharpe': {}}


if __name__ == "__main__":
    # 运行分析
    analyzer, results, data = main()
    
    # 可以使用高级分析功能
    # advanced_analyzer = AdvancedStrengthAnalyzer(...)
    # regime_analysis = advanced_analyzer.analyze_regime_switching()
    # threshold_analysis = advanced_analyzer.find_optimal_trading_thresholds()