import pandas as pd
import numpy as np
from strategy import BaseStrategy
from datetime import datetime, timedelta
import os
import torch
import torch.nn as nn
from feature_utils import prepare_features, get_feature_columns
import json
from sklearn.preprocessing import StandardScaler
prefix_mapping = {}
class EnhancedSOLModel(nn.Module):
    """神经网络模型类 - 从sol_nn_trainer.py复制"""
    def __init__(self, input_size):
        super(EnhancedSOLModel, self).__init__()
        self.lstm = nn.LSTM(input_size, 64, num_layers=2, batch_first=True,
                          bidirectional=True, dropout=0.3)
        self.seq_dropout = nn.Dropout2d(0.2)
        self.attention = nn.MultiheadAttention(embed_dim=128, num_heads=4, dropout=0.2)
        self.signal_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.5),
            nn.BatchNorm1d(64),
            nn.Dropout(0.4),
            nn.Linear(64, 1)
        )

    def _init_weights(self):
        for name, param in self.named_parameters():
            if 'weight' in name and param.dim() > 1:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0.0)

    def forward(self, x):
        num_directions = 2 if self.lstm.bidirectional else 1
        h0 = torch.zeros(self.lstm.num_layers * num_directions, x.size(0), 64).to(x.device)
        c0 = torch.zeros(self.lstm.num_layers * num_directions, x.size(0), 64).to(x.device)
        
        lstm_out, _ = self.lstm(x, (h0, c0))
        attn_out, _ = self.attention(
            lstm_out.permute(1,0,2),
            lstm_out.permute(1,0,2),
            lstm_out.permute(1,0,2)
        )
        context = attn_out.mean(dim=0)
        signal = self.signal_head(context)
        return signal

class NeuralNetworkArbitrageStrategy(BaseStrategy):
    """
    神经网络套利策略 - 基于训练好的神经网络模型生成交易信号
    入场条件: 神经网络模型预测信号
    离场条件: 神经网络模型预测反向信号或超时离场
    """
    
    def __init__(self, config):
        """
        初始化神经网络套利策略
        :param config: 策略配置字典
            - symbol1: 第一个交易对 (e.g. 'BTCUSDT')
            - symbol2: 第二个交易对 (e.g. 'ETHUSDT')
            - timeframe: K线周期 (e.g. '15min')
            - model_path: 神经网络模型路径
            - seq_length: 序列长度 (默认24)
        """
        # 多币种配置
        self.symbol1 = config.get('symbol1', config.get('symbol', 'BTCUSDT'))
        self.symbol2 = config.get('symbol2', 'ETHUSDT')
        self.timeframe = config['timeframe']
        
        # 神经网络配置
        self.model_path = config.get('model_path', 'model/SOL_USDT_USDT_nn_model.pth')
        self.seq_length = config.get('seq_length', 24)
        self.confidence_threshold = config.get('confidence_threshold', 0.5)  # 信号置信度阈值
        self.max_holding_hours = config.get('max_holding_hours', 8)  # 最大持仓时间
        self.position_ratio = config.get('position_ratio', 1.0)  # 仓位比例
        self.stop_loss_pct = config.get('stop_loss_pct', 0.05)  # 止损比例
        
        # 初始化神经网络模型
        self.model = None
        self.scaler_mean = None
        self.scaler_scale = None
        self.feature_columns = None
        self._load_model()
        
        # 数据存储
        self.data = pd.DataFrame()
        self.feature_data = pd.DataFrame()
        self.signals = pd.DataFrame(columns=[
            'timestamp', 'signal', 'price', 'take_profit', 'stop_loss',
            'symbol1', 'symbol2', 'model_confidence', 'direction'
        ])
        
        # 持仓状态
        self.current_position = None  # None, 'long_symbol1_short_symbol2', 'short_symbol1_long_symbol2'
        self.entry_time = None
        self.entry_price1 = None
        self.entry_price2 = None
        self.entry_confidence = None
        
        # 交易记录
        self.trades = []
        self.trade_id_counter = 0
        
        print(f"[NeuralNetworkArbitrageStrategy] 初始化完成")
        print(f"  交易对: {self.symbol1} vs {self.symbol2}")
        print(f"  模型路径: {self.model_path}")
        print(f"  序列长度: {self.seq_length}")
        print(f"  置信度阈值: {self.confidence_threshold}")
        print(f"  最大持仓时间: {self.max_holding_hours}小时")
        print(f"  止损比例: {self.stop_loss_pct*100}%")

    def _load_model(self):
        """加载训练好的增强版神经网络模型"""
        print("[NNStrategy] 开始加载预训练模型...")
        
        # 提取基础币种名称
        model_path = os.path.join('model', "SOL_USDT_USDT_nn_model.pth")
        
        # 添加安全全局变量（保持原有逻辑）
        import torch.serialization
        from sklearn.preprocessing._data import RobustScaler
        torch.serialization.add_safe_globals([RobustScaler])
        
        checkpoint = torch.load(
            model_path,  # 修改为动态路径
            map_location='cpu',
            weights_only=False
        )
        
        # 重建标准化器（保持原有逻辑）
        self.scaler = StandardScaler()
        self.scaler.mean_ = checkpoint['scaler_mean']  # 新增均值加载
        self.scaler.scale_ = checkpoint['scaler_scale']  # 新增标准差加载
        # 修正模型加载逻辑（关键修改点）
        # 从checkpoint直接获取输入维度（通过特征列数量）
        feature_columns = get_feature_columns()
        # print(f"\n[策略特征校验] 加载模型使用的特征数量: {len(feature_columns)}")
        # print("特征列表:", feature_columns)
        input_size = len(feature_columns)
        # 从checkpoint直接获取序列长度
        self.seq_length = 24  # 替换原来的硬编码30
        
        # 加载增强版模型结构（确保与训练器模型类一致）
        self.model = EnhancedSOLModel(input_size=input_size)
        self.model.load_state_dict(checkpoint['model_state_dict'])  # 添加缺失的权重加载
        self.model.eval()
        print(f"[NNStrategy] 增强模型加载完成，输入维度: {input_size}，序列长度: {self.seq_length}")

    def _prepare_features_for_prediction(self, data):
        """为神经网络预测准备特征"""
        try:
            # 使用feature_utils.py中的函数准备特征
            features_df = prepare_features(data)
            
            # 标准化特征
            if self.scaler_mean is not None and self.scaler_scale is not None:
                features = (features_df.values - self.scaler_mean) / self.scaler_scale
            else:
                features = features_df.values
            
            return features, features_df.columns.tolist()
            
        except Exception as e:
            print(f"[NeuralNetwork] 特征准备失败: {e}")
            return None, None
            
        except Exception as e:
            print(f"[NeuralNetwork] 特征准备失败: {str(e)}")
            # 打印数据列信息用于调试
            print(f"[NeuralNetwork] 数据列: {list(data.columns)}")
            return None

    def _create_sequences(self, features, seq_length):
        """创建序列数据用于神经网络预测"""
        if len(features) < seq_length:
            return None
        
        # 创建序列
        sequence = features[-seq_length:]
        sequence_tensor = torch.FloatTensor(sequence).unsqueeze(0)  # 添加batch维度
        
        return sequence_tensor

    def _predict_signal(self, data):
        """使用神经网络模型预测交易信号"""
        if self.model is None or data.empty:
            return None, 0.0
        
        try:
            # 准备特征
            features, feature_cols = self._prepare_features_for_prediction(data)
            if features is None:
                return None, 0.0
            
            # 创建序列
            sequence_tensor = self._create_sequences(features, self.seq_length)
            if sequence_tensor is None:
                return None, 0.0
            
            # 模型预测
            prediction = self.model(sequence_tensor)
            with torch.no_grad():
                confidence = torch.sigmoid(prediction).item()  # 转换为概率
            
            # 根据置信度生成信号
            if confidence > self.confidence_threshold:
                signal = 'long_symbol1_short_symbol2'  # 做多symbol1，做空symbol2
            elif confidence < (1 - self.confidence_threshold):
                signal = 'short_symbol1_long_symbol2'  # 做空symbol1，做多symbol2
            else:
                signal = None
            
            return signal, confidence
            
        except Exception as e:
            print(f"[NeuralNetwork] 预测失败: {e}")
            return None, 0.0

    def update_data(self, data):
        """更新策略数据"""
        
        # 检查数据类型，如果是字典则转换为DataFrame
        if isinstance(data, dict):
            # 如果是字典格式的多币种数据，需要特殊处理
            if self.symbol1 in data and self.symbol2 in data:
                # 合并两个币种的数据
                df1 = data[self.symbol1]
                df2 = data[self.symbol2]
                
                # 重命名列以避免冲突
                df1_renamed = df1.add_suffix(f'_{self.symbol1}')
                df2_renamed = df2.add_suffix(f'_{self.symbol2}')
                
                # 合并数据
                merged_data = pd.concat([df1_renamed, df2_renamed], axis=1)
                
                # 更新数据
                if isinstance(self.data, pd.DataFrame) and self.data.empty:
                    self.data = merged_data
                elif isinstance(self.data, pd.DataFrame):
                    self.data = pd.concat([self.data, merged_data], ignore_index=True)
                else:
                    self.data = merged_data
            else:
                # 如果是单币种数据字典，直接使用
                if isinstance(self.data, pd.DataFrame) and self.data.empty:
                    self.data = pd.DataFrame([data])
                elif isinstance(self.data, pd.DataFrame):
                    self.data = pd.concat([self.data, pd.DataFrame([data])], ignore_index=True)
                else:
                    self.data = pd.DataFrame([data])
        else:
            # DataFrame格式的数据
            if isinstance(self.data, pd.DataFrame) and self.data.empty:
                self.data = data
            elif isinstance(self.data, pd.DataFrame):
                self.data = pd.concat([self.data, data], ignore_index=True)
            else:
                self.data = data
        
        # 保留最近足够的数据用于序列预测
        max_data_length = self.seq_length * 2
        if isinstance(self.data, pd.DataFrame) and len(self.data) > max_data_length:
            self.data = self.data.iloc[-max_data_length:]

    def _check_entry_condition(self, latest_data):
        """检查入场条件 - 基于神经网络预测"""
        print(f"self.data len is ===> {len(self.data)}")
        signal, confidence = self._predict_signal(self.data)
        print(f"[NeuralNetwork] 预测的信号: {signal}, 置信度: {confidence:.4f}")
        if signal:
            print(f"[NeuralNetwork] 入场信号: {signal}, 置信度: {confidence:.4f}")
            return signal, confidence
        
        return None, None

    def _check_exit_condition(self, latest_data):
        """检查离场条件"""
        if self.current_position is None:
            return False
        
        # 获取当前预测信号
        print(f"self.data len is ===> {len(self.data)}")
        current_signal, current_confidence = self._predict_signal(self.data)
        
        # 条件1: 信号反转
        if current_signal and current_signal != self.current_position:
            print(f"[NeuralNetwork] 触发信号反转离场")
            return True
        
        # # 条件2: 置信度下降
        # if current_confidence < (self.confidence_threshold * 0.7):  # 置信度下降到70%
        #     print(f"[NeuralNetwork] 触发置信度下降离场: {current_confidence:.4f}")
        #     return True
        
        return False

    def _calculate_stop_loss_take_profit(self, price1, price2, position_type):
        """计算止损止盈价格"""
        if position_type == 'long_symbol1_short_symbol2':
            # 做多symbol1，做空symbol2
            stop_loss1 = price1 * (1 - self.stop_loss_pct)
            take_profit1 = price1 * (1 + self.stop_loss_pct * 1.5)
            stop_loss2 = price2 * (1 + self.stop_loss_pct)
            take_profit2 = price2 * (1 - self.stop_loss_pct * 1.5)
        else:
            # 做空symbol1，做多symbol2
            stop_loss1 = price1 * (1 + self.stop_loss_pct)
            take_profit1 = price1 * (1 - self.stop_loss_pct * 1.5)
            stop_loss2 = price2 * (1 - self.stop_loss_pct)
            take_profit2 = price2 * (1 + self.stop_loss_pct * 1.5)
        
        return (stop_loss1, take_profit1), (stop_loss2, take_profit2)
    
    def _process_multi_data_dict(self, multi_data):
        """处理字典格式的多币种数据"""
        try:
            if self.symbol1 in multi_data and self.symbol2 in multi_data:
                # 合并两个币种的数据
                df1 = multi_data[self.symbol1]
                df2 = multi_data[self.symbol2]
                
                # 打印原始列名
                print(f"[NeuralNetwork] {self.symbol1} 原始列名: {list(df1.columns)}")
                print(f"[NeuralNetwork] {self.symbol2} 原始列名: {list(df2.columns)}")
                
                # 创建前缀映射字典
                prefix_mapping = {}
                
                # 检测币种前缀映射
                if 'BTC' in self.symbol1 or 'btc' in self.symbol1.lower():
                    prefix_mapping[self.symbol1] = 'btc'
                elif 'SOL' in self.symbol1 or 'sol' in self.symbol1.lower():
                    prefix_mapping[self.symbol1] = 'btc'
                elif 'ETH' in self.symbol1 or 'eth' in self.symbol1.lower():
                    prefix_mapping[self.symbol1] = 'eth'
                else:
                    prefix_mapping[self.symbol1] = self.symbol1
                    
                if 'BTC' in self.symbol2 or 'btc' in self.symbol2.lower():
                    prefix_mapping[self.symbol2] = 'btc'
                elif 'SOL' in self.symbol2 or 'sol' in self.symbol2.lower():
                    prefix_mapping[self.symbol2] = 'eth'
                elif 'ETH' in self.symbol2 or 'eth' in self.symbol2.lower():
                    prefix_mapping[self.symbol2] = 'eth'
                else:
                    prefix_mapping[self.symbol2] = self.symbol2
                
                # 重命名列
                df1_renamed = df1.rename(columns=lambda x: f"{prefix_mapping[self.symbol1]}_{x}")
                df2_renamed = df2.rename(columns=lambda x: f"{prefix_mapping[self.symbol2]}_{x}")
                
                # print(f"[NeuralNetwork] {self.symbol1} 重命名后列名: {list(df1_renamed.columns)}")
                # print(f"[NeuralNetwork] {self.symbol2} 重命名后列名: {list(df2_renamed.columns)}")
                
                # 合并数据
                merged_data = pd.concat([df1_renamed, df2_renamed], axis=1)
                # print(f"[NeuralNetwork] 合并后总列名: {list(merged_data.columns)}")
                
                # 检查是否包含必要的列
                required_cols = ['btc_close', 'eth_close']  # 模型需要的标准列名
                missing_cols = [col for col in required_cols if col not in merged_data.columns]
                
                # if missing_cols:
                #     print(f"[NeuralNetwork] 警告：重命名后仍缺少必要的列: {missing_cols}")
                #     print(f"[NeuralNetwork] 当前可用列: {list(merged_data.columns)}")
                # else:
                #     print(f"[NeuralNetwork] 重命名成功，包含所有必要列")
                
                 # 更新数据
                if isinstance(self.data, pd.DataFrame) and self.data.empty:
                    self.data = merged_data
                elif isinstance(self.data, pd.DataFrame):
                    self.data = pd.concat([self.data, merged_data], ignore_index=True)
                else:
                    self.data = merged_data
                    
                # 添加数据长度限制 - 修复无限增长问题
                max_data_length = self.seq_length * 2
                if isinstance(self.data, pd.DataFrame) and len(self.data) > max_data_length:
                    self.data = self.data.iloc[-max_data_length:]
                    
            else:
                print(f"[NeuralNetwork] 警告：多币种数据中缺少必要的交易对: {self.symbol1}, {self.symbol2}")
                
        except Exception as e:
            print(f"[NeuralNetwork] 字典数据处理错误: {str(e)}")

    def _process_multi_data_dataframe(self, multi_data):
        # """处理DataFrame格式的多币种数据"""
        try:
            # 打印原始列名
            print(f"[NeuralNetwork] 原始数据列名: {list(multi_data.columns)}")
            
            # 创建列名映射字典，将列名改为btc_close、btc_open这种格式
            column_mapping = {}
            
            # 检测币种前缀并创建映射
            for col in multi_data.columns:
                if '_close' in col:
                    # 提取币种前缀（如BTCUSDT -> btc, ETHUSDT -> eth）
                    prefix = col.replace('_close', '')
                    
                    # 根据币种类型映射到标准前缀
                    if 'BTC' in prefix or 'btc' in prefix.lower():
                        new_prefix = 'btc'  # 将BTCUSDT映射为btc
                    elif 'ETH' in prefix or 'eth' in prefix.lower():
                        new_prefix = 'eth'  # 将ETHUSDT映射为eth
                    elif 'SOL' in prefix or 'sol' in prefix.lower():
                        new_prefix = 'btc'  # 将SOL映射为btc
                    elif 'DOGE' in prefix or 'doge' in prefix.lower():
                        new_prefix = 'doge'  # 将DOGE映射为doge
                    else:
                        new_prefix = prefix  # 保持原样
                    
                    # 创建映射关系
                    for suffix in ['_open', '_high', '_low', '_close', '_volume', '_close_time', 
                                 '_quote_asset_volume', '_trades', '_taker_buy_base', 
                                 '_taker_buy_quote', '_ignore']:
                        old_col = prefix + suffix
                        new_col = new_prefix + suffix
                        if old_col in multi_data.columns:
                            column_mapping[old_col] = new_col
            
            # 重命名列
            if column_mapping:
                # print(f"[NeuralNetwork] 列名映射关系: {column_mapping}")
                multi_data_renamed = multi_data.rename(columns=column_mapping)
                # print(f"[NeuralNetwork] 重命名后列名: {list(multi_data_renamed.columns)}")
            else:
                multi_data_renamed = multi_data
                # print("[NeuralNetwork] 未找到需要重命名的列")
            
            # 检查是否包含必要的列
            required_cols = ['btc_close', 'eth_close']  # 模型需要的标准列名
            missing_cols = [col for col in required_cols if col not in multi_data_renamed.columns]
            
            if missing_cols:
                print(f"[NeuralNetwork] 警告：重命名后仍缺少必要的列: {missing_cols}")
                print(f"[NeuralNetwork] 当前可用列: {list(multi_data_renamed.columns)}")
            else:
                print(f"[NeuralNetwork] 重命名成功，包含所有必要列")
            
            # 直接使用重命名后的DataFrame
            if isinstance(self.data, pd.DataFrame) and self.data.empty:
                self.data = multi_data_renamed
            elif isinstance(self.data, pd.DataFrame):
                self.data = pd.concat([self.data, multi_data_renamed], ignore_index=True)
            else:
                self.data = multi_data_renamed
                
            # 添加数据长度限制 - 修复无限增长问题
            max_data_length = self.seq_length * 2
            if isinstance(self.data, pd.DataFrame) and len(self.data) > max_data_length:
                self.data = self.data.iloc[-max_data_length:]
                
        except Exception as e:
            print(f"[NeuralNetwork] DataFrame数据处理错误: {str(e)}")
            # ... existing code ...
    def update_multi_data(self, multi_data):
        """
        更新多币种数据（兼容交易引擎调用）
        :param multi_data: 包含多个币种数据的字典或DataFrame
        """
        try:
            # 首先检查数据类型并打印列名
            if isinstance(multi_data, dict):
                # 字典格式：{'symbol1': df1, 'symbol2': df2}
                # 处理字典数据
                self._process_multi_data_dict(multi_data)
                
            elif isinstance(multi_data, pd.DataFrame):
                # DataFrame格式：包含多个币种列的数据
                
                # 处理DataFrame数据
                self._process_multi_data_dataframe(multi_data)
            else:
                print(f"[NeuralNetwork] 警告：未知的多币种数据格式: {type(multi_data)}")
                # 尝试使用默认的update_data方法
                if hasattr(self, 'update_data'):
                    self.update_data(multi_data)
        except Exception as e:
            print(f"[NeuralNetwork] update_multi_data错误: {str(e)}")
            # 回退到默认方法
            if hasattr(self, 'update_data'):
                self.update_data(multi_data)

    def calculate_signals(self):
        """计算交易信号 - 基于神经网络预测"""
        # 修复：检查数据是否为DataFrame且不为空
        if not isinstance(self.data, pd.DataFrame) or self.data.empty or len(self.data) < self.seq_length:
            print(f"[NeuralNetwork] 数据不足或格式错误: {type(self.data)}, 长度: {len(self.data) if isinstance(self.data, pd.DataFrame) else 'N/A'}")
            return
        
        # 获取最新数据
        latest_data = self.data.iloc[-1]
        timestamp = self.data.index[-1] if hasattr(self.data.index, 'dtype') else datetime.now()
        
        # 创建前缀映射字典
        prefix_mapping = {}
        
        # 检测币种前缀映射
        if 'BTC' in self.symbol1 or 'btc' in self.symbol1.lower():
            prefix_mapping[self.symbol1] = 'btc'
        elif 'SOL' in self.symbol1 or 'sol' in self.symbol1.lower():
            prefix_mapping[self.symbol1] = 'btc'
        elif 'ETH' in self.symbol1 or 'eth' in self.symbol1.lower():
            prefix_mapping[self.symbol1] = 'eth'
        else:
            prefix_mapping[self.symbol1] = self.symbol1
            
        if 'BTC' in self.symbol2 or 'btc' in self.symbol2.lower():
            prefix_mapping[self.symbol2] = 'btc'
        elif 'SOL' in self.symbol2 or 'sol' in self.symbol2.lower():
            prefix_mapping[self.symbol2] = 'eth'
        elif 'ETH' in self.symbol2 or 'eth' in self.symbol2.lower():
            prefix_mapping[self.symbol2] = 'eth'
        else:
            prefix_mapping[self.symbol2] = self.symbol2
        
        # 使用标准列名获取价格
        price1_col = f"{prefix_mapping[self.symbol1]}_close"
        price2_col = f"{prefix_mapping[self.symbol2]}_close"
        
        symbol1_price = latest_data.get(price1_col, 0)
        symbol2_price = latest_data.get(price2_col, 0)
        
        # 打印调试信息
        print(f"[NeuralNetwork] 套利信号价格获取: {price1_col}={symbol1_price}, {price2_col}={symbol2_price}")
        
        # 检查入场条件（无持仓时）
        if self.current_position is None:
            print("!11111111111")
            position_type, confidence = self._check_entry_condition(latest_data)
            print("2222222222222")
            
            if position_type:
                # 记录入场交易
                # self._record_trade(timestamp, position_type, '入场', symbol1_price, symbol2_price, confidence)
                
                # 设置止损止盈
                (stop_loss1, take_profit1), (stop_loss2, take_profit2) = self._calculate_stop_loss_take_profit(
                    symbol1_price, symbol2_price, position_type
                )
                
                self.current_position = {
                    'type': position_type,
                    'entry_price1': symbol1_price,
                    'entry_price2': symbol2_price,
                    'stop_loss1': stop_loss1,
                    'take_profit1': take_profit1,
                    'stop_loss2': stop_loss2,
                    'take_profit2': take_profit2,
                    'entry_time': timestamp,
                    'confidence': confidence
                }
                
                print(f"[NeuralNetwork] 入场信号: {position_type}, 价格1={symbol1_price}, 价格2={symbol2_price}")
        
        # 检查离场条件（有持仓时）
        elif self.current_position is not None:
            print("3333333333333")
            should_exit = self._check_exit_condition(latest_data)
            print("444444444444444")
            
            if should_exit:
                # 记录离场交易
                self._record_trade(timestamp, self.current_position['type'], '离场', symbol1_price, symbol2_price, 
                                 self.current_position.get('confidence', 0))
                
                print(f"[NeuralNetwork] 离场信号: {self.current_position['type']}, 价格1={symbol1_price}, 价格2={symbol2_price}")
                self.current_position = None

    def _record_trade(self, timestamp, position_type, action_type, symbol1_price, symbol2_price, confidence):
        """记录交易信息"""
        self.trade_id_counter += 1
        
        # 计算持仓时间（如果是离场交易）
        holding_hours = 0
        if action_type == '离场' and self.entry_time and hasattr(self.entry_time, 'timestamp'):
            holding_hours = (timestamp.timestamp() - self.entry_time.timestamp()) / 3600
        
        # 计算收益率（简化计算）
        return_rate = 0
        if action_type == '离场' and self.entry_price1 and self.entry_price2:
            # 简化计算：使用价格变化的平均作为收益率
            price_change1 = (symbol1_price - self.entry_price1) / self.entry_price1 if self.entry_price1 else 0
            price_change2 = (symbol2_price - self.entry_price2) / self.entry_price2 if self.entry_price2 else 0
            return_rate = (price_change1 + price_change2) / 2
        
        trade_record = {
            'trade_id': self.trade_id_counter,
            'timestamp': timestamp,
            'action_type': action_type,
            'position_type': position_type,
            'symbol1_price': symbol1_price,
            'symbol2_price': symbol2_price,
            'confidence': confidence,
            'holding_hours': holding_hours,
            'return_rate': return_rate,
            'symbol1': self.symbol1,
            'symbol2': self.symbol2
        }
        
        # 如果是入场交易，记录入场信息
        if action_type == '入场':
            self.entry_time = timestamp
            self.entry_price1 = symbol1_price
            self.entry_price2 = symbol2_price
            self.entry_confidence = confidence
        
        self.trades.append(trade_record)
        print(f"[NeuralNetwork] 记录交易: {action_type} {position_type}, 价格1={symbol1_price}, 价格2={symbol2_price}, 置信度={confidence}")

    def get_arbitrage_signals(self):
        """获取套利信号（兼容多币种回测）"""
        signals = []
        
        # 检查数据是否有效
        if not isinstance(self.data, pd.DataFrame) or self.data.empty:
            print(f"[NeuralNetwork] 数据无效，无法生成信号: {type(self.data)}, 长度: {len(self.data) if isinstance(self.data, pd.DataFrame) else 'N/A'}")
            return signals
        
        # 获取最新数据
        latest_data = self.data.iloc[-1]
        timestamp = self.data.index[-1] if hasattr(self.data.index, 'dtype') else datetime.now()
        
        # 创建前缀映射字典
        prefix_mapping = {}
        
        # 检测币种前缀映射
        if 'BTC' in self.symbol1 or 'btc' in self.symbol1.lower():
            prefix_mapping[self.symbol1] = 'btc'
        elif 'SOL' in self.symbol1 or 'sol' in self.symbol1.lower():
            prefix_mapping[self.symbol1] = 'btc'
        elif 'ETH' in self.symbol1 or 'eth' in self.symbol1.lower():
            prefix_mapping[self.symbol1] = 'eth'
        else:
            prefix_mapping[self.symbol1] = self.symbol1
            
        if 'BTC' in self.symbol2 or 'btc' in self.symbol2.lower():
            prefix_mapping[self.symbol2] = 'btc'
        elif 'SOL' in self.symbol2 or 'sol' in self.symbol2.lower():
            prefix_mapping[self.symbol2] = 'eth'
        elif 'ETH' in self.symbol2 or 'eth' in self.symbol2.lower():
            prefix_mapping[self.symbol2] = 'eth'
        else:
            prefix_mapping[self.symbol2] = self.symbol2
        
        # 使用标准列名获取价格
        price1_col = f"{prefix_mapping[self.symbol1]}_close"
        price2_col = f"{prefix_mapping[self.symbol2]}_close"
        
        symbol1_price = latest_data.get(price1_col, 0)
        symbol2_price = latest_data.get(price2_col, 0)
        
        # 打印调试信息
        print(f"[NeuralNetwork] 套利信号价格获取: {price1_col}={symbol1_price}, {price2_col}={symbol2_price}")
        
        # 检查入场条件
        if self.current_position is None:
            position_type, confidence = self._check_entry_condition(latest_data)
            
            if position_type:
                # 生成入场信号
                if 'long' in position_type and 'short' in position_type:
                    # 套利信号：做多一个币种，做空另一个币种
                    if 'symbol1' in position_type and 'symbol2' in position_type:
                        signals.append({
                            'symbol': self.symbol1,
                            'signal': '做多',
                            'price': symbol1_price,
                            'timestamp': timestamp,
                            'confidence': confidence,
                            'type': 'arbitrage_entry'
                        })
                        signals.append({
                            'symbol': self.symbol2,
                            'signal': '做空',
                            'price': symbol2_price,
                            'timestamp': timestamp,
                            'confidence': confidence,
                            'type': 'arbitrage_entry'
                        })
        
        # 检查离场条件
        elif self.current_position is not None:
            should_exit = self._check_exit_condition(latest_data)
            
            if should_exit:
                # 生成离场信号
                signals.append({
                    'symbol': self.symbol1,
                    'signal': '平仓',
                    'price': symbol1_price,
                    'timestamp': timestamp,
                    'confidence': self.current_position.get('confidence', 0),
                    'type': 'arbitrage_exit'
                })
                signals.append({
                    'symbol': self.symbol2,
                    'signal': '平仓',
                    'price': symbol2_price,
                    'timestamp': timestamp,
                    'confidence': self.current_position.get('confidence', 0),
                    'type': 'arbitrage_exit'
                })
        
        return signals

    def get_trade_summary(self):
        """获取交易汇总统计"""
        if not self.trades:
            return {
                'total_trades': 0,
                'winning_trades': 0,
                'losing_trades': 0,
                'total_return': 0,
                'avg_return': 0,
                'win_rate': 0,
                'avg_holding_hours': 0,
                'avg_confidence': 0
            }
        
        total_trades = len(self.trades)
        winning_trades = len([t for t in self.trades if t['return_rate'] > 0])
        losing_trades = len([t for t in self.trades if t['return_rate'] < 0])
        total_return = sum(t['return_rate'] for t in self.trades)
        avg_return = np.mean([t['return_rate'] for t in self.trades])
        win_rate = winning_trades / total_trades if total_trades > 0 else 0
        avg_holding_hours = np.mean([t['holding_hours'] for t in self.trades if t['holding_hours'] is not None])
        avg_confidence = np.mean([t['entry_confidence'] for t in self.trades if t['entry_confidence'] is not None])
        
        return {
            'total_trades': total_trades,
            'winning_trades': winning_trades,
            'losing_trades': losing_trades,
            'total_return': total_return,
            'avg_return': avg_return,
            'win_rate': win_rate,
            'avg_holding_hours': avg_holding_hours,
            'avg_confidence': avg_confidence,
            'symbol1': self.symbol1,
            'symbol2': self.symbol2
        }

# 保持原有策略类的兼容性
SpreadArbitrageStrategy = NeuralNetworkArbitrageStrategy