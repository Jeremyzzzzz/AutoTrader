import lightgbm as lgb
from data_adapter import DataAdapter
from feature_utils import prepare_features, get_feature_columns, generate_labels_from_csv
import numpy as np
import pandas as pd
import json
import os
import matplotlib.pyplot as plt
import datetime
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

class SOLGBMTrainer:
    def __init__(self, config):
        # 设置随机种子
        np.random.seed(42)
        
        self.data_adapter = DataAdapter(
            source=config['source'],
            path=config['data_path'],
            mode='backtest'
        )
        
        self.timeframe = config['timeframe']
        self.future_window = config.get('future_window', 1)
        self.scaler = StandardScaler()
        
        # 时间窗口配置
        self.cv_config = config.get('cv_config', {})
        self.current_fold = 0
        self.total_folds = self.cv_config.get('num_folds', 5)
        self._init_time_windows(config)
        
        # LightGBM参数配置
        self.lgb_params = {
            'objective': 'binary',
            'metric': 'binary_logloss',
            'boosting_type': 'gbdt',
            'num_leaves': 15,
            'learning_rate': 0.2,
            'feature_fraction': 0.9,
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
            'verbose': -1,
            'seed': 42,
            'max_depth': -1,
            'min_data_in_leaf': 20,
            'lambda_l1': 0.1,
            'lambda_l2': 0.1
        }
        
        # 训练配置
        self.early_stopping_rounds = 500
        self.num_boost_round = 1000
        
        # 自动训练配置
        self.auto_train_config = {
            'target_acc': 0.55,
            'max_drawdown': 0.1,
            'max_retries': 10
        }
        
        # 存储最佳模型和结果
        self.best_models = []
        self.best_val_results = []
        self.cv_results = []

    def _init_time_windows(self, config):
        """初始化时间窗口"""
        self.train_start = pd.to_datetime(
            config.get('train_start') or self.cv_config['initial_train_start']
        )
        self.train_end = pd.to_datetime(
            config.get('train_end') or self.cv_config['initial_train_end']
        )
        self.val_start = pd.to_datetime(
            config.get('val_start') or self.cv_config['initial_val_start']
        )
        self.val_end = pd.to_datetime(
            config.get('val_end') or self.cv_config['initial_val_end']
        )
        self.test_start = pd.to_datetime(
            config.get('test_start') or self.cv_config['initial_test_start']
        )
        self.test_end = pd.to_datetime(
            config.get('test_end') or self.cv_config['initial_test_end']
        )

    def move_time_window(self):
        """移动时间窗口到下一个折叠"""
        if self.current_fold >= self.total_folds - 1:
            return False
            
        step = pd.DateOffset(months=self.cv_config.get('step_months', 1))
        train_window = pd.DateOffset(days=self.cv_config['train_window_days'])
        val_window = pd.DateOffset(days=self.cv_config['val_window_days'])
        test_window = pd.DateOffset(days=self.cv_config['test_window_days'])
        
        self.train_start += step
        self.train_end = self.train_start + train_window
        self.val_start = self.train_end
        self.val_end = self.val_start + val_window
        self.test_start = self.val_end
        self.test_end = self.test_start + test_window
        
        self.current_fold += 1
        return True

    def prepare_features(self, symbol):
        """准备特征数据"""
        print("\n=== 加载原始数据 ===")
        train_raw = self.data_adapter.load_data(
            symbol=symbol,
            timeframe=self.timeframe,
            start=self.train_start,
            end=self.train_end,
            btc_symbol='BTC_USDT_USDT',
            eth_symbol='ETH_USDT_USDT',
            doge_symbol='DOGE_USDT_USDT'
        )
        
        val_raw = self.data_adapter.load_data(
            symbol=symbol,
            timeframe=self.timeframe,
            start=self.val_start,
            end=self.val_end,
            btc_symbol='BTC_USDT_USDT',
            eth_symbol='ETH_USDT_USDT',
            doge_symbol='DOGE_USDT_USDT'
        )
        
        test_raw = self.data_adapter.load_data(
            symbol=symbol,
            timeframe=self.timeframe,
            start=self.test_start,
            end=self.test_end,
            btc_symbol='BTC_USDT_USDT',
            eth_symbol='ETH_USDT_USDT',
            doge_symbol='DOGE_USDT_USDT'
        )
        
        # 新增：时间戳对齐检查
        print("\n=== 时间戳对齐检查 ===")
        self._check_timestamp_alignment(train_raw, val_raw, test_raw, symbol)
        
        # 处理特征
        print("\n=== 生成特征 ===")
        train_features = prepare_features(train_raw)
        val_features = prepare_features(val_raw)
        test_features = prepare_features(test_raw)
        
        # 生成标签
        train_labels = generate_labels_from_csv(train_features, self.future_window)
        val_labels = generate_labels_from_csv(val_features, self.future_window)
        test_labels = generate_labels_from_csv(test_features, self.future_window)
        
        # 合并特征和标签
        train_df = pd.concat([train_features, train_labels], axis=1)
        val_df = pd.concat([val_features, val_labels], axis=1)
        test_df = pd.concat([test_features, test_labels], axis=1)
        
        # 移除NaN值
        train_df = train_df.dropna()
        val_df = val_df.dropna()
        test_df = test_df.dropna()
        
        return train_df, val_df, test_df

    def _check_timestamp_alignment(self, train_raw, val_raw, test_raw, symbol):
        """检查时间戳对齐情况"""
        print(f"\n--- {symbol} 时间戳对齐检查 ---")
        
        # 检查数据集基本信息
        datasets = {
            '训练集': train_raw,
            '验证集': val_raw,
            '测试集': test_raw
        }
        
        for name, data in datasets.items():
            if data is not None and len(data) > 0:
                print(f"\n{name}:")
                print(f"  数据量: {len(data)}")
                print(f"  时间范围: {data.index[0]} 到 {data.index[-1]}")
                print(f"  时间间隔检查:")
                
                # 检查时间间隔
                time_diff = pd.Series(data.index).diff().dropna()
                expected_interval = pd.Timedelta(hours=1)  # 假设1小时间隔
                
                # 统计间隔分布
                interval_stats = time_diff.value_counts().head(5)
                print(f"  主要时间间隔分布:")
                for interval, count in interval_stats.items():
                    print(f"    {interval}: {count}次")
                
                # 检查异常间隔
                abnormal_intervals = time_diff[time_diff != expected_interval]
                if len(abnormal_intervals) > 0:
                    print(f"  ⚠️ 发现异常间隔: {len(abnormal_intervals)}个")
                    print(f"  异常间隔示例: {abnormal_intervals.head(3).tolist()}")
                else:
                    print(f"  ✅ 时间间隔正常")
                
                # 检查数据连续性
                gaps = time_diff[time_diff > expected_interval * 1.5]  # 超过1.5倍正常间隔视为间隙
                if len(gaps) > 0:
                    print(f"  ⚠️ 发现数据间隙: {len(gaps)}个")
                    for gap in gaps.head(3):
                        print(f"    间隙大小: {gap}")
                else:
                    print(f"  ✅ 数据连续性良好")
        
        # 检查数据集之间的时间对齐
        if len(train_raw) > 0 and len(val_raw) > 0:
            train_end = train_raw.index[-1]
            val_start = val_raw.index[0]
            gap_between_train_val = val_start - train_end
            
            print(f"\n训练集到验证集的时间间隔: {gap_between_train_val}")
            if gap_between_train_val > pd.Timedelta(hours=2):
                print(f"  ⚠️ 训练集和验证集之间存在较大间隔")
            else:
                print(f"  ✅ 训练集和验证集时间衔接正常")
        
        if len(val_raw) > 0 and len(test_raw) > 0:
            val_end = val_raw.index[-1]
            test_start = test_raw.index[0]
            gap_between_val_test = test_start - val_end
            
            print(f"验证集到测试集的时间间隔: {gap_between_val_test}")
            if gap_between_val_test > pd.Timedelta(hours=2):
                print(f"  ⚠️ 验证集和测试集之间存在较大间隔")
            else:
                print(f"  ✅ 验证集和测试集时间衔接正常")
        
        # 打印示例时间序列
        print(f"\n--- 示例时间序列 (前5个时间点) ---")
        for name, data in datasets.items():
            if data is not None and len(data) > 0:
                print(f"\n{name}时间序列:")
                timestamps = data.index[:5]
                for i, ts in enumerate(timestamps):
                    print(f"  {i+1}. {ts}")
        
        # 检查关键列的时间对齐
        print(f"\n--- 关键列时间戳对齐检查 ---")
        key_columns = ['sol_close', 'doge_close', 'btc_close', 'eth_close']
        
        for col in key_columns:
            if col in train_raw.columns:
                train_non_null = train_raw[col].notna().sum()
                val_non_null = val_raw[col].notna().sum() if col in val_raw.columns else 0
                test_non_null = test_raw[col].notna().sum() if col in test_raw.columns else 0
                
                print(f"{col}: 训练集非空={train_non_null}, 验证集非空={val_non_null}, 测试集非空={test_non_null}")

    def create_lgb_dataset(self, df, is_train=True):
        """创建LightGBM数据集"""
        feature_cols = get_feature_columns()
        
        # 确保特征列存在
        available_features = [col for col in feature_cols if col in df.columns]
        X = df[available_features]
        y = df['signal'].astype(int)
        
        # 新增：打印训练序列样本
        if is_train and len(df) > 0:
            self._print_training_sequence_samples(df, available_features)
        
        # 标准化特征
        if is_train:
            X_scaled = self.scaler.fit_transform(X)
        else:
            X_scaled = self.scaler.transform(X)
            
        return X_scaled, y, available_features

    def _print_training_sequence_samples(self, df, feature_names):
        """打印训练序列样本"""
        print(f"\n=== 训练序列样本检查 ===")
        print(f"总样本数: {len(df)}")
        print(f"特征数量: {len(feature_names)}")
        
        # 打印前5个样本的时间戳和关键特征
        print(f"\n--- 前5个训练样本详情 ---")
        sample_indices = min(5, len(df))
        
        for i in range(sample_indices):
            sample = df.iloc[i]
            timestamp = df.index[i]
            
            print(f"\n样本 {i+1} - 时间: {timestamp}")
            
            # 打印关键特征值
            key_features = ['sol_close', 'doge_close', 'btc_close', 'eth_close', 'signal', 'return_pct']
            for feat in key_features:
                if feat in df.columns:
                    print(f"  {feat}: {sample[feat]:.6f}")
            
            # 打印部分技术指标
            tech_features = [f for f in feature_names if f not in key_features][:3]
            for feat in tech_features:
                print(f"  {feat}: {sample[feat]:.6f}")
        
        # 检查标签分布
        if 'signal' in df.columns:
            signal_counts = df['signal'].value_counts()
            print(f"\n--- 标签分布 ---")
            print(f"买入信号 (1): {signal_counts.get(1, 0)}")
            print(f"卖出信号 (0): {signal_counts.get(0, 0)}")
            print(f"信号比例: {signal_counts.get(1, 0) / len(df) * 100:.2f}%")
        
        # 检查特征值的范围
        print(f"\n--- 特征值范围检查 ---")
        numeric_features = df.select_dtypes(include=[np.number]).columns
        for feat in numeric_features[:5]:  # 只检查前5个特征
            if feat in df.columns:
                feat_data = df[feat]
                print(f"{feat}: min={feat_data.min():.6f}, max={feat_data.max():.6f}, mean={feat_data.mean():.6f}")

    def train_model(self, symbol, params=None):
        """训练LightGBM模型"""
        if params:
            self.lgb_params.update(params)
            
        # 准备数据
        train_df, val_df, _ = self.prepare_features(symbol)
        
        # 创建数据集
        X_train, y_train, feature_names = self.create_lgb_dataset(train_df, is_train=True)
        X_val, y_val, _ = self.create_lgb_dataset(val_df, is_train=False)
        
        # 创建LightGBM数据集
        lgb_train = lgb.Dataset(X_train, y_train, feature_name=feature_names)
        lgb_val = lgb.Dataset(X_val, y_val, reference=lgb_train)
        
        print(f"\n=== 开始训练LightGBM模型 ===")
        print(f"训练样本数: {len(X_train)}")
        print(f"验证样本数: {len(X_val)}")
        print(f"特征数量: {len(feature_names)}")
        
        # 训练模型
        model = lgb.train(
            self.lgb_params,
            lgb_train,
            num_boost_round=self.num_boost_round,
            valid_sets=[lgb_train, lgb_val],
            valid_names=['train', 'valid'],
            callbacks=[
                lgb.early_stopping(self.early_stopping_rounds, verbose=True),
                lgb.log_evaluation(50)
            ]
        )
        
        # 评估模型
        train_pred = model.predict(X_train)
        val_pred = model.predict(X_val)
        
        train_acc = accuracy_score(y_train, train_pred > 0.5)
        val_acc = accuracy_score(y_val, val_pred > 0.5)
        
        print(f"\n训练准确率: {train_acc:.4f}")
        print(f"验证准确率: {val_acc:.4f}")
        
        # 特征重要性
        importance = model.feature_importance(importance_type='split')
        feature_importance = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        print("\n=== 特征重要性Top 10 ===")
        print(feature_importance.head(10))
        
        return model, feature_importance

    def evaluate_model(self, model, df, mode='val'):
        """评估模型性能"""
        X, y, feature_names = self.create_lgb_dataset(df, is_train=False)
        
        # 预测
        predictions = model.predict(X)
        pred_labels = (predictions > 0.5).astype(int)
        
        # 计算准确率
        accuracy = accuracy_score(y, pred_labels)
        
        # 计算收益
        returns = df['return_pct'].values
        actual_returns = (pred_labels == y).astype(float) * returns
        
        # 计算累计收益和最大回撤
        cumulative_returns = np.cumprod(1 + actual_returns)
        peak = np.maximum.accumulate(cumulative_returns)
        drawdown = (peak - cumulative_returns) / peak
        max_drawdown = np.max(drawdown)
        
        # 计算夏普比率
        excess_returns = actual_returns - 0.0  # 假设无风险收益率为0
        sharpe_ratio = np.mean(excess_returns) / np.std(excess_returns) if np.std(excess_returns) > 0 else 0
        
        result = {
            'accuracy': accuracy,
            'total_return': np.prod(1 + actual_returns) - 1,
            'max_drawdown': max_drawdown,
            'sharpe_ratio': sharpe_ratio,
            'predictions': predictions,
            'actual_labels': y
        }
        
        print(f"\n=== {mode.upper()} 集评估结果 ===")
        print(f"准确率: {accuracy:.4f}")
        print(f"总收益率: {result['total_return']:.4f}")
        print(f"最大回撤: {max_drawdown:.4f}")
        print(f"夏普比率: {sharpe_ratio:.4f}")
        
        return result

    def auto_train(self, symbol, max_retries=None):
        """自动训练方法"""
        max_retries = max_retries or self.auto_train_config['max_retries']
        
        best_metrics = {
            'accuracy': 0,
            'max_drawdown': 1.0,
            'model': None,
            'params': self.lgb_params.copy(),
            'attempt': -1
        }
        
        model_dir = os.path.join("model", "auto_models", symbol)
        os.makedirs(model_dir, exist_ok=True)
        saved_models = []
        
        # 参数搜索空间
        param_spaces = [
            {'learning_rate': 0.1, 'num_leaves': 63, 'max_depth': 7},
            {'learning_rate': 0.05, 'num_leaves': 31, 'max_depth': -1},
            {'learning_rate': 0.02, 'num_leaves': 127, 'max_depth': 8},
            {'learning_rate': 0.01, 'num_leaves': 255, 'max_depth': 10},
            {'learning_rate': 0.08, 'num_leaves': 15, 'max_depth': 5}
        ]
        
        for attempt in range(max_retries):
            print(f"\n=== 自动训练尝试 #{attempt+1} ===")
            
            # 选择参数
            current_params = param_spaces[attempt % len(param_spaces)]
            self.lgb_params.update(current_params)
            
            # 训练模型
            model, feature_importance = self.train_model(symbol, current_params)
            
            # 评估模型
            _, val_df, _ = self.prepare_features(symbol)
            val_result = self.evaluate_model(model, val_df, 'val')
            
            # 检查是否是最佳模型
            if (val_result['accuracy'] > best_metrics['accuracy'] or 
                (val_result['accuracy'] == best_metrics['accuracy'] and 
                 val_result['max_drawdown'] < best_metrics['max_drawdown'])):
                
                best_metrics.update({
                    'accuracy': val_result['accuracy'],
                    'max_drawdown': val_result['max_drawdown'],
                    'model': model,
                    'params': current_params.copy(),
                    'attempt': attempt + 1
                })
                
                # 保存模型
                timestamp = datetime.datetime.now().strftime("%m%d%H%M")
                model_name = (f"{symbol}_best_acc{val_result['accuracy']:.3f}_"
                             f"dd{val_result['max_drawdown']:.3f}_{timestamp}.pkl")
                model_path = os.path.join(model_dir, model_name)
                
                # 保存模型和scaler
                with open(model_path, 'wb') as f:
                    pickle.dump({
                        'model': model,
                        'scaler_mean': self.scaler.mean_,
                        'scaler_scale': self.scaler.scale_,
                        'feature_names': feature_importance['feature'].tolist(),
                        'metrics': val_result,
                        'params': current_params
                    }, f)
                
                saved_models.append(model_path)
                print(f"🏆 更新最佳模型: {os.path.basename(model_path)}")
            
            # 检查终止条件
            if (val_result['accuracy'] >= self.auto_train_config['target_acc'] and 
                val_result['max_drawdown'] <= self.auto_train_config['max_drawdown']):
                print("✅ 达到训练目标，停止自动训练")
                break
        
        # 最终处理
        print(f"\n=== 自动训练完成 ===")
        print(f"最佳准确率: {best_metrics['accuracy']:.4f}")
        print(f"最佳最大回撤: {best_metrics['max_drawdown']:.4f}")
        print(f"最佳参数: {best_metrics['params']}")
        
        # 保存最终模型
        if best_metrics['model'] is not None:
            final_path = os.path.join(model_dir, f"{symbol}_final.pkl")
            with open(final_path, 'wb') as f:
                pickle.dump({
                    'model': best_metrics['model'],
                    'scaler_mean': self.scaler.mean_,
                    'scaler_scale': self.scaler.scale_,
                    'feature_names': feature_importance['feature'].tolist(),
                    'metrics': best_metrics
                }, f)
            print(f"🔥 最终模型已保存至: {final_path}")
        
        return best_metrics['model']

    def cross_validation(self, symbol):
        """交叉验证"""
        print(f"\n=== 开始 {self.total_folds} 折交叉验证 ===")
        
        fold_results = []
        
        for fold in range(self.total_folds):
            print(f"\n--- 第 {fold+1} 折 ---")
            
            # 训练模型
            model, feature_importance = self.train_model(symbol)
            
            # 评估验证集
            _, val_df, _ = self.prepare_features(symbol)
            val_result = self.evaluate_model(model, val_df, f'val_fold_{fold+1}')
            
            fold_results.append({
                'fold': fold + 1,
                'model': model,
                'accuracy': val_result['accuracy'],
                'total_return': val_result['total_return'],
                'max_drawdown': val_result['max_drawdown'],
                'feature_importance': feature_importance
            })
            
            # 移动到下一个时间窗口
            if not self.move_time_window():
                break
        
        # 汇总结果
        avg_accuracy = np.mean([r['accuracy'] for r in fold_results])
        avg_return = np.mean([r['total_return'] for r in fold_results])
        avg_drawdown = np.mean([r['max_drawdown'] for r in fold_results])
        
        print(f"\n=== 交叉验证汇总 ===")
        print(f"平均准确率: {avg_accuracy:.4f}")
        print(f"平均收益率: {avg_return:.4f}")
        print(f"平均最大回撤: {avg_drawdown:.4f}")
        
        self.cv_results = fold_results
        return fold_results

    def plot_feature_importance(self, feature_importance, top_n=20):
        """绘制特征重要性图"""
        plt.figure(figsize=(12, 8))
        top_features = feature_importance.head(top_n)
        
        plt.barh(range(len(top_features)), top_features['importance'])
        plt.yticks(range(len(top_features)), top_features['feature'])
        plt.xlabel('特征重要性')
        plt.title('Top 特征重要性')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.show()

# 使用示例
if __name__ == "__main__":
    config = {
        'source': 'local',
        'data_path': '回测结果训练集',
        'timeframe': '1h',
        'future_window': 1,
        'cv_config': {
            'num_folds': 3,
            'step_months': 1,
            'train_window_days': 90,
            'val_window_days': 30,
            'test_window_days': 30,
            'initial_train_start': '2023-03-01',
            'initial_train_end': '2025-04-01',
            'initial_val_start': '2025-04-02',
            'initial_val_end': '2025-08-01',
            'initial_test_start': '2023-05-01',
            'initial_test_end': '2023-06-01'
        }
    }
    
    trainer = SOLGBMTrainer(config)
    
    # 单次训练
    model, importance = trainer.train_model('SOL_USDT_USDT')
    
    # 显示特征重要性
    print("\n=== 特征重要性 ===")
    print(importance.head(10))
    # 自动训练
    # best_model = trainer.auto_train('SOL_USDT_USDT')
    
    # 交叉验证
    # cv_results = trainer.cross_validation('SOL_USDT_USDT')