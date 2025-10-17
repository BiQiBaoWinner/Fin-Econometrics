import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os 
import warnings
warnings.filterwarnings('ignore')

import optuna
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix


class Siganl_Model():
    def __init__(self, feature_cols, target_col, save_dir, label_zscore=5, ft_zscore=5):
        self.feature_cols = feature_cols
        self.target_col = target_col
        self.label = f'label_{self.target_col.split('_')[-1]}'
        self.label_zscore = label_zscore
        self.ft_zscore = ft_zscore
        
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        self.save_dir = save_dir
        np.random.seed(42)
        
    def _data_preparing_(self, data, beg_train, end_train, beg_valid, end_valid, beg_test, end_test):
        data['date'] = pd.to_datetime(data['date'])
        data = data.sort_values(['code', 'date']).reset_index(drop=True)
        beg_train = pd.to_datetime(beg_train)
        end_train = pd.to_datetime(end_train)
        beg_valid = pd.to_datetime(beg_valid)
        end_valid = pd.to_datetime(end_valid)
        beg_test = pd.to_datetime(beg_test)
        end_test = pd.to_datetime(end_test)
        
        train_data = data[(data['date']>=beg_train) & (data['date']<=end_train)].reset_index(drop=True).copy()
        valid_data = data[(data['date']>=beg_valid) & (data['date']<=end_valid)].reset_index(drop=True).copy()
        test_data = data[(data['date']>=beg_test) & (data['date']<=end_test)].reset_index(drop=True).copy()
        
        
        train_data[self.label] = self._reset_label_(train_data)
        self._plot_reset_label(train_data)
        
        valid_data[self.label] = self._reset_label_(valid_data)
        test_data[self.label] = self._reset_label_(test_data)
        
        train_data[self.feature_cols] = train_data[self.feature_cols].groupby(train_data['code']).transform(self._zscore_)
        valid_data[self.feature_cols] = valid_data[self.feature_cols].groupby(valid_data['code']).transform(self._zscore_)
        test_data[self.feature_cols] = test_data[self.feature_cols].groupby(test_data['code']).transform(self._zscore_)
        
        train_data = train_data.dropna(subset=[self.label]).reset_index(drop=True).copy()
        valid_data = valid_data.dropna(subset=[self.label]).reset_index(drop=True).copy()
        test_data = test_data.dropna(subset=[self.label]).reset_index(drop=True).copy()
        mask_train = train_data[self.label] != 0
        mask_valid = valid_data[self.label] != 0
        # mask_test = test_data[self.label] != 0
        train_data = train_data[mask_train].reset_index(drop=True).copy()
        valid_data = valid_data[mask_valid].reset_index(drop=True).copy()
        # test_data = test_data[mask_test].reset_index(drop=True).copy()
        
        if 'close' not in self.feature_cols:
            X_train = train_data[['code', 'date', 'close'] + self.feature_cols]
            X_valid = valid_data[['code', 'date', 'close'] + self.feature_cols]
            X_test = test_data[['code', 'date', 'close'] + self.feature_cols]
        else:
            X_train = train_data[['code', 'date'] + self.feature_cols]
            X_valid = valid_data[['code', 'date'] + self.feature_cols]
            X_test = test_data[['code', 'date'] + self.feature_cols]    
            
        y_train = train_data[self.label]
        y_valid = valid_data[self.label]
        y_test = test_data[self.label]
        
        return (X_train, y_train), (X_valid, y_valid), (X_test, y_test)
    
    def _reset_label_(self, data):
        tmp = pd.DataFrame()
        tmp['code'] = data['code'].copy()
        tmp['date'] = data['date'].copy()
        tmp[self.target_col] = data[self.target_col].copy()
        
        def _rolling_quantile(series):
            ret_df = series.to_frame(name='ret')
            ret_df['thres1'] = ret_df['ret'].rolling(self.label_zscore).quantile(0.75)
            ret_df['thres2'] = ret_df['ret'].rolling(self.label_zscore).quantile(0.25)
            conditions = [
                ret_df['ret'] > ret_df['thres1'],
                ret_df['ret'] < ret_df['thres2']
            ]
            choices = [1, -1]
            ret_df['reset_label'] = np.select(conditions, choices, default=0)
            return ret_df['reset_label']
            
        tmp['reset_label'] = tmp.groupby('code')[self.target_col].transform(_rolling_quantile)
        
        return pd.Series(data=tmp['reset_label'].values, index=data.index)
        
    def _zscore_(self, series):
        return (series - series.rolling(self.ft_zscore).mean()) / series.rolling(self.ft_zscore).std()
    
    def create_time_decay_weights(self, n: int, decay_rate: float = 0.9): # 时间衰减权重
        position = np.arange(n)
        normalized_position = position / (n - 1)
        distance = 1 - normalized_position 
        weights = decay_rate ** distance # 距离越远,指数越小(权重越小)
        return weights * n / weights.sum()
    
    def _train_(self, X_train, y_train, X_valid, y_valid):

        def objective(trial):
            params_ = {
                'objective': 'binary',
                'metric': 'binary_logloss',
                'boosting_type': 'gbdt',
                'verbosity': -1,
                # 'device': 'gpu',
                # 'gpu_platform_id': 0,
                # 'gpu_device_id': 0,
                'seed': 42,
                'random_state': 42,
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1),
                'num_leaves': trial.suggest_int('num_leaves', 4, 150),
                'max_depth': trial.suggest_int('max_depth', 3, 15),
                'min_data_in_leaf': trial.suggest_int('min_data_in_leaf', 3, 100),
                'feature_fraction': trial.suggest_float('feature_fraction', 0.6, 1.0),
                'bagging_fraction': trial.suggest_float('bagging_fraction', 0.6, 1.0),
                'bagging_freq': trial.suggest_int('bagging_freq', 1, 10),
                'lambda_l1': trial.suggest_float('lambda_l1', 0.0, 5.0),
                'lambda_l2': trial.suggest_float('lambda_l2', 0.0, 5.0)
            }
            
            model = lgb.LGBMClassifier(**params_, n_estimators=1000)
            model.fit(
                X_train, y_train,
                eval_set=[(X_valid, y_valid)],
                eval_metric='binary_logloss',
                sample_weight=self.create_time_decay_weights(n=len(X_train), decay_rate=0.95),
                callbacks=[lgb.early_stopping(stopping_rounds=10, verbose=False)],
            )
            valid_pred = model.predict_proba(X_valid)[:,1]
            auc = roc_auc_score(y_valid, valid_pred)
            return auc
        
        sampler = optuna.samplers.TPESampler(seed=42)
        study = optuna.create_study(direction='maximize', sampler=sampler, study_name='LGBM_clf_Optimization')
        study.optimize(objective, n_trials=40, n_jobs=1)
        best_params = study.best_params
        best_params.setdefault('random_state', 42)
        best_params.setdefault('seed', 42)
        best_params.setdefault('bagging_seed', 42)
        best_params.setdefault('feature_fraction_seed', 42)
        print(f'贝叶斯超参数搜索下的最优超参数组合：{best_params}')
        best_model = lgb.LGBMClassifier(**best_params, n_estimators=700)
        best_model.fit(
            X_train, y_train,
            eval_set=[(X_valid, y_valid)],
            eval_metric='binary_logloss',
            sample_weight=self.create_time_decay_weights(n=len(X_train), decay_rate=0.95),
            callbacks=[lgb.early_stopping(stopping_rounds=10, verbose=False)],
        )
        
        class_report = classification_report(y_valid, best_model.predict(X_valid).round())
        print("Validation Classification Report:\n", class_report)
        return best_model
        
    def _predict_(self, model, X, thres1 = 0.4, thres2 = 0.6):
        signals = model.predict_proba(X)[:,1]
        signals = np.where(signals > thres2, 1, np.where(signals < thres1, -1, 0))
        return pd.Series(signals, index=X.index, name='signal')
    
    def _plot_reset_label(self, data):

        code = '300750' 
        
        plot_data = data[data['code']==code].reset_index(drop=True).copy()
        
        if len(plot_data) == 0:
            raise ValueError(f"No data found for code {code}")

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(20, 12))  # 2行1列，高度调整

        # --- 图1：价格与标签（上方） ---
        ax1.plot(plot_data['date'], plot_data['close'], label='close', color='royalblue', alpha=0.8, linewidth=1)
        mask_pos = plot_data[self.label] == 1
        mask_neg = plot_data[self.label] == -1
        ax1.scatter(
            plot_data.loc[mask_pos, 'date'], 
            plot_data['close'][mask_pos] + 0.02,  # 上方偏移
            color='red', marker='^', s=25, label='label=1'
        )
        ax1.scatter(
            plot_data.loc[mask_neg, 'date'], 
            plot_data['close'][mask_neg] - 0.02,  # 下方偏移
            color='green', marker='v', s=25, label='label=-1'
        )

        ax1.set_title(f'Price with Label | {code}_{plot_data['date'].min().strftime("%Y-%m-%d")}——{plot_data['date'].max().strftime("%Y-%m-%d")}', pad=20)  # pad增加标题间距
        ax1.set_ylabel('Price')
        ax1.set_xlabel('Date')
        ax1.legend()
        ax1.grid(alpha=0.3)  # 添加浅色网格
        ax1.tick_params(axis='x', rotation=45)

        # --- 图2：收益率与标签（下方） ---
        ax2.plot(plot_data['date'], plot_data['ret'], label='Return', color='royalblue', alpha=0.8, linewidth=1)
        ax2.scatter(
            plot_data.loc[mask_pos, 'date'], 
            plot_data['ret'][mask_pos], 
            color='red', marker='o', s=25, label='label=1'
        )
        ax2.scatter(
            plot_data.loc[mask_neg, 'date'], 
            plot_data['ret'][mask_neg], 
            color='green', marker='o', s=25, label='label=-1'
        )
        ax2.set_title(f'Return with Label | {code}_{plot_data['date'].min().strftime("%Y-%m-%d")}_{plot_data['date'].max().strftime("%Y-%m-%d")}', pad=20)
        ax2.set_ylabel('Return')
        ax2.legend()
        ax2.grid(alpha=0.3)
        ax2.tick_params(axis='x', rotation=45)

        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, f'Price_Return_with_Label_{code}.png'), dpi=400)
        plt.show()
        
    
    
    
    
