import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, roc_auc_score
from factor import TrendIndicators, MeanRevertingIndicators, MomentumIndicators, CycleIndicators, VolumeIndicators
from strategy import Strategy
from Model import Siganl_Model
from analysis import _Analysis_bt_p

from tqdm import tqdm
from joblib import Parallel, delayed
import matplotlib.pyplot as plt
import seaborn as sns
import os
import pickle
import random
import warnings
warnings.filterwarnings('ignore')

os.environ['PYTHONHASHSEED'] = '42'
random.seed(42)
np.random.seed(42)

# file = '/home/zhuzhoufan/zhaoyingbo/金融计量/data/top10_stock_data.csv'
file = '/home/zhuzhoufan/zhaoyingbo/金融计量/data/all_stock_data.csv'
file_pcf = '/home/zhuzhoufan/zhaoyingbo/金融计量/data/159915_pcf_20240830.csv'
etf_net_value = 1.5121

feature_cols = [
    'open', 'high', 'low', 'close', 'volume', 'amount',
    'sma', 'ema', 'wma', 'macd', 'macd_signal', 'macd_hist', 'adx', 
    'rsi', 'stoch_k', 'stoch_d', 'williams_r', 'cci', 'bb_upper', 'bb_middle', 'bb_lower',
    'mom', 'roc', 'rocp', 'rocr', 'rocr100', 'cmo', 'trix',
    'ht_sine', 'ht_sine_lead', 'ht_dcperiod', 'ht_dcphase', 
    'ht_phasor_inphase', 'ht_phasor_quadrature', 'ht_trendmode',
    'obv'
]

beg_end_date = {
    'train': ('2020-01-01', '2023-08-31'),
    'valid': ('2023-09-01', '2024-08-31'),
    'test': ('2024-09-01', '2025-10-09')
}

def _apply_indicator_to_groups(data, method_dict, desc):
    frames = []
    for fn, func in tqdm(method_dict.items(), desc=desc):
        indicator_name = fn.replace('calculate_', '')
        def _wrapper(g, func=func, indicator_name=indicator_name):
            out = func(g)
            if isinstance(out, pd.DataFrame):
                out.index = g.index
                return out
            if isinstance(out, (np.ndarray, pd.Series)):
                return pd.DataFrame({indicator_name: pd.Series(out, index=g.index)}, index=g.index)
            if isinstance(out, tuple):
                return pd.DataFrame({f"{indicator_name}_{i}": pd.Series(arr, index=g.index)
                                        for i, arr in enumerate(out)}, index=g.index)
            return pd.DataFrame({indicator_name: pd.Series(out, index=g.index)}, index=g.index)
        res = data.groupby('code').apply(_wrapper).reset_index(level=0, drop=True)
        frames.append(res)
    if frames:
        return pd.concat([data] + frames, axis=1)
    return data

def _calc_ret(data):
    data['ret'] = (data['close'] / data['open']) - 1
    data['ret_lead1d'] = data['ret'].shift(-1)
    data['ret_lead5d'] = data['ret'].shift(-5)
    data['ret_lead10d'] = data['ret'].shift(-10)
    return data

def _icir_(data, save_dir, ld=1):
    
    def _zscore_(series):
        return (series - series.rolling(14).mean()) / series.rolling(14).std()
    
    icir_data = data.copy()
    icir_data['date'] = pd.to_datetime(icir_data['date'])
    icir_data[feature_cols] = icir_data[feature_cols].groupby(icir_data['code']).transform(_zscore_)
    icir_data = icir_data.dropna(subset=[f'ret_lead{ld}d'] + feature_cols).reset_index(drop=True).copy()

    # timestamp = [set(group['date'].unique()) for _, group in icir_data.groupby('code')]
    # print(timestamp[0])
    # common_timestamp = set.intersection(*timestamp)
    # print(len(common_timestamp))
    common_times_sorted = sorted(icir_data['date'].unique())
    icir_df = pd.DataFrame(columns=feature_cols, index=common_times_sorted)
    
    for time_step in common_times_sorted:
        mask = (icir_data['date'] == time_step)
        corr_ = icir_data.loc[ mask, feature_cols + [f'ret_lead{ld}d'] ].corr()
        icir_df.loc[ time_step, feature_cols ] = corr_.loc[ f'ret_lead{ld}d', feature_cols ].values
    
    ic = icir_df.mean(axis=0)
    ir = icir_df.mean(axis=0) / icir_df.std(axis=0)
    ic.dropna(inplace=True)
    ir.dropna(inplace=True)
    ic.sort_values(ascending=False, inplace=True)
    ir = ir[ic.index]

    fig, ax1 = plt.subplots(figsize=(10, 10))
    color_ic = 'tab:purple'
    bars_ic = ax1.barh(ic.index, ic, color=color_ic, alpha=0.5, label='IC', height=0.4)
    ax1.set_xlabel('IC', color=color_ic)
    ax1.tick_params(axis='x', labelcolor=color_ic)
    ax1.grid(True, axis='x')
    ax1.set_ylabel('Factor')
    ax2 = ax1.twinx()
    color_ir = 'tab:red'
    bars_ir = ax2.barh(ir.index, ir, color=color_ir, alpha=0.5, label='IR', height=0.4)
    ax2.set_xlabel('IR', color=color_ir)
    ax2.tick_params(axis='x', labelcolor=color_ir)
    ax2.grid(True, axis='x')
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='lower left')
    plt.title('IC and IR')
    plt.tight_layout()
    plt.savefig(f'{save_dir}/_ICIR_.png', dpi=400)
    plt.show()
    plt.close()

    corr_matrix = icir_data[feature_cols + [f'ret_lead{ld}d']].corr()
    plt.figure(figsize=(15, 15))
    sns.heatmap(
        corr_matrix, 
        cmap="coolwarm", 
        vmin=-1,        
        vmax=1,        
        center=0,       
        linewidths=0.5, 
        linecolor="white"
    )
    plt.title("Factor Correlation Heatmap ", fontsize=14, pad=20)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout() 
    plt.savefig(f"{save_dir}/_correlation_heatmap.png", dpi=400, bbox_inches="tight")
    plt.show()
    
    return ic, ir, corr_matrix

def _icir_selected_(ic, ir, corr_matrix, threshold = 0.7, save_dir = '.'):
    
    selected_factor_list = []
    ic_thres = np.quantile(ic, 0.1)
    ic = ic[ic >= ic_thres]
    ir = ir[ic.index]
    cross_factor_corr = corr_matrix.loc[ic.index, ic.index]
    ic_copy = ic.copy()
    for i in range(150):
        selected_factor = ic_copy.abs().idxmax()  # 找到IC最大的因子
        selected_factor_list.append(selected_factor)  # 存到我要的list里面去
        # 取出已经被选出来的因子和其他因子对应的相关系数
        corr_tem = cross_factor_corr[selected_factor]
        remain_factor = corr_tem.loc[corr_tem.abs() <= threshold].index.values  # 看看能够保留下来的是哪些因子

        cross_factor_corr = cross_factor_corr.loc[remain_factor, remain_factor]
        ic_copy = ic_copy[remain_factor]

        if ic_copy.shape[0] < 1:
            break
        
    ic = ic.loc[selected_factor_list]
    ir = ir.loc[selected_factor_list]
    ic.sort_values(ascending=False, inplace=True)
    ir = ir[ic.index]

    fig, ax1 = plt.subplots(figsize=(10, 10))

    color_ic = 'tab:purple'
    bars_ic = ax1.barh(ic.index, ic, color=color_ic, label='IC', height=0.4)
    ax1.set_xlabel('IC', color=color_ic)
    ax1.tick_params(axis='x', labelcolor=color_ic)
    ax1.grid(True, axis='x')
    ax1.set_ylabel('Factor')
    ax2 = ax1.twinx()
    color_ir = 'tab:red'
    bars_ir = ax2.barh(ir.index, ir, color=color_ir, alpha=0.5, label='IR', height=0.4)
    ax2.set_xlabel('IR', color=color_ir)
    ax2.tick_params(axis='x', labelcolor=color_ir)
    ax2.grid(True, axis='x')

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right')

    plt.title('IC and IR (selected Factor)')
    plt.tight_layout()
    plt.savefig(f"{save_dir}/_ICIR_selected.png", dpi=400, bbox_inches="tight")
    plt.show()
    plt.close()
    
    return selected_factor_list

def _back_test_(single_code_data, factor, signal, ld=1, baseposition=100, stop_loss_pct=None, pos_thres=np.inf):
    strategy = Strategy(
        price_data = single_code_data,
        factor = factor,
        signal = signal,
        ld = ld
    )
    
    orders, positions, navs = strategy.run_backtest_stock(baseposition = baseposition,
                                                    retain_capital = etf_net_value * 1e6 * 6,
                                                    slippage = 0.01,
                                                    fee = 0.0003,
                                                    long_short = 'bothside',
                                                    exit_mode = 'otherwise',
                                                    stop_loss_pct = stop_loss_pct,
                                                    pos_thres = pos_thres)
    
    return orders, positions, navs


if __name__ == "__main__":
    ld = 1
    label_zscore = 14
    ft_zscore = 14
    t1 = 0.3
    t2 = 0.6
    slippage = 0.01
    fee = 0.0003
    save_dir = f'/home/zhuzhoufan/zhaoyingbo/金融计量/results/{file.split("/")[-1].split("_")[0]}'
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    etf_pcf = pd.read_csv(file_pcf, header=0, dtype={'stock_code': str, 'shares': int}) # 获取 ETF 持仓（季报数据)
    data = pd.read_csv(file)
    data['date'] = pd.to_datetime(data['date'])
    data['code'] = data['code'].astype(str)
    
    if not os.path.exists(f'/home/zhuzhoufan/zhaoyingbo/金融计量/data/{file.split("/")[-1].split("_")[0]}_stock_data_v2.csv'):
        Trend = TrendIndicators()
        MeanRevert = MeanRevertingIndicators()
        MoM = MomentumIndicators()
        Cycle = CycleIndicators()
        Vol = VolumeIndicators()
        data = _apply_indicator_to_groups(data, Trend.__dict__(), desc="Calculating Trend Indicators")
        data = _apply_indicator_to_groups(data, MeanRevert.__dict__(), desc="Calculating Mean Reverting Indicators")
        data = _apply_indicator_to_groups(data, MoM.__dict__(), desc="Calculating Momentum Indicators")
        data = _apply_indicator_to_groups(data, Cycle.__dict__(), desc="Calculating Cycle Indicators")
        data = _apply_indicator_to_groups(data, Vol.__dict__(), desc="Calculating Volume Indicators")
        
        data = data.groupby('code').apply(_calc_ret).reset_index(level=0, drop=True)
        data.to_csv(f'/home/zhuzhoufan/zhaoyingbo/金融计量/data/{file.split('/')[-1].split('_')[0]}_stock_data_v2.csv', index=None)
    else:
        data = pd.read_csv(f'/home/zhuzhoufan/zhaoyingbo/金融计量/data/{file.split('/')[-1].split("_")[0]}_stock_data_v2.csv', header=0, dtype={'code': str})
        data['date'] = pd.to_datetime(data['date'])
    data_fortest = data.copy()
    
    ic, ir, corr_m = _icir_(data, save_dir=f'/home/zhuzhoufan/zhaoyingbo/金融计量/results/{file.split('/')[-1].split('_')[0]}', ld=ld)
    selected_factors = _icir_selected_(ic, ir, corr_m, threshold=0.8, save_dir=f'/home/zhuzhoufan/zhaoyingbo/金融计量/results/{file.split('/')[-1].split('_')[0]}')
    print(f'IC&IR及相关性过滤前, 因子数量: {len(feature_cols)} | 过滤后, 因子数量: {len(selected_factors)}')
    feature_cols = selected_factors
    print(f'过滤后入模因子: {feature_cols}')
    
    #模型训练
    Signal_model = Siganl_Model(
        feature_cols = feature_cols,
        target_col = f'ret_lead{ld}d',
        save_dir = f'/home/zhuzhoufan/zhaoyingbo/金融计量/results/{file.split('/')[-1].split('_')[0]}',
        label_zscore = label_zscore,
        ft_zscore = ft_zscore,
    )
    
    train_set, valid_set, test_set = Signal_model._data_preparing_(
        data = data,
        beg_train = beg_end_date['train'][0],
        end_train = beg_end_date['train'][1],
        beg_valid = beg_end_date['valid'][0],
        end_valid = beg_end_date['valid'][1],
        beg_test = beg_end_date['test'][0],
        end_test = beg_end_date['test'][1],
    )
    
    if not os.path.exists(os.path.join(save_dir, f'model_ld{ld}_yzscore{label_zscore}_xzscore{ft_zscore}.pkl')):
        model = Signal_model._train_(
            X_train = train_set[0][feature_cols],
            y_train = train_set[1],
            X_valid = valid_set[0][feature_cols],
            y_valid = valid_set[1],
        )
        with open(os.path.join(save_dir, f'model_ld{ld}_yzscore{label_zscore}_xzscore{ft_zscore}.pkl'), 'wb') as f:
            pickle.dump(model, f)
    else:
        with open(os.path.join(save_dir, f'model_ld{ld}_yzscore{label_zscore}_xzscore{ft_zscore}.pkl'), 'rb') as f:
            model = pickle.load(f)
    
    # 回测信号
    signals_df = pd.DataFrame(index=test_set[0].index)
    signals_df['date'] = test_set[0]['date']
    signals_df['code'] = test_set[0]['code']
    signals_df = signals_df.merge(data_fortest[['code', 'date', 'open', 'close']], on=['code', 'date'], how='left')
    model_signals = Signal_model._predict_(model, test_set[0][feature_cols], thres1=t1, thres2=t2)
    model_signals_proba = model.predict_proba(test_set[0][feature_cols])[:,1]
    
    signals_df['model_signals'] = model_signals
    
    # 绘制300750的预测信号下的买卖点
    stocks = ['300750', '300308', '300803']
    for stock in stocks:
        fig, ax = plt.subplots(figsize=(12, 6))
        plot_data = signals_df[signals_df['code'] == stock].reset_index(drop=True).copy()
        plot_data = plot_data.merge(data_fortest[['code', 'date', 'volume']], on=['code', 'date'], how='left')
        ax.plot(plot_data['date'], plot_data['close'], label='Close Price', color='blue')
        ax.scatter(plot_data.loc[plot_data['model_signals'] == 1, 'date'], plot_data.loc[plot_data['model_signals'] == 1, 'close'], label='Buy Signal', marker='^', color='red', s=25)
        ax.scatter(plot_data.loc[plot_data['model_signals'] == -1, 'date'], plot_data.loc[plot_data['model_signals'] == -1, 'close'], label='Sell Signal', marker='v', color='green', s=25)
        ax.set_xlabel('Date', fontsize=12)
        # ax.xaxis.set_major_formatter(plt.FixedFormatter(plot_data['date'].dt.strftime('%Y-%m-%d')))
        ax.tick_params(axis='x', rotation=45)
        ax.grid(True)
        ax.set_title(f'Signals on Close Price | {'300750'}| Testing-Period {plot_data['date'].min().date()}——{plot_data['date'].max().date()}', fontsize=14, pad=15)
        ax1 = ax.twinx()
        ax1.bar(plot_data['date'], plot_data['volume'], alpha=0.5, color='gray', label='Volume', width=1.5)
        ax1.set_ylim(0, plot_data['volume'].max() * 2)
        ax1.set_ylabel('Volume', fontsize=12)
        lines, labels = ax.get_legend_handles_labels()
        lines1, labels1 = ax1.get_legend_handles_labels()
        ax.legend(lines + lines1, labels + labels1, loc='upper left')
        plt.tight_layout()
        plt.savefig(f'{save_dir}/{stock}_predsignals_on_close_price.png', dpi=800)
        plt.show()
        plt.close()
    
    signals_df['model_signals_proba'] = model_signals_proba
    mask_bi = test_set[1] != 0
    print(f'AUC Score: {roc_auc_score(test_set[1][mask_bi], signals_df.loc[mask_bi, 'model_signals_proba']):.3%}')
    print('Testset Classification Report:\n', classification_report(test_set[1], model_signals))
    print(f'1 Signals w/o r_signal | Recall: { ( (signals_df['model_signals']==1) & (test_set[1]==1) ).sum() / (test_set[1]==1).sum() :.3%} | Precision: { ( (signals_df['model_signals']==1) & (test_set[1]==1) ).sum() / (signals_df['model_signals']==1).sum() :.3%}')
    print(f'-1 Signals w/o r_signal | Recall: { ( (signals_df['model_signals']==-1) & (test_set[1]==-1) ).sum() / (test_set[1]==-1).sum() :.3%} | Precision: { ( (signals_df['model_signals']==-1) & (test_set[1]==-1) ).sum() / (signals_df['model_signals']==-1).sum() :.3%}')
    print(f'±1 Signals w/o r_signal | Recall: { ( (signals_df['model_signals']!=0) & (test_set[1]!=0) ).sum() / (test_set[1]!=0).sum() :.3%} | Precision: { ( (signals_df['model_signals']!=0) & (test_set[1]!=0) ).sum() / (signals_df['model_signals']!=0).sum() :.3%}')

    # 回测
    BASEPOSITIONS = dict(zip(etf_pcf['stock_code'], etf_pcf['shares']))
    CODES = test_set[0]['code'].unique().tolist()
    for code in CODES:
        if code not in BASEPOSITIONS:
            BASEPOSITIONS[code] = 0 # 补充code，底仓设为0
    bt_data = pd.DataFrame(index=test_set[0].index)
    bt_data['code'] = test_set[0]['code']
    bt_data['date'] = test_set[0]['date']
    bt_data = bt_data.merge(data_fortest[['code', 'date', 'open', 'close']], on=['code', 'date'], how='left')
    
    # results = Parallel(n_jobs=1)(
    #     delayed(_back_test_)(
    #         single_code_data = bt_data[bt_data['code'] == str(code)],
    #         factor = None,
    #         signal = signals_df[signals_df['code'] == str(code)]['model_signals'],
    #         ld = ld,
    #         baseposition = BASEPOSITIONS[code],
    #         stop_loss_pct = 0.03,
    #         pos_thres = 2
    #     ) for code in tqdm(CODES, desc='Back Test') if code in BASEPOSITIONS.keys()
    # )
    # ORDERS, POSITIONS, NAVS = zip(*results)  
    # df_orders = pd.concat(ORDERS, axis=0).reset_index(drop=True)
    # df_positions = pd.concat(POSITIONS, axis=0).reset_index(drop=True)
    # df_navs = pd.concat(NAVS, axis=0).reset_index(drop=True)
    
    strategy_instance = Strategy(
        price_data=None,
        factor=None,
        signal=None,
        ld=ld
    )
    bt_price_data = bt_data.copy()
    bt_signal_data = signals_df[['date', 'code', 'model_signals']].rename(columns={'model_signals': 'signal'})
    
    print("Starting Portfolio Backtest...")
    df_orders, df_positions, df_navs = strategy_instance.run_backtest_portfolio_v2(
        price_data = bt_price_data,
        signal_data = bt_signal_data,
        initial_capital = etf_net_value * 1e6 * 4,
        base_positions = BASEPOSITIONS,
        slippage = slippage,
        fee = fee,
        long_short = 'bothside',
        exit_mode = 'signal',  # 或 'overnight'
        stop_loss_pct = 0.10,            # 固定止损 3%
        trailing_stop_long_pct = 0.05,   # 多头动态止损 5% 回撤
        trailing_stop_short_pct = 0.05,  # 空头动态止损 5% 反弹
        pos_thres_per_stock = 2
    )
    print("Portfolio Backtest Finished.")
    
    df_navs.to_csv(f'/home/zhuzhoufan/zhaoyingbo/金融计量/results/{file.split('/')[-1].split('_')[0]}/{file.split('/')[-1].split('_')[0]}_stock_navs.csv', index=None)
    df_orders.to_csv(f'/home/zhuzhoufan/zhaoyingbo/金融计量/results/{file.split('/')[-1].split('_')[0]}/{file.split('/')[-1].split('_')[0]}_stock_orders.csv', index=None)
    df_positions.to_csv(f'/home/zhuzhoufan/zhaoyingbo/金融计量/results/{file.split('/')[-1].split('_')[0]}/{file.split('/')[-1].split('_')[0]}_stock_positions.csv', index=None)
    
    _Analysis_bt_p(
        tot_al = etf_net_value * 1e6 * 5,
        save_dir = f'/home/zhuzhoufan/zhaoyingbo/金融计量/results/{file.split('/')[-1].split('_')[0]}',
        order_path = f'/home/zhuzhoufan/zhaoyingbo/金融计量/results/{file.split('/')[-1].split('_')[0]}/{file.split('/')[-1].split('_')[0]}_stock_orders.csv',
        position_path = f'/home/zhuzhoufan/zhaoyingbo/金融计量/results/{file.split('/')[-1].split('_')[0]}/{file.split('/')[-1].split('_')[0]}_stock_positions.csv',
        nav_path = f'/home/zhuzhoufan/zhaoyingbo/金融计量/results/{file.split('/')[-1].split('_')[0]}/{file.split('/')[-1].split('_')[0]}_stock_navs.csv',
    )
    