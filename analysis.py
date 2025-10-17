import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import itertools

def _Analysis_bt_p(
    tot_al: float,
    save_dir: str,
    order_path: str,
    position_path: str,
    nav_path: str,
    log_ = False
    ):
    
    def _calc_indicators(df, allocation=1e6):
        
        total_days = len(df['date'].unique())
        df['daily_return'] = df['pnl'] / allocation
        annualized_return = df['daily_return'].sum() / total_days * 252 if total_days > 0 else 0
        annualized_volatility = df['daily_return'].std() * np.sqrt(252)
        sharpe_ratio = (annualized_return ) / annualized_volatility if annualized_volatility != 0 else np.nan
        df['cumulative_return'] = df['daily_return'].cumsum()
        cum_max = df['cumulative_return'].cummax()
        drawdown = df['cumulative_return'] - cum_max
        max_drawdown = drawdown.min()
        calmar_ratio = annualized_return / abs(max_drawdown) if max_drawdown != 0 else np.nan
        return {
            "年化收益率": f'{annualized_return:.3%}',
            "年化波动率": f'{annualized_volatility:.3%}',
            "夏普比率": f'{sharpe_ratio:.3f}',
            "最大回撤":f'{max_drawdown:.3%}',
            "卡玛比率": f'{calmar_ratio:.3f}'
        }

    df_orders = pd.read_csv(order_path, header=0)
    df_orders['date'] = pd.to_datetime(df_orders['date'])
    df_orders['code'] = df_orders['code'].astype(str)

    df_positions = pd.read_csv(position_path, header=0)
    df_positions['date'] = pd.to_datetime(df_positions['date'])
    df_positions['code'] = df_positions['code'].astype(str)

    df_navs = pd.read_csv(nav_path, header=0)
    df_navs['date'] = pd.to_datetime(df_navs['date'])
    if 'code' in df_navs.columns:
        df_navs['code'] = df_navs['code'].astype(str)

    if 'total_nav' in df_navs.columns:
        df_navs.rename(columns={'total_nav': 'nav'}, inplace=True)

    nav_df = df_navs[['date', 'nav']].copy()
    if 'hold_value' in df_navs.columns:
        nav_df['hold_value'] = df_navs['hold_value']
    if 'cash' in df_navs.columns:
        nav_df['cash'] = df_navs['cash']

    df_orders['pnl'] = df_orders['pnl'].fillna(0)
    if 'pnl_bf' not in df_orders.columns:
        df_orders['pnl_bf'] = df_orders['pnl']

    pnl_df = (
        df_orders
        .groupby('date')[['pnl', 'pnl_bf']]
        .sum()
        .reset_index()
    )

    res_df = nav_df.merge(pnl_df, on='date', how='left').fillna(0)
    res_df['cumulative_pnl_bf'] = res_df['pnl_bf'].cumsum().ffill()
    res_df['cumulative_pnl'] = res_df['pnl'].cumsum().ffill()
    res_df['cummax_pnl'] = res_df['cumulative_pnl'].cummax()
    res_df['drawdown'] = res_df['cumulative_pnl'] - res_df['cummax_pnl']
    res_df['drawdown_depth'] = res_df['cummax_pnl'] - res_df['cumulative_pnl']
    res1 = res_df[['date', 'pnl', 'cumulative_pnl']]
    res2 = res_df[['date', 'pnl_bf', 'cumulative_pnl_bf']]

    fig, ax1 = plt.subplots(figsize=(12, 6))
    ax1.bar(res1['date'], res1['pnl'], color='b', alpha=0.6, label='Daily PnL')
    ax1.plot(res1['date'], res1['cumulative_pnl'], marker='o', linestyle='-', color='r', markersize=2, label='Cumulative PnL')
    ax1.plot(res2['date'], res2['cumulative_pnl_bf'], marker='o', linestyle='-', color='g', markersize=2, label='Cumulative PnL (PreCommission)')
    ax1.set_title('Daily PnL (Bar) | Cumulative PnL (Line)')
    ax1.set_xlabel('Date')
    ax1.set_ylabel('PnL')
    handles1, labels1 = ax1.get_legend_handles_labels()
    ax1.grid(True)
    ax1.yaxis.set_major_formatter(ticker.ScalarFormatter())
    ax1.yaxis.get_major_formatter().set_scientific(False)
    for label in ax1.get_xticklabels():
        label.set_rotation(45)

    ax2 = ax1.twinx()
    ax2.bar(res_df['date'], res_df['drawdown_depth'], color='red', alpha=0.3, label='Drawdown')
    ax2.set_ylim(0, res_df['drawdown_depth'].max() * 2)
    ax2.set_ylabel('Drawdown')
    ax2.yaxis.set_major_formatter(ticker.ScalarFormatter())
    ax2.yaxis.get_major_formatter().set_scientific(False)
    ax2.invert_yaxis()
    ax2.tick_params(axis='y', colors='red')
    ax2.spines['right'].set_position(('outward', 0))
    ax2.xaxis.set_ticks_position('top')
    ax2.xaxis.set_label_position('top')
    ax2.tick_params(axis='x', labelbottom=False, labeltop=True)
    for label in ax2.get_xticklabels():
        label.set_rotation(45)
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(handles1 + handles2, labels1 + labels2, loc='upper left')
    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    save_filename = f"_pnl_plot.png"
    full_save_path = os.path.join(save_dir, save_filename)
    plt.savefig(full_save_path)
    plt.show()
    
    plt.figure(figsize=(12, 6))
    plt.plot(res_df['date'], res_df['nav'], marker='o', linestyle='-', color='b', markersize=2, label='Total NAV')
    plt.title(f'Total NAV | {res_df['date'].min().date()}——{res_df['date'].max().date()}')
    plt.xlabel('Date')
    plt.ylabel('Total NAV')
    plt.legend()
    plt.grid(True)
    ax = plt.gca()
    ax.yaxis.set_major_formatter(ticker.ScalarFormatter())
    ax.yaxis.get_major_formatter().set_scientific(False)
    plt.xticks(rotation=45)
    plt.tight_layout()
    save_filename = f"_nav_plot.png"
    full_save_path = os.path.join(save_dir, save_filename)
    plt.savefig(full_save_path)
    plt.show()

    if 'held_days' in df_positions.columns:
        avg_held_days = f"{df_positions['held_days'].dropna().mean():.2f} 天"
    else:
        avg_held_days = 'N/A'

    traded_codes = len(df_orders['code'].unique())
    nav_code_count = len(df_navs['code'].unique()) if 'code' in df_navs.columns else traded_codes

    print(_calc_indicators(pnl_df, allocation=tot_al))
    print(f"交易笔数： {len(df_orders[~df_orders['pnl'].isnull()])} | 盈利笔数： {len(df_orders[df_orders['pnl']>0])} | 亏损笔数： {len(df_orders[df_orders['pnl']<0])} | 平手笔数： {len(df_orders[df_orders['pnl']==0])}")
    print(f"平均持仓时间： {avg_held_days}")
    print(f"交易股票数： {traded_codes} | 占比： {traded_codes / nav_code_count :.2%}")
    print(f"费前胜率： {len(df_orders[df_orders['pnl_bf']>0])/len(df_orders[~df_orders['pnl'].isnull()]) :.2%} | 费后胜率： {len(df_orders[df_orders['pnl']>0])/len(df_orders[~df_orders['pnl'].isnull()]) :.2%}")

    if log_:
        return {
            "指标": _calc_indicators(pnl_df, allocation=tot_al),
            "交易笔数": len(df_orders[~df_orders['pnl'].isnull()]),
            "盈利笔数": len(df_orders[df_orders['pnl']>0]),
            "亏损笔数": len(df_orders[df_orders['pnl']<0]),
            "平手笔数": len(df_orders[df_orders['pnl']==0]),
            "平均持仓时间": avg_held_days,
            "交易股票数": traded_codes,
            "交易股票占比": f'{traded_codes / nav_code_count :.2%}',
            "费前胜率": f'{len(df_orders[df_orders['pnl_bf']>0])/len(df_orders[~df_orders['pnl'].isnull()]) :.2%}',
            "费后胜率": f'{len(df_orders[df_orders['pnl']>0])/len(df_orders[~df_orders['pnl'].isnull()]) :.2%}'
        }

def _Analysis_bt_s(
    tot_al: float,
    save_dir: str,
    order_path: str,
    position_path: str,
    nav_path: str,
    log_=False
):
    def _calc_indicators(df, allocation=1e6):
        total_days = df['date'].nunique()
        df = df.copy()
        df['daily_return'] = df['pnl'] / allocation
        ann_ret = df['daily_return'].sum() / total_days * 252 if total_days else 0
        ann_vol = df['daily_return'].std(ddof=0) * np.sqrt(252)
        sharpe = ann_ret / ann_vol if ann_vol else np.nan
        df['cum_ret'] = df['daily_return'].cumsum()
        drawdown = df['cum_ret'] - df['cum_ret'].cummax()
        max_dd = drawdown.min()
        calmar = ann_ret / abs(max_dd) if max_dd else np.nan
        return {
            "年化收益率": f'{ann_ret:.3%}',
            "年化波动率": f'{ann_vol:.3%}',
            "夏普比率": f'{sharpe:.3f}',
            "最大回撤": f'{max_dd:.3%}',
            "卡玛比率": f'{calmar:.3f}'
        }

    df_orders = pd.read_csv(order_path)
    df_orders['date'] = pd.to_datetime(df_orders['date'])
    if 'code' in df_orders.columns:
        df_orders['code'] = df_orders['code'].astype(str)
    df_orders['pnl'] = df_orders['pnl'].fillna(0)
    if 'pnl_bf' not in df_orders.columns:
        df_orders['pnl_bf'] = df_orders['pnl']

    df_positions = pd.read_csv(position_path)
    df_positions['date'] = pd.to_datetime(df_positions['date'])
    if 'code' in df_positions.columns:
        df_positions['code'] = df_positions['code'].astype(str)

    df_navs = pd.read_csv(nav_path)
    df_navs['date'] = pd.to_datetime(df_navs['date'])
    if 'code' in df_navs.columns:
        df_navs['code'] = df_navs['code'].astype(str)

    if 'nav' not in df_navs.columns:
        df_navs['nav'] = df_navs.get('cash', 0).fillna(0) + df_navs.get('hold_value', 0).fillna(0)

    agg_cols = {'nav': 'sum'}
    if 'cash' in df_navs.columns:
        agg_cols['cash'] = 'sum'
    if 'hold_value' in df_navs.columns:
        agg_cols['hold_value'] = 'sum'
    nav_df = (df_navs.groupby('date', as_index=False).agg(agg_cols).sort_values('date'))
    pnl_df = (df_orders.groupby('date')[['pnl', 'pnl_bf']].sum().reset_index().sort_values('date'))

    res_df = nav_df.merge(pnl_df, on='date', how='left').fillna(0)
    res_df['cumulative_pnl'] = res_df['pnl'].cumsum()
    res_df['cumulative_pnl_bf'] = res_df['pnl_bf'].cumsum()
    res_df['cummax_pnl'] = res_df['cumulative_pnl'].cummax()
    res_df['drawdown'] = res_df['cumulative_pnl'] - res_df['cummax_pnl']
    res_df['drawdown_depth'] = res_df['cummax_pnl'] - res_df['cumulative_pnl']

    fig, ax1 = plt.subplots(figsize=(12, 6))
    ax1.bar(res_df['date'], res_df['pnl'], color='b', alpha=0.6, label='Daily PnL')
    ax1.plot(res_df['date'], res_df['cumulative_pnl'], color='r', linewidth=1.2, label='Cumulative PnL')
    ax1.plot(res_df['date'], res_df['cumulative_pnl_bf'], color='g', linewidth=1.2, label='Cumulative PnL (PreCommission)')
    ax1.set_title('Daily PnL (Bar) | Cumulative PnL (Line)')
    ax1.set_xlabel('Date')
    ax1.set_ylabel('PnL')
    ax1.grid(True)
    ax1.tick_params(axis='x', rotation=45)
    handles1, labels1 = ax1.get_legend_handles_labels()

    ax2 = ax1.twinx()
    ax2.bar(res_df['date'], res_df['drawdown_depth'], color='red', alpha=0.3, label='Drawdown')
    ax2.set_ylabel('Drawdown')
    ax2.invert_yaxis()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(handles1 + handles2, labels1 + labels2, loc='upper left')
    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(os.path.join(save_dir, '_pnl_plot_single.png'))
    plt.show()

    plt.figure(figsize=(12, 6))
    plt.plot(res_df['date'], res_df['nav'], color='b', linewidth=1.2, label='Total NAV')
    plt.title(f'Total NAV | {res_df["date"].min().date()}-{res_df["date"].max().date()}')
    plt.xlabel('Date')
    plt.ylabel('Total NAV')
    plt.legend()
    plt.grid(True)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, '_nav_plot_single.png'))
    plt.show()

    if 'held_days' in df_positions.columns:
        avg_held_days = f"{df_positions['held_days'].dropna().mean():.2f} 天"
    else:
        avg_held_days = 'N/A'

    traded_codes = df_orders['code'].nunique() if 'code' in df_orders.columns else 1

    indicators = _calc_indicators(pnl_df, allocation=tot_al)
    print(indicators)
    print(f"交易笔数： {len(df_orders)} | 盈利笔数： {len(df_orders[df_orders['pnl']>0])} | 亏损笔数： {len(df_orders[df_orders['pnl']<0])} | 平手笔数： {len(df_orders[df_orders['pnl']==0])}")
    print(f"平均持仓时间： {avg_held_days}")
    print(f"交易股票数： {traded_codes}")
    print(f"费前胜率： {len(df_orders[df_orders['pnl_bf']>0])/len(df_orders) if len(df_orders) else 0:.2%} | 费后胜率： {len(df_orders[df_orders['pnl']>0])/len(df_orders) if len(df_orders) else 0:.2%}")

    if log_:
        return {
            "指标": indicators,
            "交易笔数": len(df_orders),
            "盈利笔数": len(df_orders[df_orders['pnl']>0]),
            "亏损笔数": len(df_orders[df_orders['pnl']<0]),
            "平手笔数": len(df_orders[df_orders['pnl']==0]),
            "平均持仓时间": avg_held_days,
            "交易股票数": traded_codes,
            "费前胜率": f'{len(df_orders[df_orders['pnl_bf']>0])/len(df_orders) if len(df_orders) else 0:.2%}',
            "费后胜率": f'{len(df_orders[df_orders['pnl']>0])/len(df_orders) if len(df_orders) else 0:.2%}'
        }
  

    

