import pandas as pd
import numpy as np
from tqdm import tqdm

class Strategy:
    def __init__(self, price_data, factor, signal, ld):
        self.price_data = price_data.reset_index(drop=True).copy() if price_data is not None else None
        self.factor = factor.reset_index(drop=True) if factor is not None else None
        self.signal = signal.reset_index(drop=True) if signal is not None else None
        self.leading_day = ld
        
    def generate_signals(self, window=14):
        '''
        生成交易信号
        '''
        if self.factor is not None:
            long = self.factor.rolling(window=window).std() * 2 + self.factor.rolling(window=window).mean()
            cover_long = - self.factor.rolling(window=window).std() * 1 + self.factor.rolling(window=window).mean()
            short = - self.factor.rolling(window=window).std() * 2 + self.factor.rolling(window=window).mean()
            cover_short = self.factor.rolling(window=window).std() * 1 + self.factor.rolling(window=window).mean()
            
            self.price_data['signal'] = 0
            self.price_data.loc[self.factor > long, 'signal'] = 1
            self.price_data.loc[self.factor < cover_long, 'signal'] = 0
            self.price_data.loc[self.factor < short, 'signal'] = -1
            self.price_data.loc[self.factor > cover_short, 'signal'] = 0
        elif self.signal is not None:
            self.price_data['signal'] = self.signal
        else:
            raise ValueError("Either factor or signal must be provided.")
    
    def run_backtest_stock(self,
                     baseposition: int,
                     retain_capital = 1e6,
                     slippage = 0.01,
                     fee = 0.0001,
                     long_short = 'bothside',
                     exit_mode = 'overnight',
                     stop_loss_pct = None, # 固定点位止损逻辑
                     pos_thres = np.inf): # 持仓上限, 避免过多仓位暴露在单边风险下
        '''
        回测函数: 
        retain_capital: 初始资金, 配置底仓
        slippage: 滑点
        fee: 手续费
        long_short: 'long' 仅做多, 'short' 仅做空, 'bothside' 多空都做
        exit_mode: 'overnight' 隔夜平仓, otherwise: 随信号平仓
        '''
        self.generate_signals()
        self.price_data = self.price_data.sort_values(by='date').reset_index(drop=True)
        stock_id = self.price_data['code'].unique()[0]

        n = len(self.price_data)
        self.price_data['position'] = 0
        self.price_data.loc[0, 'position'] = baseposition
        cash = float(retain_capital)
        base_pos = int(baseposition)
        current_pos = int(base_pos)
        allow_long = long_short in ('bothside', 'long')
        allow_short = long_short in ('bothside', 'short')
        nav = []

        orders = []
        positions = []
        position_state = {
            'side': None,
            'shares': 0,
            'open_price': 0.0,
            'open_value': 0.0,
            'open_fee': 0.0,
            'open_date': None,
            'scheduled_cover_date': None
        }

        for i in range(n):
            date = self.price_data.loc[i, 'date']
            current_p = self.price_data.loc[i, 'close']
            signal = int(self.price_data.loc[i, 'signal'])
            position_logged = False

            # 新增: 止损检查逻辑 (最高优先级)
            if stop_loss_pct is not None and position_state['side'] is not None:
                unrealized_pnl_pct = 0
                if position_state['side'] == 'long':
                    # 以当前收盘价计算未实现盈亏
                    unrealized_pnl_pct = (current_p - position_state['open_price']) / position_state['open_price']
                elif position_state['side'] == 'short':
                    unrealized_pnl_pct = (position_state['open_price'] - current_p) / position_state['open_price']

                if unrealized_pnl_pct < -abs(stop_loss_pct):
                    shares = position_state['shares']
                    if position_state['side'] == 'long':
                        ret_cover = self._cover_long_(date, shares, current_p, slippage=slippage, fee=fee)
                        cash += ret_cover['cover_money'] - ret_cover['fee']
                        pnl_bf = ret_cover['cover_money'] - position_state['open_value']
                        pnl = (ret_cover['cover_money'] - ret_cover['fee']) - (position_state['open_value'] + position_state['open_fee'])
                        positions.append({
                            'date': date, 'code': stock_id,
                            'position_before_trading': current_pos, 'position_after_trading': current_pos - shares
                        })
                        orders.append({
                            'date': date, 
                            'code': stock_id, 
                            'type': 'stop_loss_long',
                            'price': ret_cover['cover_price'], 
                            'quantity': -shares, 
                            'money': ret_cover['cover_money'],
                            'fee': ret_cover['fee'], 
                            'cashin': ret_cover['cover_money'] - ret_cover['fee'],
                            'slippage': slippage, 
                            'pnl_bf': pnl_bf, 
                            'pnl': pnl
                        })
                        current_pos -= shares
                    else: # 'short'
                        ret_cover = self._cover_short_(date, shares, current_p, slippage=slippage, fee=fee)
                        cash -= ret_cover['cover_money'] + ret_cover['fee']
                        pnl_bf = position_state['open_value'] - ret_cover['cover_money']
                        pnl = (position_state['open_value'] - position_state['open_fee']) - (ret_cover['cover_money'] + ret_cover['fee'])
                        positions.append({
                            'date': date, 
                            'code': stock_id,
                            'position_before_trading': current_pos, 
                            'position_after_trading': current_pos + shares
                        })
                        orders.append({
                            'date': date, 
                            'code': stock_id, 
                            'type': 'stop_loss_short',
                            'price': ret_cover['cover_price'], 
                            'quantity': shares, 
                            'money': ret_cover['cover_money'],
                            'fee': ret_cover['fee'], 
                            'cashin': -(ret_cover['cover_money'] + ret_cover['fee']),
                            'slippage': slippage, 
                            'pnl_bf': pnl_bf, 
                            'pnl': pnl
                        })
                        current_pos += shares
                    
                    position_state = {
                        'side': None, 
                        'shares': 0, 
                        'open_price': 0.0, 
                        'open_value': 0.0,
                        'open_fee': 0.0, 
                        'open_date': None, 
                        'scheduled_cover_date': None
                    }
                    position_logged = True

            # 先处理隔夜模式下需要自动平仓的仓位
            if exit_mode == 'overnight' and position_state['side'] is not None:
                if position_state['scheduled_cover_date'] is not None and position_state['scheduled_cover_date'] == date:
                    shares = position_state['shares']
                    if position_state['side'] == 'long':
                        ret_cover = self._cover_long_(date, shares, current_p, slippage=slippage, fee=fee)
                        cash += ret_cover['cover_money'] - ret_cover['fee']
                        pnl_bf = ret_cover['cover_money'] - position_state['open_value']
                        pnl = (ret_cover['cover_money'] - ret_cover['fee']) - (position_state['open_value'] + position_state['open_fee'])
                        positions.append({
                            'date': date,
                            'code': stock_id,
                            'position_before_trading': current_pos,
                            'position_after_trading': current_pos - shares
                        })
                        orders.append({
                            'date': date,
                            'code': stock_id,
                            'type': 'cover_long',
                            'price': ret_cover['cover_price'],
                            'quantity': -shares,
                            'money': ret_cover['cover_money'],
                            'fee': ret_cover['fee'],
                            'cashin': ret_cover['cover_money'] - ret_cover['fee'],
                            'slippage': slippage,
                            'pnl_bf': pnl_bf,
                            'pnl': pnl
                        })
                        current_pos -= shares
                    else:
                        ret_cover = self._cover_short_(date, shares, current_p, slippage=slippage, fee=fee)
                        cash -= ret_cover['cover_money'] + ret_cover['fee']
                        pnl_bf = position_state['open_value'] - ret_cover['cover_money']
                        pnl = (position_state['open_value'] - position_state['open_fee']) - (ret_cover['cover_money'] + ret_cover['fee'])
                        positions.append({
                            'date': date,
                            'code': stock_id,
                            'position_before_trading': current_pos,
                            'position_after_trading': current_pos + shares
                        })
                        orders.append({
                            'date': date,
                            'code': stock_id,
                            'type': 'cover_short',
                            'price': ret_cover['cover_price'],
                            'quantity': shares,
                            'money': ret_cover['cover_money'],
                            'fee': ret_cover['fee'],
                            'cashin': -(ret_cover['cover_money'] + ret_cover['fee']),
                            'slippage': slippage,
                            'pnl_bf': pnl_bf,
                            'pnl': pnl
                        })
                        current_pos += shares

                    position_state = {
                        'side': None,
                        'shares': 0,
                        'open_price': 0.0,
                        'open_value': 0.0,
                        'open_fee': 0.0,
                        'open_date': None,
                        'scheduled_cover_date': None
                    }
                    position_logged = True

            # 信号驱动的平仓(仅在非隔夜模式触发)
            if exit_mode != 'overnight' and position_state['side'] is not None:
                if position_state['side'] == 'long' and signal == -1:
                    shares = position_state['shares']
                    ret_cover = self._cover_long_(date, shares, current_p, slippage=slippage, fee=fee)
                    cash += ret_cover['cover_money'] - ret_cover['fee']
                    pnl_bf = ret_cover['cover_money'] - position_state['open_value']
                    pnl = (ret_cover['cover_money'] - ret_cover['fee']) - (position_state['open_value'] + position_state['open_fee'])
                    positions.append({
                        'date': date,
                        'code': stock_id,
                        'position_before_trading': current_pos,
                        'position_after_trading': current_pos - shares,
                        'held_days': (pd.to_datetime(date) - pd.to_datetime(position_state['open_date'])).days
                    })
                    orders.append({
                        'date': date,
                        'code': stock_id,
                        'type': 'cover_long',
                        'price': ret_cover['cover_price'],
                        'quantity': -shares,
                        'money': ret_cover['cover_money'],
                        'fee': ret_cover['fee'],
                        'cashin': ret_cover['cover_money'] - ret_cover['fee'],
                        'slippage': slippage,
                        'pnl_bf': pnl_bf,
                        'pnl': pnl
                    })
                    current_pos -= shares
                    position_state = {
                        'side': None,
                        'shares': 0,
                        'open_price': 0.0,
                        'open_value': 0.0,
                        'open_fee': 0.0,
                        'open_date': None,
                        'scheduled_cover_date': None
                    }
                    position_logged = True
                elif position_state['side'] == 'short' and signal == 1:
                    shares = position_state['shares']
                    ret_cover = self._cover_short_(date, shares, current_p, slippage=slippage, fee=fee)
                    cash -= ret_cover['cover_money'] + ret_cover['fee']
                    pnl_bf = position_state['open_value'] - ret_cover['cover_money']
                    pnl = (position_state['open_value'] - position_state['open_fee']) - (ret_cover['cover_money'] + ret_cover['fee'])
                    positions.append({
                        'date': date,
                        'code': stock_id,
                        'position_before_trading': current_pos,
                        'position_after_trading': current_pos + shares,
                        'held_days': (pd.to_datetime(date) - pd.to_datetime(position_state['open_date'])).days
                    })
                    orders.append({
                        'date': date,
                        'code': stock_id,
                        'type': 'cover_short',
                        'price': ret_cover['cover_price'],
                        'quantity': shares,
                        'money': ret_cover['cover_money'],
                        'fee': ret_cover['fee'],
                        'cashin': -(ret_cover['cover_money'] + ret_cover['fee']),
                        'slippage': slippage,
                        'pnl_bf': pnl_bf,
                        'pnl': pnl
                    })
                    current_pos += shares
                    position_state = {
                        'side': None,
                        'shares': 0,
                        'open_price': 0.0,
                        'open_value': 0.0,
                        'open_fee': 0.0,
                        'open_date': None,
                        'scheduled_cover_date': None
                    }
                    position_logged = True

            # 处理新的建仓信号
            can_open_today = position_state['side'] is None
            has_next_day = (i < n - 1)
            if can_open_today:
                # 隔夜模式要求存在下一交易日, 否则无法在次日平仓
                if exit_mode == 'overnight' and not has_next_day:
                    pass
                else:
                    if signal == 1 and allow_long:
                        buy_price = current_p * (1 + slippage)
                        max_buy_qty = int(cash // buy_price) // 100 * 100 # 计算当前现金最大购买股数
                        max_buy_qty = min(max_buy_qty, max(0, pos_thres * base_pos - current_pos))
                        
                        if max_buy_qty > 0:
                            shares = max_buy_qty
                            ret_open = self._long_(date, shares, current_p, slippage=slippage, fee=fee)
                            cash -= ret_open['long_money'] + ret_open['fee']
                            positions.append({
                                'date': date,
                                'code': stock_id,
                                'position_before_trading': current_pos,
                                'position_after_trading': current_pos + shares
                            })
                            orders.append({
                                'date': date,
                                'code': stock_id,
                                'type': 'open_long',
                                'price': ret_open['long_price'],
                                'quantity': shares,
                                'money': ret_open['long_money'],
                                'fee': ret_open['fee'],
                                'cashin': -(ret_open['long_money'] + ret_open['fee']),
                                'slippage': slippage
                            })
                            current_pos += shares
                            position_state = {
                                'side': 'long',
                                'shares': shares,
                                'open_price': ret_open['long_price'],
                                'open_value': ret_open['long_money'],
                                'open_fee': ret_open['fee'],
                                'open_date': date,
                                'scheduled_cover_date': self.price_data.loc[i + self.leading_day, 'date'] if exit_mode == 'overnight' else None
                            }
                            position_logged = True
                    elif signal == -1 and allow_short and base_pos > 0:
                        shares = int(base_pos)
                        ret_open = self._short_(date, shares, current_p, slippage=slippage, fee=fee)
                        cash += ret_open['short_money'] - ret_open['fee']
                        positions.append({
                            'date': date,
                            'code': stock_id,
                            'position_before_trading': current_pos,
                            'position_after_trading': current_pos - shares
                        })
                        orders.append({
                            'date': date,
                            'code': stock_id,
                            'type': 'open_short',
                            'price': ret_open['short_price'],
                            'quantity': -shares,
                            'money': ret_open['short_money'],
                            'fee': ret_open['fee'],
                            'cashin': ret_open['short_money'] - ret_open['fee'],
                            'slippage': slippage
                        })
                        current_pos -= shares
                        position_state = {
                            'side': 'short',
                            'shares': shares,
                            'open_price': ret_open['short_price'],
                            'open_value': ret_open['short_money'],
                            'open_fee': ret_open['fee'],
                            'open_date': date,
                            'scheduled_cover_date': self.price_data.loc[i + self.leading_day, 'date'] if exit_mode == 'overnight' else None
                        }
                        position_logged = True

            # 无交易时记录当日持仓情况, 便于回溯
            if not position_logged:
                held_days = 0
                if position_state['side'] is not None and position_state['open_date'] is not None:
                    held_days = (pd.to_datetime(date) - pd.to_datetime(position_state['open_date'])).days
                positions.append({
                    'date': date,
                    'code': stock_id,
                    'position_before_trading': current_pos,
                    'position_after_trading': current_pos,
                    'held_days': held_days
                })

            # 记录当日净值(以收盘价计)
            daily_cash_flow = 0
            if orders:
                # 筛选出当天的所有交易
                todays_orders = [o for o in orders if pd.to_datetime(o['date']) == pd.to_datetime(date)]
                if todays_orders:
                    # 将当天所有交易的 cashin 加总
                    daily_cash_flow = sum(o['cashin'] for o in todays_orders)

            hold_value = current_pos * current_p
            nav.append({'date': date, 'code': stock_id, 'cash': cash, 'position': current_pos, 'price': current_p,
                        'hold_value': hold_value, 'cash_flow': daily_cash_flow})

        # 回测结束, 保存交易记录与每日净值到实例
        self.orders = pd.DataFrame(orders)
        self.positions = pd.DataFrame(positions)
        self.nav = pd.DataFrame(nav)
        # # 更新 price_data 中的 position 为回测结束的持仓序列(按日期顺序填充)
        # # 由 nav 中的 position 列构造
        # self.price_data = self.price_data.copy()
        # self.price_data['position'] = self.nav['position'].values
        # return {'final_cash': cash, 'final_position': current_pos, 'nav': self.nav, 'trades': self.trades}
        return self.orders, self.positions, self.nav
    
    def run_backtest_portfolio(self,
                         price_data: pd.DataFrame,
                         signal_data: pd.DataFrame,
                         initial_capital: float,
                         base_positions: dict,
                         slippage: float = 0.01,
                         fee: float = 0.0001,
                         long_short: str = 'bothside',
                         exit_mode: str = 'overnight',
                         stop_loss_pct: float = None,
                         trailing_stop_long_pct: float = None,
                         trailing_stop_short_pct: float = None,
                         pos_thres_per_stock = np.inf):
        """
        输入参数: 
            price_data: 所有股票行情数据。
            signal_data: 信号数据。
            initial_capital: 初始总资金。
            base_positions: 字典, 键为股票代码, 值为底仓股数。
            slippage / fee / long_short / exit_mode / stop_loss_pct: 滑点 / 手续费 / 交易模式 / 平仓模式 / 固定点位止损逻辑
            pos_thres_per_stock: 控制最大多头仓位的倍数。
            
        回测逻辑说明: 
            信号滞后执行: T日的 signal 在 T+1 日开盘价执行(即 signal 代表对次日的交易建议)。
            每日交易分三阶段:
                1) 开盘执行(T日开盘): 
                - 优先执行前一交易日(T-1)排队的 平仓指令(pending_close)(如止损、隔夜到期、信号反转等)
                - 再执行前一交易日排队的 开仓信号(pending_signal), 前提是当前无持仓。
                - 平仓与开仓均使用T日开盘价 + 滑点。
                2) 收盘决策(T日收盘后): 
                - 基于T日收盘价判断是否触发 止损/跟踪止损
                - 检查是否到达隔夜持仓到期日
                - 或根据T日signal判断是否需 信号反转平仓
                - 若触发平仓条件, 则设置 pending_close_reason, 并决定是否保留T日 signal 用于次日开仓: 
                    • 止损/止盈/隔夜到期 → pending_signal = 0(次日不开仓, 废除T日signal)。
                    • 信号反转平仓(如持多仓遇 signal=-1)→ pending_signal = -1(次日开空)。
                - 若无持仓, 则将 T 日 signal 存为 pending_signal, 供 T+1 日开仓使用。
                3) 净值计算(T日收盘后): 
                - 持仓市值 = Σ(当前持仓 × T日收盘价)
                - 总净值 = 现金 + 持仓市值。
        持仓与平仓规则: 
        - 多头开仓: 
            • 受现金约束 + 最大底仓倍数限制(base_positions[code] * pos_thres_per_stock);
            • 仅当当前无持仓且 pending_signal == 1 时开仓。
        - 空头开仓: 
            • 固定开仓数量 = base_positions[code](未做100股对齐, 需注意);
            • 仅当当前无持仓且 pending_signal == -1 时开仓。
        - 平仓触发条件(任一满足即安排次日开盘平仓): 
            • 固定止损: 多头亏损 ≥ stop_loss_pct, 或空头亏损 ≥ stop_loss_pct(基于开仓价);
            • 跟踪止损: 多头当前价 ≤ 最高水位 × (1 - trailing_stop_long_pct), 或空头当前价 ≥ 最低水位 × (1 + trailing_stop_short_pct);
            • 隔夜到期: 若 exit_mode='overnight', 持仓持有 self.leading_day 天后强制平仓;
            • 信号反转: 若 exit_mode != 'overnight', 持多仓遇 signal=-1 则平多, 持空仓遇 signal=1 则平空。
                
        """
        if price_data is None or signal_data is None:
            raise ValueError('price_data 与 signal_data 均不能为空')

        price_df = price_data.copy()
        signal_df = signal_data.copy()
        price_df['date'] = pd.to_datetime(price_df['date'])
        signal_df['date'] = pd.to_datetime(signal_df['date'])

        merged = pd.merge(
            price_df,
            signal_df[['date', 'code', 'signal']],
            on=['date', 'code'],
            how='left'
        ).fillna({'signal': 0})
        merged = merged.sort_values(['date', 'code']).reset_index(drop=True)

        all_dates = merged['date'].drop_duplicates().tolist()
        date_to_idx = {d: idx for idx, d in enumerate(all_dates)}
        allow_long = long_short in ('bothside', 'long')
        allow_short = long_short in ('bothside', 'short')

        cash = float(initial_capital)
        state_by_code = {}
        orders, positions, nav_records = [], [], []

        for date, day_rows in merged.groupby('date', sort=False):
            row_map = day_rows.set_index('code')
            start_pos_map = {}
            day_orders = []

            for code in row_map.index.unique():
                if code not in base_positions:
                    continue
                row = row_map.loc[code]
                if isinstance(row, pd.DataFrame):
                    row = row.iloc[0]
                if code not in state_by_code:
                    base_pos = int(base_positions[code])
                    state_by_code[code] = {
                        'base_pos': base_pos,
                        'current_pos': base_pos,
                        'position_state': {
                            'side': None,
                            'shares': 0,
                            'open_price': 0.0,
                            'open_value': 0.0,
                            'open_fee': 0.0,
                            'open_date': None,
                            'scheduled_cover_date': None,
                            'water_mark': row['close']
                        },
                        'pending_signal': 0,
                        'pending_close_reason': None
                    }
                start_pos_map[code] = state_by_code[code]['current_pos']

            # 在今日开盘价执行前一交易日排队的信号/平仓
            for code, state in state_by_code.items():
                if code not in row_map.index:
                    continue
                row = row_map.loc[code]
                if isinstance(row, pd.DataFrame):
                    row = row.iloc[0]
                open_p = row['open']
                current_p = row['close']
                high_p = row.get('high', current_p)
                low_p = row.get('low', current_p)

                pos_state = state['position_state']
                pending_sig = state.get('pending_signal', 0)
                pending_close = state.get('pending_close_reason')

                # 若有待执行的平仓pending_close, 先按开盘价完成
                if pending_close and pos_state['side'] is not None:
                    shares = pos_state['shares']
                    held_days = 0
                    if pos_state['open_date'] is not None:
                        held_days = (pd.to_datetime(date) - pd.to_datetime(pos_state['open_date'])).days
                    if pos_state['side'] == 'long':
                        ret_cover = self._cover_long_(date, shares, open_p, slippage=slippage, fee=fee)
                        cash += ret_cover['cover_money'] - ret_cover['fee']
                        pnl_bf = ret_cover['cover_money'] - pos_state['open_value']
                        pnl = (ret_cover['cover_money'] - ret_cover['fee']) - (pos_state['open_value'] + pos_state['open_fee'])
                        state['current_pos'] -= shares
                        order = {
                            'date': date, 'code': code, 'type': pending_close,
                            'price': ret_cover['cover_price'], 'quantity': -shares,
                            'money': ret_cover['cover_money'], 'fee': ret_cover['fee'],
                            'cashin': ret_cover['cover_money'] - ret_cover['fee'],
                            'slippage': slippage, 'pnl_bf': pnl_bf, 'pnl': pnl
                        }
                    else:
                        ret_cover = self._cover_short_(date, shares, open_p, slippage=slippage, fee=fee)
                        cash -= ret_cover['cover_money'] + ret_cover['fee']
                        pnl_bf = pos_state['open_value'] - ret_cover['cover_money']
                        pnl = (pos_state['open_value'] - pos_state['open_fee']) - (ret_cover['cover_money'] + ret_cover['fee'])
                        state['current_pos'] += shares
                        order = {
                            'date': date, 'code': code, 'type': pending_close,
                            'price': ret_cover['cover_price'], 'quantity': shares,
                            'money': ret_cover['cover_money'], 'fee': ret_cover['fee'],
                            'cashin': -(ret_cover['cover_money'] + ret_cover['fee']),
                            'slippage': slippage, 'pnl_bf': pnl_bf, 'pnl': pnl
                        }
                    orders.append(order)
                    day_orders.append(order)
                    positions.append({
                        'date': date, 'code': code,
                        'position_before_trading': start_pos_map.get(code, state['current_pos'] + (shares if pos_state['side']=="long" else -shares)),
                        'position_after_trading': state['current_pos'],
                        'held_days': held_days
                    })
                    pos_state.update({
                        'side': None, 'shares': 0, 'open_price': 0.0,
                        'open_value': 0.0, 'open_fee': 0.0,
                        'open_date': None, 'scheduled_cover_date': None,
                        'water_mark': open_p
                    })
                    state['pending_close_reason'] = None
                    pending_sig = state.get('pending_signal', 0)

                # 依据待pendding_sig在开盘价建新仓
                if pending_sig == 1 and allow_long and pos_state['side'] is None:
                    buy_price = open_p * (1 + slippage)
                    pos_limit = base_positions[code] if pos_thres_per_stock is np.inf else int(base_positions[code] * pos_thres_per_stock)
                    remaining_capacity = pos_limit - state['current_pos']
                    max_buy_by_cash = int(cash // buy_price) // 100 * 100
                    shares = max(0, min(max_buy_by_cash, remaining_capacity))
                    shares = (shares // 100) * 100
                    if shares > 0:
                        ret_open = self._long_(date, shares, open_p, slippage=slippage, fee=fee)
                        cash -= ret_open['long_money'] + ret_open['fee']
                        state['current_pos'] += shares
                        pos_state.update({
                            'side': 'long',
                            'shares': shares,
                            'open_price': ret_open['long_price'],
                            'open_value': ret_open['long_money'],
                            'open_fee': ret_open['fee'],
                            'open_date': date,
                            'scheduled_cover_date': all_dates[date_to_idx[date] + self.leading_day] if (exit_mode == 'overnight' and date_to_idx[date] + self.leading_day < len(all_dates)) else None,
                            'water_mark': ret_open['long_price']
                        })
                        order = {
                            'date': date, 'code': code, 'type': 'open_long',
                            'price': ret_open['long_price'], 'quantity': shares,
                            'money': ret_open['long_money'], 'fee': ret_open['fee'],
                            'cashin': -(ret_open['long_money'] + ret_open['fee']),
                            'slippage': slippage
                        }
                        orders.append(order)
                        day_orders.append(order)
                        positions.append({
                            'date': date, 'code': code,
                            'position_before_trading': start_pos_map.get(code, state['current_pos'] - shares),
                            'position_after_trading': state['current_pos'],
                            'held_days': 0
                        })

                elif pending_sig == -1 and allow_short and pos_state['side'] is None:
                    shares = int(base_positions[code])
                    if shares > 0:
                        ret_open = self._short_(date, shares, open_p, slippage=slippage, fee=fee)
                        cash += ret_open['short_money'] - ret_open['fee']
                        state['current_pos'] -= shares
                        pos_state.update({
                            'side': 'short',
                            'shares': shares,
                            'open_price': ret_open['short_price'],
                            'open_value': ret_open['short_money'],
                            'open_fee': ret_open['fee'],
                            'open_date': date,
                            'scheduled_cover_date': all_dates[date_to_idx[date] + self.leading_day] if (exit_mode == 'overnight' and date_to_idx[date] + self.leading_day < len(all_dates)) else None,
                            'water_mark': ret_open['short_price']
                        })
                        order = {
                            'date': date, 'code': code, 'type': 'open_short',
                            'price': ret_open['short_price'], 'quantity': -shares,
                            'money': ret_open['short_money'], 'fee': ret_open['fee'],
                            'cashin': ret_open['short_money'] - ret_open['fee'],
                            'slippage': slippage
                        }
                        orders.append(order)
                        day_orders.append(order)
                        positions.append({
                            'date': date, 'code': code,
                            'position_before_trading': start_pos_map.get(code, state['current_pos'] + shares),
                            'position_after_trading': state['current_pos'],
                            'held_days': 0
                        })

                # 今日高低价继续用于动态止损的水位线维护
                if pos_state['side'] == 'long':
                    pos_state['water_mark'] = max(pos_state.get('water_mark', pos_state['open_price']), high_p)
                elif pos_state['side'] == 'short':
                    pos_state['water_mark'] = min(pos_state.get('water_mark', pos_state['open_price']), low_p)

            # 根据T日信号决定T+1日的 pending_signal / pending_close
            for code in row_map.index.unique():
                if code not in state_by_code:
                    continue
                row = row_map.loc[code]
                if isinstance(row, pd.DataFrame):
                    row = row.iloc[0]
                state = state_by_code[code]
                pos_state = state['position_state']
                signal_today = int(row['signal'])

                # 止损条件命中, 次日开盘平仓
                close_reason = None
                if pos_state['side'] == 'long':
                    if stop_loss_pct and (row['close'] <= pos_state['open_price'] * (1 - stop_loss_pct)):
                        close_reason = 'stop_loss_long'
                    elif trailing_stop_long_pct and (row['close'] <= pos_state['water_mark'] * (1 - trailing_stop_long_pct)):
                        close_reason = 'trailing_stop_long'
                elif pos_state['side'] == 'short':
                    if stop_loss_pct and (row['close'] >= pos_state['open_price'] * (1 + stop_loss_pct)):
                        close_reason = 'stop_loss_short'
                    elif trailing_stop_short_pct and (row['close'] >= pos_state['water_mark'] * (1 + trailing_stop_short_pct)):
                        close_reason = 'trailing_stop_short'

                if close_reason:
                    state['pending_close_reason'] = close_reason # 如果命中止损强制平仓条件
                    state['pending_signal'] = 0 # 这里对于前一个交易日pending来的交易信号, 选择忽视
                    continue

                if exit_mode == 'overnight':
                    scheduled = pos_state.get('scheduled_cover_date')
                    if scheduled is not None and pd.to_datetime(scheduled) <= pd.to_datetime(date):
                        state['pending_close_reason'] = 'overnight_close'
                        state['pending_signal'] = 0
                        continue
                else:
                    if pos_state['side'] == 'long' and signal_today == -1:
                        state['pending_close_reason'] = 'signal_close_long' # 当前仓位是多头仓位, 但是收到预测信号是-1, 安排次日开盘平多
                        state['pending_signal'] = -1 # 这里保留 signal_close_long 的平仓信号, 允许后续再开反向仓位
                        continue
                    if pos_state['side'] == 'short' and signal_today == 1: 
                        state['pending_close_reason'] = 'signal_close_short' # 逻辑与上述类似
                        state['pending_signal'] = 1
                        continue

                if pos_state['side'] is None:
                    state['pending_signal'] = signal_today
                else:
                    state['pending_signal'] = 0

            # 3) 统计当日净值
            day_cash_flow = sum(o['cashin'] for o in day_orders) if day_orders else 0
            hold_value = 0.0
            for code, state in state_by_code.items():
                price = row_map.loc[code]['close'] if code in row_map.index else state['position_state'].get('open_price', 0)
                if isinstance(price, pd.Series):
                    price = price.iloc[0]
                hold_value += state['current_pos'] * price
            nav_records.append({
                'date': date,
                'cash': cash,
                'hold_value': hold_value,
                'total_nav': cash + hold_value,
                'cash_flow': day_cash_flow
            })

        orders_df = pd.DataFrame(orders)
        positions_df = pd.DataFrame(positions)
        nav_df = pd.DataFrame(nav_records)

        return orders_df, positions_df, nav_df
    
    def run_backtest_portfolio_v2(self,
                         price_data: pd.DataFrame,
                         signal_data: pd.DataFrame,
                         initial_capital: float,
                         base_positions: dict,
                         slippage: float = 0.01,
                         fee: float = 0.0001,
                         long_short: str = 'bothside',
                         exit_mode: str = 'overnight',
                         stop_loss_pct: float = None,
                         trailing_stop_long_pct: float = None,
                         trailing_stop_short_pct: float = None,
                         pos_thres_per_stock = np.inf):
        
        if price_data is None or signal_data is None:
            raise ValueError('price_data 与 signal_data 均不能为空')

        price_df = price_data.copy()
        signal_df = signal_data.copy()
        price_df['date'] = pd.to_datetime(price_df['date'])
        signal_df['date'] = pd.to_datetime(signal_df['date'])

        merged = pd.merge(
            price_df,
            signal_df[['date', 'code', 'signal']],
            on=['date', 'code'],
            how='left'
        ).fillna({'signal': 0})
        merged = merged.sort_values(['date', 'code']).reset_index(drop=True)

        all_dates = merged['date'].drop_duplicates().tolist()
        date_to_idx = {d: idx for idx, d in enumerate(all_dates)}
        allow_long = long_short in ('bothside', 'long')
        allow_short = long_short in ('bothside', 'short')

        cash = float(initial_capital)
        state_by_code = {}
        orders, positions, nav_records = [], [], []

        for date, day_rows in merged.groupby('date', sort=False):
            row_map = day_rows.set_index('code')
            start_pos_map = {}
            day_orders = []

            # 初始化状态（仅首次出现时）
            for code in row_map.index.unique():
                if code not in base_positions:
                    continue
                if code not in state_by_code:
                    base_pos = int(base_positions[code])
                    state_by_code[code] = {
                        'base_pos': base_pos,
                        'active_side': None,      # None, 'long', 'short'
                        'active_shares': 0,       # 主动交易的股数
                        'open_price': 0.0,
                        'open_value': 0.0,
                        'open_fee': 0.0,
                        'open_date': None,
                        'scheduled_cover_date': None,
                        'water_mark': None,
                        'pending_signal': 0,
                        'pending_close_reason': None
                    }
                # 计算总持仓 = 底仓 + 主动部分
                state = state_by_code[code]
                total_pos = state['base_pos']
                if state['active_side'] == 'long':
                    total_pos += state['active_shares']
                elif state['active_side'] == 'short':
                    total_pos -= state['active_shares']
                start_pos_map[code] = total_pos

            # === 阶段1: T日开盘执行前一日排队的指令 ===
            for code, state in state_by_code.items():
                if code not in row_map.index:
                    continue
                row = row_map.loc[code]
                if isinstance(row, pd.DataFrame):
                    row = row.iloc[0]
                open_p = row['open']

                pending_close = state.get('pending_close_reason')
                pending_sig = state.get('pending_signal', 0)

                # --- 先处理平仓 ---
                if pending_close and state['active_side'] is not None:
                    shares = state['active_shares']
                    held_days = 0
                    if state['open_date'] is not None:
                        held_days = (pd.to_datetime(date) - pd.to_datetime(state['open_date'])).days

                    if state['active_side'] == 'long':
                        ret_cover = self._cover_long_(date, shares, open_p, slippage=slippage, fee=fee)
                        cash += ret_cover['cover_money'] - ret_cover['fee']
                        pnl_bf = ret_cover['cover_money'] - state['open_value']
                        pnl = (ret_cover['cover_money'] - ret_cover['fee']) - (state['open_value'] + state['open_fee'])
                        order = {
                            'date': date, 'code': code, 'type': pending_close,
                            'price': ret_cover['cover_price'], 'quantity': -shares,
                            'money': ret_cover['cover_money'], 'fee': ret_cover['fee'],
                            'cashin': ret_cover['cover_money'] - ret_cover['fee'],
                            'slippage': slippage, 'pnl_bf': pnl_bf, 'pnl': pnl
                        }
                    else:  # short
                        ret_cover = self._cover_short_(date, shares, open_p, slippage=slippage, fee=fee)
                        cash -= ret_cover['cover_money'] + ret_cover['fee']
                        pnl_bf = state['open_value'] - ret_cover['cover_money']
                        pnl = (state['open_value'] - state['open_fee']) - (ret_cover['cover_money'] + ret_cover['fee'])
                        order = {
                            'date': date, 'code': code, 'type': pending_close,
                            'price': ret_cover['cover_price'], 'quantity': shares,
                            'money': ret_cover['cover_money'], 'fee': ret_cover['fee'],
                            'cashin': -(ret_cover['cover_money'] + ret_cover['fee']),
                            'slippage': slippage, 'pnl_bf': pnl_bf, 'pnl': pnl
                        }

                    orders.append(order)
                    day_orders.append(order)
                    positions.append({
                        'date': date, 'code': code,
                        'position_before_trading': start_pos_map[code],
                        'position_after_trading': state['base_pos'],  # 平仓后回到纯底仓
                        'held_days': held_days
                    })

                    # 重置主动状态
                    state.update({
                        'active_side': None,
                        'active_shares': 0,
                        'open_price': 0.0,
                        'open_value': 0.0,
                        'open_fee': 0.0,
                        'open_date': None,
                        'scheduled_cover_date': None,
                        'water_mark': open_p,
                        'pending_close_reason': None
                    })
                    pending_sig = state.get('pending_signal', 0)

                # --- 再处理开仓（仅当无主动仓位时）---
                if state['active_side'] is None:
                    if pending_sig == 1 and allow_long:
                        # 多头加仓
                        buy_price = open_p * (1 + slippage)
                        base_pos = state['base_pos']
                        max_total_pos = base_pos * pos_thres_per_stock if pos_thres_per_stock != np.inf else np.inf
                        current_total_pos = base_pos  # 当前只有底仓
                        max_add_shares = max(0, int(max_total_pos - current_total_pos))
                        max_by_cash = int(cash // buy_price) // 100 * 100
                        shares = min(max_add_shares, max_by_cash)
                        shares = (shares // 100) * 100  # A股100股整数

                        if shares > 0:
                            ret_open = self._long_(date, shares, open_p, slippage=slippage, fee=fee)
                            cash -= ret_open['long_money'] + ret_open['fee']
                            state.update({
                                'active_side': 'long',
                                'active_shares': shares,
                                'open_price': ret_open['long_price'],
                                'open_value': ret_open['long_money'],
                                'open_fee': ret_open['fee'],
                                'open_date': date,
                                'scheduled_cover_date': all_dates[date_to_idx[date] + self.leading_day] 
                                    if (exit_mode == 'overnight' and date_to_idx[date] + self.leading_day < len(all_dates)) else None,
                                'water_mark': ret_open['long_price']
                            })
                            order = {
                                'date': date, 'code': code, 'type': 'open_long',
                                'price': ret_open['long_price'], 'quantity': shares,
                                'money': ret_open['long_money'], 'fee': ret_open['fee'],
                                'cashin': -(ret_open['long_money'] + ret_open['fee']),
                                'slippage': slippage
                            }
                            orders.append(order)
                            day_orders.append(order)
                            positions.append({
                                'date': date, 'code': code,
                                'position_before_trading': start_pos_map[code],
                                'position_after_trading': base_pos + shares,
                                'held_days': 0
                            })

                    elif pending_sig == -1 and allow_short:
                        # 空头开仓：固定开 base_pos 股
                        shares = int(state['base_pos'])
                        if shares > 0:
                            ret_open = self._short_(date, shares, open_p, slippage=slippage, fee=fee)
                            cash += ret_open['short_money'] - ret_open['fee']
                            state.update({
                                'active_side': 'short',
                                'active_shares': shares,
                                'open_price': ret_open['short_price'],
                                'open_value': ret_open['short_money'],
                                'open_fee': ret_open['fee'],
                                'open_date': date,
                                'scheduled_cover_date': all_dates[date_to_idx[date] + self.leading_day] 
                                    if (exit_mode == 'overnight' and date_to_idx[date] + self.leading_day < len(all_dates)) else None,
                                'water_mark': ret_open['short_price']
                            })
                            order = {
                                'date': date, 'code': code, 'type': 'open_short',
                                'price': ret_open['short_price'], 'quantity': -shares,
                                'money': ret_open['short_money'], 'fee': ret_open['fee'],
                                'cashin': ret_open['short_money'] - ret_open['fee'],
                                'slippage': slippage
                            }
                            orders.append(order)
                            day_orders.append(order)
                            positions.append({
                                'date': date, 'code': code,
                                'position_before_trading': start_pos_map[code],
                                'position_after_trading': state['base_pos'] - shares,  # = 0 if fully hedged
                                'held_days': 0
                            })

                # 更新水位线（用于跟踪止损）
                if state['active_side'] == 'long':
                    state['water_mark'] = max(state.get('water_mark', state['open_price']), row.get('high', row['close']))
                elif state['active_side'] == 'short':
                    state['water_mark'] = min(state.get('water_mark', state['open_price']), row.get('low', row['close']))

            # === 阶段2: T日收盘后生成次日指令 ===
            for code in row_map.index.unique():
                if code not in state_by_code:
                    continue
                row = row_map.loc[code]
                if isinstance(row, pd.DataFrame):
                    row = row.iloc[0]
                state = state_by_code[code]
                signal_today = int(row['signal'])
                close_reason = None

                # 止损/跟踪止损判断
                if state['active_side'] == 'long':
                    if stop_loss_pct and (row['close'] <= state['open_price'] * (1 - stop_loss_pct)):
                        close_reason = 'stop_loss_long'
                    elif trailing_stop_long_pct and (row['close'] <= state['water_mark'] * (1 - trailing_stop_long_pct)):
                        close_reason = 'trailing_stop_long'
                elif state['active_side'] == 'short':
                    if stop_loss_pct and (row['close'] >= state['open_price'] * (1 + stop_loss_pct)):
                        close_reason = 'stop_loss_short'
                    elif trailing_stop_short_pct and (row['close'] >= state['water_mark'] * (1 + trailing_stop_short_pct)):
                        close_reason = 'trailing_stop_short'

                if close_reason:
                    state['pending_close_reason'] = close_reason
                    state['pending_signal'] = 0
                    continue

                # 到期平仓 or 信号反转平仓
                if exit_mode == 'overnight':
                    scheduled = state.get('scheduled_cover_date')
                    if scheduled is not None and pd.to_datetime(scheduled) <= pd.to_datetime(date):
                        state['pending_close_reason'] = 'overnight_close'
                        state['pending_signal'] = 0
                        continue
                else:
                    if state['active_side'] == 'long' and signal_today == -1:
                        state['pending_close_reason'] = 'signal_close_long'
                        state['pending_signal'] = -1  # 允许次日开空
                        continue
                    if state['active_side'] == 'short' and signal_today == 1:
                        state['pending_close_reason'] = 'signal_close_short'
                        state['pending_signal'] = 1   # 允许次日开多
                        continue

                # 无主动仓位时，记录信号用于次日开仓
                if state['active_side'] is None:
                    state['pending_signal'] = signal_today
                else:
                    state['pending_signal'] = 0

            # === 阶段3: 计算净值 ===
            day_cash_flow = sum(o['cashin'] for o in day_orders) if day_orders else 0
            hold_value = 0.0
            for code, state in state_by_code.items():
                if code in row_map.index:
                    close_price = row_map.loc[code]['close']
                    if isinstance(close_price, pd.Series):
                        close_price = close_price.iloc[0]
                else:
                    close_price = state.get('open_price', 0)

                total_pos = state['base_pos']
                if state['active_side'] == 'long':
                    total_pos += state['active_shares']
                elif state['active_side'] == 'short':
                    total_pos -= state['active_shares']
                hold_value += total_pos * close_price

            nav_records.append({
                'date': date,
                'cash': cash,
                'hold_value': hold_value,
                'total_nav': cash + hold_value,
                'cash_flow': day_cash_flow
            })

        orders_df = pd.DataFrame(orders)
        positions_df = pd.DataFrame(positions)
        nav_df = pd.DataFrame(nav_records)

        return orders_df, positions_df, nav_df

    def _long_(self, date, shares, current_p, slippage=0.01, fee=0.0001):
        '''
        开多
        '''
        # position 表示股数
        buy_price = current_p * (1 + slippage)
        buy_amount = int(shares)
        buy_cost = buy_amount * buy_price
        buy_fee = buy_cost * fee
        ret = {
            'tradding_date': date,
            'long_price': buy_price,
            'long_amount': buy_amount,
            'long_money': buy_cost,
            'fee': buy_fee,
            'slippage': slippage
        }
        return ret
    
    def _cover_long_(self, date, shares, current_p, slippage=0.01, fee=0.0001):
        '''
        平多
        '''
        sell_amount = int(shares)
        sell_price = current_p * (1 - slippage)
        sell_money = sell_amount * sell_price
        sell_fee = sell_money * fee
        ret = {
            'tradding_date': date,
            'cover_price': sell_price,
            'cover_amount': sell_amount,
            'cover_money': sell_money,
            'fee': sell_fee,
            'slippage': slippage
        }
        return ret
    
    def _short_(self, date, shares, current_p, slippage=0.01, fee=0.0001):
        '''
        开空, 前置底仓
        '''
        short_amount = int(shares)
        short_price = current_p * (1 - slippage)
        short_money = short_amount * short_price
        short_fee = short_money * fee
        ret = {
            'tradding_date': date,
            'short_price': short_price,
            'short_amount': short_amount,
            'short_money': short_money,
            'fee': short_fee,
            'slippage': slippage
        }
        return ret
    
    def _cover_short_(self, date, shares, current_p, slippage=0.01, fee=0.0001):
        '''
        平空, 买回前置底仓
        '''
        cover_amount = int(shares)
        cover_price = current_p * (1 + slippage)
        cover_money = cover_amount * cover_price
        cover_fee = cover_money * fee
        ret = {
            'tradding_date': date,
            'cover_price': cover_price,
            'cover_amount': cover_amount,
            'cover_money': cover_money,
            'fee': cover_fee,
            'slippage': slippage
        }
        return ret
