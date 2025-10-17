import talib
import numpy as np
import pandas as pd

class TrendIndicators:
    """
    趋势性指标类，包含跟随价格趋势的指标
    """
    def __init__(self):
        pass
    
    def __dict__(self):
        return {
            'calculate_sma': self.calculate_sma,
            'calculate_ema': self.calculate_ema,
            'calculate_wma': self.calculate_wma,
            'calculate_macd': self.calculate_macd,
            'calculate_adx': self.calculate_adx,
            # 'calculate_parabolic_sar': self.calculate_parabolic_sar
        }
    
    def calculate_sma(self, data, period=14):
        """
        计算简单移动平均线 (Simple Moving Average)
        :param data: pandas DataFrame, 包含 'close' 列
        :param period: 周期
        :return: SMA 值
        """
        sma = talib.SMA(data['close'].values, timeperiod=period)
        return pd.DataFrame({'sma': sma}, index=data.index)

    def calculate_ema(self, data, period=14):
        """
        计算指数移动平均线 (Exponential Moving Average)
        :param data: pandas DataFrame, 包含 'close' 列
        :param period: 周期
        :return: EMA 值
        """
        ema = talib.EMA(data['close'].values, timeperiod=period)
        return pd.DataFrame({'ema': ema}, index=data.index)

    def calculate_wma(self, data, period=14):
        """
        计算加权移动平均线 (Weighted Moving Average)
        :param data: pandas DataFrame, 包含 'close' 列
        :param period: 周期
        :return: WMA 值
        """
        wma = talib.WMA(data['close'].values, timeperiod=period)
        return pd.DataFrame({'wma': wma}, index=data.index)

    def calculate_macd(self, data, fast=12, slow=26, signal=9):
        """
        计算MACD指标 (Moving Average Convergence Divergence)
        :param data: pandas DataFrame, 包含 'close' 列
        :param fast: 快线周期
        :param slow: 慢线周期
        :param signal: 信号线周期
        :return: MACD线, 信号线, 直方图
        """
        macd, macdsignal, macdhist = talib.MACD(data['close'].values, fastperiod=fast, slowperiod=slow, signalperiod=signal)
        return pd.DataFrame({'macd': macd, 'macd_signal': macdsignal, 'macd_hist': macdhist}, index=data.index)

    def calculate_adx(self, data, period=14):
        """
        计算平均趋向指数 (Average Directional Movement Index)
        :param data: pandas DataFrame, 包含 'high', 'low', 'close' 列
        :param period: 周期
        :return: ADX 值
        """
        adx = talib.ADX(data['high'].values, data['low'].values, data['close'].values, timeperiod=period)
        return pd.DataFrame({'adx': adx}, index=data.index)

    def calculate_parabolic_sar(self, data, acceleration=0.02, maximum=0.2):
        """
        计算抛物线转向指标 (Parabolic SAR)
        :param data: pandas DataFrame, 包含 'high', 'low' 列
        :param acceleration: 加速度因子
        :param maximum: 最大加速度
        :return: Parabolic SAR 值
        """
        sar = talib.SAR(data['high'].values, data['low'].values, acceleration=acceleration, maximum=maximum)
        return pd.DataFrame({'parabolic_sar': sar}, index=data.index)


class MeanRevertingIndicators:
    """
    回归型指标类，包含假设价格回归均值的指标
    """
    def __init__(self):
        pass
    
    def __dict__(self):
        return {
            'calculate_rsi': self.calculate_rsi,
            'calculate_stoch': self.calculate_stoch,
            'calculate_williams_r': self.calculate_williams_r,
            'calculate_cci': self.calculate_cci,
            'calculate_bollinger_bands': self.calculate_bollinger_bands,
            # 'calculate_mfi': self.calculate_mfi
        }
    
    def calculate_rsi(self, data, period=14):
        """
        计算相对强弱指数 (Relative Strength Index)
        :param data: pandas DataFrame, 包含 'close' 列
        :param period: 周期
        :return: RSI 值
        """
        rsi = talib.RSI(data['close'].values, timeperiod=period)
        return pd.DataFrame({'rsi': rsi}, index=data.index)

    def calculate_stoch(self, data, k_period=14, d_period=3):
        """
        计算随机振荡器 (Stochastic Oscillator)
        :param data: pandas DataFrame, 包含 'high', 'low', 'close' 列
        :param k_period: %K 周期
        :param d_period: %D 周期
        :return: %K, %D
        """
        slowk, slowd = talib.STOCH(data['high'].values, data['low'].values, data['close'].values,
                                   fastk_period=k_period, slowk_period=d_period, slowd_period=d_period)
        return pd.DataFrame({'stoch_k': slowk, 'stoch_d': slowd}, index=data.index)

    def calculate_williams_r(self, data, period=14):
        """
        计算威廉指标 (Williams %R)
        :param data: pandas DataFrame, 包含 'high', 'low', 'close' 列
        :param period: 周期
        :return: Williams %R 值
        """
        willr = talib.WILLR(data['high'].values, data['low'].values, data['close'].values, timeperiod=period)
        return pd.DataFrame({'williams_r': willr}, index=data.index)

    def calculate_cci(self, data, period=20):
        """
        计算顺势指标 (Commodity Channel Index)
        :param data: pandas DataFrame, 包含 'high', 'low', 'close' 列
        :param period: 周期
        :return: CCI 值
        """
        cci = talib.CCI(data['high'].values, data['low'].values, data['close'].values, timeperiod=period)
        return pd.DataFrame({'cci': cci}, index=data.index)

    def calculate_bollinger_bands(self, data, period=20, nbdevup=2, nbdevdn=2):
        """
        计算布林带 (Bollinger Bands)
        :param data: pandas DataFrame, 包含 'close' 列
        :param period: 周期
        :param nbdevup: 上轨标准差倍数
        :param nbdevdn: 下轨标准差倍数
        :return: 上轨, 中轨, 下轨
        """
        upper, middle, lower = talib.BBANDS(data['close'].values, timeperiod=period, nbdevup=nbdevup, nbdevdn=nbdevdn, matype=0)
        return pd.DataFrame({'bb_upper': upper, 'bb_middle': middle, 'bb_lower': lower}, index=data.index)

    def calculate_mfi(self, data, period=14):
        """
        计算资金流量指数 (Money Flow Index)
        :param data: pandas DataFrame, 包含 'high', 'low', 'close', 'volume' 列
        :param period: 周期
        :return: MFI 值
        """
        mfi = talib.MFI(data['high'].values, data['low'].values, data['close'].values, data['volume'].values, timeperiod=period)
        return pd.DataFrame({'mfi': mfi}, index=data.index)


class MomentumIndicators:
    """
    动量指标类
    """
    def __init__(self):
        pass

    def __dict__(self):
        return {
            'calculate_mom': self.calculate_mom,
            'calculate_roc': self.calculate_roc,
            'calculate_rocp': self.calculate_rocp,
            'calculate_rocr': self.calculate_rocr,
            'calculate_rocr100': self.calculate_rocr100,
            'calculate_cmo': self.calculate_cmo,
            'calculate_trix': self.calculate_trix,
        }

    def calculate_mom(self, data, period=10):
        """
        计算动量 (Momentum)
        :param data: pandas DataFrame, 包含 'close' 列
        :param period: 周期
        :return: MOM 值
        """
        mom = talib.MOM(data['close'].values, timeperiod=period)
        return pd.DataFrame({'mom': mom}, index=data.index)

    def calculate_roc(self, data, period=10):
        """
        计算变动率 (Rate of change)
        :param data: pandas DataFrame, 包含 'close' 列
        :param period: 周期
        :return: ROC 值
        """
        roc = talib.ROC(data['close'].values, timeperiod=period)
        return pd.DataFrame({'roc': roc}, index=data.index)

    def calculate_rocp(self, data, period=10):
        """
        计算变动率百分比 (Rate of change Percentage)
        :param data: pandas DataFrame, 包含 'close' 列
        :param period: 周期
        :return: ROCP 值
        """
        rocp = talib.ROCP(data['close'].values, timeperiod=period)
        return pd.DataFrame({'rocp': rocp}, index=data.index)

    def calculate_rocr(self, data, period=10):
        """
        计算变动率比率 (Rate of change ratio)
        :param data: pandas DataFrame, 包含 'close' 列
        :param period: 周期
        :return: ROCR 值
        """
        rocr = talib.ROCR(data['close'].values, timeperiod=period)
        return pd.DataFrame({'rocr': rocr}, index=data.index)

    def calculate_rocr100(self, data, period=10):
        """
        计算变动率比率 * 100 (Rate of change ratio 100 scale)
        :param data: pandas DataFrame, 包含 'close' 列
        :param period: 周期
        :return: ROCR100 值
        """
        rocr100 = talib.ROCR100(data['close'].values, timeperiod=period)
        return pd.DataFrame({'rocr100': rocr100}, index=data.index)

    def calculate_cmo(self, data, period=14):
        """
        计算钱德动量摆动指标 (Chande Momentum Oscillator)
        :param data: pandas DataFrame, 包含 'close' 列
        :param period: 周期
        :return: CMO 值
        """
        cmo = talib.CMO(data['close'].values, timeperiod=period)
        return pd.DataFrame({'cmo': cmo}, index=data.index)

    def calculate_trix(self, data, period=30):
        """
        计算TRIX
        :param data: pandas DataFrame, 包含 'close' 列
        :param period: 周期
        :return: TRIX 值
        """
        trix = talib.TRIX(data['close'].values, timeperiod=period)
        return pd.DataFrame({'trix': trix}, index=data.index)


class CycleIndicators:
    """
    周期指标类
    """
    def __init__(self):
        pass

    def __dict__(self):
        return {
            'calculate_ht_sine': self.calculate_ht_sine,
            'calculate_ht_dcperiod': self.calculate_ht_dcperiod,
            'calculate_ht_dcphase': self.calculate_ht_dcphase,
            'calculate_ht_phasor': self.calculate_ht_phasor,
            'calculate_ht_trendmode': self.calculate_ht_trendmode,
        }

    def calculate_ht_sine(self, data):
        """
        计算希尔伯特变换正弦波 (Hilbert Transform - SineWave)
        :param data: pandas DataFrame, 包含 'close' 列
        :return: SINE, LEADSINE
        """
        sine, leadsine = talib.HT_SINE(data['close'].values)
        return pd.DataFrame({'ht_sine': sine, 'ht_sine_lead': leadsine}, index=data.index)

    def calculate_ht_dcperiod(self, data):
        """
        计算希尔伯特变换主导周期 (Hilbert Transform - Dominant Cycle Period)
        :param data: pandas DataFrame, 包含 'close' 列
        :return: HT_DCPERIOD 值
        """
        dcperiod = talib.HT_DCPERIOD(data['close'].values)
        return pd.DataFrame({'ht_dcperiod': dcperiod}, index=data.index)

    def calculate_ht_dcphase(self, data):
        """
        计算希尔伯特变换主导周期相位 (Hilbert Transform - Dominant Cycle Phase)
        :param data: pandas DataFrame, 包含 'close' 列
        :return: HT_DCPHASE 值
        """
        dcphase = talib.HT_DCPHASE(data['close'].values)
        return pd.DataFrame({'ht_dcphase': dcphase}, index=data.index)

    def calculate_ht_phasor(self, data):
        """
        计算希尔伯特变换相量分量 (Hilbert Transform - Phasor Components)
        :param data: pandas DataFrame, 包含 'close' 列
        :return: inphase, quadrature
        """
        inphase, quadrature = talib.HT_PHASOR(data['close'].values)
        return pd.DataFrame({'ht_phasor_inphase': inphase, 'ht_phasor_quadrature': quadrature}, index=data.index)

    def calculate_ht_trendmode(self, data):
        """
        计算希尔伯特变换趋势与周期模式 (Hilbert Transform - Trend vs Cycle Mode)
        :param data: pandas DataFrame, 包含 'close' 列
        :return: HT_TRENDMODE 值
        """
        trendmode = talib.HT_TRENDMODE(data['close'].values)
        return pd.DataFrame({'ht_trendmode': trendmode}, index=data.index)


class VolumeIndicators:
    """
    交易量指标类
    """
    def __init__(self):
        pass

    def __dict__(self):
        return {
            'calculate_obv': self.calculate_obv,
        }

    def calculate_obv(self, data):
        """
        计算能量潮 (On Balance Volume)
        :param data: pandas DataFrame, 包含 'close', 'volume' 列
        :return: OBV 值
        """
        close = data['close'].astype('float64').values
        volume = data['volume'].astype('float64').values
        obv = talib.OBV(close, volume)
        return pd.DataFrame({'obv': obv}, index=data.index)
