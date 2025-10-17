"""
Multiprocess sensitivity analysis for portfolio backtest hyper-parameters.

Runs two 10x10 grids:
    1) Slippage vs fee (Sharpe heatmap).
    2) t1 vs t2 signal thresholds (Sharpe heatmap).

Results are stored under results/sensitivity/.
"""

from __future__ import annotations

import itertools
import multiprocessing as mp
import os
import pickle
import random
from pathlib import Path
from typing import Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from tqdm import tqdm

from Model import Siganl_Model
from strategy import Strategy

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
RESULT_DIR = ROOT_DIR / "results" / "sensitivity"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

RAW_DATA_FILE = DATA_DIR / "all_stock_data.csv"
PROCESSED_DATA_FILE = DATA_DIR / "all_stock_data_v2.csv"
ETF_PCF_FILE = DATA_DIR / "159915_pcf_20240830.csv"

LD = 1
LABEL_ZSCORE = 14
FEATURE_ZSCORE = 14
MODEL_PATH = (
    ROOT_DIR
    / "results"
    / RAW_DATA_FILE.name.split("_")[0]
    / f"model_ld{LD}_yzscore{LABEL_ZSCORE}_xzscore{FEATURE_ZSCORE}.pkl"
)
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

ETF_NET_VALUE = 1.5121
INITIAL_CAPITAL = ETF_NET_VALUE * 1_000_000 * 4
TOTAL_ALLOCATION = ETF_NET_VALUE * 1_000_000 * 5

STOP_LOSS_PCT = 0.10
TRAIL_STOP_LONG = 0.05
TRAIL_STOP_SHORT = 0.05
POS_THRES_PER_STOCK = 2
EXIT_MODE = "signal"
LONG_SHORT = "bothside"

T1_DEFAULT = 0.30
T2_DEFAULT = 0.60
SLIPPAGE_DEFAULT = 0.01
FEE_DEFAULT = 0.0003

MODEL_FEATURES: Sequence[str] = [
    "high",
    "amount",
    "ema",
    "bb_middle",
    "trix",
    "macd",
    "obv",
    "bb_upper",
    "macd_hist",
    "adx",
    "ht_phasor_inphase",
    "bb_lower",
    "williams_r",
    "ht_dcphase",
    "ht_phasor_quadrature",
]

# Parameter
SLIPPAGE_GRID = np.linspace(0.00, 0.09, 10)
FEE_GRID = np.linspace(0.0001, 0.0010, 10)
T1_GRID = np.linspace(0.25, 0.34, 10)
T2_GRID = np.linspace(0.55, 0.64, 10)

PRICE_DATA: Optional[pd.DataFrame] = None
SIGNAL_TEMPLATE: Optional[pd.DataFrame] = None
BASE_POSITIONS: Optional[dict[str, int]] = None
PROBABILITIES: Optional[np.ndarray] = None
DEFAULT_SIGNAL_DF: Optional[pd.DataFrame] = None


def set_deterministic_seed(seed: int = 42) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def load_data() -> pd.DataFrame:
    if PROCESSED_DATA_FILE.exists():
        data = pd.read_csv(PROCESSED_DATA_FILE, dtype={"code": str})
        data["date"] = pd.to_datetime(data["date"])
        return data
    if not RAW_DATA_FILE.exists():
        raise FileNotFoundError("Processed data missing and raw data unavailable.")
    raw = pd.read_csv(RAW_DATA_FILE, dtype={"code": str})
    raw["date"] = pd.to_datetime(raw["date"])
    raw["ret"] = (raw["close"] / raw["open"]) - 1
    raw[f"ret_lead{LD}d"] = raw["ret"].shift(-LD)
    raw.to_csv(PROCESSED_DATA_FILE, index=False)
    return raw


def ensure_feature_list(data: pd.DataFrame) -> Sequence[str]:
    missing = [col for col in MODEL_FEATURES if col not in data.columns]
    if missing:
        raise ValueError(
            "Processed data missing required feature columns for saved model: "
            + ", ".join(missing)
        )
    return list(MODEL_FEATURES)


def build_base_positions() -> dict[str, int]:
    etf_df = pd.read_csv(ETF_PCF_FILE, dtype={"stock_code": str, "shares": int})
    return dict(zip(etf_df["stock_code"], etf_df["shares"]))


def load_or_train_model(data: pd.DataFrame, feature_cols: Sequence[str]) -> Tuple[np.ndarray, pd.DataFrame]:
    model = None
    if MODEL_PATH.exists():
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)
    signal_model = Siganl_Model(
        feature_cols=feature_cols,
        target_col=f"ret_lead{LD}d",
        save_dir=str(MODEL_PATH.parent),
        label_zscore=LABEL_ZSCORE,
        ft_zscore=FEATURE_ZSCORE,
    )
    train_set, valid_set, test_set = signal_model._data_preparing_(
        data=data,
        beg_train="2020-01-01",
        end_train="2023-08-31",
        beg_valid="2023-09-01",
        end_valid="2024-08-31",
        beg_test="2024-09-01",
        end_test="2025-10-09",
    )
    if model is None:
        model = signal_model._train_(
            X_train=train_set[0][feature_cols],
            y_train=train_set[1],
            X_valid=valid_set[0][feature_cols],
            y_valid=valid_set[1],
        )
        with open(MODEL_PATH, "wb") as f:
            pickle.dump(model, f)

    probs = model.predict_proba(test_set[0][feature_cols])[:, 1]
    template = test_set[0][["code", "date"]].copy()
    price_cols = [c for c in ("open", "high", "low", "close") if c in data.columns]
    price_df = data[["code", "date", *price_cols]].drop_duplicates(subset=["code", "date"])
    template = template.merge(price_df, on=["code", "date"], how="left")
    if {"open", "close"}.difference(template.columns):
        raise ValueError("Price data must include 'open' and 'close' columns.")
    return probs, template


def compute_sharpe(orders: pd.DataFrame, allocation: float) -> float:
    if orders.empty:
        return np.nan
    pnl_daily = orders.groupby("date")["pnl"].sum().reset_index()
    if pnl_daily.empty:
        return np.nan
    total_days = pnl_daily["date"].nunique()
    if total_days == 0:
        return np.nan
    pnl_daily["daily_return"] = pnl_daily["pnl"] / allocation
    annualized_return = pnl_daily["daily_return"].sum() / total_days * 252
    annualized_volatility = pnl_daily["daily_return"].std() * np.sqrt(252)
    if pd.isna(annualized_volatility) or annualized_volatility == 0:
        return np.nan
    return annualized_return / annualized_volatility


def generate_signals(probabilities: np.ndarray, t1: float, t2: float) -> np.ndarray:
    return np.where(probabilities > t2, 1, np.where(probabilities < t1, -1, 0))


def run_portfolio_backtest(signal_df: pd.DataFrame, slippage: float, fee: float) -> float:
    strategy = Strategy(price_data=None, factor=None, signal=None, ld=LD)
    orders, _, _ = strategy.run_backtest_portfolio(
        price_data=PRICE_DATA,
        signal_data=signal_df,
        initial_capital=INITIAL_CAPITAL,
        base_positions=BASE_POSITIONS,
        slippage=slippage,
        fee=fee,
        long_short=LONG_SHORT,
        exit_mode=EXIT_MODE,
        stop_loss_pct=STOP_LOSS_PCT,
        trailing_stop_long_pct=TRAIL_STOP_LONG,
        trailing_stop_short_pct=TRAIL_STOP_SHORT,
        pos_thres_per_stock=POS_THRES_PER_STOCK,
    )
    return compute_sharpe(orders, TOTAL_ALLOCATION)


def evaluate_slippage_fee(params: Tuple[float, float]) -> dict[str, float]:
    slippage, fee = params
    sharpe = run_portfolio_backtest(DEFAULT_SIGNAL_DF, slippage, fee)
    return {"slippage": slippage, "fee": fee, "sharpe": sharpe}


def evaluate_threshold_pair(params: Tuple[float, float]) -> dict[str, float]:
    t1, t2 = params
    if t1 >= t2:
        return {"t1": t1, "t2": t2, "sharpe": np.nan}
    signals = generate_signals(PROBABILITIES, t1, t2)
    signal_df = SIGNAL_TEMPLATE.copy()
    signal_df["signal"] = signals
    sharpe = run_portfolio_backtest(signal_df, SLIPPAGE_DEFAULT, FEE_DEFAULT)
    return {"t1": t1, "t2": t2, "sharpe": sharpe}


def plot_heatmap(
    df: pd.DataFrame,
    row_key: str,
    col_key: str,
    value_key: str,
    title: str,
    path: Path,
    row_format: str = "{:.2f}",
    col_format: str = "{:.2f}",
) -> None:
    working = df.copy()
    working["row_label"] = working[row_key].map(lambda x: row_format.format(x))
    working["col_label"] = working[col_key].map(lambda x: col_format.format(x))
    row_order = (
        working[[row_key, "row_label"]]
        .drop_duplicates()
        .sort_values(row_key)["row_label"].tolist()
    )
    col_order = (
        working[[col_key, "col_label"]]
        .drop_duplicates()
        .sort_values(col_key)["col_label"].tolist()
    )
    pivot = working.pivot(index="row_label", columns="col_label", values=value_key)
    pivot = pivot.reindex(index=row_order, columns=col_order)
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        pivot,
        annot=True,
        fmt=".2f",
        cmap="RdYlGn",
        center=0,
        cbar_kws={"label": "Sharpe"},
        linewidths=0.5,
    )
    plt.title(title)
    plt.xlabel(col_key)
    plt.ylabel(row_key)
    plt.tight_layout()
    plt.savefig(path, dpi=500)
    plt.close()


def run_sensitivity() -> None:
    set_deterministic_seed()
    data = load_data()
    feature_cols = ensure_feature_list(data)
    probabilities, template = load_or_train_model(data, feature_cols)

    base_positions = build_base_positions()
    for code in template["code"].unique():
        base_positions.setdefault(code, 0)

    price_cols = [c for c in ("open", "high", "low", "close") if c in template.columns]
    price_data = template[["date", "code", *price_cols]].copy()
    signal_template = template[["date", "code"]].copy()

    default_signals = generate_signals(probabilities, T1_DEFAULT, T2_DEFAULT)
    default_signal_df = signal_template.copy()
    default_signal_df["signal"] = default_signals

    def _init_worker(
        price_df: pd.DataFrame,
        signal_tpl: pd.DataFrame,
        base_pos: dict[str, int],
        probs: np.ndarray,
        default_signal: pd.DataFrame,
    ) -> None:
        global PRICE_DATA, SIGNAL_TEMPLATE, BASE_POSITIONS, PROBABILITIES, DEFAULT_SIGNAL_DF
        PRICE_DATA = price_df
        SIGNAL_TEMPLATE = signal_tpl
        BASE_POSITIONS = base_pos
        PROBABILITIES = probs
        DEFAULT_SIGNAL_DF = default_signal

    _init_worker(price_data, signal_template, base_positions, probabilities, default_signal_df)

    slippage_fee_params = list(itertools.product(SLIPPAGE_GRID, FEE_GRID))
    ctx = mp.get_context("fork") if hasattr(mp, "get_context") else mp
    with ctx.Pool(
        processes=min(mp.cpu_count(), len(slippage_fee_params)),
        initializer=_init_worker,
        initargs=(price_data, signal_template, base_positions, probabilities, default_signal_df),
    ) as pool:
        slippage_fee_results = list(
            tqdm(
                pool.imap_unordered(evaluate_slippage_fee, slippage_fee_params),
                total=len(slippage_fee_params),
                desc="Slippage/Fee grid",
            )
        )

    slippage_fee_df = pd.DataFrame(slippage_fee_results).sort_values(["slippage", "fee"])
    slippage_fee_csv = RESULT_DIR / "slippage_fee_sensitivity.csv"
    slippage_fee_df.to_csv(slippage_fee_csv, index=False)
    plot_heatmap(
        slippage_fee_df,
        row_key="slippage",
        col_key="fee",
        value_key="sharpe",
        title="Sharpe Heatmap: Slippage vs Fee",
        path=RESULT_DIR / "slippage_fee_heatmap.png",
        row_format="{:.2f}",
        col_format="{:.4f}",
    )

    # t1 vs t2 grid
    threshold_params = list(itertools.product(T1_GRID, T2_GRID))
    with ctx.Pool(
        processes=min(mp.cpu_count(), len(threshold_params)),
        initializer=_init_worker,
        initargs=(price_data, signal_template, base_positions, probabilities, default_signal_df),
    ) as pool:
        threshold_results = list(
            tqdm(
                pool.imap_unordered(evaluate_threshold_pair, threshold_params),
                total=len(threshold_params),
                desc="t1/t2 grid",
            )
        )

    threshold_df = pd.DataFrame(threshold_results).sort_values(["t1", "t2"])
    threshold_csv = RESULT_DIR / "t1_t2_sensitivity.csv"
    threshold_df.to_csv(threshold_csv, index=False)
    plot_heatmap(
        threshold_df,
        row_key="t1",
        col_key="t2",
        value_key="sharpe",
        title="Sharpe Heatmap: t1 vs t2",
        path=RESULT_DIR / "t1_t2_heatmap.png",
        row_format="{:.2f}",
        col_format="{:.2f}",
    )

    print("Slippage/Fee sensitivity saved to:", slippage_fee_csv)
    print("t1/t2 sensitivity saved to:", threshold_csv)


if __name__ == "__main__":
    run_sensitivity()
