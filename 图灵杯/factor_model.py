from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

import lightgbm as lgb
import numpy as np
import pandas as pd

from dual_stream_gru import (
    DualStreamGRUConfig,
    DualStreamGRUExtractor,
    build_dual_stream_embeddings,
    build_dual_stream_inputs,
    get_dual_stream_gru_config,
)
from tiny_seq_model import (
    TinySequenceConfig,
    TinySequenceExtractor,
    build_tiny_sequence_embeddings,
    build_tiny_sequence_inputs,
    get_tiny_sequence_config,
)
from xsy_dual_model import (
    XSYDualConfig,
    XSYDualExtractor,
    build_xsy_dual_embeddings,
    build_xsy_dual_inputs,
    get_xsy_dual_config,
    get_xsy_reference_architecture,
)
from utils import (
    KNOWN_HEADER_FIXES,
    build_session_id,
    build_time_bucket,
    compute_ic,
    ensure_output_dirs,
    load_json,
    safe_divide,
    save_json,
)

warnings.simplefilter("ignore", category=pd.errors.PerformanceWarning)


BASE_COLUMNS = [
    "Time",
    "BidPrice1",
    "BidPrice2",
    "BidPrice3",
    "BidPrice4",
    "BidPrice5",
    "BidVolume1",
    "BidVolume2",
    "BidVolume3",
    "BidVolume4",
    "BidVolume5",
    "AskPrice1",
    "AskPrice2",
    "AskPrice3",
    "AskPrice4",
    "AskPrice5",
    "AskVolume1",
    "AskVolume2",
    "AskVolume3",
    "AskVolume4",
    "AskVolume5",
    "OrderBuyNum",
    "OrderSellNum",
    "OrderBuyVolume",
    "OrderSellVolume",
    "TradeBuyNum",
    "TradeSellNum",
    "TradeBuyVolume",
    "TradeSellVolume",
    "TradeBuyAmount",
    "TradeSellAmount",
    "LastPrice",
]
TARGET_COLUMN = "Return5min"


@dataclass
class ModelConfig:
    data_dir: Path = Path("比赛数据")
    output_dir: Path = Path("outputs")
    feature_version: str = "longhorizon_regime_v2"
    stocks: tuple[str, ...] = ("A", "B", "C", "D", "E")
    target_stock: str = "E"
    peers: tuple[str, ...] = ("A", "B", "C", "D")
    horizon_steps: int = 600
    windows: tuple[int, ...] = (2, 10, 20, 60, 120, 240, 360, 600)
    return_windows: tuple[int, ...] = (2, 10, 20, 60, 120, 240, 360, 600)
    rv_windows: tuple[int, ...] = (10, 20, 60, 120, 240, 360, 600)
    rolling_state_windows: tuple[int, ...] = (20, 60, 120, 240, 360, 600)
    seed: int = 42
    num_boost_round: int = 600
    early_stopping_rounds: int = 80
    lgb_params: dict[str, float | int | str | bool] = field(
        default_factory=lambda: {
            "objective": "huber",
            "learning_rate": 0.05,
            "num_leaves": 31,
            "max_depth": 6,
            "min_data_in_leaf": 200,
            "feature_fraction": 0.85,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "lambda_l1": 0.5,
            "lambda_l2": 5.0,
            "metric": "None",
            "verbosity": -1,
            "num_threads": -1,
            "force_col_wise": True,
            "first_metric_only": True,
        }
    )

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["data_dir"] = str(self.data_dir)
        payload["output_dir"] = str(self.output_dir)
        return payload


def get_config(
    data_dir: str | Path = "比赛数据",
    output_dir: str | Path = "outputs",
) -> ModelConfig:
    return ModelConfig(data_dir=Path(data_dir), output_dir=Path(output_dir))


def get_window_steps(config: ModelConfig | None = None) -> dict[int, str]:
    cfg = config or get_config()
    return {
        2: "1s",
        10: "5s",
        20: "10s",
        60: "30s",
        120: "1min",
        240: "2min",
        360: "3min",
        600: "5min",
    } | {window: f"{window} steps" for window in cfg.windows if window not in {2, 10, 20, 60, 120, 240, 360, 600}}


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename_map = {col: KNOWN_HEADER_FIXES[col] for col in df.columns if col in KNOWN_HEADER_FIXES}
    if rename_map:
        df = df.rename(columns=rename_map)
    return df


def validate_columns(df: pd.DataFrame, require_target: bool = False) -> None:
    required = list(BASE_COLUMNS)
    if require_target:
        required.append(TARGET_COLUMN)
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def load_single_stock(
    path: str | Path,
    stock_name: str,
    require_target: bool = False,
) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = standardize_columns(df)
    validate_columns(df, require_target=require_target)
    df = df.sort_values("Time").drop_duplicates("Time").reset_index(drop=True)
    df["Time"] = df["Time"].astype(int)
    numeric_cols = [col for col in df.columns if col != "Time"]
    df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
    return df


def add_stock_prefix(
    df: pd.DataFrame,
    stock_name: str,
    keep_target: bool = False,
) -> pd.DataFrame:
    work = df.copy()
    if not keep_target and TARGET_COLUMN in work.columns:
        work = work.drop(columns=[TARGET_COLUMN])
    rename_map = {col: f"{stock_name}_{col}" for col in work.columns if col != "Time"}
    return work.rename(columns=rename_map)


def align_stocks_on_time(stock_dict: dict[str, pd.DataFrame]) -> pd.DataFrame:
    aligned: pd.DataFrame | None = None
    for stock_name in sorted(stock_dict):
        frame = stock_dict[stock_name]
        if aligned is None:
            aligned = frame
            continue
        aligned = aligned.merge(frame, on="Time", how="inner", validate="one_to_one")
    if aligned is None:
        raise ValueError("No stock data found to align.")
    return aligned.sort_values("Time").reset_index(drop=True)


def compute_basic_book_fields(df: pd.DataFrame, prefix: str) -> None:
    bid_volume_cols = [f"{prefix}_BidVolume{i}" for i in range(1, 6)]
    ask_volume_cols = [f"{prefix}_AskVolume{i}" for i in range(1, 6)]
    bid_price_cols = [f"{prefix}_BidPrice{i}" for i in range(1, 6)]
    ask_price_cols = [f"{prefix}_AskPrice{i}" for i in range(1, 6)]

    df[f"{prefix}_MidPrice"] = (df[f"{prefix}_BidPrice1"] + df[f"{prefix}_AskPrice1"]) / 2.0
    df[f"{prefix}_Spread1"] = df[f"{prefix}_AskPrice1"] - df[f"{prefix}_BidPrice1"]
    df[f"{prefix}_RelativeSpread1"] = safe_divide(df[f"{prefix}_Spread1"], df[f"{prefix}_MidPrice"])
    df[f"{prefix}_BidDepth1"] = df[f"{prefix}_BidVolume1"]
    df[f"{prefix}_AskDepth1"] = df[f"{prefix}_AskVolume1"]
    df[f"{prefix}_BidDepth3"] = df[bid_volume_cols[:3]].sum(axis=1)
    df[f"{prefix}_AskDepth3"] = df[ask_volume_cols[:3]].sum(axis=1)
    df[f"{prefix}_BidDepth5"] = df[bid_volume_cols].sum(axis=1)
    df[f"{prefix}_AskDepth5"] = df[ask_volume_cols].sum(axis=1)
    df[f"{prefix}_LiquidityL1"] = df[f"{prefix}_BidDepth1"] + df[f"{prefix}_AskDepth1"]
    df[f"{prefix}_LiquidityL5"] = df[f"{prefix}_BidDepth5"] + df[f"{prefix}_AskDepth5"]
    df[f"{prefix}_OBI_l1"] = safe_divide(
        df[f"{prefix}_BidDepth1"] - df[f"{prefix}_AskDepth1"],
        df[f"{prefix}_LiquidityL1"],
    )
    df[f"{prefix}_OBI_l5"] = safe_divide(
        df[f"{prefix}_BidDepth5"] - df[f"{prefix}_AskDepth5"],
        df[f"{prefix}_LiquidityL5"],
    )
    df[f"{prefix}_MicroPrice"] = safe_divide(
        df[f"{prefix}_AskPrice1"] * df[f"{prefix}_BidDepth1"]
        + df[f"{prefix}_BidPrice1"] * df[f"{prefix}_AskDepth1"],
        df[f"{prefix}_LiquidityL1"],
    )
    df[f"{prefix}_BidGap12"] = df[f"{prefix}_BidPrice1"] - df[f"{prefix}_BidPrice2"]
    df[f"{prefix}_AskGap12"] = df[f"{prefix}_AskPrice2"] - df[f"{prefix}_AskPrice1"]
    df[f"{prefix}_BookSlope"] = safe_divide(
        df[f"{prefix}_BidDepth5"] - df[f"{prefix}_AskDepth5"],
        (df[ask_price_cols].mean(axis=1) - df[bid_price_cols].mean(axis=1)).abs() + 1.0,
    )


def compute_basic_flow_fields(df: pd.DataFrame, prefix: str) -> None:
    df[f"{prefix}_TotalOrderNum"] = df[f"{prefix}_OrderBuyNum"] + df[f"{prefix}_OrderSellNum"]
    df[f"{prefix}_TotalOrderVolume"] = df[f"{prefix}_OrderBuyVolume"] + df[f"{prefix}_OrderSellVolume"]
    df[f"{prefix}_TotalTradeNum"] = df[f"{prefix}_TradeBuyNum"] + df[f"{prefix}_TradeSellNum"]
    df[f"{prefix}_TotalTradeVolume"] = df[f"{prefix}_TradeBuyVolume"] + df[f"{prefix}_TradeSellVolume"]
    df[f"{prefix}_TotalTradeAmount"] = df[f"{prefix}_TradeBuyAmount"] + df[f"{prefix}_TradeSellAmount"]
    df[f"{prefix}_VWAPBuyProxy"] = safe_divide(
        df[f"{prefix}_TradeBuyAmount"], df[f"{prefix}_TradeBuyVolume"]
    )
    df[f"{prefix}_VWAPSellProxy"] = safe_divide(
        df[f"{prefix}_TradeSellAmount"], df[f"{prefix}_TradeSellVolume"]
    )
    df[f"{prefix}_OrderNumImb"] = safe_divide(
        df[f"{prefix}_OrderBuyNum"] - df[f"{prefix}_OrderSellNum"],
        df[f"{prefix}_TotalOrderNum"],
    )
    df[f"{prefix}_OrderVolImb"] = safe_divide(
        df[f"{prefix}_OrderBuyVolume"] - df[f"{prefix}_OrderSellVolume"],
        df[f"{prefix}_TotalOrderVolume"],
    )
    df[f"{prefix}_TradeNumImb"] = safe_divide(
        df[f"{prefix}_TradeBuyNum"] - df[f"{prefix}_TradeSellNum"],
        df[f"{prefix}_TotalTradeNum"],
    )
    df[f"{prefix}_TradeVolImb"] = safe_divide(
        df[f"{prefix}_TradeBuyVolume"] - df[f"{prefix}_TradeSellVolume"],
        df[f"{prefix}_TotalTradeVolume"],
    )
    df[f"{prefix}_TradeAmtImb"] = safe_divide(
        df[f"{prefix}_TradeBuyAmount"] - df[f"{prefix}_TradeSellAmount"],
        df[f"{prefix}_TotalTradeAmount"],
    )
    df[f"{prefix}_OrderPressure"] = safe_divide(
        df[f"{prefix}_OrderBuyVolume"], df[f"{prefix}_AskDepth1"]
    ) - safe_divide(df[f"{prefix}_OrderSellVolume"], df[f"{prefix}_BidDepth1"])


def _rolling_transform(
    df: pd.DataFrame,
    group_cols: list[str],
    column: str,
    window: int,
    agg: str,
) -> pd.Series:
    min_periods = max(2, min(window, max(4, window // 5)))
    return df.groupby(group_cols, sort=False)[column].transform(
        lambda series: getattr(series.rolling(window, min_periods=min_periods), agg)()
    )


def _rolling_apply_raw(
    df: pd.DataFrame,
    group_cols: list[str],
    column: str,
    window: int,
    func,
) -> pd.Series:
    min_periods = max(2, min(window, max(4, window // 5)))
    return df.groupby(group_cols, sort=False)[column].transform(
        lambda series: series.rolling(window, min_periods=min_periods).apply(func, raw=True)
    )


def _rolling_mean_of_condition(
    df: pd.DataFrame,
    group_cols: list[str],
    column: str,
    window: int,
    predicate,
) -> pd.Series:
    indicator = predicate(df[column]).astype(np.float32)
    temp_col = f"__tmp_{column}_{window}_{abs(hash(predicate.__name__)) % 10_000}"
    df[temp_col] = indicator
    values = _rolling_transform(df, group_cols, temp_col, window, "mean")
    df.drop(columns=[temp_col], inplace=True)
    return values


def _rolling_flipcount(
    df: pd.DataFrame,
    group_cols: list[str],
    column: str,
    window: int,
) -> pd.Series:
    temp_sign = f"__tmp_sign_{column}"
    temp_change = f"__tmp_flip_{column}"
    signed = np.sign(df[column]).astype(np.float32)
    df[temp_sign] = signed
    df[temp_change] = df.groupby(group_cols, sort=False)[temp_sign].transform(
        lambda series: series.diff().fillna(0).abs().gt(0).astype(np.float32)
    )
    values = _rolling_transform(df, group_cols, temp_change, window, "sum")
    df.drop(columns=[temp_sign, temp_change], inplace=True)
    return values


def _rolling_rank_last(
    df: pd.DataFrame,
    group_cols: list[str],
    column: str,
    window: int,
) -> pd.Series:
    return _rolling_apply_raw(
        df,
        group_cols,
        column,
        window,
        lambda arr: float(np.sum(arr <= arr[-1]) / len(arr)),
    )


def compute_stock_time_series_features(
    df: pd.DataFrame,
    prefix: str,
    group_cols: list[str],
    config: ModelConfig,
) -> None:
    clean_last = df.groupby(group_cols, sort=False)[f"{prefix}_LastPrice"].transform(
        lambda series: series.replace(0, np.nan).ffill()
    )
    df[f"{prefix}_LastPriceClean"] = clean_last.fillna(df[f"{prefix}_MidPrice"])
    df[f"{prefix}_LastMinusMid"] = df[f"{prefix}_LastPriceClean"] - df[f"{prefix}_MidPrice"]
    df[f"{prefix}_LastOverMid"] = safe_divide(df[f"{prefix}_LastPriceClean"], df[f"{prefix}_MidPrice"])
    df[f"{prefix}_MicroMinusMid"] = df[f"{prefix}_MicroPrice"] - df[f"{prefix}_MidPrice"]
    df[f"{prefix}_MicroMinusLast"] = df[f"{prefix}_MicroPrice"] - df[f"{prefix}_LastPriceClean"]
    df[f"{prefix}_RetMid_1"] = (
        df.groupby(group_cols, sort=False)[f"{prefix}_MidPrice"].pct_change(1).replace([np.inf, -np.inf], np.nan)
    )
    df[f"{prefix}_RetLast_1"] = (
        df.groupby(group_cols, sort=False)[f"{prefix}_LastPriceClean"].pct_change(1).replace([np.inf, -np.inf], np.nan)
    )

    for window in config.return_windows:
        df[f"{prefix}_RetMid_{window}"] = (
            df.groupby(group_cols, sort=False)[f"{prefix}_MidPrice"].pct_change(window).replace([np.inf, -np.inf], np.nan)
        )
        df[f"{prefix}_RetLast_{window}"] = (
            df.groupby(group_cols, sort=False)[f"{prefix}_LastPriceClean"]
            .pct_change(window)
            .replace([np.inf, -np.inf], np.nan)
        )

    for window in config.rv_windows:
        df[f"{prefix}_RV_{window}"] = _rolling_transform(
            df, group_cols, f"{prefix}_RetLast_1", window, "std"
        )


def build_e_book_features(df: pd.DataFrame) -> list[str]:
    return [
        "E_Spread1",
        "E_RelativeSpread1",
        "E_OBI_l1",
        "E_OBI_l5",
        "E_MicroMinusMid",
        "E_LastMinusMid",
        "E_BookSlope",
        "E_LiquidityL1",
        "E_LiquidityL5",
    ]


def build_e_order_features(df: pd.DataFrame) -> list[str]:
    return [
        "E_OrderNumImb",
        "E_OrderVolImb",
        "E_OrderPressure",
        "E_TotalOrderVolume",
    ]


def build_e_trade_features(df: pd.DataFrame) -> list[str]:
    return [
        "E_TradeNumImb",
        "E_TradeVolImb",
        "E_TradeAmtImb",
        "E_TotalTradeVolume",
    ]


def build_e_return_features(df: pd.DataFrame, windows: Iterable[int]) -> list[str]:
    return [f"E_RetLast_{window}" for window in windows]


def build_e_volatility_features(df: pd.DataFrame, windows: Iterable[int]) -> list[str]:
    return [f"E_RV_{window}" for window in windows]


def build_e_rolling_state_features(
    df: pd.DataFrame,
    windows: Iterable[int],
    group_cols: list[str],
) -> list[str]:
    rolling_cols = [
        "E_Spread1",
        "E_OBI_l1",
        "E_TradeVolImb",
    ]
    created: list[str] = []
    for base_col in rolling_cols:
        for window in windows:
            mean_col = f"{base_col}_mean_{window}"
            std_col = f"{base_col}_std_{window}"
            z_col = f"{base_col}_z_{window}"
            df[mean_col] = _rolling_transform(df, group_cols, base_col, window, "mean")
            df[std_col] = _rolling_transform(df, group_cols, base_col, window, "std")
            df[z_col] = safe_divide(df[base_col] - df[mean_col], df[std_col])
            created.extend([mean_col, z_col])
    return created


def build_e_shape_regime_features(
    df: pd.DataFrame,
    group_cols: list[str],
) -> list[str]:
    created: list[str] = []

    df["E_ret_slope_20_120"] = safe_divide(df["E_RetLast_120"] - df["E_RetLast_20"], 100.0)
    df["E_ret_slope_60_600"] = safe_divide(df["E_RetLast_600"] - df["E_RetLast_60"], 540.0)
    df["E_ret_accel_10_60"] = df["E_RetLast_10"] - df["E_RetLast_60"]
    created.extend(
        [
            "E_ret_slope_20_120",
            "E_ret_slope_60_600",
            "E_ret_accel_10_60",
        ]
    )

    ret_signs = np.sign(df[["E_RetLast_20", "E_RetLast_60", "E_RetLast_120"]].to_numpy())
    majority_count = np.maximum.reduce(
        [
            (ret_signs > 0).sum(axis=1),
            (ret_signs < 0).sum(axis=1),
            (ret_signs == 0).sum(axis=1),
        ]
    )
    df["E_ret_sign_consistency_20_60_120"] = (majority_count / 3.0).astype(np.float32)
    monotonic_ladder = df[
        ["E_RetLast_20", "E_RetLast_60", "E_RetLast_120", "E_RetLast_240"]
    ].to_numpy()
    diffs = np.diff(monotonic_ladder, axis=1)
    inc_score = (diffs >= 0).mean(axis=1)
    dec_score = (diffs <= 0).mean(axis=1)
    df["E_ret_trend_monotonicity_20_60_120_240"] = np.maximum(inc_score, dec_score).astype(
        np.float32
    )
    created.extend(
        [
            "E_ret_sign_consistency_20_60_120",
            "E_ret_trend_monotonicity_20_60_120_240",
        ]
    )

    df["E_RV_ratio_20_120"] = safe_divide(df["E_RV_20"], df["E_RV_120"])
    df["E_RV_ratio_60_600"] = safe_divide(df["E_RV_60"], df["E_RV_600"])
    df["E_RV_change_20_120"] = df["E_RV_20"] - df["E_RV_120"]
    created.extend(["E_RV_ratio_20_120", "E_RV_ratio_60_600", "E_RV_change_20_120"])

    for base_col in ["E_OBI_l1", "E_TradeVolImb", "E_Spread1"]:
        for window in [20, 60]:
            slope_col = f"{base_col}_slope_{window}"
            df[slope_col] = safe_divide(
                df[base_col] - df.groupby(group_cols, sort=False)[base_col].shift(window - 1),
                float(window - 1),
            )
            created.append(slope_col)

    df["E_OBI_l1_persist_pos_20"] = _rolling_mean_of_condition(
        df, group_cols, "E_OBI_l1", 20, lambda s: s > 0
    )
    df["E_OBI_l1_persist_neg_20"] = _rolling_mean_of_condition(
        df, group_cols, "E_OBI_l1", 20, lambda s: s < 0
    )
    df["E_OBI_l1_flipcount_20"] = _rolling_flipcount(df, group_cols, "E_OBI_l1", 20)
    df["E_OBI_l1_extreme_dwell_20"] = _rolling_mean_of_condition(
        df, group_cols, "E_OBI_l1_z_20", 20, lambda s: s.abs() > 1.0
    )
    df["E_OBI_l1_extreme_dwell_60"] = _rolling_mean_of_condition(
        df, group_cols, "E_OBI_l1_z_20", 60, lambda s: s.abs() > 1.0
    )
    created.extend(
        [
            "E_OBI_l1_persist_pos_20",
            "E_OBI_l1_persist_neg_20",
            "E_OBI_l1_flipcount_20",
            "E_OBI_l1_extreme_dwell_20",
            "E_OBI_l1_extreme_dwell_60",
        ]
    )

    df["E_TradeVolImb_persist_20"] = _rolling_mean_of_condition(
        df, group_cols, "E_TradeVolImb", 20, lambda s: s > 0
    )
    df["E_TradeVolImb_flipcount_20"] = _rolling_flipcount(df, group_cols, "E_TradeVolImb", 20)
    df["E_TradeVolImb_extreme_dwell_20"] = _rolling_mean_of_condition(
        df, group_cols, "E_TradeVolImb_z_20", 20, lambda s: s.abs() > 1.0
    )
    created.extend(
        [
            "E_TradeVolImb_persist_20",
            "E_TradeVolImb_flipcount_20",
            "E_TradeVolImb_extreme_dwell_20",
        ]
    )

    spread_diff = df.groupby(group_cols, sort=False)["E_Spread1"].diff().fillna(0.0)
    temp_col = "__tmp_E_Spread1_diff"
    df[temp_col] = spread_diff
    df["E_Spread1_compression_20"] = _rolling_mean_of_condition(
        df, group_cols, temp_col, 20, lambda s: s < 0
    )
    df["E_Spread1_expansion_20"] = _rolling_mean_of_condition(
        df, group_cols, temp_col, 20, lambda s: s > 0
    )
    df.drop(columns=[temp_col], inplace=True)
    df["E_Spread1_rank_120"] = _rolling_rank_last(df, group_cols, "E_Spread1", 120)
    created.extend(
        [
            "E_Spread1_compression_20",
            "E_Spread1_expansion_20",
            "E_Spread1_rank_120",
        ]
    )

    df["E_chop_ratio_60"] = safe_divide(df["E_RV_60"], df["E_RetLast_60"].abs())
    df["E_chop_ratio_120"] = safe_divide(df["E_RV_120"], df["E_RetLast_120"].abs())
    df["E_shock_flag_10"] = (
        df["E_RetLast_10"].abs() > (1.5 * (df["E_RV_120"] + 1e-6))
    ).astype(np.float32)
    df["E_shock_flag_20"] = (
        df["E_RetLast_20"].abs() > (1.5 * (df["E_RV_120"] + 1e-6))
    ).astype(np.float32)
    trailing_drift = _rolling_transform(df, group_cols, "E_RetLast_1", 20, "mean")
    shock_direction = np.sign(df["E_RetLast_20"])
    df["E_post_shock_drift_20"] = shock_direction * trailing_drift
    df["E_post_shock_reversal_score_20"] = -shock_direction * trailing_drift
    created.extend(
        [
            "E_chop_ratio_60",
            "E_chop_ratio_120",
            "E_shock_flag_10",
            "E_shock_flag_20",
            "E_post_shock_drift_20",
            "E_post_shock_reversal_score_20",
        ]
    )

    return created


def build_peer_core_features(
    df: pd.DataFrame,
    peer: str,
    windows: Iterable[int],
) -> list[str]:
    selected = [f"{peer}_RetMid_{window}" for window in windows]
    selected.extend(
        [
            f"{peer}_OBI_l1",
            f"{peer}_RelativeSpread1",
            f"{peer}_OrderVolImb",
            f"{peer}_TradeVolImb",
        ]
    )
    return selected


def build_sector_aggregate_features(
    df: pd.DataFrame,
    peers: Iterable[str],
    windows: Iterable[int],
) -> list[str]:
    peer_list = list(peers)
    created: list[str] = []
    std_windows = {10, 20, 60, 120, 240, 600}
    breadth_windows = {10, 20, 60, 120, 240, 600}
    for window in windows:
        ret_cols = [f"{peer}_RetMid_{window}" for peer in peer_list]
        df[f"sector_mean_ret_{window}"] = df[ret_cols].mean(axis=1)
        created.append(f"sector_mean_ret_{window}")
        if window in std_windows:
            df[f"sector_std_ret_{window}"] = df[ret_cols].std(axis=1).fillna(0.0)
            created.append(f"sector_std_ret_{window}")
        if window in breadth_windows:
            df[f"sector_pos_ret_ratio_{window}"] = (df[ret_cols] > 0).mean(axis=1)
            created.append(f"sector_pos_ret_ratio_{window}")

    peer_obi_cols = [f"{peer}_OBI_l1" for peer in peer_list]
    peer_trade_cols = [f"{peer}_TradeVolImb" for peer in peer_list]
    peer_order_cols = [f"{peer}_OrderVolImb" for peer in peer_list]
    peer_spread_cols = [f"{peer}_RelativeSpread1" for peer in peer_list]

    df["sector_mean_obi_l1"] = df[peer_obi_cols].mean(axis=1)
    df["sector_mean_trade_vol_imb"] = df[peer_trade_cols].mean(axis=1)
    df["sector_mean_order_vol_imb"] = df[peer_order_cols].mean(axis=1)
    df["sector_mean_rel_spread"] = df[peer_spread_cols].mean(axis=1)
    df["sector_buy_pressure_ratio"] = (df[peer_trade_cols] > 0).mean(axis=1)
    created.extend(
        [
            "sector_mean_obi_l1",
            "sector_mean_trade_vol_imb",
            "sector_mean_order_vol_imb",
            "sector_mean_rel_spread",
            "sector_buy_pressure_ratio",
        ]
    )
    if "sector_std_ret_60" in df.columns:
        df["sector_chop_ratio_60"] = safe_divide(
            df["sector_std_ret_60"], df["sector_mean_ret_60"].abs()
        )
        created.append("sector_chop_ratio_60")
    if "sector_std_ret_120" in df.columns:
        df["sector_chop_ratio_120"] = safe_divide(
            df["sector_std_ret_120"], df["sector_mean_ret_120"].abs()
        )
        created.append("sector_chop_ratio_120")
    return created


def build_relative_value_features(
    df: pd.DataFrame,
    windows: Iterable[int],
) -> list[str]:
    created = []
    for window in windows:
        col = f"E_minus_sector_ret_{window}"
        df[col] = df[f"E_RetLast_{window}"] - df[f"sector_mean_ret_{window}"]
        created.append(col)
    df["E_minus_sector_obi"] = df["E_OBI_l1"] - df["sector_mean_obi_l1"]
    df["E_minus_sector_trade_imb"] = df["E_TradeVolImb"] - df["sector_mean_trade_vol_imb"]
    df["E_minus_sector_order_imb"] = df["E_OrderVolImb"] - df["sector_mean_order_vol_imb"]
    df["E_minus_sector_spread"] = df["E_RelativeSpread1"] - df["sector_mean_rel_spread"]
    created.extend(
        [
            "E_minus_sector_obi",
            "E_minus_sector_trade_imb",
            "E_minus_sector_order_imb",
            "E_minus_sector_spread",
        ]
    )
    return created


def build_fusion_features(df: pd.DataFrame) -> list[str]:
    created = []
    for window in (10, 20, 60, 120, 240, 600):
        catchup_col = f"catchup_signal_{window}"
        df[catchup_col] = np.sign(df[f"sector_mean_ret_{window}"]) * (
            -(df[f"E_minus_sector_ret_{window}"])
        )
        created.append(catchup_col)
        if window in {10, 20, 60, 120, 240}:
            consensus_col = f"sector_consensus_strength_{window}"
            df[consensus_col] = safe_divide(
                df[f"sector_mean_ret_{window}"], df[f"sector_std_ret_{window}"]
            )
            created.append(consensus_col)
        if window in {10, 20, 60, 120}:
            follow_col = f"sector_follow_score_{window}"
            df[follow_col] = df[f"E_RetLast_{window}"] * df[f"sector_mean_ret_{window}"]
            created.append(follow_col)

    df["E_obi_x_sector_mean_ret_10"] = df["E_OBI_l1"] * df["sector_mean_ret_10"]
    df["E_trade_x_sector_mean_ret_10"] = df["E_TradeVolImb"] * df["sector_mean_ret_10"]
    df["E_micro_x_sector_trade_imb"] = (
        df["E_MicroMinusMid"] * df["sector_mean_trade_vol_imb"]
    )
    created.extend(
        [
            "E_obi_x_sector_mean_ret_10",
            "E_trade_x_sector_mean_ret_10",
            "E_micro_x_sector_trade_imb",
        ]
    )
    return created


def _load_aligned_day(day_dir: Path, config: ModelConfig) -> pd.DataFrame:
    stock_dict = {}
    for stock in config.stocks:
        raw = load_single_stock(
            day_dir / f"{stock}.csv",
            stock_name=stock,
            require_target=(stock == config.target_stock),
        )
        stock_dict[stock] = add_stock_prefix(
            raw,
            stock_name=stock,
            keep_target=(stock == config.target_stock),
        )
    return align_stocks_on_time(stock_dict)


def prepare_day_dataset(day_dir: str | Path, config: ModelConfig) -> tuple[pd.DataFrame, list[str]]:
    day_path = Path(day_dir)
    day_frame = _load_aligned_day(day_path, config)
    day_frame["day_id"] = int(day_path.name)
    day_frame["session_id"] = build_session_id(day_frame["Time"])
    day_frame["time_bucket"] = build_time_bucket(day_frame["Time"]).astype(str)
    group_cols = ["session_id"]

    for stock in config.stocks:
        compute_basic_book_fields(day_frame, stock)
        compute_basic_flow_fields(day_frame, stock)
        compute_stock_time_series_features(day_frame, stock, group_cols, config)

    feature_columns: list[str] = []
    feature_columns.extend(build_e_book_features(day_frame))
    feature_columns.extend(build_e_order_features(day_frame))
    feature_columns.extend(build_e_trade_features(day_frame))
    feature_columns.extend(build_e_return_features(day_frame, config.return_windows))
    feature_columns.extend(build_e_volatility_features(day_frame, config.rv_windows))
    feature_columns.extend(
        build_e_rolling_state_features(day_frame, config.rolling_state_windows, group_cols)
    )
    feature_columns.extend(build_e_shape_regime_features(day_frame, group_cols))
    for peer in config.peers:
        feature_columns.extend(build_peer_core_features(day_frame, peer, config.return_windows))
    feature_columns.extend(
        build_sector_aggregate_features(day_frame, config.peers, config.return_windows)
    )
    feature_columns.extend(build_relative_value_features(day_frame, (2, 10, 20, 60, 120, 240, 600)))
    feature_columns.extend(build_fusion_features(day_frame))
    feature_columns = list(dict.fromkeys(feature_columns))

    keep_columns = [
        "day_id",
        "Time",
        "session_id",
        "time_bucket",
        f"{config.target_stock}_{TARGET_COLUMN}",
    ] + feature_columns
    dataset = day_frame[keep_columns].copy()
    dataset = dataset.rename(columns={f"{config.target_stock}_{TARGET_COLUMN}": "target"})
    dataset[feature_columns] = dataset[feature_columns].replace([np.inf, -np.inf], np.nan)
    dataset[feature_columns] = dataset[feature_columns].fillna(0.0).astype(np.float32)
    dataset["target"] = dataset["target"].astype(np.float32)
    return dataset, feature_columns


def prepare_train_matrix(
    config: ModelConfig | None = None,
    force_rebuild: bool = False,
) -> tuple[pd.DataFrame, list[str]]:
    cfg = config or get_config()
    output_dirs = ensure_output_dirs(cfg.output_dir)
    feature_path = output_dirs["features"] / f"train_matrix_{cfg.feature_version}.parquet"
    meta_path = output_dirs["features"] / f"train_matrix_meta_{cfg.feature_version}.json"

    if feature_path.exists() and meta_path.exists() and not force_rebuild:
        dataset = pd.read_parquet(feature_path)
        meta = load_json(meta_path)
        return dataset, list(meta["feature_columns"])

    day_frames = []
    feature_columns: list[str] | None = None
    day_dirs = sorted(
        [path for path in cfg.data_dir.iterdir() if path.is_dir()],
        key=lambda path: int(path.name),
    )
    for day_dir in day_dirs:
        day_dataset, day_features = prepare_day_dataset(day_dir, cfg)
        if feature_columns is None:
            feature_columns = day_features
        day_frames.append(day_dataset)

    if feature_columns is None:
        raise ValueError(f"No day directories found under {cfg.data_dir}")

    dataset = pd.concat(day_frames, ignore_index=True)
    dataset.to_parquet(feature_path, index=False)
    save_json(
        meta_path,
        {
            "feature_columns": feature_columns,
            "rows": int(len(dataset)),
            "config": cfg.to_dict(),
        },
    )
    return dataset, feature_columns


def build_cv_splits(df: pd.DataFrame) -> list[tuple[str, np.ndarray, np.ndarray]]:
    splits = []
    for day_id in sorted(df["day_id"].unique()):
        train_idx = df.index[df["day_id"] != day_id].to_numpy()
        valid_idx = df.index[df["day_id"] == day_id].to_numpy()
        splits.append((f"day_{int(day_id)}", train_idx, valid_idx))
    return splits


def _ic_eval(preds: np.ndarray, train_data: lgb.Dataset) -> tuple[str, float, bool]:
    labels = train_data.get_label()
    return "ic", compute_ic(labels, preds), True


def train_lgbm_fold(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_valid: pd.DataFrame,
    y_valid: pd.Series,
    config: ModelConfig,
    seed_offset: int = 0,
) -> tuple[lgb.Booster, np.ndarray]:
    params = dict(config.lgb_params)
    params["seed"] = config.seed + seed_offset
    train_dataset = lgb.Dataset(X_train, label=y_train, feature_name=list(X_train.columns))
    valid_dataset = lgb.Dataset(X_valid, label=y_valid, feature_name=list(X_valid.columns))
    model = lgb.train(
        params=params,
        train_set=train_dataset,
        num_boost_round=config.num_boost_round,
        valid_sets=[valid_dataset],
        valid_names=["valid"],
        feval=_ic_eval,
        callbacks=[
            lgb.early_stopping(config.early_stopping_rounds, first_metric_only=True, verbose=False),
            lgb.log_evaluation(period=0),
        ],
    )
    preds = model.predict(X_valid, num_iteration=model.best_iteration)
    return model, preds


def _select_feature_subset(
    feature_columns: list[str],
    feature_subset: Iterable[str] | None,
) -> list[str]:
    if feature_subset is None:
        return list(feature_columns)
    subset = [feature for feature in feature_columns if feature in set(feature_subset)]
    if not subset:
        raise ValueError("Selected feature subset is empty.")
    return subset


def _build_oof_frame(
    dataset: pd.DataFrame,
    predictions: np.ndarray,
    extra_columns: pd.DataFrame | None = None,
) -> pd.DataFrame:
    diagnostic_columns = [
        "E_RelativeSpread1",
        "E_RV_20",
        "E_LiquidityL1",
        "sector_consensus_strength_20",
        "sector_buy_pressure_ratio",
        "catchup_signal_20",
    ]
    columns = ["day_id", "Time", "session_id", "time_bucket", "target"] + diagnostic_columns
    frame = dataset[columns].copy()
    frame["prediction"] = predictions.astype(np.float32)
    if extra_columns is not None:
        frame = pd.concat([frame, extra_columns], axis=1)
    return frame


def run_cv_training(
    config: ModelConfig | None = None,
    dataset: pd.DataFrame | None = None,
    feature_columns: list[str] | None = None,
    feature_subset: Iterable[str] | None = None,
    experiment_name: str = "full_v1",
    force_rebuild: bool = False,
) -> dict:
    cfg = config or get_config()
    output_dirs = ensure_output_dirs(cfg.output_dir)

    if dataset is None or feature_columns is None:
        dataset, feature_columns = prepare_train_matrix(cfg, force_rebuild=force_rebuild)

    active_features = _select_feature_subset(feature_columns, feature_subset)
    splits = build_cv_splits(dataset)
    oof_predictions = np.zeros(len(dataset), dtype=np.float32)
    fold_rows = []
    importance_frames = []

    for fold_idx, (fold_name, train_idx, valid_idx) in enumerate(splits):
        X_train = dataset.loc[train_idx, active_features]
        y_train = dataset.loc[train_idx, "target"]
        X_valid = dataset.loc[valid_idx, active_features]
        y_valid = dataset.loc[valid_idx, "target"]

        model, valid_preds = train_lgbm_fold(
            X_train=X_train,
            y_train=y_train,
            X_valid=X_valid,
            y_valid=y_valid,
            config=cfg,
            seed_offset=fold_idx,
        )
        oof_predictions[valid_idx] = valid_preds.astype(np.float32)
        fold_ic = compute_ic(y_valid, valid_preds)
        fold_rows.append(
            {
                "experiment": experiment_name,
                "fold": fold_name,
                "valid_day": int(dataset.loc[valid_idx, "day_id"].iloc[0]),
                "train_rows": int(len(train_idx)),
                "valid_rows": int(len(valid_idx)),
                "best_iteration": int(model.best_iteration),
                "ic": fold_ic,
            }
        )
        importance_frames.append(
            pd.DataFrame(
                {
                    "feature": active_features,
                    "gain": model.feature_importance(importance_type="gain"),
                    "split": model.feature_importance(importance_type="split"),
                    "fold": fold_name,
                }
            )
        )
        model.save_model(str(output_dirs["models"] / f"{experiment_name}_{fold_name}.txt"))

    fold_metrics = pd.DataFrame(fold_rows)
    importance_df = pd.concat(importance_frames, ignore_index=True)
    summary = {
        "experiment": experiment_name,
        "mean_ic": float(fold_metrics["ic"].mean()),
        "std_ic": float(fold_metrics["ic"].std(ddof=0)),
        "oof_ic": compute_ic(dataset["target"], oof_predictions),
        "feature_count": len(active_features),
        "rows": int(len(dataset)),
    }

    full_rounds = max(50, int(fold_metrics["best_iteration"].mean()))
    full_params = dict(cfg.lgb_params)
    full_params["seed"] = cfg.seed
    full_train = lgb.Dataset(
        dataset[active_features],
        label=dataset["target"],
        feature_name=active_features,
    )
    full_model = lgb.train(
        params=full_params,
        train_set=full_train,
        num_boost_round=full_rounds,
        callbacks=[lgb.log_evaluation(period=0)],
    )
    full_model.save_model(str(output_dirs["models"] / f"{experiment_name}_full_model.txt"))

    oof_frame = _build_oof_frame(dataset, oof_predictions)
    oof_path = output_dirs["preds"] / f"oof_predictions_{experiment_name}.csv"
    fold_metrics_path = output_dirs["reports"] / f"fold_metrics_{experiment_name}.csv"
    importance_path = output_dirs["reports"] / f"feature_importance_{experiment_name}.csv"
    summary_path = output_dirs["reports"] / f"training_summary_{experiment_name}.json"
    meta_path = output_dirs["models"] / f"{experiment_name}_model_meta.json"

    oof_frame.to_csv(oof_path, index=False)
    fold_metrics.to_csv(fold_metrics_path, index=False)
    (
        importance_df.groupby("feature", as_index=False)[["gain", "split"]]
        .mean()
        .sort_values("gain", ascending=False)
        .to_csv(importance_path, index=False)
    )
    save_json(summary_path, summary)
    save_json(
        meta_path,
        {
            "experiment": experiment_name,
            "active_features": active_features,
            "summary": summary,
            "config": cfg.to_dict(),
            "full_model_rounds": full_rounds,
        },
    )

    return {
        "dataset": dataset,
        "feature_columns": feature_columns,
        "active_features": active_features,
        "oof_frame": oof_frame,
        "fold_metrics": fold_metrics,
        "importance": importance_df.groupby("feature", as_index=False)[["gain", "split"]]
        .mean()
        .sort_values("gain", ascending=False),
        "summary": summary,
        "paths": {
            "oof": oof_path,
            "fold_metrics": fold_metrics_path,
            "importance": importance_path,
            "summary": summary_path,
            "meta": meta_path,
        },
    }


def run_dual_stream_cv_training(
    config: ModelConfig | None = None,
    dataset: pd.DataFrame | None = None,
    feature_columns: list[str] | None = None,
    feature_subset: Iterable[str] | None = None,
    gru_config: DualStreamGRUConfig | None = None,
    experiment_name: str = "dual_stream_gru_lgbm",
    force_rebuild: bool = False,
) -> dict:
    cfg = config or get_config()
    latent_cfg = gru_config or get_dual_stream_gru_config()
    output_dirs = ensure_output_dirs(cfg.output_dir)

    if dataset is None or feature_columns is None:
        dataset, feature_columns = prepare_train_matrix(cfg, force_rebuild=force_rebuild)

    manual_features = _select_feature_subset(feature_columns, feature_subset)
    splits = build_cv_splits(dataset)
    latent_feature_names = [f"latent_gru_{idx}" for idx in range(latent_cfg.latent_dim)] + [
        "latent_gru_pred"
    ]
    combined_feature_names = manual_features + latent_feature_names

    oof_predictions = np.zeros(len(dataset), dtype=np.float32)
    oof_latents = pd.DataFrame(
        np.zeros((len(dataset), len(latent_feature_names)), dtype=np.float32),
        index=dataset.index,
        columns=latent_feature_names,
    )
    fold_rows = []
    importance_frames = []

    for fold_idx, (fold_name, train_idx, valid_idx) in enumerate(splits):
        train_latent, valid_latent, latent_model, latent_metrics = build_dual_stream_embeddings(
            dataset=dataset,
            train_indices=train_idx,
            valid_indices=valid_idx,
            config=latent_cfg,
        )
        oof_latents.loc[valid_idx, latent_feature_names] = valid_latent[latent_feature_names].values

        X_train = pd.concat(
            [
                dataset.loc[train_idx, manual_features],
                train_latent[latent_feature_names],
            ],
            axis=1,
        )
        X_valid = pd.concat(
            [
                dataset.loc[valid_idx, manual_features],
                valid_latent[latent_feature_names],
            ],
            axis=1,
        )
        y_train = dataset.loc[train_idx, "target"]
        y_valid = dataset.loc[valid_idx, "target"]

        model, valid_preds = train_lgbm_fold(
            X_train=X_train,
            y_train=y_train,
            X_valid=X_valid,
            y_valid=y_valid,
            config=cfg,
            seed_offset=fold_idx,
        )
        oof_predictions[valid_idx] = valid_preds.astype(np.float32)
        fold_ic = compute_ic(y_valid, valid_preds)
        fold_rows.append(
            {
                "experiment": experiment_name,
                "fold": fold_name,
                "valid_day": int(dataset.loc[valid_idx, "day_id"].iloc[0]),
                "train_rows": int(len(train_idx)),
                "valid_rows": int(len(valid_idx)),
                "best_iteration": int(model.best_iteration),
                "ic": fold_ic,
                "latent_valid_ic": float(latent_metrics["valid_ic"]),
                "latent_train_loss": float(latent_metrics["train_loss"]),
                "latent_valid_loss": float(latent_metrics["valid_loss"]),
                "latent_best_epoch": int(latent_model.best_epoch_ or latent_cfg.epochs),
            }
        )
        importance_frames.append(
            pd.DataFrame(
                {
                    "feature": combined_feature_names,
                    "gain": model.feature_importance(importance_type="gain"),
                    "split": model.feature_importance(importance_type="split"),
                    "fold": fold_name,
                }
            )
        )
        model.save_model(str(output_dirs["models"] / f"{experiment_name}_{fold_name}.txt"))
        latent_model.save(str(output_dirs["models"] / f"{experiment_name}_{fold_name}_latent_model.npz"))

    fold_metrics = pd.DataFrame(fold_rows)
    importance_df = pd.concat(importance_frames, ignore_index=True)
    summary = {
        "experiment": experiment_name,
        "mean_ic": float(fold_metrics["ic"].mean()),
        "std_ic": float(fold_metrics["ic"].std(ddof=0)),
        "oof_ic": compute_ic(dataset["target"], oof_predictions),
        "feature_count": len(combined_feature_names),
        "manual_feature_count": len(manual_features),
        "latent_feature_count": len(latent_feature_names),
        "latent_mean_valid_ic": float(fold_metrics["latent_valid_ic"].mean()),
        "rows": int(len(dataset)),
    }

    all_indices = dataset.index.to_numpy()
    full_stock_sequences, full_sector_sequences, latent_norm_meta = build_dual_stream_inputs(
        dataset=dataset,
        config=latent_cfg,
        train_indices=all_indices,
    )
    full_latent_model = DualStreamGRUExtractor(latent_cfg)
    full_latent_metrics = full_latent_model.fit(
        stock_sequences=full_stock_sequences,
        sector_sequences=full_sector_sequences,
        targets=dataset["target"].to_numpy(dtype=np.float32),
        train_indices=all_indices,
        valid_indices=all_indices,
    )
    _, full_embeddings = full_latent_model.predict_with_embeddings(
        full_stock_sequences,
        full_sector_sequences,
    )
    full_latent_pred, _ = full_latent_model.predict_with_embeddings(
        full_stock_sequences,
        full_sector_sequences,
    )
    full_latent_frame = pd.DataFrame(full_embeddings, columns=latent_feature_names[:-1])
    full_latent_frame["latent_gru_pred"] = full_latent_pred.astype(np.float32)

    full_rounds = max(50, int(fold_metrics["best_iteration"].mean()))
    full_params = dict(cfg.lgb_params)
    full_params["seed"] = cfg.seed
    full_train = lgb.Dataset(
        pd.concat([dataset[manual_features], full_latent_frame], axis=1),
        label=dataset["target"],
        feature_name=combined_feature_names,
    )
    full_model = lgb.train(
        params=full_params,
        train_set=full_train,
        num_boost_round=full_rounds,
        callbacks=[lgb.log_evaluation(period=0)],
    )
    full_model.save_model(str(output_dirs["models"] / f"{experiment_name}_full_model.txt"))
    full_latent_model.save(str(output_dirs["models"] / f"{experiment_name}_full_latent_model.npz"))

    oof_frame = _build_oof_frame(
        dataset=dataset,
        predictions=oof_predictions,
        extra_columns=oof_latents[latent_feature_names],
    )
    oof_path = output_dirs["preds"] / f"oof_predictions_{experiment_name}.csv"
    fold_metrics_path = output_dirs["reports"] / f"fold_metrics_{experiment_name}.csv"
    importance_path = output_dirs["reports"] / f"feature_importance_{experiment_name}.csv"
    summary_path = output_dirs["reports"] / f"training_summary_{experiment_name}.json"
    latent_path = output_dirs["features"] / f"latent_oof_{experiment_name}.parquet"
    meta_path = output_dirs["models"] / f"{experiment_name}_model_meta.json"

    oof_frame.to_csv(oof_path, index=False)
    oof_latents.to_parquet(latent_path, index=False)
    fold_metrics.to_csv(fold_metrics_path, index=False)
    (
        importance_df.groupby("feature", as_index=False)[["gain", "split"]]
        .mean()
        .sort_values("gain", ascending=False)
        .to_csv(importance_path, index=False)
    )
    save_json(summary_path, summary)
    save_json(
        meta_path,
        {
            "experiment": experiment_name,
            "manual_features": manual_features,
            "latent_features": latent_feature_names,
            "summary": summary,
            "config": cfg.to_dict(),
            "dual_stream_gru_config": latent_cfg.to_dict(),
            "latent_normalization": {
                "stock_mean": latent_norm_meta["stock_mean"].tolist(),
                "stock_std": latent_norm_meta["stock_std"].tolist(),
                "sector_mean": latent_norm_meta["sector_mean"].tolist(),
                "sector_std": latent_norm_meta["sector_std"].tolist(),
            },
            "full_model_rounds": full_rounds,
            "full_latent_metrics": full_latent_metrics,
        },
    )

    return {
        "dataset": dataset,
        "feature_columns": feature_columns,
        "active_features": combined_feature_names,
        "manual_features": manual_features,
        "latent_features": latent_feature_names,
        "oof_frame": oof_frame,
        "fold_metrics": fold_metrics,
        "importance": importance_df.groupby("feature", as_index=False)[["gain", "split"]]
        .mean()
        .sort_values("gain", ascending=False),
        "summary": summary,
        "paths": {
            "oof": oof_path,
            "latent_oof": latent_path,
            "fold_metrics": fold_metrics_path,
            "importance": importance_path,
            "summary": summary_path,
            "meta": meta_path,
        },
    }


def run_tiny_sequence_cv_training(
    config: ModelConfig | None = None,
    dataset: pd.DataFrame | None = None,
    feature_columns: list[str] | None = None,
    feature_subset: Iterable[str] | None = None,
    seq_config: TinySequenceConfig | None = None,
    experiment_name: str = "tiny_seq_gru_lgbm",
    force_rebuild: bool = False,
) -> dict:
    cfg = config or get_config()
    tiny_cfg = seq_config or get_tiny_sequence_config()
    output_dirs = ensure_output_dirs(cfg.output_dir)

    if dataset is None or feature_columns is None:
        dataset, feature_columns = prepare_train_matrix(cfg, force_rebuild=force_rebuild)

    manual_features = _select_feature_subset(feature_columns, feature_subset)
    splits = build_cv_splits(dataset)
    seq_feature_names = [f"seq_emb_{idx}" for idx in range(1, tiny_cfg.embedding_dim + 1)] + [
        "seq_emb_pred"
    ]
    combined_feature_names = manual_features + seq_feature_names

    oof_predictions = np.zeros(len(dataset), dtype=np.float32)
    oof_embeddings = pd.DataFrame(
        np.zeros((len(dataset), len(seq_feature_names)), dtype=np.float32),
        index=dataset.index,
        columns=seq_feature_names,
    )
    fold_rows = []
    importance_frames = []

    for fold_idx, (fold_name, train_idx, valid_idx) in enumerate(splits):
        train_seq, valid_seq, seq_model, seq_metrics = build_tiny_sequence_embeddings(
            dataset=dataset,
            train_indices=train_idx,
            valid_indices=valid_idx,
            config=tiny_cfg,
        )
        oof_embeddings.loc[valid_idx, seq_feature_names] = valid_seq[seq_feature_names].values

        X_train = pd.concat([dataset.loc[train_idx, manual_features], train_seq[seq_feature_names]], axis=1)
        X_valid = pd.concat([dataset.loc[valid_idx, manual_features], valid_seq[seq_feature_names]], axis=1)
        y_train = dataset.loc[train_idx, "target"]
        y_valid = dataset.loc[valid_idx, "target"]

        model, valid_preds = train_lgbm_fold(
            X_train=X_train,
            y_train=y_train,
            X_valid=X_valid,
            y_valid=y_valid,
            config=cfg,
            seed_offset=fold_idx,
        )
        oof_predictions[valid_idx] = valid_preds.astype(np.float32)
        fold_ic = compute_ic(y_valid, valid_preds)
        fold_rows.append(
            {
                "experiment": experiment_name,
                "fold": fold_name,
                "valid_day": int(dataset.loc[valid_idx, "day_id"].iloc[0]),
                "train_rows": int(len(train_idx)),
                "valid_rows": int(len(valid_idx)),
                "best_iteration": int(model.best_iteration),
                "ic": fold_ic,
                "seq_valid_ic": float(seq_metrics["valid_ic"]),
                "seq_train_loss": float(seq_metrics["train_loss"]),
                "seq_valid_loss": float(seq_metrics["valid_loss"]),
                "seq_best_epoch": int(seq_model.best_epoch_ or tiny_cfg.epochs),
            }
        )
        importance_frames.append(
            pd.DataFrame(
                {
                    "feature": combined_feature_names,
                    "gain": model.feature_importance(importance_type="gain"),
                    "split": model.feature_importance(importance_type="split"),
                    "fold": fold_name,
                }
            )
        )
        model.save_model(str(output_dirs["models"] / f"{experiment_name}_{fold_name}.txt"))
        seq_model.save(str(output_dirs["models"] / f"{experiment_name}_{fold_name}_seq_model.npz"))

    fold_metrics = pd.DataFrame(fold_rows)
    importance_df = pd.concat(importance_frames, ignore_index=True)
    summary = {
        "experiment": experiment_name,
        "mean_ic": float(fold_metrics["ic"].mean()),
        "std_ic": float(fold_metrics["ic"].std(ddof=0)),
        "oof_ic": compute_ic(dataset["target"], oof_predictions),
        "feature_count": len(combined_feature_names),
        "manual_feature_count": len(manual_features),
        "seq_feature_count": len(seq_feature_names),
        "seq_mean_valid_ic": float(fold_metrics["seq_valid_ic"].mean()),
        "rows": int(len(dataset)),
    }

    all_indices = dataset.index.to_numpy()
    full_stock_sequences, full_sector_sequences, seq_norm_meta = build_tiny_sequence_inputs(
        dataset=dataset,
        config=tiny_cfg,
        train_indices=all_indices,
    )
    full_seq_model = TinySequenceExtractor(tiny_cfg)
    full_seq_metrics = full_seq_model.fit(
        stock_sequences=full_stock_sequences,
        sector_sequences=full_sector_sequences,
        targets=dataset["target"].to_numpy(dtype=np.float32),
        train_indices=all_indices,
        valid_indices=all_indices,
    )
    full_seq_pred, full_embeddings = full_seq_model.predict_with_embeddings(
        full_stock_sequences,
        full_sector_sequences,
    )
    full_seq_frame = pd.DataFrame(full_embeddings, columns=seq_feature_names[:-1])
    full_seq_frame["seq_emb_pred"] = full_seq_pred.astype(np.float32)

    full_rounds = max(50, int(fold_metrics["best_iteration"].mean()))
    full_params = dict(cfg.lgb_params)
    full_params["seed"] = cfg.seed
    full_train = lgb.Dataset(
        pd.concat([dataset[manual_features], full_seq_frame], axis=1),
        label=dataset["target"],
        feature_name=combined_feature_names,
    )
    full_model = lgb.train(
        params=full_params,
        train_set=full_train,
        num_boost_round=full_rounds,
        callbacks=[lgb.log_evaluation(period=0)],
    )
    full_model.save_model(str(output_dirs["models"] / f"{experiment_name}_full_model.txt"))
    full_seq_model.save(str(output_dirs["models"] / f"{experiment_name}_full_seq_model.npz"))

    oof_frame = _build_oof_frame(
        dataset=dataset,
        predictions=oof_predictions,
        extra_columns=oof_embeddings[seq_feature_names],
    )
    oof_path = output_dirs["preds"] / f"oof_predictions_{experiment_name}.csv"
    seq_path = output_dirs["features"] / f"seqemb_oof_{experiment_name}.parquet"
    fold_metrics_path = output_dirs["reports"] / f"fold_metrics_{experiment_name}.csv"
    importance_path = output_dirs["reports"] / f"feature_importance_{experiment_name}.csv"
    summary_path = output_dirs["reports"] / f"training_summary_{experiment_name}.json"
    meta_path = output_dirs["models"] / f"{experiment_name}_model_meta.json"

    oof_frame.to_csv(oof_path, index=False)
    oof_embeddings.to_parquet(seq_path, index=False)
    fold_metrics.to_csv(fold_metrics_path, index=False)
    (
        importance_df.groupby("feature", as_index=False)[["gain", "split"]]
        .mean()
        .sort_values("gain", ascending=False)
        .to_csv(importance_path, index=False)
    )
    save_json(summary_path, summary)
    save_json(
        meta_path,
        {
            "experiment": experiment_name,
            "manual_features": manual_features,
            "seq_features": seq_feature_names,
            "summary": summary,
            "config": cfg.to_dict(),
            "tiny_sequence_config": tiny_cfg.to_dict(),
            "sequence_normalization": {
                "stock_mean": seq_norm_meta["stock_mean"].tolist(),
                "stock_std": seq_norm_meta["stock_std"].tolist(),
                "sector_mean": seq_norm_meta["sector_mean"].tolist(),
                "sector_std": seq_norm_meta["sector_std"].tolist(),
            },
            "full_model_rounds": full_rounds,
            "full_seq_metrics": full_seq_metrics,
        },
    )

    return {
        "dataset": dataset,
        "feature_columns": feature_columns,
        "active_features": combined_feature_names,
        "manual_features": manual_features,
        "seq_features": seq_feature_names,
        "oof_frame": oof_frame,
        "fold_metrics": fold_metrics,
        "importance": importance_df.groupby("feature", as_index=False)[["gain", "split"]]
        .mean()
        .sort_values("gain", ascending=False),
        "summary": summary,
        "paths": {
            "oof": oof_path,
            "seq_oof": seq_path,
            "fold_metrics": fold_metrics_path,
            "importance": importance_path,
            "summary": summary_path,
            "meta": meta_path,
        },
    }


def run_xsy_dual_cv_training(
    config: ModelConfig | None = None,
    dataset: pd.DataFrame | None = None,
    feature_columns: list[str] | None = None,
    feature_subset: Iterable[str] | None = None,
    xsy_config: XSYDualConfig | None = None,
    experiment_name: str = "xsy_dual_lgbm",
    force_rebuild: bool = False,
) -> dict:
    cfg = config or get_config()
    latent_cfg = xsy_config or get_xsy_dual_config()
    output_dirs = ensure_output_dirs(cfg.output_dir)

    if dataset is None or feature_columns is None:
        dataset, feature_columns = prepare_train_matrix(cfg, force_rebuild=force_rebuild)

    manual_features = _select_feature_subset(feature_columns, feature_subset)
    splits = build_cv_splits(dataset)
    latent_feature_names = [f"xsy_latent_{idx}" for idx in range(latent_cfg.fusion_dim)] + [
        "xsy_latent_pred"
    ]
    combined_feature_names = manual_features + latent_feature_names

    oof_predictions = np.zeros(len(dataset), dtype=np.float32)
    oof_latents = pd.DataFrame(
        np.zeros((len(dataset), len(latent_feature_names)), dtype=np.float32),
        index=dataset.index,
        columns=latent_feature_names,
    )
    fold_rows = []
    importance_frames = []

    for fold_idx, (fold_name, train_idx, valid_idx) in enumerate(splits):
        train_latent, valid_latent, latent_model, latent_metrics = build_xsy_dual_embeddings(
            dataset=dataset,
            train_indices=train_idx,
            valid_indices=valid_idx,
            config=latent_cfg,
        )
        oof_latents.loc[valid_idx, latent_feature_names] = valid_latent[latent_feature_names].values

        X_train = pd.concat(
            [
                dataset.loc[train_idx, manual_features],
                train_latent[latent_feature_names],
            ],
            axis=1,
        )
        X_valid = pd.concat(
            [
                dataset.loc[valid_idx, manual_features],
                valid_latent[latent_feature_names],
            ],
            axis=1,
        )
        y_train = dataset.loc[train_idx, "target"]
        y_valid = dataset.loc[valid_idx, "target"]

        model, valid_preds = train_lgbm_fold(
            X_train=X_train,
            y_train=y_train,
            X_valid=X_valid,
            y_valid=y_valid,
            config=cfg,
            seed_offset=fold_idx,
        )
        oof_predictions[valid_idx] = valid_preds.astype(np.float32)
        fold_ic = compute_ic(y_valid, valid_preds)
        fold_rows.append(
            {
                "experiment": experiment_name,
                "fold": fold_name,
                "valid_day": int(dataset.loc[valid_idx, "day_id"].iloc[0]),
                "train_rows": int(len(train_idx)),
                "valid_rows": int(len(valid_idx)),
                "best_iteration": int(model.best_iteration),
                "ic": fold_ic,
                "xsy_valid_ic": float(latent_metrics["valid_ic"]),
                "xsy_train_loss": float(latent_metrics["train_loss"]),
                "xsy_valid_loss": float(latent_metrics["valid_loss"]),
                "xsy_best_epoch": int(latent_model.best_epoch_ or latent_cfg.epochs),
            }
        )
        importance_frames.append(
            pd.DataFrame(
                {
                    "feature": combined_feature_names,
                    "gain": model.feature_importance(importance_type="gain"),
                    "split": model.feature_importance(importance_type="split"),
                    "fold": fold_name,
                }
            )
        )
        model.save_model(str(output_dirs["models"] / f"{experiment_name}_{fold_name}.txt"))
        latent_model.save(str(output_dirs["models"] / f"{experiment_name}_{fold_name}_xsy_model.npz"))

    fold_metrics = pd.DataFrame(fold_rows)
    importance_df = pd.concat(importance_frames, ignore_index=True)
    summary = {
        "experiment": experiment_name,
        "mean_ic": float(fold_metrics["ic"].mean()),
        "std_ic": float(fold_metrics["ic"].std(ddof=0)),
        "oof_ic": compute_ic(dataset["target"], oof_predictions),
        "feature_count": len(combined_feature_names),
        "manual_feature_count": len(manual_features),
        "xsy_latent_feature_count": len(latent_feature_names),
        "xsy_mean_valid_ic": float(fold_metrics["xsy_valid_ic"].mean()),
        "rows": int(len(dataset)),
    }

    all_indices = dataset.index.to_numpy()
    full_stock_sequences, full_sector_sequences, latent_norm_meta = build_xsy_dual_inputs(
        dataset=dataset,
        config=latent_cfg,
        train_indices=all_indices,
    )
    full_latent_model = XSYDualExtractor(latent_cfg)
    full_latent_metrics = full_latent_model.fit(
        stock_sequences=full_stock_sequences,
        sector_sequences=full_sector_sequences,
        targets=dataset["target"].to_numpy(dtype=np.float32),
        train_indices=all_indices,
        valid_indices=all_indices,
    )
    full_latent_pred, full_embeddings = full_latent_model.predict_with_embeddings(
        full_stock_sequences,
        full_sector_sequences,
    )
    full_latent_frame = pd.DataFrame(full_embeddings, columns=latent_feature_names[:-1])
    full_latent_frame["xsy_latent_pred"] = full_latent_pred.astype(np.float32)

    full_rounds = max(50, int(fold_metrics["best_iteration"].mean()))
    full_params = dict(cfg.lgb_params)
    full_params["seed"] = cfg.seed
    full_train = lgb.Dataset(
        pd.concat([dataset[manual_features], full_latent_frame], axis=1),
        label=dataset["target"],
        feature_name=combined_feature_names,
    )
    full_model = lgb.train(
        params=full_params,
        train_set=full_train,
        num_boost_round=full_rounds,
        callbacks=[lgb.log_evaluation(period=0)],
    )
    full_model.save_model(str(output_dirs["models"] / f"{experiment_name}_full_model.txt"))
    full_latent_model.save(str(output_dirs["models"] / f"{experiment_name}_full_xsy_model.npz"))

    oof_frame = _build_oof_frame(
        dataset=dataset,
        predictions=oof_predictions,
        extra_columns=oof_latents[latent_feature_names],
    )
    oof_path = output_dirs["preds"] / f"oof_predictions_{experiment_name}.csv"
    fold_metrics_path = output_dirs["reports"] / f"fold_metrics_{experiment_name}.csv"
    importance_path = output_dirs["reports"] / f"feature_importance_{experiment_name}.csv"
    summary_path = output_dirs["reports"] / f"training_summary_{experiment_name}.json"
    latent_path = output_dirs["features"] / f"latent_oof_{experiment_name}.parquet"
    meta_path = output_dirs["models"] / f"{experiment_name}_model_meta.json"

    oof_frame.to_csv(oof_path, index=False)
    oof_latents.to_parquet(latent_path, index=False)
    fold_metrics.to_csv(fold_metrics_path, index=False)
    (
        importance_df.groupby("feature", as_index=False)[["gain", "split"]]
        .mean()
        .sort_values("gain", ascending=False)
        .to_csv(importance_path, index=False)
    )
    save_json(summary_path, summary)
    save_json(
        meta_path,
        {
            "experiment": experiment_name,
            "manual_features": manual_features,
            "latent_features": latent_feature_names,
            "summary": summary,
            "config": cfg.to_dict(),
            "xsy_dual_config": latent_cfg.to_dict(),
            "xsy_reference_architecture": get_xsy_reference_architecture(),
            "latent_normalization": {
                "stock_mean": latent_norm_meta["stock_mean"].tolist(),
                "stock_std": latent_norm_meta["stock_std"].tolist(),
                "sector_mean": latent_norm_meta["sector_mean"].tolist(),
                "sector_std": latent_norm_meta["sector_std"].tolist(),
            },
            "full_model_rounds": full_rounds,
            "full_latent_metrics": full_latent_metrics,
        },
    )

    return {
        "dataset": dataset,
        "feature_columns": feature_columns,
        "active_features": combined_feature_names,
        "manual_features": manual_features,
        "latent_features": latent_feature_names,
        "oof_frame": oof_frame,
        "fold_metrics": fold_metrics,
        "importance": importance_df.groupby("feature", as_index=False)[["gain", "split"]]
        .mean()
        .sort_values("gain", ascending=False),
        "summary": summary,
        "paths": {
            "oof": oof_path,
            "latent_oof": latent_path,
            "fold_metrics": fold_metrics_path,
            "importance": importance_path,
            "summary": summary_path,
            "meta": meta_path,
        },
    }


if __name__ == "__main__":
    config = get_config()
    result = run_cv_training(config=config, experiment_name="full_v1", force_rebuild=True)
    print(pd.DataFrame([result["summary"]]).to_string(index=False))
