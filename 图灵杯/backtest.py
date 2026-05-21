from __future__ import annotations

import os
from pathlib import Path

_CACHE_ROOT = (Path(__file__).resolve().parent / "outputs" / ".cache").resolve()
_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
_MPL_CONFIG_DIR = _CACHE_ROOT / "matplotlib"
_MPL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(_MPL_CONFIG_DIR)
os.environ.setdefault("XDG_CACHE_HOME", str(_CACHE_ROOT))
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from utils import compute_ic, ensure_output_dirs, load_json, save_json


TIME_BUCKET_ORDER = [
    "09:30-10:00",
    "10:00-10:30",
    "10:30-11:00",
    "11:00-11:30",
    "13:00-13:30",
    "13:30-14:00",
    "14:00-14:30",
    "14:30-15:00",
]


def load_predictions_and_truth(
    output_dir: str | Path = "outputs",
    experiment_name: str = "full_v1",
) -> pd.DataFrame:
    output_root = Path(output_dir)
    path = output_root / "preds" / f"oof_predictions_{experiment_name}.csv"
    frame = pd.read_csv(path)
    return frame.sort_values(["day_id", "Time"]).reset_index(drop=True)


def compute_daily_ic(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for day_id, day_frame in predictions.groupby("day_id", sort=True):
        rows.append(
            {
                "day_id": int(day_id),
                "samples": int(len(day_frame)),
                "ic": compute_ic(day_frame["target"], day_frame["prediction"]),
            }
        )
    return pd.DataFrame(rows)


def compute_time_bucket_ic(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for bucket, bucket_frame in predictions.groupby("time_bucket", sort=False):
        if bucket == "nan":
            continue
        rows.append(
            {
                "time_bucket": bucket,
                "samples": int(len(bucket_frame)),
                "ic": compute_ic(bucket_frame["target"], bucket_frame["prediction"]),
            }
        )
    frame = pd.DataFrame(rows)
    frame["time_bucket"] = pd.Categorical(
        frame["time_bucket"], categories=TIME_BUCKET_ORDER, ordered=True
    )
    return frame.sort_values("time_bucket").reset_index(drop=True)


def compute_ic_time_curve(
    predictions: pd.DataFrame,
    block_size: int = 600,
) -> pd.DataFrame:
    frame = predictions.sort_values(["day_id", "Time"]).reset_index(drop=True).copy()
    rows = []

    for day_id, day_frame in frame.groupby("day_id", sort=True):
        day_frame = day_frame.reset_index(drop=True)
        num_blocks = int(np.ceil(len(day_frame) / block_size))
        for block_idx in range(num_blocks):
            start = block_idx * block_size
            end = min((block_idx + 1) * block_size, len(day_frame))
            block = day_frame.iloc[start:end]
            if len(block) < max(50, block_size // 5):
                continue
            rows.append(
                {
                    "day_id": int(day_id),
                    "block_id": int(block_idx),
                    "global_block_id": 0,
                    "start_idx": int(start),
                    "end_idx": int(end - 1),
                    "start_time": int(block["Time"].iloc[0]),
                    "end_time": int(block["Time"].iloc[-1]),
                    "samples": int(len(block)),
                    "ic": compute_ic(block["target"], block["prediction"]),
                }
            )

    curve = pd.DataFrame(rows)
    if curve.empty:
        return curve

    curve["global_block_id"] = np.arange(len(curve), dtype=int)
    curve["cum_ic"] = curve["ic"].cumsum()
    curve["expanding_mean_ic"] = curve["ic"].expanding().mean()
    return curve


def run_signal_diagnostics(predictions: pd.DataFrame) -> pd.DataFrame:
    frame = predictions.copy()
    frame["spread_regime"] = np.where(
        frame["E_RelativeSpread1"] >= frame["E_RelativeSpread1"].median(),
        "high_spread",
        "low_spread",
    )
    frame["vol_regime"] = np.where(
        frame["E_RV_20"] >= frame["E_RV_20"].median(),
        "high_vol",
        "low_vol",
    )
    frame["consensus_regime"] = np.where(
        frame["sector_consensus_strength_20"].abs()
        >= frame["sector_consensus_strength_20"].abs().median(),
        "strong_consensus",
        "weak_consensus",
    )
    frame["liquidity_regime"] = np.where(
        frame["E_LiquidityL1"] <= frame["E_LiquidityL1"].median(),
        "low_liquidity",
        "high_liquidity",
    )

    rows = []
    for regime_name in [
        "spread_regime",
        "vol_regime",
        "consensus_regime",
        "liquidity_regime",
    ]:
        for regime_value, regime_frame in frame.groupby(regime_name, sort=False):
            rows.append(
                {
                    "regime": regime_name,
                    "group": regime_value,
                    "samples": int(len(regime_frame)),
                    "ic": compute_ic(regime_frame["target"], regime_frame["prediction"]),
                }
            )
    return pd.DataFrame(rows)


def run_pseudo_backtest(
    predictions: pd.DataFrame,
    horizon_steps: int = 600,
    upper_quantile: float = 0.9,
    lower_quantile: float = 0.1,
) -> tuple[pd.DataFrame, dict]:
    trades = []
    for day_id, day_frame in predictions.groupby("day_id", sort=True):
        day_frame = day_frame.sort_values("Time").reset_index(drop=True)
        upper = day_frame["prediction"].quantile(upper_quantile)
        lower = day_frame["prediction"].quantile(lower_quantile)
        row_idx = 0
        while row_idx < len(day_frame):
            prediction = day_frame.loc[row_idx, "prediction"]
            direction = 0
            if prediction >= upper:
                direction = 1
            elif prediction <= lower:
                direction = -1

            if direction == 0:
                row_idx += 1
                continue

            realized = direction * day_frame.loc[row_idx, "target"]
            trades.append(
                {
                    "day_id": int(day_id),
                    "entry_idx": int(row_idx),
                    "Time": int(day_frame.loc[row_idx, "Time"]),
                    "prediction": float(prediction),
                    "signal": "long" if direction == 1 else "short",
                    "target": float(day_frame.loc[row_idx, "target"]),
                    "realized_return": float(realized),
                }
            )
            row_idx += horizon_steps

    trade_frame = pd.DataFrame(trades)
    if trade_frame.empty:
        summary = {
            "trade_count": 0,
            "avg_long_return": 0.0,
            "avg_short_return": 0.0,
            "hit_ratio": 0.0,
            "cumulative_pnl": 0.0,
            "max_drawdown": 0.0,
            "upper_quantile": upper_quantile,
            "lower_quantile": lower_quantile,
        }
        return trade_frame, summary

    trade_frame["cumulative_pnl"] = trade_frame["realized_return"].cumsum()
    running_max = trade_frame["cumulative_pnl"].cummax()
    drawdown = trade_frame["cumulative_pnl"] - running_max
    summary = {
        "trade_count": int(len(trade_frame)),
        "avg_long_return": float(
            trade_frame.loc[trade_frame["signal"] == "long", "realized_return"].mean()
        ),
        "avg_short_return": float(
            trade_frame.loc[trade_frame["signal"] == "short", "realized_return"].mean()
        ),
        "hit_ratio": float((trade_frame["realized_return"] > 0).mean()),
        "cumulative_pnl": float(trade_frame["realized_return"].sum()),
        "max_drawdown": float(drawdown.min()),
        "upper_quantile": upper_quantile,
        "lower_quantile": lower_quantile,
    }
    return trade_frame, summary


def _compute_threshold_sensitivity(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for upper, lower in [(0.8, 0.2), (0.85, 0.15), (0.9, 0.1)]:
        _, summary = run_pseudo_backtest(
            predictions,
            upper_quantile=upper,
            lower_quantile=lower,
        )
        rows.append(summary)
    return pd.DataFrame(rows)


def _save_plots(
    daily_ic: pd.DataFrame,
    time_bucket_ic: pd.DataFrame,
    ic_curve: pd.DataFrame,
    regime_ic: pd.DataFrame,
    trades: pd.DataFrame,
    output_dir: Path,
    experiment_name: str,
) -> Path:
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(3, 2, figsize=(18, 14))

    sns.barplot(data=daily_ic, x="day_id", y="ic", ax=axes[0, 0], color="#2b6cb0")
    axes[0, 0].set_title("Daily IC")
    axes[0, 0].set_xlabel("Day")
    axes[0, 0].set_ylabel("IC")

    sns.barplot(
        data=time_bucket_ic,
        x="time_bucket",
        y="ic",
        ax=axes[0, 1],
        color="#dd6b20",
    )
    axes[0, 1].set_title("Time Bucket IC")
    axes[0, 1].tick_params(axis="x", rotation=30)
    axes[0, 1].set_xlabel("")
    axes[0, 1].set_ylabel("IC")

    if ic_curve.empty:
        axes[1, 0].text(0.5, 0.5, "No IC time curve", ha="center", va="center")
        axes[1, 0].set_axis_off()
        axes[1, 1].text(0.5, 0.5, "No cumulative IC curve", ha="center", va="center")
        axes[1, 1].set_axis_off()
    else:
        axes[1, 0].plot(
            ic_curve["global_block_id"].values,
            ic_curve["ic"].values,
            color="#805ad5",
            linewidth=1.8,
            label="5-min block IC",
        )
        axes[1, 0].axhline(0.0, color="#718096", linewidth=1, linestyle="--")
        axes[1, 0].set_title("IC Over Time")
        axes[1, 0].set_xlabel("Chronological 5-min Block")
        axes[1, 0].set_ylabel("IC")
        axes[1, 0].legend()

        axes[1, 1].plot(
            ic_curve["global_block_id"].values,
            ic_curve["cum_ic"].values,
            color="#6b46c1",
            linewidth=2.0,
            label="Cumulative IC",
        )
        axes[1, 1].plot(
            ic_curve["global_block_id"].values,
            ic_curve["expanding_mean_ic"].values,
            color="#b794f4",
            linewidth=1.5,
            linestyle="--",
            label="Expanding Mean IC",
        )
        axes[1, 1].axhline(0.0, color="#718096", linewidth=1, linestyle="--")
        axes[1, 1].set_title("Cumulative IC Curve")
        axes[1, 1].set_xlabel("Chronological 5-min Block")
        axes[1, 1].set_ylabel("IC")
        axes[1, 1].legend()

    sns.barplot(data=regime_ic, x="group", y="ic", hue="regime", ax=axes[2, 0])
    axes[2, 0].set_title("Regime Diagnostics")
    axes[2, 0].tick_params(axis="x", rotation=20)
    axes[2, 0].set_xlabel("")
    axes[2, 0].set_ylabel("IC")

    if trades.empty:
        axes[2, 1].text(0.5, 0.5, "No pseudo trades", ha="center", va="center")
        axes[2, 1].set_axis_off()
    else:
        axes[2, 1].plot(trades["cumulative_pnl"].values, color="#1a202c", linewidth=2)
        axes[2, 1].set_title("Pseudo PnL")
        axes[2, 1].set_xlabel("Trade Number")
        axes[2, 1].set_ylabel("Cumulative Return")

    plt.tight_layout()
    plot_path = output_dir / "plots" / f"diagnostics_{experiment_name}.png"
    fig.savefig(plot_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return plot_path


def save_report(
    daily_ic: pd.DataFrame,
    time_bucket_ic: pd.DataFrame,
    ic_curve: pd.DataFrame,
    regime_ic: pd.DataFrame,
    trades: pd.DataFrame,
    threshold_sensitivity: pd.DataFrame,
    summary: dict,
    output_dir: str | Path = "outputs",
    experiment_name: str = "full_v1",
) -> dict[str, Path]:
    output_dirs = ensure_output_dirs(output_dir)
    paths = {
        "daily_ic": output_dirs["reports"] / f"daily_ic_{experiment_name}.csv",
        "time_bucket_ic": output_dirs["reports"] / f"time_bucket_ic_{experiment_name}.csv",
        "ic_curve": output_dirs["reports"] / f"ic_curve_{experiment_name}.csv",
        "regime_ic": output_dirs["reports"] / f"regime_ic_{experiment_name}.csv",
        "trades": output_dirs["reports"] / f"pseudo_trades_{experiment_name}.csv",
        "threshold": output_dirs["reports"] / f"threshold_sensitivity_{experiment_name}.csv",
        "summary": output_dirs["reports"] / f"backtest_summary_{experiment_name}.json",
    }
    daily_ic.to_csv(paths["daily_ic"], index=False)
    time_bucket_ic.to_csv(paths["time_bucket_ic"], index=False)
    ic_curve.to_csv(paths["ic_curve"], index=False)
    regime_ic.to_csv(paths["regime_ic"], index=False)
    trades.to_csv(paths["trades"], index=False)
    threshold_sensitivity.to_csv(paths["threshold"], index=False)
    save_json(paths["summary"], summary)
    plot_path = _save_plots(
        daily_ic=daily_ic,
        time_bucket_ic=time_bucket_ic,
        ic_curve=ic_curve,
        regime_ic=regime_ic,
        trades=trades,
        output_dir=Path(output_dir),
        experiment_name=experiment_name,
    )
    paths["plot"] = plot_path
    return paths


def run_backtest_pipeline(
    output_dir: str | Path = "outputs",
    experiment_name: str = "full_v1",
) -> dict:
    predictions = load_predictions_and_truth(output_dir=output_dir, experiment_name=experiment_name)
    daily_ic = compute_daily_ic(predictions)
    time_bucket_ic = compute_time_bucket_ic(predictions)
    ic_curve = compute_ic_time_curve(predictions)
    regime_ic = run_signal_diagnostics(predictions)
    trades, pseudo_summary = run_pseudo_backtest(predictions)
    threshold_sensitivity = _compute_threshold_sensitivity(predictions)

    daily_mean = float(daily_ic["ic"].mean())
    daily_std = float(daily_ic["ic"].std(ddof=0))
    summary = {
        "experiment": experiment_name,
        "full_period_ic": compute_ic(predictions["target"], predictions["prediction"]),
        "mean_daily_ic": daily_mean,
        "daily_ic_std": daily_std,
        "ic_ir": float(daily_mean / daily_std) if daily_std > 0 else 0.0,
        "pseudo_backtest": pseudo_summary,
    }
    paths = save_report(
        daily_ic=daily_ic,
        time_bucket_ic=time_bucket_ic,
        ic_curve=ic_curve,
        regime_ic=regime_ic,
        trades=trades,
        threshold_sensitivity=threshold_sensitivity,
        summary=summary,
        output_dir=output_dir,
        experiment_name=experiment_name,
    )
    return {
        "predictions": predictions,
        "daily_ic": daily_ic,
        "time_bucket_ic": time_bucket_ic,
        "ic_curve": ic_curve,
        "regime_ic": regime_ic,
        "trades": trades,
        "threshold_sensitivity": threshold_sensitivity,
        "summary": summary,
        "paths": paths,
    }


if __name__ == "__main__":
    result = run_backtest_pipeline()
    print(pd.DataFrame([result["summary"]]).to_string(index=False))
