from __future__ import annotations

from pathlib import Path
from textwrap import dedent

import nbformat as nbf


def markdown(text: str):
    return nbf.v4.new_markdown_cell(dedent(text).strip())


def code(text: str):
    return nbf.v4.new_code_cell(dedent(text).strip())


def build_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb["cells"] = [
        markdown(
            """
            # 图灵杯项目实现与结果展示

            这个 notebook 对应 `projectPrompt.txt` 与 `update_prompt.txt` 的联合实现，重点有四件事：

            - 把 `full_v1` 升级为和 5 分钟标签更一致的多尺度手工因子版本
            - 用同一套升级后的手工因子，重跑 `dual_stream_gru_lgbm`
            - 新增一个更轻量的 `tiny_seq_gru_lgbm`，用短窗序列 embedding 做辅助增强
            - 基于同事提供的 `xsy/*.pth` 反推一个更接近其 checkpoint 结构的 `xsy_dual_lgbm`

            notebook 默认优先读取 `outputs/` 中的训练与回测结果；如果想强制重跑，把下面的 `RERUN_TRAINING / RERUN_BACKTEST` 改成 `True`。
            """
        ),
        code(
            '''
            from pathlib import Path
            import json
            import os
            import sys
            import importlib
            import warnings

            ROOT = Path.cwd()
            CACHE_ROOT = ROOT / "outputs" / ".cache"
            MPL_DIR = CACHE_ROOT / "matplotlib"
            MPL_DIR.mkdir(parents=True, exist_ok=True)
            os.environ["MPLCONFIGDIR"] = str(MPL_DIR)
            os.environ.setdefault("XDG_CACHE_HOME", str(CACHE_ROOT))
            os.environ.setdefault("MPLBACKEND", "Agg")

            import numpy as np
            import pandas as pd
            import matplotlib.pyplot as plt
            import seaborn as sns
            from IPython.display import display, Markdown

            if str(ROOT) not in sys.path:
                sys.path.insert(0, str(ROOT))

            import factor_model as factor_model_module
            import backtest as backtest_module

            factor_model_module = importlib.reload(factor_model_module)
            backtest_module = importlib.reload(backtest_module)

            get_config = factor_model_module.get_config
            prepare_train_matrix = factor_model_module.prepare_train_matrix
            run_cv_training = factor_model_module.run_cv_training
            run_dual_stream_cv_training = factor_model_module.run_dual_stream_cv_training
            run_tiny_sequence_cv_training = factor_model_module.run_tiny_sequence_cv_training
            run_xsy_dual_cv_training = factor_model_module.run_xsy_dual_cv_training
            get_xsy_reference_architecture = factor_model_module.get_xsy_reference_architecture
            run_backtest_pipeline = backtest_module.run_backtest_pipeline

            warnings.filterwarnings("ignore")
            pd.set_option("display.max_columns", 200)
            pd.set_option("display.width", 200)
            sns.set_theme(style="whitegrid")
            plt.rcParams["axes.unicode_minus"] = False

            config = get_config()
            TRAIN_DIR = ROOT / config.data_dir
            OUTPUT_DIR = ROOT / config.output_dir
            REPORT_DIR = OUTPUT_DIR / "reports"
            PRED_DIR = OUTPUT_DIR / "preds"

            RERUN_TRAINING = False
            RERUN_BACKTEST = False

            def read_json(path: Path):
                return json.loads(path.read_text(encoding="utf-8"))

            print("Working directory:", ROOT)
            print("Feature version:", config.feature_version)
            print("Data directory:", TRAIN_DIR)
            print("Output directory:", OUTPUT_DIR)
            '''
        ),
        markdown(
            """
            ## 1. 数据结构与建模约束

            这道题的难点没有变：样本只有 `5 天 x 5 只股票`，但标签是 `E` 的未来 5 分钟收益，因此模型必须尽量把“有限样本”和“更长预测周期”对齐。

            先快速确认数据结构和板块联动事实。
            """
        ),
        code(
            '''
            summary_rows = []
            for day_dir in sorted([p for p in TRAIN_DIR.iterdir() if p.is_dir()], key=lambda p: int(p.name)):
                for stock in ["A", "B", "C", "D", "E"]:
                    csv_path = day_dir / f"{stock}.csv"
                    df = pd.read_csv(csv_path, nrows=5)
                    row_count = sum(1 for _ in open(csv_path, "r", encoding="utf-8")) - 1
                    summary_rows.append(
                        {
                            "day_id": int(day_dir.name),
                            "stock": stock,
                            "rows": row_count,
                            "cols": len(df.columns),
                            "has_target": "Return5min" in df.columns,
                        }
                    )

            summary_df = pd.DataFrame(summary_rows)
            overview = (
                summary_df.groupby("stock", as_index=False)
                .agg(days=("day_id", "nunique"), rows_per_file=("rows", "mean"), cols=("cols", "mean"))
            )

            display(summary_df.head(10))
            display(overview)

            display(
                Markdown(
                    f"""
                    **结论**：

                    - 训练集共有 **{summary_df['day_id'].nunique()} 天 x {summary_df['stock'].nunique()} 只股票**
                    - 单文件固定为 **{int(summary_df['rows'].iloc[0]):,} 行 / {int(summary_df['cols'].iloc[0])} 列**
                    - 目标股票 `E` 的总样本量为 **{summary_df.loc[summary_df['stock'] == 'E', 'rows'].sum():,} 行**
                    """
                )
            )
            '''
        ),
        code(
            '''
            e_frames = []
            corr_rows = []
            for day in range(1, 6):
                day_returns = {}
                for stock in ["A", "B", "C", "D", "E"]:
                    df = pd.read_csv(TRAIN_DIR / str(day) / f"{stock}.csv", usecols=["Time", "Return5min"])
                    day_returns[stock] = df["Return5min"]
                    if stock == "E":
                        temp = df.copy()
                        temp["day_id"] = day
                        e_frames.append(temp)

                for peer in ["A", "B", "C", "D"]:
                    corr_rows.append(
                        {
                            "day_id": day,
                            "peer": peer,
                            "corr_with_E": day_returns[peer].corr(day_returns["E"]),
                        }
                    )

            e_all = pd.concat(e_frames, ignore_index=True)
            corr_df = pd.DataFrame(corr_rows)
            corr_pivot = corr_df.pivot(index="day_id", columns="peer", values="corr_with_E")

            fig, axes = plt.subplots(1, 2, figsize=(14, 4))
            sns.boxplot(data=e_all, x="day_id", y="Return5min", ax=axes[0], color="#2b6cb0")
            axes[0].set_title("E Return5min Distribution by Day")
            axes[0].set_xlabel("Day")
            axes[0].set_ylabel("Return5min")

            sns.heatmap(corr_pivot, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=axes[1])
            axes[1].set_title("Peer Label Correlation With E")
            axes[1].set_xlabel("Peer")
            axes[1].set_ylabel("Day")
            plt.tight_layout()

            display(
                Markdown(
                    """
                    **关键观察**：

                    - `E` 的标签分布跨日差异明显，所以验证必须按天切。
                    - `A/B/C/D` 与 `E` 的未来收益存在稳定联动，这也是 sector/beta 分支保留的前提。
                    """
                )
            )
            '''
        ),
        markdown(
            """
            ## 2. 升级后的因子矩阵

            `update_prompt.txt` 的核心是把旧的短窗因子升级成更贴近 5 分钟标签的多尺度手工因子：

            - 窗口从 `[2, 10, 20, 60, 120]` 扩展到 `[2, 10, 20, 60, 120, 240, 360, 600]`
            - 保留原有 alpha/beta/sector/fusion
            - 新增 long-horizon、shape、persistence、regime 因子
            """
        ),
        code(
            '''
            dataset, feature_columns = prepare_train_matrix(config, force_rebuild=False)

            alpha_features = [
                col for col in feature_columns
                if col.startswith("E_") and "sector" not in col and "_x_sector" not in col
            ]
            peer_features = [col for col in feature_columns if col[:2] in {"A_", "B_", "C_", "D_"}]
            sector_features = [col for col in feature_columns if col.startswith("sector_")]
            relative_features = [
                col for col in feature_columns if col.startswith("E_minus_sector") or col.startswith("catchup_signal")
            ]
            fusion_features = [
                col for col in feature_columns if col.startswith("sector_follow_score") or "_x_sector" in col
            ]
            long_horizon_features = [
                col for col in feature_columns
                if any(token in col for token in ["_240", "_360", "_600"])
            ]
            shape_regime_features = [
                col for col in feature_columns
                if (
                    col.startswith("E_ret_")
                    or col.startswith("E_RV_ratio")
                    or col.startswith("E_RV_change")
                    or col.startswith("E_chop_ratio")
                    or col.startswith("sector_chop_ratio")
                    or col.startswith("E_shock_")
                    or col.startswith("E_post_shock_")
                )
            ]
            persistence_features = [
                col for col in feature_columns
                if any(token in col for token in ["persist", "flipcount", "extreme_dwell", "compression", "expansion", "rank_120"])
            ]

            family_counts = pd.DataFrame(
                {
                    "feature_family": [
                        "alpha(E)",
                        "peer(A-D)",
                        "sector",
                        "relative",
                        "fusion",
                        "long_horizon",
                        "shape_regime",
                        "persistence",
                        "total",
                    ],
                    "count": [
                        len(alpha_features),
                        len(peer_features),
                        len(sector_features),
                        len(relative_features),
                        len(fusion_features),
                        len(long_horizon_features),
                        len(shape_regime_features),
                        len(persistence_features),
                        len(feature_columns),
                    ],
                }
            )

            feature_preview = pd.DataFrame(
                {
                    "long_horizon_examples": long_horizon_features[:10],
                    "shape_regime_examples": (shape_regime_features + [""] * 10)[:10],
                    "persistence_examples": (persistence_features + [""] * 10)[:10],
                }
            )

            display(family_counts)
            display(feature_preview)
            display(dataset.head(3))

            display(
                Markdown(
                    f"""
                    当前训练矩阵共有 **{len(dataset):,} 行 x {len(feature_columns)} 个特征**。

                    这版 `full_v1` 的关键变化不是简单堆更多列，而是把状态信息拉长到 **240/360/600 bars**，让手工因子的时间尺度和 5 分钟标签更一致。
                    """
                )
            )
            '''
        ),
        markdown(
            """
            ## 3. 四个实验版本

            这次一共对比四条主线：

            - `full_v1`：升级后的手工因子 + LightGBM
            - `dual_stream_gru_lgbm`：升级后的手工因子 + dual-stream GRU latent + LightGBM
            - `tiny_seq_gru_lgbm`：升级后的手工因子 + tiny sequence embedding + LightGBM
            - `xsy_dual_lgbm`：按同事 checkpoint 反推的 `44-stock / 31-sector / hidden64 / fusion32` 双流 GRU + LightGBM
            """
        ),
        code(
            '''
            xsy_arch = get_xsy_reference_architecture()
            xsy_arch_frame = pd.DataFrame(
                [
                    {
                        "component": "stock_gru",
                        "input_dim": xsy_arch["inferred_large_architecture"]["stock_input_dim"],
                        "hidden_or_output_dim": xsy_arch["inferred_large_architecture"]["hidden_dim"],
                    },
                    {
                        "component": "sector_gru",
                        "input_dim": xsy_arch["inferred_large_architecture"]["sector_input_dim"],
                        "hidden_or_output_dim": xsy_arch["inferred_large_architecture"]["hidden_dim"],
                    },
                    {
                        "component": "gate_fc",
                        "input_dim": xsy_arch["inferred_large_architecture"]["hidden_dim"] * 2,
                        "hidden_or_output_dim": xsy_arch["inferred_large_architecture"]["gate_dim"],
                    },
                    {
                        "component": "fusion_fc",
                        "input_dim": xsy_arch["inferred_large_architecture"]["hidden_dim"],
                        "hidden_or_output_dim": xsy_arch["inferred_large_architecture"]["fusion_dim"],
                    },
                ]
            )
            display(xsy_arch_frame)
            display(
                Markdown(
                    """
                    `xsy_dual_lgbm` 不是凭空新造的结构，而是根据 `xsy/*.pth` 里可识别的层名和张量尺寸反推出来的近似实现。
                    当前最大的不可观测部分只有两项：**原始特征顺序** 和 **原始 sequence length**。
                    """
                )
            )
            '''
        ),
        code(
            '''
            def ensure_experiment(experiment_name: str, runner: str):
                summary_path = REPORT_DIR / f"training_summary_{experiment_name}.json"
                fold_path = REPORT_DIR / f"fold_metrics_{experiment_name}.csv"
                oof_path = PRED_DIR / f"oof_predictions_{experiment_name}.csv"

                if RERUN_TRAINING or not (summary_path.exists() and fold_path.exists() and oof_path.exists()):
                    if runner == "manual":
                        result = run_cv_training(
                            config=config,
                            dataset=dataset,
                            feature_columns=feature_columns,
                            experiment_name=experiment_name,
                            force_rebuild=False,
                        )
                    elif runner == "dual":
                        result = run_dual_stream_cv_training(
                            config=config,
                            dataset=dataset,
                            feature_columns=feature_columns,
                            experiment_name=experiment_name,
                            force_rebuild=False,
                        )
                    elif runner == "tiny":
                        result = run_tiny_sequence_cv_training(
                            config=config,
                            dataset=dataset,
                            feature_columns=feature_columns,
                            experiment_name=experiment_name,
                            force_rebuild=False,
                        )
                    elif runner == "xsy":
                        result = run_xsy_dual_cv_training(
                            config=config,
                            dataset=dataset,
                            feature_columns=feature_columns,
                            experiment_name=experiment_name,
                            force_rebuild=False,
                        )
                    else:
                        raise ValueError(f"Unknown runner: {runner}")
                    return result["summary"], result["fold_metrics"], result["oof_frame"]

                return (
                    read_json(summary_path),
                    pd.read_csv(fold_path),
                    pd.read_csv(oof_path),
                )


            full_summary, full_folds, full_oof = ensure_experiment("full_v1", "manual")
            dual_summary, dual_folds, dual_oof = ensure_experiment("dual_stream_gru_lgbm", "dual")
            tiny_summary, tiny_folds, tiny_oof = ensure_experiment("tiny_seq_gru_lgbm", "tiny")
            xsy_summary, xsy_folds, xsy_oof = ensure_experiment("xsy_dual_lgbm", "xsy")

            comparison = pd.DataFrame([full_summary, dual_summary, tiny_summary, xsy_summary])[
                ["experiment", "feature_count", "mean_ic", "std_ic", "oof_ic"]
            ]
            display(comparison.sort_values("mean_ic", ascending=False).reset_index(drop=True))
            '''
        ),
        code(
            '''
            fig, axes = plt.subplots(1, 2, figsize=(14, 4))

            metric_plot = comparison.melt(
                id_vars="experiment",
                value_vars=["mean_ic", "oof_ic"],
                var_name="metric",
                value_name="value",
            )
            sns.barplot(data=metric_plot, x="metric", y="value", hue="experiment", ax=axes[0])
            axes[0].set_title("Four-Model Comparison")
            axes[0].set_xlabel("")
            axes[0].set_ylabel("IC")

            fold_compare = pd.concat(
                [
                    full_folds.assign(experiment="full_v1"),
                    dual_folds.assign(experiment="dual_stream_gru_lgbm"),
                    tiny_folds.assign(experiment="tiny_seq_gru_lgbm"),
                    xsy_folds.assign(experiment="xsy_dual_lgbm"),
                ],
                ignore_index=True,
            )
            sns.lineplot(
                data=fold_compare,
                x="valid_day",
                y="ic",
                hue="experiment",
                marker="o",
                ax=axes[1],
            )
            axes[1].set_title("Fold IC by Validation Day")
            axes[1].set_xlabel("Validation Day")
            axes[1].set_ylabel("IC")
            plt.tight_layout()

            best_mean = comparison.sort_values("mean_ic", ascending=False).iloc[0]
            best_oof = comparison.sort_values("oof_ic", ascending=False).iloc[0]

            display(
                Markdown(
                    f"""
                    **训练层面的结论**：

                    - 当前 **平均日度 IC 最强** 的版本是 **{best_mean['experiment']}**，对应 **{best_mean['mean_ic']:.3f}**
                    - 当前 **OOF IC 最强** 的版本是 **{best_oof['experiment']}**，对应 **{best_oof['oof_ic']:.3f}**
                    - 如果升级后的 `full_v1` 继续领先，说明这轮 update 的主要收益来自更贴近 5 分钟目标的手工因子扩展
                    - `xsy_dual_lgbm` 的意义在于，它更接近同事 checkpoint 的结构口径，因此可以单独回答“同类双流结构是否值得保留”这个问题
                    - 如果 `dual`、`tiny_seq` 或 `xsy_dual` 只提升 OOF、不提升平均日度 IC，则更像“增加了补充信号，但稳定性不够”
                    """
                )
            )
            '''
        ),
        markdown(
            """
            ## 4. 回测与诊断对比

            下面统一比较这四个版本在回测诊断层面的差异，包括：

            - 总览指标
            - 重要性结构
            - 按时间推进的 IC 曲线
            - 分日、分时段、分 regime 的 IC
            - pseudo-backtest 的收益画像
            """
        ),
        code(
            '''
            def ensure_backtest(experiment_name: str):
                summary_path = REPORT_DIR / f"backtest_summary_{experiment_name}.json"
                curve_path = REPORT_DIR / f"ic_curve_{experiment_name}.csv"
                if RERUN_BACKTEST or not (summary_path.exists() and curve_path.exists()):
                    return run_backtest_pipeline(output_dir=config.output_dir, experiment_name=experiment_name)

                return {
                    "summary": read_json(summary_path),
                    "daily_ic": pd.read_csv(REPORT_DIR / f"daily_ic_{experiment_name}.csv"),
                    "time_bucket_ic": pd.read_csv(REPORT_DIR / f"time_bucket_ic_{experiment_name}.csv"),
                    "ic_curve": pd.read_csv(REPORT_DIR / f"ic_curve_{experiment_name}.csv"),
                    "regime_ic": pd.read_csv(REPORT_DIR / f"regime_ic_{experiment_name}.csv"),
                    "trades": pd.read_csv(REPORT_DIR / f"pseudo_trades_{experiment_name}.csv"),
                    "threshold_sensitivity": pd.read_csv(REPORT_DIR / f"threshold_sensitivity_{experiment_name}.csv"),
                }


            backtests = {
                "full_v1": ensure_backtest("full_v1"),
                "dual_stream_gru_lgbm": ensure_backtest("dual_stream_gru_lgbm"),
                "tiny_seq_gru_lgbm": ensure_backtest("tiny_seq_gru_lgbm"),
                "xsy_dual_lgbm": ensure_backtest("xsy_dual_lgbm"),
            }
            importances = {
                name: pd.read_csv(REPORT_DIR / f"feature_importance_{name}.csv")
                for name in backtests
            }

            summary_rows = []
            for name, result in backtests.items():
                summary_rows.append(
                    {
                        "experiment": name,
                        "full_period_ic": result["summary"]["full_period_ic"],
                        "mean_daily_ic": result["summary"]["mean_daily_ic"],
                        "daily_ic_std": result["summary"]["daily_ic_std"],
                        "ic_ir": result["summary"]["ic_ir"],
                        "trade_count": result["summary"]["pseudo_backtest"]["trade_count"],
                        "hit_ratio": result["summary"]["pseudo_backtest"]["hit_ratio"],
                        "cumulative_pnl": result["summary"]["pseudo_backtest"]["cumulative_pnl"],
                        "max_drawdown": result["summary"]["pseudo_backtest"]["max_drawdown"],
                    }
                )

            summary_frame = pd.DataFrame(summary_rows).sort_values("mean_daily_ic", ascending=False).reset_index(drop=True)
            display(summary_frame)
            '''
        ),
        code(
            '''
            fig, axes = plt.subplots(2, 2, figsize=(18, 12))
            color_map = {
                "full_v1": "#2f855a",
                "dual_stream_gru_lgbm": "#dd6b20",
                "tiny_seq_gru_lgbm": "#2b6cb0",
                "xsy_dual_lgbm": "#c53030",
            }

            for ax, experiment in zip(axes.flatten(), ["full_v1", "dual_stream_gru_lgbm", "tiny_seq_gru_lgbm", "xsy_dual_lgbm"]):
                top_features = importances[experiment].head(12).sort_values("gain", ascending=True)
                sns.barplot(data=top_features, x="gain", y="feature", color=color_map[experiment], ax=ax)
                ax.set_title(f"Top Features: {experiment}")
                ax.set_xlabel("Average Gain")
                ax.set_ylabel("")

            plt.tight_layout()

            dual_latent = importances["dual_stream_gru_lgbm"][
                importances["dual_stream_gru_lgbm"]["feature"].str.contains("latent_gru", na=False)
            ]
            tiny_latent = importances["tiny_seq_gru_lgbm"][
                importances["tiny_seq_gru_lgbm"]["feature"].str.contains("seq_emb", na=False)
            ]
            xsy_latent = importances["xsy_dual_lgbm"][
                importances["xsy_dual_lgbm"]["feature"].str.contains("xsy_latent", na=False)
            ]

            display(Markdown("**dual-stream latent 特征重要性**"))
            display(dual_latent.head(12))
            display(Markdown("**tiny sequence embedding 重要性**"))
            display(tiny_latent.head(12))
            display(Markdown("**xsy latent 特征重要性**"))
            display(xsy_latent.head(12))
            '''
        ),
        code(
            '''
            daily_compare = pd.concat(
                [result["daily_ic"].assign(experiment=name) for name, result in backtests.items()],
                ignore_index=True,
            )
            time_compare = pd.concat(
                [result["time_bucket_ic"].assign(experiment=name) for name, result in backtests.items()],
                ignore_index=True,
            )
            ic_curve_compare = pd.concat(
                [result["ic_curve"].assign(experiment=name) for name, result in backtests.items()],
                ignore_index=True,
            )
            regime_compare = pd.concat(
                [result["regime_ic"].assign(experiment=name) for name, result in backtests.items()],
                ignore_index=True,
            )
            regime_compare["regime_group"] = regime_compare["regime"] + " | " + regime_compare["group"]
            experiment_order = ["full_v1", "dual_stream_gru_lgbm", "tiny_seq_gru_lgbm", "xsy_dual_lgbm"]

            fig, axes = plt.subplots(3, 2, figsize=(18, 15))

            sns.barplot(data=daily_compare, x="day_id", y="ic", hue="experiment", ax=axes[0, 0])
            axes[0, 0].set_title("Daily IC Comparison")
            axes[0, 0].set_xlabel("Day")
            axes[0, 0].set_ylabel("IC")

            sns.barplot(data=time_compare, x="time_bucket", y="ic", hue="experiment", ax=axes[0, 1])
            axes[0, 1].set_title("Time Bucket IC Comparison")
            axes[0, 1].set_xlabel("")
            axes[0, 1].set_ylabel("IC")
            axes[0, 1].tick_params(axis="x", rotation=30)

            sns.lineplot(
                data=ic_curve_compare,
                x="global_block_id",
                y="ic",
                hue="experiment",
                ax=axes[1, 0],
            )
            axes[1, 0].axhline(0.0, color="#718096", linewidth=1, linestyle="--")
            axes[1, 0].set_title("IC Over Time (5-min Blocks)")
            axes[1, 0].set_xlabel("Chronological 5-min Block")
            axes[1, 0].set_ylabel("IC")

            sns.lineplot(
                data=ic_curve_compare,
                x="global_block_id",
                y="cum_ic",
                hue="experiment",
                ax=axes[1, 1],
            )
            axes[1, 1].axhline(0.0, color="#718096", linewidth=1, linestyle="--")
            axes[1, 1].set_title("Cumulative IC Curve")
            axes[1, 1].set_xlabel("Chronological 5-min Block")
            axes[1, 1].set_ylabel("Cumulative IC")

            sns.barplot(data=regime_compare, x="regime_group", y="ic", hue="experiment", ax=axes[2, 0])
            axes[2, 0].set_title("Regime IC Comparison")
            axes[2, 0].set_xlabel("")
            axes[2, 0].set_ylabel("IC")
            axes[2, 0].tick_params(axis="x", rotation=40)

            aligned_trade_events = []
            for experiment in experiment_order:
                trades = backtests[experiment]["trades"].copy()
                if trades.empty:
                    continue
                event_frame = (
                    trades.groupby(["day_id", "Time", "entry_idx"], as_index=False)["realized_return"]
                    .sum()
                    .sort_values(["day_id", "Time", "entry_idx"])
                )
                event_frame["experiment"] = experiment
                aligned_trade_events.append(event_frame)

            if aligned_trade_events:
                all_trade_events = pd.concat(aligned_trade_events, ignore_index=True)
                trade_calendar = (
                    all_trade_events[["day_id", "Time", "entry_idx"]]
                    .drop_duplicates()
                    .sort_values(["day_id", "Time", "entry_idx"])
                    .reset_index(drop=True)
                )
                trade_calendar["timeline_idx"] = np.arange(len(trade_calendar))

                for experiment in experiment_order:
                    trades = backtests[experiment]["trades"].copy()
                    if trades.empty:
                        continue
                    curve = (
                        trades.groupby(["day_id", "Time", "entry_idx"], as_index=False)["realized_return"]
                        .sum()
                        .merge(trade_calendar, on=["day_id", "Time", "entry_idx"], how="right")
                        .sort_values("timeline_idx")
                    )
                    curve["realized_return"] = curve["realized_return"].fillna(0.0)
                    curve["cumulative_pnl_aligned"] = curve["realized_return"].cumsum()
                    axes[2, 1].plot(
                        curve["timeline_idx"].values,
                        curve["cumulative_pnl_aligned"].values,
                        label=experiment,
                        linewidth=2,
                        color=color_map[experiment],
                    )

                day_boundaries = (
                    trade_calendar.groupby("day_id", as_index=False)["timeline_idx"]
                    .max()
                    .sort_values("day_id")
                )
                for boundary in day_boundaries["timeline_idx"].iloc[:-1]:
                    axes[2, 1].axvline(boundary, color="#cbd5e0", linewidth=0.8, linestyle="--")

            axes[2, 1].set_title("Pseudo PnL Comparison (Time-Aligned)")
            axes[2, 1].set_xlabel("Chronological Signal Time")
            axes[2, 1].set_ylabel("Cumulative Return")
            axes[2, 1].legend()

            plt.tight_layout()
            '''
        ),
        code(
            '''
            threshold_compare = pd.concat(
                [result["threshold_sensitivity"].assign(experiment=name) for name, result in backtests.items()],
                ignore_index=True,
            )
            display(threshold_compare)

            mean_rank = summary_frame.sort_values("mean_daily_ic", ascending=False).reset_index(drop=True)
            pnl_rank = summary_frame.sort_values("cumulative_pnl", ascending=False).reset_index(drop=True)
            oof_rank = comparison.sort_values("oof_ic", ascending=False).reset_index(drop=True)

            display(
                Markdown(
                    f"""
                    **最终结论**：

                    1. 升级后的手工因子版本 `full_v1` 是否合理，核心看它有没有在 **mean daily IC / PnL** 这两个维度保持领先；当前最强的平均日度 IC 版本是 **{mean_rank.loc[0, 'experiment']}**，最强的 pseudo PnL 版本是 **{pnl_rank.loc[0, 'experiment']}**。
                    2. 从 representation 角度看，OOF IC 最强的是 **{oof_rank.loc[0, 'experiment']}**，这更能反映“是否引入了额外信息”，但不等于跨日最稳。
                    3. `xsy_dual_lgbm` 的意义是验证“更贴近同事 checkpoint 的双流结构”是否真能带来增益；如果它比我们原先的 `dual_stream_gru_lgbm` 更稳，说明问题主要不在 dual-stream 思路，而在原先实现的结构口径。
                    4. 如果 `dual_stream_gru_lgbm`、`tiny_seq_gru_lgbm` 或 `xsy_dual_lgbm` 只在 OOF IC 上更好、却在 mean daily IC 或 PnL 上落后，那么它们的定位更适合当增强分支，而不是当前默认主模型。
                    5. 如果更新后的 `full_v1` 同时拿下 mean daily IC 和 PnL，说明这轮 update 的主要价值来自 **更长窗口 + regime/persistence 特征**；如果 `xsy_dual_lgbm` 在 OOF 或 PnL 上明显更强，则说明更接近同事版本的双流结构仍然值得保留。
                    """
                )
            )
            '''
        ),
    ]
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.11"},
    }
    return nb


def main() -> None:
    notebook = build_notebook()
    output_path = Path("项目实现与结果展示.ipynb")
    output_path.write_text(nbf.writes(notebook), encoding="utf-8")
    print(output_path)


if __name__ == "__main__":
    main()
