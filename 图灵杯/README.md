# 图灵杯因子建模项目

本项目基于 `projectPrompt.txt` 与 `update_prompt.txt` 的要求实现了四条主线：

- `full_v1`：升级后的纯手工因子版本，在原始 alpha/beta/sector/fusion 基础上加入更长窗口的时序特征、shape/persistence/regime 因子，并用 LightGBM 做按日留一验证。
- `dual_stream_gru_lgbm`：在升级版 `full_v1` 基础上增加双流 GRU latent extractor，把 `E` 的 stock stream 和 `A-D` 聚合后的 sector stream 分开编码，再用 gated fusion 得到 `h_fuse`，最后与手工特征拼接后送入 LightGBM。
- `tiny_seq_gru_lgbm`：新增轻量 sequence encoder，使用短窗 `E` 流与 sector summary 流生成 `seq_emb_*`，再与升级后的手工因子拼接后送入 LightGBM。
- `xsy_dual_lgbm`：根据 `xsy/*.pth` 反推出更接近同事 checkpoint 的双流结构，使用 `44` 个 `E` 序列特征和 `31` 个 sector 序列特征，经 `GRU -> gated fusion -> LightGBM` 建模。
- `dual_stream_gru.py`：双流 GRU 编码器、门控融合、latent embeddings 生成。
- `tiny_seq_model.py`：轻量双流 sequence encoder，生成辅助 embedding 特征。
- `xsy_dual_model.py`：`xsy` 风格双流 GRU 编码器与 latent embedding 生成。
- `factor_model.py`：手工特征工程、LightGBM 训练，以及双流 GRU / tiny sequence + LightGBM 的实验入口。
- `backtest.py`：读取 OOF 预测结果，计算日度 IC、时间分桶 IC、分 regime 诊断和简化 pseudo-backtest。
- `main.py`：串联训练与回测，可切换实验版本。
- `项目实现与结果展示.ipynb`：分步调用模块并做可视化展示。

## 运行环境

- Python 3.11
- 建议环境：`conda activate DeepLearning`
- 主要依赖：`pandas`、`numpy`、`lightgbm`、`scikit-learn`、`matplotlib`、`seaborn`、`nbformat`、`jupyter`

## 运行方式

在当前 `图灵杯` 目录下执行：

运行纯手工因子版本：

```bash
conda run --no-capture-output -n DeepLearning python main.py --experiment full_v1 --force-rebuild
```

运行双流 GRU + LightGBM 版本：

```bash
conda run --no-capture-output -n DeepLearning python main.py --experiment dual_stream_gru_lgbm
```

运行轻量 sequence encoder + LightGBM 版本：

```bash
conda run --no-capture-output -n DeepLearning python main.py --experiment tiny_seq_gru_lgbm
```

运行 `xsy` 风格双流 GRU + LightGBM 版本：

```bash
conda run --no-capture-output -n DeepLearning python main.py --experiment xsy_dual_lgbm
```

训练与回测完成后，结果会保存到 `outputs/`：

- `outputs/features/`：训练特征矩阵与元信息
- `outputs/models/`：各折模型、全量模型、模型元数据
- `outputs/preds/`：OOF 预测
- `outputs/reports/`：IC、特征重要性、回测诊断
- `outputs/plots/`：诊断图
