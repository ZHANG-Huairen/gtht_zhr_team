from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from dual_stream_gru import (
    _build_group_indices,
    _build_sequence_tensor,
    _init_matrix,
    _init_vector,
    _sigmoid,
)
from utils import EPS, compute_ic


def get_xsy_reference_architecture() -> dict:
    return {
        "reference_dir": "xsy",
        "reference_checkpoints": [
            "xsy/gru_encoder.pth",
            "xsy/gru_encoder_fold1.pth",
            "xsy/gru_encoder_default.pth",
        ],
        "inferred_large_architecture": {
            "stock_input_dim": 44,
            "sector_input_dim": 31,
            "hidden_dim": 64,
            "gate_dim": 64,
            "fusion_dim": 32,
            "head": "dropout -> linear(32, 1)",
        },
        "notes": [
            "The checkpoints do not expose feature names or sequence length.",
            "The xsy_dual implementation matches the inferable layer widths and routing.",
            "Input column mapping is reconstructed from the current project feature space.",
        ],
    }


def get_xsy_stock_input_cols() -> tuple[str, ...]:
    return (
        "E_Spread1",
        "E_RelativeSpread1",
        "E_OBI_l1",
        "E_OBI_l5",
        "E_MicroMinusMid",
        "E_LastMinusMid",
        "E_BookSlope",
        "E_LiquidityL1",
        "E_LiquidityL5",
        "E_OrderNumImb",
        "E_OrderVolImb",
        "E_OrderPressure",
        "E_TotalOrderVolume",
        "E_TradeNumImb",
        "E_TradeVolImb",
        "E_TradeAmtImb",
        "E_TotalTradeVolume",
        "E_RetLast_2",
        "E_RetLast_10",
        "E_RetLast_20",
        "E_RetLast_60",
        "E_RetLast_120",
        "E_RetLast_240",
        "E_RetLast_360",
        "E_RetLast_600",
        "E_RV_10",
        "E_RV_20",
        "E_RV_60",
        "E_RV_120",
        "E_RV_240",
        "E_RV_360",
        "E_RV_600",
        "E_Spread1_mean_120",
        "E_Spread1_z_120",
        "E_Spread1_mean_600",
        "E_Spread1_z_600",
        "E_OBI_l1_mean_120",
        "E_OBI_l1_z_120",
        "E_OBI_l1_mean_600",
        "E_OBI_l1_z_600",
        "E_TradeVolImb_mean_120",
        "E_TradeVolImb_z_120",
        "E_TradeVolImb_mean_600",
        "E_TradeVolImb_z_600",
    )


def get_xsy_sector_input_cols() -> tuple[str, ...]:
    return (
        "sector_mean_ret_2",
        "sector_mean_ret_10",
        "sector_mean_ret_20",
        "sector_mean_ret_60",
        "sector_mean_ret_120",
        "sector_mean_ret_240",
        "sector_mean_ret_360",
        "sector_mean_ret_600",
        "sector_std_ret_10",
        "sector_std_ret_20",
        "sector_std_ret_60",
        "sector_std_ret_120",
        "sector_std_ret_240",
        "sector_std_ret_600",
        "sector_pos_ret_ratio_10",
        "sector_pos_ret_ratio_20",
        "sector_pos_ret_ratio_60",
        "sector_pos_ret_ratio_120",
        "sector_pos_ret_ratio_240",
        "sector_pos_ret_ratio_600",
        "sector_mean_obi_l1",
        "sector_mean_trade_vol_imb",
        "sector_mean_order_vol_imb",
        "sector_mean_rel_spread",
        "sector_buy_pressure_ratio",
        "sector_chop_ratio_120",
        "sector_consensus_strength_10",
        "sector_consensus_strength_20",
        "sector_consensus_strength_60",
        "sector_consensus_strength_120",
        "sector_consensus_strength_240",
    )


@dataclass
class XSYDualConfig:
    stock_input_cols: tuple[str, ...] = get_xsy_stock_input_cols()
    sector_input_cols: tuple[str, ...] = get_xsy_sector_input_cols()
    sequence_length: int = 10
    hidden_dim: int = 64
    fusion_dim: int = 32
    gru_dropout: float = 0.10
    fusion_dropout: float = 0.10
    regressor_dropout: float = 0.10
    epochs: int = 3
    batch_size: int = 256
    learning_rate: float = 0.004
    weight_decay: float = 1e-4
    grad_clip: float = 5.0
    train_sample_stride: int = 16
    predict_batch_size: int = 512
    seed: int = 42

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["reference_architecture"] = get_xsy_reference_architecture()
        return payload


def get_xsy_dual_config() -> XSYDualConfig:
    return XSYDualConfig()


def _relu(values: np.ndarray) -> np.ndarray:
    return np.maximum(values, 0.0).astype(np.float32)


def _dropout_forward(
    values: np.ndarray,
    probability: float,
    rng: np.random.Generator,
    training: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    if not training or probability <= 0.0:
        return values, None
    keep_prob = 1.0 - probability
    mask = (rng.random(values.shape, dtype=np.float32) < keep_prob).astype(np.float32)
    mask /= keep_prob
    return values * mask, mask


class XSYDualExtractor:
    def __init__(self, config: XSYDualConfig):
        self.config = config
        self.rng = np.random.default_rng(config.seed)
        self.params: dict[str, np.ndarray] = {}
        self._init_params()
        self.best_epoch_: int | None = None
        self.best_valid_ic_: float | None = None

    def _init_params(self) -> None:
        stock_dim = len(self.config.stock_input_cols)
        sector_dim = len(self.config.sector_input_cols)
        hidden_dim = self.config.hidden_dim
        fusion_dim = self.config.fusion_dim
        self.params = {
            **self._init_gru_params("stock", stock_dim, hidden_dim),
            **self._init_gru_params("sector", sector_dim, hidden_dim),
            "gate_w": _init_matrix(self.rng, hidden_dim * 2, hidden_dim),
            "gate_b": _init_vector(hidden_dim),
            "fusion_w": _init_matrix(self.rng, hidden_dim, fusion_dim),
            "fusion_b": _init_vector(fusion_dim),
            "head_w": _init_matrix(self.rng, fusion_dim, 1).reshape(-1),
            "head_b": np.zeros(1, dtype=np.float32),
        }

    def _init_gru_params(self, prefix: str, input_dim: int, hidden_dim: int) -> dict[str, np.ndarray]:
        return {
            f"{prefix}_W_z": _init_matrix(self.rng, input_dim, hidden_dim),
            f"{prefix}_U_z": _init_matrix(self.rng, hidden_dim, hidden_dim),
            f"{prefix}_b_z": _init_vector(hidden_dim),
            f"{prefix}_W_r": _init_matrix(self.rng, input_dim, hidden_dim),
            f"{prefix}_U_r": _init_matrix(self.rng, hidden_dim, hidden_dim),
            f"{prefix}_b_r": _init_vector(hidden_dim),
            f"{prefix}_W_n": _init_matrix(self.rng, input_dim, hidden_dim),
            f"{prefix}_U_n": _init_matrix(self.rng, hidden_dim, hidden_dim),
            f"{prefix}_b_n": _init_vector(hidden_dim),
        }

    def _forward_gru(
        self,
        inputs: np.ndarray,
        prefix: str,
    ) -> tuple[np.ndarray, list[dict[str, np.ndarray]]]:
        batch_size, sequence_length, _ = inputs.shape
        hidden = np.zeros((batch_size, self.config.hidden_dim), dtype=np.float32)
        caches: list[dict[str, np.ndarray]] = []

        for step in range(sequence_length):
            x_t = inputs[:, step, :]
            h_prev = hidden
            z_gate = _sigmoid(x_t @ self.params[f"{prefix}_W_z"] + h_prev @ self.params[f"{prefix}_U_z"] + self.params[f"{prefix}_b_z"])
            r_gate = _sigmoid(x_t @ self.params[f"{prefix}_W_r"] + h_prev @ self.params[f"{prefix}_U_r"] + self.params[f"{prefix}_b_r"])
            reset_hidden = r_gate * h_prev
            n_gate = np.tanh(
                x_t @ self.params[f"{prefix}_W_n"] + reset_hidden @ self.params[f"{prefix}_U_n"] + self.params[f"{prefix}_b_n"]
            )
            hidden = (1.0 - z_gate) * n_gate + z_gate * h_prev
            caches.append(
                {
                    "x_t": x_t,
                    "h_prev": h_prev,
                    "z_gate": z_gate,
                    "r_gate": r_gate,
                    "n_gate": n_gate,
                    "reset_hidden": reset_hidden,
                }
            )
        return hidden, caches

    def _backward_gru(
        self,
        grad_hidden: np.ndarray,
        caches: list[dict[str, np.ndarray]],
        prefix: str,
    ) -> dict[str, np.ndarray]:
        grads = {
            f"{prefix}_W_z": np.zeros_like(self.params[f"{prefix}_W_z"]),
            f"{prefix}_U_z": np.zeros_like(self.params[f"{prefix}_U_z"]),
            f"{prefix}_b_z": np.zeros_like(self.params[f"{prefix}_b_z"]),
            f"{prefix}_W_r": np.zeros_like(self.params[f"{prefix}_W_r"]),
            f"{prefix}_U_r": np.zeros_like(self.params[f"{prefix}_U_r"]),
            f"{prefix}_b_r": np.zeros_like(self.params[f"{prefix}_b_r"]),
            f"{prefix}_W_n": np.zeros_like(self.params[f"{prefix}_W_n"]),
            f"{prefix}_U_n": np.zeros_like(self.params[f"{prefix}_U_n"]),
            f"{prefix}_b_n": np.zeros_like(self.params[f"{prefix}_b_n"]),
        }
        grad_next = grad_hidden.astype(np.float32, copy=True)

        for cache in reversed(caches):
            x_t = cache["x_t"]
            h_prev = cache["h_prev"]
            z_gate = cache["z_gate"]
            r_gate = cache["r_gate"]
            n_gate = cache["n_gate"]
            reset_hidden = cache["reset_hidden"]

            grad_z = grad_next * (h_prev - n_gate)
            grad_n = grad_next * (1.0 - z_gate)
            grad_prev = grad_next * z_gate

            grad_n_linear = grad_n * (1.0 - n_gate**2)
            grads[f"{prefix}_W_n"] += x_t.T @ grad_n_linear
            grads[f"{prefix}_U_n"] += reset_hidden.T @ grad_n_linear
            grads[f"{prefix}_b_n"] += grad_n_linear.sum(axis=0)

            grad_reset_hidden = grad_n_linear @ self.params[f"{prefix}_U_n"].T
            grad_r = grad_reset_hidden * h_prev
            grad_prev += grad_reset_hidden * r_gate

            grad_r_linear = grad_r * r_gate * (1.0 - r_gate)
            grads[f"{prefix}_W_r"] += x_t.T @ grad_r_linear
            grads[f"{prefix}_U_r"] += h_prev.T @ grad_r_linear
            grads[f"{prefix}_b_r"] += grad_r_linear.sum(axis=0)
            grad_prev += grad_r_linear @ self.params[f"{prefix}_U_r"].T

            grad_z_linear = grad_z * z_gate * (1.0 - z_gate)
            grads[f"{prefix}_W_z"] += x_t.T @ grad_z_linear
            grads[f"{prefix}_U_z"] += h_prev.T @ grad_z_linear
            grads[f"{prefix}_b_z"] += grad_z_linear.sum(axis=0)
            grad_prev += grad_z_linear @ self.params[f"{prefix}_U_z"].T

            grad_next = grad_prev
        return grads

    def _forward_batch(
        self,
        stock_inputs: np.ndarray,
        sector_inputs: np.ndarray,
        training: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        stock_hidden_raw, stock_cache = self._forward_gru(stock_inputs, "stock")
        sector_hidden_raw, sector_cache = self._forward_gru(sector_inputs, "sector")

        stock_hidden, stock_dropout_mask = _dropout_forward(
            stock_hidden_raw,
            self.config.gru_dropout,
            self.rng,
            training,
        )
        sector_hidden, sector_dropout_mask = _dropout_forward(
            sector_hidden_raw,
            self.config.gru_dropout,
            self.rng,
            training,
        )

        gate_input = np.concatenate([stock_hidden, sector_hidden], axis=1)
        gate_linear = gate_input @ self.params["gate_w"] + self.params["gate_b"]
        gate = _sigmoid(gate_linear)
        fused_hidden = gate * stock_hidden + (1.0 - gate) * sector_hidden

        fusion_linear = fused_hidden @ self.params["fusion_w"] + self.params["fusion_b"]
        fusion_hidden = _relu(fusion_linear)
        fusion_hidden, fusion_dropout_mask = _dropout_forward(
            fusion_hidden,
            self.config.fusion_dropout,
            self.rng,
            training,
        )
        regressor_hidden, regressor_dropout_mask = _dropout_forward(
            fusion_hidden,
            self.config.regressor_dropout,
            self.rng,
            training,
        )
        predictions = regressor_hidden @ self.params["head_w"] + self.params["head_b"][0]

        cache = {
            "stock_cache": stock_cache,
            "sector_cache": sector_cache,
            "stock_hidden": stock_hidden,
            "sector_hidden": sector_hidden,
            "stock_dropout_mask": stock_dropout_mask,
            "sector_dropout_mask": sector_dropout_mask,
            "gate_input": gate_input,
            "gate": gate,
            "fused_hidden": fused_hidden,
            "fusion_linear": fusion_linear,
            "fusion_hidden": fusion_hidden,
            "fusion_dropout_mask": fusion_dropout_mask,
            "regressor_hidden": regressor_hidden,
            "regressor_dropout_mask": regressor_dropout_mask,
        }
        return predictions.astype(np.float32), fusion_hidden.astype(np.float32), cache

    def _compute_loss_and_grad(self, predictions: np.ndarray, targets: np.ndarray) -> tuple[float, np.ndarray]:
        errors = predictions - targets
        loss = float(np.mean(errors**2))
        grad_pred = (2.0 / max(len(targets), 1)) * errors
        return loss, grad_pred.astype(np.float32)

    def _backward_batch(self, cache: dict, grad_pred: np.ndarray) -> dict[str, np.ndarray]:
        grads = {name: np.zeros_like(value) for name, value in self.params.items()}
        regressor_hidden = cache["regressor_hidden"]
        fusion_hidden = cache["fusion_hidden"]
        fusion_linear = cache["fusion_linear"]
        fused_hidden = cache["fused_hidden"]
        stock_hidden = cache["stock_hidden"]
        sector_hidden = cache["sector_hidden"]
        gate = cache["gate"]
        gate_input = cache["gate_input"]

        grads["head_w"] = regressor_hidden.T @ grad_pred
        grads["head_b"] = np.array([grad_pred.sum()], dtype=np.float32)
        grad_regressor_hidden = grad_pred[:, None] * self.params["head_w"][None, :]

        regressor_dropout_mask = cache["regressor_dropout_mask"]
        if regressor_dropout_mask is not None:
            grad_fusion_hidden = grad_regressor_hidden * regressor_dropout_mask
        else:
            grad_fusion_hidden = grad_regressor_hidden

        fusion_dropout_mask = cache["fusion_dropout_mask"]
        if fusion_dropout_mask is not None:
            grad_fusion_hidden = grad_fusion_hidden * fusion_dropout_mask

        grad_fusion_linear = grad_fusion_hidden * (fusion_linear > 0.0).astype(np.float32)
        grads["fusion_w"] = fused_hidden.T @ grad_fusion_linear
        grads["fusion_b"] = grad_fusion_linear.sum(axis=0)
        grad_fused_hidden = grad_fusion_linear @ self.params["fusion_w"].T

        grad_gate = grad_fused_hidden * (stock_hidden - sector_hidden)
        grad_stock_hidden = grad_fused_hidden * gate
        grad_sector_hidden = grad_fused_hidden * (1.0 - gate)

        grad_gate_linear = grad_gate * gate * (1.0 - gate)
        grads["gate_w"] = gate_input.T @ grad_gate_linear
        grads["gate_b"] = grad_gate_linear.sum(axis=0)
        grad_gate_input = grad_gate_linear @ self.params["gate_w"].T
        hidden_dim = self.config.hidden_dim
        grad_stock_hidden += grad_gate_input[:, :hidden_dim]
        grad_sector_hidden += grad_gate_input[:, hidden_dim:]

        stock_dropout_mask = cache["stock_dropout_mask"]
        if stock_dropout_mask is not None:
            grad_stock_hidden = grad_stock_hidden * stock_dropout_mask
        sector_dropout_mask = cache["sector_dropout_mask"]
        if sector_dropout_mask is not None:
            grad_sector_hidden = grad_sector_hidden * sector_dropout_mask

        stock_grads = self._backward_gru(grad_stock_hidden, cache["stock_cache"], "stock")
        sector_grads = self._backward_gru(grad_sector_hidden, cache["sector_cache"], "sector")
        grads.update(stock_grads)
        grads.update(sector_grads)
        return grads

    def _clip_grads(self, grads: dict[str, np.ndarray]) -> None:
        total_norm = np.sqrt(sum(float(np.sum(grad**2)) for grad in grads.values()))
        if total_norm <= self.config.grad_clip or total_norm < EPS:
            return
        scale = self.config.grad_clip / total_norm
        for grad in grads.values():
            grad *= scale

    def _create_adam_state(self) -> dict[str, dict[str, np.ndarray]]:
        return {
            "m": {name: np.zeros_like(value) for name, value in self.params.items()},
            "v": {name: np.zeros_like(value) for name, value in self.params.items()},
            "t": 0,
        }

    def _adam_step(self, grads: dict[str, np.ndarray], state: dict[str, dict[str, np.ndarray] | int]) -> None:
        beta1 = 0.9
        beta2 = 0.999
        eps = 1e-8
        state["t"] = int(state["t"]) + 1
        t = int(state["t"])

        for name, grad in grads.items():
            grad = grad + self.config.weight_decay * self.params[name]
            state["m"][name] = beta1 * state["m"][name] + (1.0 - beta1) * grad
            state["v"][name] = beta2 * state["v"][name] + (1.0 - beta2) * (grad**2)
            m_hat = state["m"][name] / (1.0 - beta1**t)
            v_hat = state["v"][name] / (1.0 - beta2**t)
            self.params[name] -= self.config.learning_rate * m_hat / (np.sqrt(v_hat) + eps)

    def fit(
        self,
        stock_sequences: np.ndarray,
        sector_sequences: np.ndarray,
        targets: np.ndarray,
        train_indices: np.ndarray,
        valid_indices: np.ndarray,
    ) -> dict[str, float]:
        optimizer_state = self._create_adam_state()
        sample_rng = np.random.default_rng(self.config.seed + 17)
        sampled_train = train_indices.copy()
        if self.config.train_sample_stride > 1:
            sample_size = max(len(train_indices) // self.config.train_sample_stride, 3072)
            sample_size = min(sample_size, len(train_indices))
            sampled_train = np.sort(sample_rng.choice(train_indices, size=sample_size, replace=False))

        best_params = deepcopy(self.params)
        best_metrics = {
            "train_loss": np.nan,
            "valid_loss": np.nan,
            "valid_ic": -np.inf,
        }

        for epoch in range(1, self.config.epochs + 1):
            epoch_indices = sampled_train.copy()
            sample_rng.shuffle(epoch_indices)
            for start in range(0, len(epoch_indices), self.config.batch_size):
                batch_idx = epoch_indices[start : start + self.config.batch_size]
                preds, _, cache = self._forward_batch(
                    stock_sequences[batch_idx],
                    sector_sequences[batch_idx],
                    training=True,
                )
                _, grad_pred = self._compute_loss_and_grad(preds, targets[batch_idx])
                grads = self._backward_batch(cache, grad_pred)
                self._clip_grads(grads)
                self._adam_step(grads, optimizer_state)

            train_pred, _ = self.predict_with_embeddings(
                stock_sequences[sampled_train],
                sector_sequences[sampled_train],
            )
            valid_pred, _ = self.predict_with_embeddings(
                stock_sequences[valid_indices],
                sector_sequences[valid_indices],
            )
            train_loss = float(np.mean((train_pred - targets[sampled_train]) ** 2))
            valid_loss = float(np.mean((valid_pred - targets[valid_indices]) ** 2))
            valid_ic = compute_ic(targets[valid_indices], valid_pred)

            if valid_ic > best_metrics["valid_ic"]:
                best_metrics = {
                    "train_loss": train_loss,
                    "valid_loss": valid_loss,
                    "valid_ic": valid_ic,
                }
                best_params = deepcopy(self.params)
                self.best_epoch_ = epoch
                self.best_valid_ic_ = valid_ic

        self.params = best_params
        return best_metrics

    def predict_with_embeddings(
        self,
        stock_sequences: np.ndarray,
        sector_sequences: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        predictions = []
        embeddings = []
        for start in range(0, len(stock_sequences), self.config.predict_batch_size):
            batch_slice = slice(start, start + self.config.predict_batch_size)
            pred_batch, emb_batch, _ = self._forward_batch(
                stock_sequences[batch_slice],
                sector_sequences[batch_slice],
                training=False,
            )
            predictions.append(pred_batch)
            embeddings.append(emb_batch)
        return np.concatenate(predictions), np.concatenate(embeddings)

    def save(self, path: str) -> None:
        np.savez_compressed(path, **self.params)


def build_xsy_dual_inputs(
    dataset: pd.DataFrame,
    config: XSYDualConfig | None = None,
    train_indices: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray | list[np.ndarray]]]:
    cfg = config or get_xsy_dual_config()
    required_columns = list(cfg.stock_input_cols) + list(cfg.sector_input_cols)
    missing = [column for column in required_columns if column not in dataset.columns]
    if missing:
        missing_preview = ", ".join(missing[:10])
        raise KeyError(f"Missing XSY dual input columns: {missing_preview}")

    stock_values = dataset.loc[:, list(cfg.stock_input_cols)].to_numpy(dtype=np.float32, copy=True)
    sector_values = dataset.loc[:, list(cfg.sector_input_cols)].to_numpy(dtype=np.float32, copy=True)
    if train_indices is None:
        train_indices = dataset.index.to_numpy()

    stock_mean = stock_values[train_indices].mean(axis=0)
    stock_std = stock_values[train_indices].std(axis=0)
    stock_std = np.where(stock_std < 1e-6, 1.0, stock_std)
    sector_mean = sector_values[train_indices].mean(axis=0)
    sector_std = sector_values[train_indices].std(axis=0)
    sector_std = np.where(sector_std < 1e-6, 1.0, sector_std)

    stock_norm = ((stock_values - stock_mean) / stock_std).astype(np.float32)
    sector_norm = ((sector_values - sector_mean) / sector_std).astype(np.float32)
    group_indices = _build_group_indices(dataset)
    stock_sequences = _build_sequence_tensor(stock_norm, group_indices, cfg.sequence_length)
    sector_sequences = _build_sequence_tensor(sector_norm, group_indices, cfg.sequence_length)
    meta = {
        "group_indices": group_indices,
        "stock_mean": stock_mean.astype(np.float32),
        "stock_std": stock_std.astype(np.float32),
        "sector_mean": sector_mean.astype(np.float32),
        "sector_std": sector_std.astype(np.float32),
    }
    return stock_sequences, sector_sequences, meta


def build_xsy_dual_embeddings(
    dataset: pd.DataFrame,
    train_indices: np.ndarray,
    valid_indices: np.ndarray,
    config: XSYDualConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, XSYDualExtractor, dict[str, float]]:
    cfg = config or get_xsy_dual_config()
    stock_sequences, sector_sequences, _ = build_xsy_dual_inputs(
        dataset=dataset,
        config=cfg,
        train_indices=train_indices,
    )
    model = XSYDualExtractor(cfg)
    metrics = model.fit(
        stock_sequences=stock_sequences,
        sector_sequences=sector_sequences,
        targets=dataset["target"].to_numpy(dtype=np.float32),
        train_indices=train_indices,
        valid_indices=valid_indices,
    )

    train_preds, train_embeddings = model.predict_with_embeddings(
        stock_sequences[train_indices],
        sector_sequences[train_indices],
    )
    valid_preds, valid_embeddings = model.predict_with_embeddings(
        stock_sequences[valid_indices],
        sector_sequences[valid_indices],
    )
    latent_columns = [f"xsy_latent_{idx}" for idx in range(cfg.fusion_dim)]
    train_frame = pd.DataFrame(train_embeddings, index=train_indices, columns=latent_columns)
    valid_frame = pd.DataFrame(valid_embeddings, index=valid_indices, columns=latent_columns)
    train_frame["xsy_latent_pred"] = train_preds.astype(np.float32)
    valid_frame["xsy_latent_pred"] = valid_preds.astype(np.float32)
    return train_frame, valid_frame, model, metrics
