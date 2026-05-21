from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from utils import EPS, compute_ic


@dataclass
class DualStreamGRUConfig:
    stock_input_cols: tuple[str, ...] = (
        "E_RelativeSpread1",
        "E_OBI_l1",
        "E_OBI_l5",
        "E_OrderVolImb",
        "E_TradeVolImb",
        "E_TradeAmtImb",
        "E_LastMinusMid",
        "E_MicroMinusMid",
        "E_LiquidityL1",
        "E_RV_10",
    )
    sector_input_cols: tuple[str, ...] = (
        "sector_mean_ret_2",
        "sector_mean_ret_10",
        "sector_mean_ret_20",
        "sector_std_ret_10",
        "sector_mean_obi_l1",
        "sector_mean_trade_vol_imb",
        "sector_mean_order_vol_imb",
        "sector_mean_rel_spread",
        "sector_buy_pressure_ratio",
        "sector_pos_ret_ratio_10",
    )
    sequence_length: int = 20
    hidden_dim: int = 8
    latent_dim: int = 8
    epochs: int = 4
    batch_size: int = 256
    learning_rate: float = 0.01
    weight_decay: float = 1e-4
    grad_clip: float = 5.0
    train_sample_stride: int = 4
    predict_batch_size: int = 1024
    seed: int = 42

    def to_dict(self) -> dict:
        return asdict(self)


def get_dual_stream_gru_config() -> DualStreamGRUConfig:
    return DualStreamGRUConfig()


def _sigmoid(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _build_group_indices(frame: pd.DataFrame) -> list[np.ndarray]:
    group_keys = frame[["day_id", "session_id"]].astype(int)
    groups: list[np.ndarray] = []
    for _, group_frame in group_keys.groupby(["day_id", "session_id"], sort=False):
        groups.append(group_frame.index.to_numpy())
    return groups


def _build_sequence_tensor(
    values: np.ndarray,
    group_indices: list[np.ndarray],
    sequence_length: int,
) -> np.ndarray:
    rows, feature_dim = values.shape
    tensor = np.zeros((rows, sequence_length, feature_dim), dtype=np.float32)
    for indices in group_indices:
        group_values = values[indices]
        for pos, idx in enumerate(indices):
            start = max(0, pos - sequence_length + 1)
            window = group_values[start : pos + 1]
            tensor[idx, -len(window) :, :] = window
    return tensor


def _init_matrix(rng: np.random.Generator, in_dim: int, out_dim: int) -> np.ndarray:
    scale = np.sqrt(2.0 / max(in_dim + out_dim, 1))
    return rng.normal(0.0, scale, size=(in_dim, out_dim)).astype(np.float32)


def _init_vector(out_dim: int) -> np.ndarray:
    return np.zeros(out_dim, dtype=np.float32)


class DualStreamGRUExtractor:
    def __init__(self, config: DualStreamGRUConfig):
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
        latent_dim = self.config.latent_dim
        self.params = {
            **self._init_gru_params("stock", stock_dim, hidden_dim),
            **self._init_gru_params("sector", sector_dim, hidden_dim),
            "fusion_stock_w": _init_matrix(self.rng, hidden_dim, latent_dim),
            "fusion_stock_b": _init_vector(latent_dim),
            "fusion_sector_w": _init_matrix(self.rng, hidden_dim, latent_dim),
            "fusion_sector_b": _init_vector(latent_dim),
            "gate_w": _init_matrix(self.rng, hidden_dim * 2, latent_dim),
            "gate_b": _init_vector(latent_dim),
            "head_w": _init_matrix(self.rng, latent_dim, 1).reshape(-1),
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
        hidden_dim = self.config.hidden_dim
        hidden = np.zeros((batch_size, hidden_dim), dtype=np.float32)
        caches: list[dict[str, np.ndarray]] = []
        params = self.params

        for step in range(sequence_length):
            x_t = inputs[:, step, :]
            h_prev = hidden

            z_linear = x_t @ params[f"{prefix}_W_z"] + h_prev @ params[f"{prefix}_U_z"] + params[f"{prefix}_b_z"]
            z_gate = _sigmoid(z_linear)
            r_linear = x_t @ params[f"{prefix}_W_r"] + h_prev @ params[f"{prefix}_U_r"] + params[f"{prefix}_b_r"]
            r_gate = _sigmoid(r_linear)
            reset_hidden = r_gate * h_prev
            n_linear = x_t @ params[f"{prefix}_W_n"] + reset_hidden @ params[f"{prefix}_U_n"] + params[f"{prefix}_b_n"]
            n_gate = np.tanh(n_linear)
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
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        stock_hidden, stock_cache = self._forward_gru(stock_inputs, "stock")
        sector_hidden, sector_cache = self._forward_gru(sector_inputs, "sector")

        stock_linear = stock_hidden @ self.params["fusion_stock_w"] + self.params["fusion_stock_b"]
        stock_proj = np.tanh(stock_linear)
        sector_linear = sector_hidden @ self.params["fusion_sector_w"] + self.params["fusion_sector_b"]
        sector_proj = np.tanh(sector_linear)

        gate_input = np.concatenate([stock_hidden, sector_hidden], axis=1)
        gate_linear = gate_input @ self.params["gate_w"] + self.params["gate_b"]
        gate = _sigmoid(gate_linear)
        fused = gate * stock_proj + (1.0 - gate) * sector_proj
        predictions = fused @ self.params["head_w"] + self.params["head_b"][0]

        cache = {
            "stock_cache": stock_cache,
            "sector_cache": sector_cache,
            "stock_hidden": stock_hidden,
            "sector_hidden": sector_hidden,
            "stock_proj": stock_proj,
            "sector_proj": sector_proj,
            "gate_input": gate_input,
            "gate": gate,
            "fused": fused,
        }
        return predictions.astype(np.float32), fused.astype(np.float32), cache

    def _compute_loss_and_grad(
        self,
        predictions: np.ndarray,
        targets: np.ndarray,
    ) -> tuple[float, np.ndarray]:
        errors = predictions - targets
        loss = float(np.mean(errors**2))
        grad_pred = (2.0 / max(len(targets), 1)) * errors
        return loss, grad_pred.astype(np.float32)

    def _backward_batch(
        self,
        cache: dict,
        grad_pred: np.ndarray,
    ) -> dict[str, np.ndarray]:
        grads = {name: np.zeros_like(value) for name, value in self.params.items()}
        fused = cache["fused"]
        stock_proj = cache["stock_proj"]
        sector_proj = cache["sector_proj"]
        gate = cache["gate"]
        stock_hidden = cache["stock_hidden"]
        sector_hidden = cache["sector_hidden"]
        gate_input = cache["gate_input"]

        grads["head_w"] = fused.T @ grad_pred
        grads["head_b"] = np.array([grad_pred.sum()], dtype=np.float32)
        grad_fused = grad_pred[:, None] * self.params["head_w"][None, :]

        grad_gate = grad_fused * (stock_proj - sector_proj)
        grad_stock_proj = grad_fused * gate
        grad_sector_proj = grad_fused * (1.0 - gate)

        grad_stock_linear = grad_stock_proj * (1.0 - stock_proj**2)
        grads["fusion_stock_w"] = stock_hidden.T @ grad_stock_linear
        grads["fusion_stock_b"] = grad_stock_linear.sum(axis=0)
        grad_stock_hidden = grad_stock_linear @ self.params["fusion_stock_w"].T

        grad_sector_linear = grad_sector_proj * (1.0 - sector_proj**2)
        grads["fusion_sector_w"] = sector_hidden.T @ grad_sector_linear
        grads["fusion_sector_b"] = grad_sector_linear.sum(axis=0)
        grad_sector_hidden = grad_sector_linear @ self.params["fusion_sector_w"].T

        grad_gate_linear = grad_gate * gate * (1.0 - gate)
        grads["gate_w"] = gate_input.T @ grad_gate_linear
        grads["gate_b"] = grad_gate_linear.sum(axis=0)
        grad_gate_input = grad_gate_linear @ self.params["gate_w"].T
        hidden_dim = self.config.hidden_dim
        grad_stock_hidden += grad_gate_input[:, :hidden_dim]
        grad_sector_hidden += grad_gate_input[:, hidden_dim:]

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

    def _adam_step(
        self,
        grads: dict[str, np.ndarray],
        state: dict[str, dict[str, np.ndarray] | int],
    ) -> None:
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
        sample_rng = np.random.default_rng(self.config.seed + 7)
        sampled_train = train_indices.copy()
        if self.config.train_sample_stride > 1:
            sample_size = max(len(train_indices) // self.config.train_sample_stride, 4096)
            sample_size = min(sample_size, len(train_indices))
            sampled_train = np.sort(
                sample_rng.choice(train_indices, size=sample_size, replace=False)
            )

        best_params = deepcopy(self.params)
        best_metrics = {
            "train_loss": np.nan,
            "valid_loss": np.nan,
            "valid_ic": -np.inf,
        }

        for epoch in range(1, self.config.epochs + 1):
            epoch_indices = sampled_train.copy()
            sample_rng.shuffle(epoch_indices)
            batch_losses = []

            for start in range(0, len(epoch_indices), self.config.batch_size):
                batch_idx = epoch_indices[start : start + self.config.batch_size]
                preds, _, cache = self._forward_batch(
                    stock_sequences[batch_idx],
                    sector_sequences[batch_idx],
                )
                loss, grad_pred = self._compute_loss_and_grad(preds, targets[batch_idx])
                grads = self._backward_batch(cache, grad_pred)
                self._clip_grads(grads)
                self._adam_step(grads, optimizer_state)
                batch_losses.append(loss)

            train_pred, _, _ = self._forward_batch(
                stock_sequences[sampled_train],
                sector_sequences[sampled_train],
            )
            valid_pred, _, _ = self._forward_batch(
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
            )
            predictions.append(pred_batch)
            embeddings.append(emb_batch)
        return np.concatenate(predictions), np.concatenate(embeddings)

    def save(self, path: str) -> None:
        np.savez_compressed(path, **self.params)


def build_dual_stream_inputs(
    dataset: pd.DataFrame,
    config: DualStreamGRUConfig | None = None,
    train_indices: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray | list[np.ndarray]]]:
    cfg = config or get_dual_stream_gru_config()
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


def build_dual_stream_embeddings(
    dataset: pd.DataFrame,
    train_indices: np.ndarray,
    valid_indices: np.ndarray,
    config: DualStreamGRUConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, DualStreamGRUExtractor, dict[str, float]]:
    cfg = config or get_dual_stream_gru_config()
    stock_sequences, sector_sequences, _ = build_dual_stream_inputs(
        dataset=dataset,
        config=cfg,
        train_indices=train_indices,
    )
    model = DualStreamGRUExtractor(cfg)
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
    latent_columns = [f"latent_gru_{idx}" for idx in range(cfg.latent_dim)]
    train_frame = pd.DataFrame(train_embeddings, index=train_indices, columns=latent_columns)
    valid_frame = pd.DataFrame(valid_embeddings, index=valid_indices, columns=latent_columns)
    train_frame["latent_gru_pred"] = train_preds.astype(np.float32)
    valid_frame["latent_gru_pred"] = valid_preds.astype(np.float32)
    return train_frame, valid_frame, model, metrics
