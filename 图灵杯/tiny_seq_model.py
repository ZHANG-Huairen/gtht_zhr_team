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


@dataclass
class TinySequenceConfig:
    stock_input_cols: tuple[str, ...] = (
        "E_RetLast_2",
        "E_Spread1",
        "E_OBI_l1",
        "E_TradeVolImb",
        "E_OrderVolImb",
        "E_MicroMinusMid",
    )
    sector_input_cols: tuple[str, ...] = (
        "sector_mean_ret_2",
        "sector_std_ret_10",
        "sector_pos_ret_ratio_10",
        "sector_mean_obi_l1",
        "sector_mean_trade_vol_imb",
    )
    sequence_length: int = 60
    hidden_dim: int = 8
    embedding_dim: int = 8
    epochs: int = 4
    batch_size: int = 256
    learning_rate: float = 0.008
    weight_decay: float = 1e-4
    grad_clip: float = 5.0
    train_sample_stride: int = 6
    predict_batch_size: int = 1024
    seed: int = 42

    def to_dict(self) -> dict:
        return asdict(self)


def get_tiny_sequence_config() -> TinySequenceConfig:
    return TinySequenceConfig()


class TinySequenceExtractor:
    def __init__(self, config: TinySequenceConfig):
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
        embedding_dim = self.config.embedding_dim
        self.params = {
            **self._init_gru_params("stock", stock_dim, hidden_dim),
            **self._init_gru_params("sector", sector_dim, hidden_dim),
            "fusion_w": _init_matrix(self.rng, hidden_dim * 2, embedding_dim),
            "fusion_b": _init_vector(embedding_dim),
            "head_w": _init_matrix(self.rng, embedding_dim, 1).reshape(-1),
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

    def _forward_gru(self, inputs: np.ndarray, prefix: str) -> tuple[np.ndarray, list[dict[str, np.ndarray]]]:
        batch_size, sequence_length, _ = inputs.shape
        hidden = np.zeros((batch_size, self.config.hidden_dim), dtype=np.float32)
        caches: list[dict[str, np.ndarray]] = []
        params = self.params

        for step in range(sequence_length):
            x_t = inputs[:, step, :]
            h_prev = hidden
            z_gate = _sigmoid(x_t @ params[f"{prefix}_W_z"] + h_prev @ params[f"{prefix}_U_z"] + params[f"{prefix}_b_z"])
            r_gate = _sigmoid(x_t @ params[f"{prefix}_W_r"] + h_prev @ params[f"{prefix}_U_r"] + params[f"{prefix}_b_r"])
            reset_hidden = r_gate * h_prev
            n_gate = np.tanh(
                x_t @ params[f"{prefix}_W_n"] + reset_hidden @ params[f"{prefix}_U_n"] + params[f"{prefix}_b_n"]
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
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        stock_hidden, stock_cache = self._forward_gru(stock_inputs, "stock")
        sector_hidden, sector_cache = self._forward_gru(sector_inputs, "sector")
        fusion_input = np.concatenate([stock_hidden, sector_hidden], axis=1)
        embedding_linear = fusion_input @ self.params["fusion_w"] + self.params["fusion_b"]
        embedding = np.tanh(embedding_linear)
        predictions = embedding @ self.params["head_w"] + self.params["head_b"][0]
        cache = {
            "stock_cache": stock_cache,
            "sector_cache": sector_cache,
            "stock_hidden": stock_hidden,
            "sector_hidden": sector_hidden,
            "fusion_input": fusion_input,
            "embedding": embedding,
        }
        return predictions.astype(np.float32), embedding.astype(np.float32), cache

    def _compute_loss_and_grad(self, predictions: np.ndarray, targets: np.ndarray) -> tuple[float, np.ndarray]:
        errors = predictions - targets
        loss = float(np.mean(errors**2))
        grad_pred = (2.0 / max(len(targets), 1)) * errors
        return loss, grad_pred.astype(np.float32)

    def _backward_batch(self, cache: dict, grad_pred: np.ndarray) -> dict[str, np.ndarray]:
        grads = {name: np.zeros_like(value) for name, value in self.params.items()}
        embedding = cache["embedding"]
        fusion_input = cache["fusion_input"]
        grads["head_w"] = embedding.T @ grad_pred
        grads["head_b"] = np.array([grad_pred.sum()], dtype=np.float32)
        grad_embedding = grad_pred[:, None] * self.params["head_w"][None, :]
        grad_embedding_linear = grad_embedding * (1.0 - embedding**2)
        grads["fusion_w"] = fusion_input.T @ grad_embedding_linear
        grads["fusion_b"] = grad_embedding_linear.sum(axis=0)
        grad_fusion_input = grad_embedding_linear @ self.params["fusion_w"].T
        hidden_dim = self.config.hidden_dim
        stock_grads = self._backward_gru(
            grad_fusion_input[:, :hidden_dim],
            cache["stock_cache"],
            "stock",
        )
        sector_grads = self._backward_gru(
            grad_fusion_input[:, hidden_dim:],
            cache["sector_cache"],
            "sector",
        )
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
        sample_rng = np.random.default_rng(self.config.seed + 11)
        sampled_train = train_indices.copy()
        if self.config.train_sample_stride > 1:
            sample_size = max(len(train_indices) // self.config.train_sample_stride, 4096)
            sample_size = min(sample_size, len(train_indices))
            sampled_train = np.sort(sample_rng.choice(train_indices, size=sample_size, replace=False))

        best_params = deepcopy(self.params)
        best_metrics = {"train_loss": np.nan, "valid_loss": np.nan, "valid_ic": -np.inf}

        for epoch in range(1, self.config.epochs + 1):
            epoch_indices = sampled_train.copy()
            sample_rng.shuffle(epoch_indices)
            for start in range(0, len(epoch_indices), self.config.batch_size):
                batch_idx = epoch_indices[start : start + self.config.batch_size]
                preds, _, cache = self._forward_batch(stock_sequences[batch_idx], sector_sequences[batch_idx])
                _, grad_pred = self._compute_loss_and_grad(preds, targets[batch_idx])
                grads = self._backward_batch(cache, grad_pred)
                self._clip_grads(grads)
                self._adam_step(grads, optimizer_state)

            train_pred, _, _ = self._forward_batch(stock_sequences[sampled_train], sector_sequences[sampled_train])
            valid_pred, _, _ = self._forward_batch(stock_sequences[valid_indices], sector_sequences[valid_indices])
            train_loss = float(np.mean((train_pred - targets[sampled_train]) ** 2))
            valid_loss = float(np.mean((valid_pred - targets[valid_indices]) ** 2))
            valid_ic = compute_ic(targets[valid_indices], valid_pred)
            if valid_ic > best_metrics["valid_ic"]:
                best_params = deepcopy(self.params)
                best_metrics = {
                    "train_loss": train_loss,
                    "valid_loss": valid_loss,
                    "valid_ic": valid_ic,
                }
                self.best_epoch_ = epoch
                self.best_valid_ic_ = valid_ic

        self.params = best_params
        return best_metrics

    def predict_with_embeddings(self, stock_sequences: np.ndarray, sector_sequences: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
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


def build_tiny_sequence_inputs(
    dataset: pd.DataFrame,
    config: TinySequenceConfig | None = None,
    train_indices: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray | list[np.ndarray]]]:
    cfg = config or get_tiny_sequence_config()
    stock_values = dataset.loc[:, list(cfg.stock_input_cols)].to_numpy(dtype=np.float32, copy=True)
    sector_values = dataset.loc[:, list(cfg.sector_input_cols)].to_numpy(dtype=np.float32, copy=True)
    if train_indices is None:
        train_indices = dataset.index.to_numpy()

    stock_mean = stock_values[train_indices].mean(axis=0)
    stock_std = np.where(stock_values[train_indices].std(axis=0) < 1e-6, 1.0, stock_values[train_indices].std(axis=0))
    sector_mean = sector_values[train_indices].mean(axis=0)
    sector_std = np.where(sector_values[train_indices].std(axis=0) < 1e-6, 1.0, sector_values[train_indices].std(axis=0))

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


def build_tiny_sequence_embeddings(
    dataset: pd.DataFrame,
    train_indices: np.ndarray,
    valid_indices: np.ndarray,
    config: TinySequenceConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, TinySequenceExtractor, dict[str, float]]:
    cfg = config or get_tiny_sequence_config()
    stock_sequences, sector_sequences, _ = build_tiny_sequence_inputs(
        dataset=dataset,
        config=cfg,
        train_indices=train_indices,
    )
    model = TinySequenceExtractor(cfg)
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
    emb_cols = [f"seq_emb_{idx}" for idx in range(1, cfg.embedding_dim + 1)]
    train_frame = pd.DataFrame(train_embeddings, index=train_indices, columns=emb_cols)
    valid_frame = pd.DataFrame(valid_embeddings, index=valid_indices, columns=emb_cols)
    train_frame["seq_emb_pred"] = train_preds.astype(np.float32)
    valid_frame["seq_emb_pred"] = valid_preds.astype(np.float32)
    return train_frame, valid_frame, model, metrics
