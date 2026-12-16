from __future__ import annotations

import json
import os
from dataclasses import dataclass
from math import factorial
from pathlib import Path

import numpy as np
import pandas as pd


try:
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.preprocessing import StandardScaler
except ImportError as exc:
    StandardScaler = None
    _SKLEARN_IMPORT_ERROR = exc
else:
    _SKLEARN_IMPORT_ERROR = None

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

try:
    import tensorflow as tf
    from tensorflow import keras
except Exception as exc:
    tf = None
    keras = None
    _TENSORFLOW_IMPORT_ERROR = exc
else:
    _TENSORFLOW_IMPORT_ERROR = None
    tf.get_logger().setLevel("ERROR")


RESPONSE_FEATURES = [
    "jsc_linear",
    "voc_linear",
    "ff_linear",
    "pmax_linear",
    "vmax_linear",
    "imax_linear",
    "pce_linear",
]
RESPONSE_TARGETS = ["pegde"]


@dataclass(frozen=True)
class ResponseModelConfig:
    random_state: int = 42
    epochs: int = 180
    batch_size: int = 32
    patience: int = 60
    learning_rate: float = 0.001
    attention_heads: int = 2
    attention_key_dim: int = 8
    embed_dim: int = 16
    ffn_units: int = 16
    latent_dim: int = 8
    dropout: float = 0.2
    adversarial_weight: float = 0.5
    low_conc_weight_boost: float = 5.0
    low_conc_decay_scale: float = 0.6
    verbose: bool = True
    progress_every: int = 1


def _require_sklearn() -> None:
    if _SKLEARN_IMPORT_ERROR is not None:
        raise RuntimeError(
            "scikit-learn is required for the response model. "
            "Install local dependencies with: pip install -r requirements.txt"
        ) from _SKLEARN_IMPORT_ERROR


def _require_tensorflow() -> None:
    if _TENSORFLOW_IMPORT_ERROR is not None:
        raise RuntimeError(
            "TensorFlow is required for the attention adversarial response model. "
            "Install it with a TensorFlow-compatible Python version, for example "
            "Python 3.11 or 3.12, then run: pip install -r requirements.txt"
        ) from _TENSORFLOW_IMPORT_ERROR


def _metric_row(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | int]:
    return {
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 2),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "r2": round(float(r2_score(y_true, y_pred)), 2),
        "n": int(len(y_true)),
    }


def _as_2d_prediction(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        return values.reshape(-1, 1)
    return values


def _keras_infer(model: keras.Model, values: np.ndarray) -> np.ndarray:
    tensor = tf.convert_to_tensor(values, dtype=tf.float32)
    return np.asarray(model(tensor, training=False).numpy(), dtype=float)


class PerturbationMLPRegressor:

    model_name = "Attention adversarial neural network"

    def __init__(self, config: ResponseModelConfig = ResponseModelConfig()):
        _require_sklearn()
        _require_tensorflow()
        self.config = config
        self.feature_scaler = StandardScaler()
        self.target_scaler = StandardScaler()
        self.model: keras.Model | None = None
        self.encoder: keras.Model | None = None
        self.selected_l2: float | None = None
        self.selected_epsilon: float | None = None
        self.selected_hidden_layers: tuple[int, ...] | None = None
        self.training_history: list[dict[str, float | int]] = []

    @staticmethod
    def _mse(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        return tf.reduce_mean(tf.square(y_true - y_pred))

    @staticmethod
    def _weighted_mse(y_true: tf.Tensor, y_pred: tf.Tensor, weights: tf.Tensor) -> tf.Tensor:
        return tf.reduce_mean(weights * tf.square(y_true - y_pred))

    def _build_model(
        self,
        n_features: int,
        n_targets: int,
        l2: float,
    ) -> tuple[keras.Model, keras.Model]:
        regularizer = keras.regularizers.l2(l2)
        inputs = keras.Input(shape=(n_features,), name="features")
        tokens = keras.layers.Reshape((n_features, 1), name="feature_tokens")(inputs)
        x = keras.layers.Dense(
            self.config.embed_dim,
            activation="relu",
            kernel_regularizer=regularizer,
            name="token_projection",
        )(tokens)
        attention = keras.layers.MultiHeadAttention(
            num_heads=self.config.attention_heads,
            key_dim=self.config.attention_key_dim,
            dropout=self.config.dropout,
            name="multi_head_attention",
        )(x, x)
        attention = keras.layers.Dropout(self.config.dropout, name="attention_dropout")(attention)
        x = keras.layers.Add(name="attention_residual")([x, attention])
        x = keras.layers.LayerNormalization(name="attention_layer_norm")(x)

        ffn = keras.layers.Dense(
            self.config.ffn_units,
            activation="relu",
            kernel_regularizer=regularizer,
            name="ffn_dense",
        )(x)
        ffn = keras.layers.Dropout(self.config.dropout, name="ffn_dropout")(ffn)
        ffn = keras.layers.Dense(
            self.config.embed_dim,
            kernel_regularizer=regularizer,
            name="ffn_projection",
        )(ffn)
        x = keras.layers.Add(name="ffn_residual")([x, ffn])
        x = keras.layers.LayerNormalization(name="ffn_layer_norm")(x)

        x = keras.layers.Flatten(name="flatten_attention_features")(x)
        x = keras.layers.Dense(
            self.config.ffn_units,
            activation="relu",
            kernel_regularizer=regularizer,
            name="post_attention_dense",
        )(x)
        x = keras.layers.Dropout(self.config.dropout, name="post_attention_dropout")(x)
        latent = keras.layers.Dense(
            self.config.latent_dim,
            activation="relu",
            kernel_regularizer=regularizer,
            name="latent",
        )(x)
        outputs = keras.layers.Dense(n_targets, name="pegde_output")(latent)

        model = keras.Model(inputs=inputs, outputs=outputs, name="attention_adversarial_regressor")
        encoder = keras.Model(inputs=inputs, outputs=latent, name="attention_adversarial_encoder")
        return model, encoder

    def _fit_candidate(
        self,
        model: keras.Model,
        train_x: np.ndarray,
        train_y: np.ndarray,
        train_weights: np.ndarray,
        val_x: np.ndarray,
        val_y: np.ndarray,
        epsilon: float,
    ) -> tuple[float, float, list[dict[str, float | int]]]:
        optimizer = keras.optimizers.Adam(learning_rate=self.config.learning_rate)
        train_x_tf = tf.convert_to_tensor(train_x, dtype=tf.float32)
        train_y_tf = tf.convert_to_tensor(train_y, dtype=tf.float32)
        train_w_tf = tf.convert_to_tensor(train_weights, dtype=tf.float32)
        val_x_tf = tf.convert_to_tensor(val_x, dtype=tf.float32)
        val_y_tf = tf.convert_to_tensor(val_y, dtype=tf.float32)
        dataset = (
            tf.data.Dataset.from_tensor_slices((train_x_tf, train_y_tf, train_w_tf))
            .shuffle(buffer_size=len(train_x), seed=self.config.random_state, reshuffle_each_iteration=True)
            .batch(self.config.batch_size)
        )

        best_val_loss = np.inf
        best_weights = model.get_weights()
        wait = 0
        history: list[dict[str, float | int]] = []

        for epoch in range(1, self.config.epochs + 1):
            clean_losses = []
            adv_losses = []
            total_losses = []
            for batch_x, batch_y, batch_w in dataset:
                with tf.GradientTape() as input_tape:
                    input_tape.watch(batch_x)
                    watched_pred = model(batch_x, training=True)
                    watched_loss = self._weighted_mse(batch_y, watched_pred, batch_w)
                input_grad = input_tape.gradient(watched_loss, batch_x)
                if input_grad is None:
                    input_grad = tf.zeros_like(batch_x)
                batch_x_adv = batch_x + epsilon * tf.sign(input_grad)

                with tf.GradientTape() as model_tape:
                    clean_pred = model(batch_x, training=True)
                    adv_pred = model(batch_x_adv, training=True)
                    clean_loss = self._weighted_mse(batch_y, clean_pred, batch_w)
                    adv_loss = self._weighted_mse(batch_y, adv_pred, batch_w)
                    reg_loss = tf.add_n(model.losses) if model.losses else 0.0
                    total_loss = clean_loss + self.config.adversarial_weight * adv_loss + reg_loss
                grads = model_tape.gradient(total_loss, model.trainable_variables)
                grads_and_vars = [
                    (grad, var)
                    for grad, var in zip(grads, model.trainable_variables)
                    if grad is not None
                ]
                if not grads_and_vars:
                    raise RuntimeError("No trainable gradients were produced for the attention adversarial model.")
                optimizer.apply_gradients(grads_and_vars)
                clean_losses.append(float(clean_loss.numpy()))
                adv_losses.append(float(adv_loss.numpy()))
                total_losses.append(float(total_loss.numpy()))

            val_pred = model(val_x_tf, training=False)
            val_loss = float(self._mse(val_y_tf, val_pred).numpy())
            history.append(
                {
                    "epoch": epoch,
                    "train_clean_loss": float(np.mean(clean_losses)),
                    "train_adversarial_loss": float(np.mean(adv_losses)),
                    "train_total_loss": float(np.mean(total_losses)),
                    "validation_loss": val_loss,
                    "adversarial_epsilon": float(epsilon),
                }
            )
            if self.config.verbose and (
                epoch == 1
                or epoch == self.config.epochs
                or epoch % max(1, self.config.progress_every) == 0
            ):
                print(
                    "Epoch "
                    f"{epoch:03d}/{self.config.epochs} | "
                    f"epsilon={epsilon:.4g} | "
                    f"clean_loss={history[-1]['train_clean_loss']:.6f} | "
                    f"adv_loss={history[-1]['train_adversarial_loss']:.6f} | "
                    f"val_loss={val_loss:.6f}",
                    flush=True,
                )

            if val_loss < best_val_loss - 1e-7:
                best_val_loss = val_loss
                best_weights = model.get_weights()
                wait = 0
            else:
                wait += 1
                if wait >= self.config.patience:
                    if self.config.verbose:
                        print(f"Early stopping at epoch {epoch}.", flush=True)
                    break

        model.set_weights(best_weights)
        pred_scaled = _keras_infer(model, val_x)
        pred = self.target_scaler.inverse_transform(_as_2d_prediction(pred_scaled))
        mae = float(mean_absolute_error(self.target_scaler.inverse_transform(val_y), pred))
        return mae, best_val_loss, history

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray,
        y_val: np.ndarray,
    ) -> "PerturbationMLPRegressor":
        tf.keras.utils.set_random_seed(self.config.random_state)
        x_train_scaled = self.feature_scaler.fit_transform(x_train)
        y_train_scaled = self.target_scaler.fit_transform(y_train)
        x_val_scaled = self.feature_scaler.transform(x_val)
        y_val_scaled = self.target_scaler.transform(y_val)

        raw_weights = 1.0 + self.config.low_conc_weight_boost * np.exp(
            -y_train[:, 0] / self.config.low_conc_decay_scale
        )
        train_weights = (raw_weights / np.mean(raw_weights)).astype("float32").reshape(-1, 1)

        hidden_options = ((self.config.ffn_units, self.config.latent_dim),)
        l2_options = (1e-3,)
        epsilon_options = (0.02,)

        best = None
        for hidden_layers in hidden_options:
            for l2 in l2_options:
                for epsilon in epsilon_options:
                    if self.config.verbose:
                        print(
                            "Training candidate | "
                            f"hidden_layers={hidden_layers} | "
                            f"l2={l2:.4g} | "
                            f"epsilon={epsilon:.4g}",
                            flush=True,
                        )
                    model, encoder = self._build_model(
                        n_features=x_train_scaled.shape[1],
                        n_targets=y_train_scaled.shape[1],
                        l2=l2,
                    )
                    mae, val_loss, history = self._fit_candidate(
                        model,
                        x_train_scaled.astype("float32"),
                        y_train_scaled.astype("float32"),
                        train_weights,
                        x_val_scaled.astype("float32"),
                        y_val_scaled.astype("float32"),
                        epsilon=epsilon,
                    )
                    score = (mae, val_loss)
                    if best is None or score < best[0]:
                        best = (score, hidden_layers, l2, epsilon, model, encoder, history)

        assert best is not None
        self.selected_hidden_layers = tuple(best[1])
        self.selected_l2 = float(best[2])
        self.selected_epsilon = float(best[3])
        self.model = best[4]
        self.encoder = best[5]
        self.training_history = best[6]
        return self

    def save_weights(self, weights_dir: Path) -> Path:
        if self.model is None:
            raise RuntimeError("The attention adversarial model is not fitted.")
        weights_dir = Path(weights_dir)
        weights_dir.mkdir(parents=True, exist_ok=True)
        weights_path = weights_dir / "attention_model.weights.h5"
        self.model.save_weights(weights_path)
        meta = {
            "selected_l2": self.selected_l2,
            "selected_epsilon": self.selected_epsilon,
            "selected_hidden_layers": list(self.selected_hidden_layers or ()),
        }
        (weights_dir / "attention_model_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return weights_path

    def load_weights(self, weights_dir: Path, x_train: np.ndarray, y_train: np.ndarray) -> "PerturbationMLPRegressor":
        weights_dir = Path(weights_dir)
        weights_path = weights_dir / "attention_model.weights.h5"
        if not weights_path.exists():
            raise FileNotFoundError(f"Saved weights not found: {weights_path}")
        meta_path = weights_dir / "attention_model_meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.selected_l2 = float(meta.get("selected_l2", 1e-3))
            self.selected_epsilon = float(meta.get("selected_epsilon", 0.02))
            self.selected_hidden_layers = tuple(meta.get("selected_hidden_layers", [self.config.ffn_units, self.config.latent_dim]))
        else:
            self.selected_l2 = 1e-3
            self.selected_epsilon = 0.02
            self.selected_hidden_layers = (self.config.ffn_units, self.config.latent_dim)

        self.feature_scaler.fit(x_train)
        self.target_scaler.fit(y_train)
        self.model, self.encoder = self._build_model(
            n_features=x_train.shape[1],
            n_targets=y_train.shape[1],
            l2=self.selected_l2,
        )
        self.model.load_weights(weights_path)
        return self

    def encode(self, x: np.ndarray) -> np.ndarray:
        if self.encoder is None:
            raise RuntimeError("The attention adversarial model is not fitted.")
        x_scaled = self.feature_scaler.transform(x)
        return _keras_infer(self.encoder, x_scaled)

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("The attention adversarial model is not fitted.")
        x_scaled = self.feature_scaler.transform(x)
        pred_scaled = _keras_infer(self.model, x_scaled)
        return self.target_scaler.inverse_transform(_as_2d_prediction(pred_scaled))


def build_response_model_table(dense: pd.DataFrame, split_data: pd.DataFrame) -> pd.DataFrame:
    missing = [col for col in RESPONSE_FEATURES + RESPONSE_TARGETS if col not in dense.columns]
    if missing:
        raise ValueError(f"Missing columns required for response model training: {missing}")
    table = dense[RESPONSE_FEATURES + RESPONSE_TARGETS].copy()
    split_lookup = split_data[["pegde", "split", "random_state"]].copy()
    table = table.merge(split_lookup, on="pegde", how="left")
    if table["split"].isna().any():
        raise ValueError("Some interpolated rows did not receive a train/validation/test split.")
    return table


def train_response_model(
    response_table: pd.DataFrame,
    config: ResponseModelConfig = ResponseModelConfig(),
    weights_dir: Path | None = None,
    retrain: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, PerturbationMLPRegressor]:
    train = response_table.loc[response_table["split"] == "train"]
    val = response_table.loc[response_table["split"] == "validation"]

    x_train = train[RESPONSE_FEATURES].to_numpy(dtype=float)
    y_train = train[RESPONSE_TARGETS].to_numpy(dtype=float)
    x_val = val[RESPONSE_FEATURES].to_numpy(dtype=float)
    y_val = val[RESPONSE_TARGETS].to_numpy(dtype=float)
    model = PerturbationMLPRegressor(config=config)
    weights_path = Path(weights_dir) / "attention_model.weights.h5" if weights_dir is not None else None
    if weights_path is not None and weights_path.exists() and not retrain:
        if config.verbose:
            print(f"Loading saved weights from {weights_path}", flush=True)
        model.load_weights(Path(weights_dir), x_train, y_train)
    else:
        model.fit(x_train, y_train, x_val, y_val)
        if weights_dir is not None:
            saved_path = model.save_weights(Path(weights_dir))
            if config.verbose:
                print(f"Saved model weights to {saved_path}", flush=True)

    prediction_rows = []
    metric_rows = []
    latent_rows = []
    model_name = model.model_name
    hidden_layers = model.selected_hidden_layers
    hidden_layers_text = ",".join(str(v) for v in hidden_layers) if hidden_layers else ""

    for split_name in ["train", "validation", "test"]:
        subset = response_table.loc[response_table["split"] == split_name].copy()
        x = subset[RESPONSE_FEATURES].to_numpy(dtype=float)
        y = subset[RESPONSE_TARGETS].to_numpy(dtype=float)
        pred = model.predict(x)

        aggregate = _metric_row(y, pred)
        metric_rows.append(
            {
                "model": model_name,
                "target": "all_targets",
                "split": split_name,
                **aggregate,
                "selected": True,
                "l2": model.selected_l2,
                "adversarial_epsilon": model.selected_epsilon,
                "adversarial_weight": model.config.adversarial_weight,
                "attention_heads": model.config.attention_heads,
                "dropout": model.config.dropout,
                "hidden_layers": hidden_layers_text,
            }
        )
        for target_idx, target in enumerate(RESPONSE_TARGETS):
            metrics = _metric_row(y[:, target_idx], pred[:, target_idx])
            metric_rows.append(
                {
                    "model": model_name,
                    "target": target,
                    "split": split_name,
                    **metrics,
                    "selected": True,
                    "l2": model.selected_l2,
                    "adversarial_epsilon": model.selected_epsilon,
                    "adversarial_weight": model.config.adversarial_weight,
                    "attention_heads": model.config.attention_heads,
                    "dropout": model.config.dropout,
                    "hidden_layers": hidden_layers_text,
                }
            )

        z = model.encode(x)
        for row_idx, row in enumerate(subset.itertuples(index=False)):
            for target_idx, target in enumerate(RESPONSE_TARGETS):
                actual = float(y[row_idx, target_idx])
                predicted = float(pred[row_idx, target_idx])
                prediction_rows.append(
                    {
                        "model": model_name,
                        "target": target,
                        "split": split_name,
                        "pegde": float(row.pegde),
                        "actual_value": actual,
                        "predicted_value": predicted,
                        "residual": actual - predicted,
                        "actual_pegde": actual if target == "pegde" else np.nan,
                        "predicted_pegde": predicted if target == "pegde" else np.nan,
                        "selected": True,
                    }
                )
            latent_rows.append(
                {
                    "model": model_name,
                    "split": split_name,
                    "pegde": float(row.pegde),
                    "selected": True,
                    **{f"mlp_z{i + 1}": float(value) for i, value in enumerate(z[row_idx])},
                }
            )

    return pd.DataFrame(metric_rows), pd.DataFrame(prediction_rows), pd.DataFrame(latent_rows), model


def predict_response_model_curve(dense: pd.DataFrame, model: PerturbationMLPRegressor) -> pd.DataFrame:
    x = dense[RESPONSE_FEATURES].to_numpy(dtype=float)
    pred = model.predict(x)
    result = pd.DataFrame(
        {
            "pegde": dense["pegde"].to_numpy(dtype=float),
            "selected_model": model.model_name,
        }
    )
    for target_idx, target in enumerate(RESPONSE_TARGETS):
        result[f"target_{target}"] = dense[target].to_numpy(dtype=float)
        result[f"predicted_{target}"] = pred[:, target_idx]
    return result


def build_training_history_table(model: PerturbationMLPRegressor) -> pd.DataFrame:
    history = pd.DataFrame(model.training_history)
    if history.empty:
        return history
    history.insert(0, "model", model.model_name)
    history["l2"] = model.selected_l2
    history["adversarial_weight"] = model.config.adversarial_weight
    history["attention_heads"] = model.config.attention_heads
    history["dropout"] = model.config.dropout
    return history


def exact_shapley_values(
    model: PerturbationMLPRegressor,
    response_table: pd.DataFrame,
    feature_cols: list[str] | None = None,
    target_col: str | None = None,
) -> pd.DataFrame:
    if feature_cols is None:
        feature_cols = RESPONSE_FEATURES
    target_cols = RESPONSE_TARGETS if target_col is None else [target_col]
    unknown = [target for target in target_cols if target not in RESPONSE_TARGETS]
    if unknown:
        raise ValueError(f"target_col must be one of {RESPONSE_TARGETS}; got {unknown}")

    train = response_table.loc[response_table["split"] == "train"]
    baseline = train[feature_cols].mean(axis=0).to_numpy(dtype=float)
    x_all = response_table[feature_cols].to_numpy(dtype=float)
    m = len(feature_cols)

    masks = np.array(
        [[bool((mask >> j) & 1) for j in range(m)] for mask in range(2**m)],
        dtype=bool,
    )
    subset_sizes = masks.sum(axis=1)
    mask_to_index = {tuple(mask.tolist()): idx for idx, mask in enumerate(masks)}
    weights = {
        size: factorial(size) * factorial(m - size - 1) / factorial(m)
        for size in range(m)
    }

    rows = []
    for row_idx, row in enumerate(response_table.itertuples(index=False)):
        x = x_all[row_idx]
        coalition_matrix = np.where(masks, x, baseline)
        all_predictions = model.predict(coalition_matrix)
        for current_target in target_cols:
            target_idx = RESPONSE_TARGETS.index(current_target)
            predictions = all_predictions[:, target_idx]
            shap_values = np.zeros(m, dtype=float)
            for j in range(m):
                absent = np.where(~masks[:, j])[0]
                total = 0.0
                for idx in absent:
                    mask = masks[idx].copy()
                    with_j = mask.copy()
                    with_j[j] = True
                    idx_with_j = mask_to_index[tuple(with_j.tolist())]
                    total += weights[int(subset_sizes[idx])] * (predictions[idx_with_j] - predictions[idx])
                shap_values[j] = total

            target_value = float(getattr(row, current_target))
            for feature, feature_value, shap_value in zip(feature_cols, x, shap_values):
                rows.append(
                    {
                        "row": row_idx,
                        "split": row.split,
                        "pegde": float(row.pegde),
                        "target": current_target,
                        "feature": feature,
                        "feature_value": float(feature_value),
                        "shap_value": float(shap_value),
                        "target_value": target_value,
                    }
                )
    return pd.DataFrame(rows)
