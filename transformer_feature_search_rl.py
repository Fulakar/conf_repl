import hashlib
import json
import os
import random
import time
from pathlib import Path
from typing import Callable, Literal
from tqdm import tqdm

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import chi2_contingency
from scipy.stats import norm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, TargetEncoder
import warnings

warnings.filterwarnings("ignore", module="statsmodels")

# =========================
# User configuration
# =========================
DATA_PATH = "data/adengi-internship/train.csv"
TARGET_COL = "churn"

NUMERIC_FEATURES: list[str] = []
CATEGORICAL_FEATURES: list[str] = []

# 0 = drop, 1 = keep, 2..A-1 = nonlinear safe transforms
SEED = 12312
CV_SPLITS = 5
TRAIN_STEPS = 200
BATCH_SIZE = 100
SAMPLE_SIZE = 40000

D_MODEL = 16
N_LAYERS = 5
N_HEADS = 1
LR = 2e-3
WEIGHT_DECAY = 1e-4
MAX_GRAD_NORM = 1.0

LAMBDA_VALUES = (0.0, 0.005, 0.01, 0.02)
BETA_START = 0.05
BETA_END = 0.0

INFERENCE_TOP_K: int | None = None
TOP_CANDIDATES_TO_SAVE = 10


def safe_log(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    out = np.sign(x) * np.log1p(np.abs(x) + eps)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def safe_sqrt(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    out = np.sign(x) * np.sqrt(np.abs(x))
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def safe_tanh(x: np.ndarray) -> np.ndarray:
    out = np.tanh(np.asarray(x, dtype=float))
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def safe_clip(x: np.ndarray, low_q: float = 0.01, high_q: float = 0.99) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    lo = np.nanquantile(arr, low_q)
    hi = np.nanquantile(arr, high_q)
    out = np.clip(arr, lo, hi)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def safe_winsorize(x: np.ndarray, k: float = 1.5) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    q1 = np.nanquantile(arr, 0.25)
    q3 = np.nanquantile(arr, 0.75)
    iqr = q3 - q1
    lo = q1 - k * iqr
    hi = q3 + k * iqr
    out = np.clip(arr, lo, hi)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


TRANSFORMS: dict[int, Callable[[np.ndarray], np.ndarray]] = {
    2: safe_log,
    3: safe_sqrt,
    4: safe_tanh,
    5: safe_clip,
    6: safe_winsorize,
}

ACTION_NAMES = {
    0: "drop",
    1: "identity",
    2: "safe_log",
    3: "safe_sqrt",
    4: "tanh",
    5: "clip_q01_q99",
    6: "winsorize_iqr",
}


def make_deterministic(seed: int = SEED) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def validate_config(df: pd.DataFrame) -> None:
    overlap = set(NUMERIC_FEATURES) & set(CATEGORICAL_FEATURES)
    if overlap:
        raise ValueError(f"Features overlap between numeric/categorical: {sorted(overlap)}")

    if TARGET_COL not in df.columns:
        raise ValueError(f"Target column '{TARGET_COL}' is missing in dataframe")

    missing_cols = [
        c for c in (NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET_COL]) if c not in df.columns
    ]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")


def validate_transforms(transform_map: dict[int, Callable[[np.ndarray], np.ndarray]]) -> int:
    if not transform_map:
        return 1

    bad_keys = [k for k in transform_map if not isinstance(k, int) or k < 2]
    if bad_keys:
        raise ValueError(f"Transformation ids must be int >= 2. Bad keys: {bad_keys}")

    for k, fn in transform_map.items():
        if not callable(fn):
            raise ValueError(f"Transformation id {k} is not callable")

    max_id = max(transform_map.keys())
    expected = set(range(2, max_id + 1))
    missing = sorted(expected - set(transform_map.keys()))
    if missing:
        raise ValueError(f"Transformation ids must be contiguous, missing ids: {missing}")

    return max_id


def prepare_data(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    drop_rate = df.isna().mean()
    removable = [c for c in drop_rate.index if c != target_col and drop_rate[c] > 0.05]
    return df.drop(columns=removable).copy()


def make_base_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), NUMERIC_FEATURES),
            ("cat", Pipeline(steps=[("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", TargetEncoder(target_type="binary", random_state=SEED))]), CATEGORICAL_FEATURES)
            ],
        remainder="drop",
        sparse_threshold=0.0)


def build_estimator() -> Pipeline:
    # No gradient through this estimator: reward comes from black-box CV score.
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000, solver="lbfgs", random_state=SEED)),
        ]
    )


def compute_cramers_v(x: pd.Series, y: pd.Series) -> float:
    tmp = pd.DataFrame({"x": x.astype(str), "y": y})
    tmp = tmp.dropna()
    if tmp.empty:
        return 0.0
    contingency = pd.crosstab(tmp["x"], tmp["y"])
    if contingency.shape[0] < 2 or contingency.shape[1] < 2:
        return 0.0
    chi2, _, _, _ = chi2_contingency(contingency, correction=False)
    n = contingency.to_numpy().sum()
    if n <= 1:
        return 0.0
    phi2 = chi2 / n
    r, k = contingency.shape
    phi2corr = max(0.0, phi2 - ((k - 1) * (r - 1)) / (n - 1))
    rcorr = r - ((r - 1) ** 2) / (n - 1)
    kcorr = k - ((k - 1) ** 2) / (n - 1)
    denom = min(kcorr - 1, rcorr - 1)
    if denom <= 0:
        return 0.0
    return float(np.sqrt(phi2corr / denom))


def compute_meta_features(
    X_df: pd.DataFrame,
    y: np.ndarray,
    numeric_features: list[str],
    categorical_features: list[str],
) -> np.ndarray:
    y_ser = pd.Series(y)
    n = len(X_df)
    rows: list[list[float]] = []

    for col in numeric_features + categorical_features:
        s = X_df[col]
        missing_rate = float(s.isna().mean())
        zero_rate = float((s == 0).mean()) if col in numeric_features else 0.0
        cardinality_ratio = float(s.nunique(dropna=True) / max(n, 1))

        if col in numeric_features:
            x = pd.to_numeric(s, errors="coerce")
            x_no_na = x.dropna()
            if x_no_na.empty:
                mean_v = std_v = min_v = max_v = q25 = q50 = q75 = 0.0
                skew_v = kurt_v = out_iqr = out_mad = assoc = 0.0
            else:
                mean_v = float(x_no_na.mean())
                std_v = float(x_no_na.std(ddof=0))
                min_v = float(x_no_na.min())
                max_v = float(x_no_na.max())
                q25 = float(x_no_na.quantile(0.25))
                q50 = float(x_no_na.quantile(0.5))
                q75 = float(x_no_na.quantile(0.75))
                skew_v = float(x_no_na.skew()) if len(x_no_na) > 2 else 0.0
                kurt_v = float(x_no_na.kurt()) if len(x_no_na) > 3 else 0.0

                iqr = q75 - q25
                if iqr > 0:
                    lo = q25 - 1.5 * iqr
                    hi = q75 + 1.5 * iqr
                    out_iqr = float(((x_no_na < lo) | (x_no_na > hi)).mean())
                else:
                    out_iqr = 0.0

                med = float(x_no_na.median())
                mad = float(np.median(np.abs(x_no_na - med)))
                if mad > 0:
                    out_mad = float((np.abs(x_no_na - med) > 3.5 * mad).mean())
                else:
                    out_mad = 0.0

                assoc_raw = x.corr(y_ser, method="spearman")
                assoc = float(abs(assoc_raw)) if pd.notna(assoc_raw) else 0.0

            entropy = 0.0
            is_num = 1.0
            is_cat = 0.0
        else:
            vc = s.astype(str).value_counts(normalize=True, dropna=True)
            entropy = float(-(vc * np.log(vc + 1e-12)).sum()) if not vc.empty else 0.0
            assoc = compute_cramers_v(s, y_ser)

            mean_v = std_v = min_v = max_v = q25 = q50 = q75 = 0.0
            skew_v = kurt_v = out_iqr = out_mad = 0.0
            is_num = 0.0
            is_cat = 1.0

        rows.append(
            [
                is_num,
                is_cat,
                missing_rate,
                zero_rate,
                mean_v,
                std_v,
                min_v,
                max_v,
                q25,
                q50,
                q75,
                skew_v,
                kurt_v,
                out_iqr,
                out_mad,
                cardinality_ratio,
                entropy,
                assoc,
            ]
        )

    meta = np.asarray(rows, dtype=np.float64)
    mu = meta.mean(axis=0, keepdims=True)
    sigma = meta.std(axis=0, keepdims=True)
    meta = (meta - mu) / (sigma + 1e-8)
    return np.nan_to_num(meta, nan=0.0, posinf=0.0, neginf=0.0)


class FeatureTransformTransformer(nn.Module):
    """
    Input:  meta-features per column:  [B, P, F]
    Output: logits per column for actions 0..A-1: [B, P, A]
    """

    def __init__(
        self,
        n_meta: int,
        n_actions: int,
        d_model: int = D_MODEL,
        n_layers: int = N_LAYERS,
        n_heads: int = N_HEADS,
    ):
        super().__init__()
        self.proj = nn.Linear(n_meta, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=4 * d_model,
            dropout=0.0,
            batch_first=True,
            activation="gelu",
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, n_actions),
        )

    def forward(self, meta_feats: torch.Tensor) -> torch.Tensor:
        x = self.proj(meta_feats)
        x = self.encoder(x)
        return self.head(x)


def action_hash(action_vector: np.ndarray) -> str:
    arr = np.asarray(action_vector, dtype=np.int16)
    return hashlib.sha1(arr.tobytes()).hexdigest()


def apply_action_vector(
    X: np.ndarray,
    action_vector: np.ndarray,
    transform_map: dict[int, Callable[[np.ndarray], np.ndarray]],
) -> tuple[np.ndarray | None, int]:
    parts: list[np.ndarray] = []
    selected = 0

    for j, code in enumerate(np.asarray(action_vector, dtype=int)):
        if code == 0:
            continue

        col = X[:, j].astype(float)
        if code == 1:
            transformed = col
        else:
            fn = transform_map.get(int(code))
            if fn is None:
                return None, 0
            transformed = fn(col)

        transformed = np.asarray(transformed, dtype=float)
        transformed = np.nan_to_num(transformed, nan=0.0, posinf=0.0, neginf=0.0)
        if transformed.ndim != 1 or transformed.shape[0] != X.shape[0]:
            return None, 0
        if not np.isfinite(transformed).all():
            return None, 0

        parts.append(transformed.reshape(-1, 1))
        selected += 1

    if not parts:
        return None, 0
    return np.hstack(parts), selected

def calc_p_value(coef:np.array, intercept:int, train:np.array, pred:np.array, scaler:StandardScaler=None):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', category=RuntimeWarning)
        if scaler is not None:
            train = scaler.transform(train)
        x_des = np.c_[np.ones(train.shape[0]), train]
        all_coef = np.r_[intercept, coef.ravel()]
        w = pred * (1 - pred)
        h = x_des.T @ (x_des* w[:, None])
        try:
            cov = np.linalg.inv(h)
            se = np.sqrt(np.diag(cov))
            z = all_coef / se
            pvals = 2 * (1 - norm.cdf(np.abs(z)))
            return pvals
        except np.linalg.LinAlgError:
            return np.full(len(all_coef), 1.0)

def evaluate_candidate(
    action_vector: np.ndarray,
    X_base: np.ndarray,
    y: np.ndarray,
    base_estimator: Pipeline,
    transform_map: dict[int, Callable[[np.ndarray], np.ndarray]],
    lambda_penalty: float,
    cache: dict[str, dict[str, float | int | list[int]]],
) -> tuple[dict[str, float | int | list[int]], bool]:
    key = action_hash(action_vector)
    cached = cache.get(key)
    if cached is not None:
        metric_roc_auc = cached["metric_roc_auc"]
        metric_vif = cached["metric_vif"]
        metric_pvalues = cached["metric_pvalues"]
        p = X_base.shape[1]
        reward_cached = metric_roc_auc - metric_vif - metric_pvalues
        out_cached = {
            "vector": list(cached["vector"]),
            "metric_roc_auc": float(metric_roc_auc),
            "metric_vif": float(metric_vif),
            "metric_pvalues": float(metric_pvalues),
            "reward": float(reward_cached),
            "fit_time_sec": float(cached["fit_time_sec"]),
        }
        return out_cached, True

    t0 = time.perf_counter()
    X_sel, k = apply_action_vector(X_base, action_vector, transform_map)
    p = X_base.shape[1]

    if X_sel is None or k == 0:
        auc = 0.5
        fit_time = 0.0
    else:
        fold_scores: list[float] = []
        model = clone(base_estimator)
        model.fit(X_sel, y)
        predict_proba = model.predict_proba(X_sel)[:, 1]
        metric_roc_auc = roc_auc_score(y, predict_proba)
        metric_vif = max(variance_inflation_factor(X_sel, i) for i in range(X_sel.shape[1]))
        metric_vif = 1e4 if metric_vif == np.inf else metric_vif
        for step in model:
            if isinstance(step, LogisticRegression):
                metric_pvalues = calc_p_value(step.coef_, step.intercept_, X_sel, predict_proba)
                metric_pvalues = (metric_pvalues > 0.05).sum()
                break

        fit_time = float(time.perf_counter() - t0)

    out = {
        "vector": np.asarray(action_vector, dtype=int).tolist(),
        "metric_roc_auc": float(metric_roc_auc),
        "metric_vif": float(metric_vif),
        "metric_pvalues": float(metric_pvalues),
        "fit_time_sec": float(fit_time),
    }
    cache[key] = out
    out_with_reward = {
        "vector": out["vector"],
        "metric_roc_auc": float(metric_roc_auc),
        "metric_vif": float(metric_vif),
        "metric_pvalues": float(metric_pvalues),
        "reward": float(metric_roc_auc - metric_vif - metric_pvalues),
        "fit_time_sec": float(out["fit_time_sec"]),
    }
    return out_with_reward, False


def sample_actions_and_stats(
    logits: torch.Tensor,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    probs = torch.softmax(logits, dim=-1)
    log_probs = torch.log_softmax(logits, dim=-1)
    b, p, a = probs.shape

    sampled = torch.multinomial(
        probs.reshape(b * p, a),
        num_samples=1,
        replacement=True,
        generator=generator,
    ).reshape(b, p)

    chosen_log_prob = log_probs.gather(-1, sampled.unsqueeze(-1)).squeeze(-1).sum(dim=-1)
    entropy = -(probs * log_probs).sum(dim=-1).mean(dim=-1)
    return sampled, chosen_log_prob, entropy


def beta_schedule(step: int, total_steps: int, beta_start: float, beta_end: float) -> float:
    if total_steps <= 1:
        return float(beta_end)
    t = (step - 1) / (total_steps - 1)
    return float(beta_start + (beta_end - beta_start) * t)

def compute_logprob_entropy_for_fixed_actions(
    logits: torch.Tensor,           # [B, P, A]
    actions: torch.Tensor           # [B, P]
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Возвращает:
      log_prob_sum: [B]
      entropy: [B]
    для уже зафиксированных actions.
    """
    log_probs = torch.nn.functional.log_softmax(logits, dim=-1)         # [B,P,A]
    probs = torch.softmax(logits, dim=-1)             # [B,P,A]

    chosen_log_probs = log_probs.gather(
        dim=-1,
        index=actions.unsqueeze(-1)
    ).squeeze(-1)                                     # [B,P]

    log_prob_sum = chosen_log_probs.sum(dim=1)        # [B]

    entropy_per_token = -(probs * log_probs).sum(dim=-1)   # [B,P]
    entropy = entropy_per_token.mean(dim=1)                # [B]

    return log_prob_sum, entropy


def run_training(
    model,
    meta_features: np.ndarray,
    X_base: np.ndarray,
    y: np.ndarray,
    transform_map: dict[int, Callable[[np.ndarray], np.ndarray]],
):
    device = torch.device("cpu")
    model = model.to(device)
    model.train()

    p = X_base.shape[1]
    a = max(transform_map.keys()) + 1

    meta_t = torch.tensor(meta_features, dtype=torch.float32, device=device)
    meta_batch = meta_t.unsqueeze(0).repeat(BATCH_SIZE, 1, 1)  # [B,P,F]

    optimizer = torch.optim.LBFGS(
        model.parameters(),
        lr=LR,
        max_iter=20,
        max_eval=25,
        tolerance_grad=1e-7,
        tolerance_change=1e-9,
        history_size=100,
        line_search_fn="strong_wolfe",   # можно None
    )

    # scheduler с LBFGS обычно либо не нужен, либо нужен очень аккуратно
    # scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(TRAIN_STEPS, 1))

    torch_gen = torch.Generator(device=device)
    torch_gen.manual_seed(SEED)
    np_rng = np.random.default_rng(SEED)

    base_estimator = build_estimator()

    cache: dict[str, dict[str, float | int | list[int]]] = {}
    logs: list[dict[str, float | int | list[float]]] = []
    best = {
        "vector": [0] * p,
        "metric_roc_auc": 0.0,
        "metric_vif": 0,
        "metric_pvalues": 0,
        "reward": -1e9,
        "fit_time_sec": 0.0,
    }
    best_auc_so_far = 0.0

    for step in tqdm(range(1, TRAIN_STEPS + 1)):
        lambda_penalty = float(np_rng.choice(np.asarray(LAMBDA_VALUES, dtype=float)))
        beta = beta_schedule(step, TRAIN_STEPS, BETA_START, BETA_END)

        # =========================================================
        # 1) Один раз семплируем действия и считаем reward ВНЕ closure
        # =========================================================
        with torch.no_grad():
            logits_snapshot = model(meta_batch)  # [B,P,A]
            sampled_actions, _, _ = sample_actions_and_stats(logits_snapshot, torch_gen)

        actions_np = sampled_actions.detach().cpu().numpy().astype(np.int16)
        rewards: list[float] = []
        aucs: list[float] = []
        vifs: list[float] = []
        p_values: list[float] = []
        fit_times: list[float] = []
        cache_hits = 0

        for i in tqdm(range(BATCH_SIZE), leave=False):
            metrics, from_cache = evaluate_candidate(
                action_vector=actions_np[i],
                X_base=X_base,
                y=y,
                base_estimator=base_estimator,
                transform_map=transform_map,
                lambda_penalty=lambda_penalty,
                cache=cache,
            )
            if from_cache:
                cache_hits += 1

            reward_i = float(metrics["reward"])
            metric_roc_auc_i = float(metrics["metric_roc_auc"])
            metric_vif_i = float(metrics["metric_vif"])
            metric_pvalues_i = float(metrics["metric_pvalues"])
            fit_time_i = float(metrics["fit_time_sec"])

            rewards.append(reward_i)
            aucs.append(metric_roc_auc_i)
            vifs.append(metric_vif_i)
            p_values.append(metric_pvalues_i)
            fit_times.append(fit_time_i)

            if reward_i > float(best["reward"]):
                best = metrics

        best_auc_so_far = max(best_auc_so_far, float(np.max(aucs)))

        reward_t = torch.tensor(rewards, dtype=torch.float32, device=device)
        advantage = reward_t - reward_t.mean()
        advantage = advantage / (advantage.std(unbiased=False) + 1e-8)

        fixed_actions = sampled_actions.detach()  # [B,P]

        # для логирования сохраним значения из closure
        closure_state = {
            "loss": None,
            "policy_loss": None,
            "entropy_mean": None,
        }

        # =========================================================
        # 2) closure: только forward/backward для фиксированных actions
        # =========================================================
        def closure():
            optimizer.zero_grad()

            logits = model(meta_batch)  # [B,P,A]

            log_prob_sum, entropy = compute_logprob_entropy_for_fixed_actions(
                logits=logits,
                actions=fixed_actions,
            )

            policy_loss = -(advantage * log_prob_sum).mean()
            entropy_mean = entropy.mean()
            loss = policy_loss - beta * entropy_mean

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)

            closure_state["loss"] = float(loss.item())
            closure_state["policy_loss"] = float(policy_loss.item())
            closure_state["entropy_mean"] = float(entropy_mean.item())

            return loss

        optimizer.step(closure)
        # scheduler.step()  # обычно с LBFGS лучше не трогать

        action_counts = np.bincount(actions_np.reshape(-1), minlength=a).astype(int)

        logs.append(
            {
                "step": step,
                "lambda_penalty": lambda_penalty,
                "beta": beta,
                "loss": float(closure_state["loss"]),
                "policy_loss": float(closure_state["policy_loss"]),
                "entropy": float(closure_state["entropy_mean"]),
                "lr": float(optimizer.param_groups[0]["lr"]),
                "reward_mean": float(np.mean(rewards)),
                "reward_max": float(np.max(rewards)),
                "reward_best_so_far": float(best["reward"]),
                "auc_mean": float(np.mean(aucs)),
                "auc_max": float(np.max(aucs)),
                "auc_best_so_far": float(best_auc_so_far),
                "vifs_mean": float(np.mean(vifs)),
                "vifs_std": float(np.std(vifs)),
                "vifs_values": [float(x) for x in vifs],
                "pvalues_mean": float(np.mean(p_values)),
                "pvalues_std": float(np.std(p_values)),
                "pvalues_values": [float(x) for x in p_values],
                "fit_time_mean": float(np.mean(fit_times)),
                "cache_hits": int(cache_hits),
                "cache_size": int(len(cache)),
                "action_freq": (action_counts / max(action_counts.sum(), 1)).tolist(),
            }
        )

    return model, logs, cache, best


@torch.no_grad()
def infer_actions(
    model: FeatureTransformTransformer,
    meta_features: np.ndarray,
    top_k: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    device = torch.device("cpu")
    meta_t = torch.tensor(meta_features, dtype=torch.float32, device=device).unsqueeze(0)
    logits = model(meta_t)  # [1,P,A]
    actions = logits.argmax(dim=-1).squeeze(0)  # [P]

    if top_k is not None:
        p = actions.shape[0]
        k = min(max(int(top_k), 0), p)
        if k == 0:
            actions = torch.zeros_like(actions)
        elif k < p:
            score = logits[0, :, 1:].max(dim=-1).values
            top_idx = score.topk(k=k, dim=0).indices
            keep_mask = torch.zeros_like(actions, dtype=torch.bool)
            keep_mask.scatter_(0, top_idx, True)
            actions = torch.where(keep_mask, actions, torch.zeros_like(actions))

    return actions.cpu().numpy().astype(int), logits.squeeze(0).cpu().numpy()


def decode_solution(
    action_vector: np.ndarray,
    feature_names: list[str],
) -> list[dict[str, str | int]]:
    rows: list[dict[str, str | int]] = []
    for j, code in enumerate(np.asarray(action_vector, dtype=int)):
        if code == 0:
            continue
        rows.append(
            {
                "feature_index": int(j),
                "feature_name": feature_names[j],
                "action_id": int(code),
                "transform_name": ACTION_NAMES.get(int(code), f"transform_{int(code)}"),
            }
        )
    return rows


def collect_top_candidates(
    cache: dict[str, dict[str, float | int | list[int]]],
    k: int,
    lambda_penalty: float,
    n_features: int,
) -> list[dict[str, float | int | list[int]]]:
    rows: list[dict[str, float | int | list[int]]] = []
    for r in cache.values():
        metric_roc_auc = r["metric_roc_auc"]
        metric_vif = r["metric_vif"]
        metric_pvalues = r["metric_pvalues"]
        reward = metric_roc_auc - metric_vif - metric_pvalues
        rows.append(
            {
                "vector": list(r["vector"]),
                "metric_roc_auc": float(metric_roc_auc),
                "metric_vif": float(metric_vif),
                "metric_pvalues": float(metric_pvalues),
                "reward": float(reward),
                "fit_time_sec": float(r["fit_time_sec"]),
            }
        )
    rows.sort(key=lambda r: (-float(r["reward"]), -float(r["metric_roc_auc"]), float(r["metric_vif"]), float(r["metric_pvalues"])))
    return rows[:k]


def save_outputs(
    logs: list[dict[str, float | int | list[float]]],
    best_train: dict[str, float | int | list[int]],
    final_metrics: dict[str, float | int | list[int]],
    selected_features: list[dict[str, str | int]],
    top_candidates: list[dict[str, float | int | list[int]]],
    n_meta: int,
    n_actions: int,
) -> None:
    out_dir = Path("results/transformer_rl")
    out_dir.mkdir(parents=True, exist_ok=True)

    logs_df = pd.DataFrame(logs)
    logs_df.to_csv(out_dir / "transformer_policy_training_log.csv", index=False)

    summary = {
        "config": {
            "seed": SEED,
            "cv_splits": CV_SPLITS,
            "train_steps": TRAIN_STEPS,
            "batch_size": BATCH_SIZE,
            "lambda_values": list(map(float, LAMBDA_VALUES)),
            "d_model": D_MODEL,
            "n_layers": N_LAYERS,
            "n_heads": N_HEADS,
            "n_meta_features": int(n_meta),
            "n_actions": int(n_actions),
            "inference_top_k": INFERENCE_TOP_K,
        },
        "determinism": {
            "torch_use_deterministic_algorithms": True,
            "torch_cudnn_deterministic": True,
            "torch_cudnn_benchmark": False,
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG", ""),
            "dropout": 0.0,
            "mixed_precision": False,
            "num_workers": 0,
        },
        "best_train_candidate": best_train,
        "final_inference_candidate": final_metrics,
        "selected_features": selected_features,
        "top_candidates": top_candidates,
    }
    print(summary)
    (out_dir / "transformer_policy_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("Saved training log: results/transformer_policy_training_log.csv")
    print("Saved summary: results/transformer_policy_summary.json")


def main() -> None:
    global NUMERIC_FEATURES, CATEGORICAL_FEATURES

    make_deterministic(SEED)
    max_action_id = validate_transforms(TRANSFORMS)
    n_actions = max_action_id + 1

    df = pd.read_csv(DATA_PATH, parse_dates=True)
    if SAMPLE_SIZE is not None and len(df) > SAMPLE_SIZE:
        df = df.sample(n=SAMPLE_SIZE, random_state=SEED).reset_index(drop=True)
    df = prepare_data(df, target_col=TARGET_COL)

    NUMERIC_FEATURES = df.select_dtypes(include=["number"]).columns.drop(TARGET_COL).tolist()
    CATEGORICAL_FEATURES = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    validate_config(df)

    feature_names = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X_raw = df[feature_names].copy()
    y = df[TARGET_COL].astype(int).to_numpy()

    meta_features = compute_meta_features(
        X_df=X_raw,
        y=y,
        numeric_features=NUMERIC_FEATURES,
        categorical_features=CATEGORICAL_FEATURES,
    )

    preprocessor = make_base_preprocessor()
    X_base = preprocessor.fit_transform(X_raw, y)
    X_base = np.asarray(X_base, dtype=np.float64)

    if X_base.shape[1] != len(feature_names):
        raise ValueError(
            "Preprocessor changed feature count; expected one encoded column per raw feature. "
            f"Expected {len(feature_names)}, got {X_base.shape[1]}"
        )

    model = FeatureTransformTransformer(
        n_meta=meta_features.shape[1],
        n_actions=n_actions,
        d_model=D_MODEL,
        n_layers=N_LAYERS,
        n_heads=N_HEADS,
    )

    model, logs, cache, best_train = run_training(
        model=model,
        meta_features=meta_features,
        X_base=X_base,
        y=y,
        transform_map=TRANSFORMS,
    )

    final_actions, _ = infer_actions(
        model=model,
        meta_features=meta_features,
        top_k=INFERENCE_TOP_K,
    )

    final_lambda = float(LAMBDA_VALUES[0])
    final_metrics, _ = evaluate_candidate(
        action_vector=final_actions,
        X_base=X_base,
        y=y,
        base_estimator=build_estimator(),
        transform_map=TRANSFORMS,
        lambda_penalty=final_lambda,
        cache=cache,
    )

    selected_features = decode_solution(final_actions, feature_names)
    top_candidates = collect_top_candidates(
        cache=cache,
        k=TOP_CANDIDATES_TO_SAVE,
        lambda_penalty=final_lambda,
        n_features=X_base.shape[1],
    )
    save_outputs(
        logs=logs,
        best_train=best_train,
        final_metrics=final_metrics,
        selected_features=selected_features,
        top_candidates=top_candidates,
        n_meta=meta_features.shape[1],
        n_actions=n_actions,
    )

    print("\nFinal deterministic action vector:")
    print(final_actions.tolist())
    print(f"Final roc_auc: {final_metrics['metric_roc_auc']}")
    print(f"Final vif: {final_metrics['metric_vif']}")
    print(f"Final pvalues: {final_metrics['metric_pvalues']}")
    print("Selected feature-transform pairs:")
    for row in selected_features:
        print(
            f"[{row['feature_index']}] {row['feature_name']}: "
            f"{row['transform_name']} (action={row['action_id']})"
        )

if __name__ == "__main__":
    main()
