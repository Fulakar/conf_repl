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
import torch.nn.functional as F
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

DEVICE = "cpu"
GUMBEL_TAU = 1.0
LAMBDA_SPARSE = 0.01
LAMBDA_CORR = 0.01
LAMBDA_STAT = 0.01
CORR_TAU = 0.3
Z_THRESHOLD = 1.96
NUMERIC_EPS = 1e-6
HEAD_LBFGS_MAX_ITER = 20
HEAD_LBFGS_LR = 1.0
SELECTOR_LBFGS_MAX_ITER = 20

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


def safe_log_torch(x: torch.Tensor, eps: float = NUMERIC_EPS) -> torch.Tensor:
    out = torch.sign(x) * torch.log1p(torch.abs(x) + float(eps))
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def safe_sqrt_torch(x: torch.Tensor) -> torch.Tensor:
    out = torch.sign(x) * torch.sqrt(torch.abs(x).clamp_min(0.0))
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def safe_tanh_torch(x: torch.Tensor) -> torch.Tensor:
    out = torch.tanh(x)
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def safe_clip_torch(x: torch.Tensor, low_q: float = 0.01, high_q: float = 0.99) -> torch.Tensor:
    lo = torch.quantile(x, q=float(low_q), dim=0, keepdim=True)
    hi = torch.quantile(x, q=float(high_q), dim=0, keepdim=True)
    out = torch.clamp(x, min=lo, max=hi)
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def safe_winsorize_torch(x: torch.Tensor, k: float = 1.5) -> torch.Tensor:
    q1 = torch.quantile(x, q=0.25, dim=0, keepdim=True)
    q3 = torch.quantile(x, q=0.75, dim=0, keepdim=True)
    iqr = q3 - q1
    lo = q1 - float(k) * iqr
    hi = q3 + float(k) * iqr
    out = torch.clamp(x, min=lo, max=hi)
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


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

    metric_roc_auc = 0.5
    metric_vif = 1e4
    metric_pvalues = float(p)
    fit_time = 0.0

    if X_sel is not None and k > 0:
        model = clone(base_estimator)
        try:
            model.fit(X_sel, y)
            predict_proba = model.predict_proba(X_sel)[:, 1]
            metric_roc_auc = float(roc_auc_score(y, predict_proba))
        except Exception:
            predict_proba = np.full_like(y, fill_value=0.5, dtype=float)
            metric_roc_auc = 0.5

        try:
            if X_sel.shape[1] <= 1:
                metric_vif = 0.0
            else:
                metric_vif = max(variance_inflation_factor(X_sel, i) for i in range(X_sel.shape[1]))
                metric_vif = 1e4 if metric_vif == np.inf else float(metric_vif)
        except Exception:
            metric_vif = 1e4

        try:
            pval_count = float(X_sel.shape[1])
            for step in model:
                if isinstance(step, LogisticRegression):
                    metric_pvalues_arr = calc_p_value(step.coef_, step.intercept_, X_sel, predict_proba)
                    pval_count = float((metric_pvalues_arr > 0.05).sum())
                    break
            metric_pvalues = pval_count
        except Exception:
            metric_pvalues = float(X_sel.shape[1])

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


def resolve_device(device_name: str) -> torch.device:
    normalized = str(device_name).strip().lower()
    if normalized not in {"cpu", "cuda"}:
        raise ValueError(f"Unsupported DEVICE='{device_name}'. Use 'cpu' or 'cuda'.")
    if normalized == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("DEVICE='cuda' is requested, but CUDA is not available on this machine.")
    return torch.device(normalized)


def set_requires_grad(module: nn.Module, enabled: bool) -> None:
    for param in module.parameters():
        param.requires_grad_(enabled)


def build_action_feature_bank(
    X_base: np.ndarray,
    transform_map: dict[int, Callable[[np.ndarray], np.ndarray]],
    n_actions: int,
    device: torch.device,
) -> torch.Tensor:
    n, p = X_base.shape
    x_t = torch.tensor(X_base, dtype=torch.float32, device=device)
    bank = torch.zeros((n, p, n_actions), dtype=torch.float32, device=device)
    bank[:, :, 1] = x_t

    torch_map: dict[int, Callable[[torch.Tensor], torch.Tensor]] = {
        2: lambda t: safe_log_torch(t, NUMERIC_EPS),
        3: safe_sqrt_torch,
        4: safe_tanh_torch,
        5: safe_clip_torch,
        6: safe_winsorize_torch,
    }

    for action_id in range(2, n_actions):
        fn = transform_map.get(action_id)
        if fn is None:
            raise ValueError(f"Missing transform function for action id={action_id}")

        torch_fn = torch_map.get(action_id)
        if torch_fn is not None:
            transformed_t = torch_fn(x_t)
            if transformed_t.shape != x_t.shape:
                raise ValueError(
                    f"Torch transform action id={action_id} returned invalid shape {tuple(transformed_t.shape)}; "
                    f"expected {tuple(x_t.shape)}"
                )
            bank[:, :, action_id] = transformed_t
            continue

        transformed_cols: list[np.ndarray] = []
        for j in range(p):
            col = X_base[:, j].astype(float)
            transformed = np.asarray(fn(col), dtype=float)
            transformed = np.nan_to_num(transformed, nan=0.0, posinf=0.0, neginf=0.0)
            if transformed.ndim != 1 or transformed.shape[0] != n:
                raise ValueError(
                    f"Transform action id={action_id} returned invalid shape {transformed.shape}; expected ({n},)"
                )
            transformed_cols.append(transformed)
        bank[:, :, action_id] = torch.tensor(
            np.stack(transformed_cols, axis=1),
            dtype=torch.float32,
            device=device,
        )

    return torch.nan_to_num(bank, nan=0.0, posinf=0.0, neginf=0.0)


def mix_features_single(
    action_weights: torch.Tensor,   # [P, A]
    feature_bank: torch.Tensor,     # [N, P, A]
) -> torch.Tensor:
    x = torch.einsum("pa,npa->np", action_weights, feature_bank)
    return torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def safe_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    try:
        return float(roc_auc_score(y_true, y_score))
    except Exception:
        return 0.5


class LogisticHead(nn.Module):
    def __init__(self, in_features: int):
        super().__init__()
        self.linear = nn.Linear(in_features, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x).squeeze(-1)


def compute_corr_penalty(
    x: torch.Tensor,                # [N, P]
    non_drop: torch.Tensor,         # [P]
    tau: float,
    eps: float,
) -> torch.Tensor:
    n, p = x.shape
    if float(non_drop.sum().item()) <= 1.0:
        return x.new_zeros(())

    centered = x - x.mean(dim=0, keepdim=True)
    centered = torch.nan_to_num(centered, nan=0.0, posinf=0.0, neginf=0.0)
    var = centered.pow(2).mean(dim=0).clamp_min(eps)
    std = torch.sqrt(var)

    denom_n = float(max(n - 1, 1))
    cov = centered.transpose(0, 1) @ centered / denom_n
    corr = cov / (std.unsqueeze(1) * std.unsqueeze(0) + eps)
    corr = torch.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)

    offdiag = 1.0 - torch.eye(p, device=x.device, dtype=x.dtype)
    active = torch.outer(non_drop.clamp(0.0, 1.0), non_drop.clamp(0.0, 1.0))
    weights = offdiag * active
    weight_sum = weights.sum()
    if float(weight_sum.item()) <= eps:
        return x.new_zeros(())

    excess = torch.relu(torch.abs(corr) - float(tau))
    penalty = (excess.pow(2) * weights).sum() / weight_sum.clamp_min(eps)
    return torch.nan_to_num(penalty, nan=0.0, posinf=0.0, neginf=0.0)


def compute_statistical_penalty(
    x_full: torch.Tensor,           # [N, P]
    logits_full: torch.Tensor,      # [N]
    head: LogisticHead,
    active_idx: torch.Tensor,       # [K]
    z_threshold: float,
    eps: float,
) -> torch.Tensor:
    if active_idx.numel() == 0:
        return x_full.new_zeros(())

    x = x_full[:, active_idx]
    if x.shape[1] == 0:
        return x_full.new_zeros(())

    probs = torch.sigmoid(logits_full).clamp(min=eps, max=1.0 - eps)
    w = (probs * (1.0 - probs)).clamp_min(eps)

    xw = x * w.unsqueeze(-1)
    hessian = x.transpose(0, 1) @ xw
    k = x.shape[1]
    hessian = hessian + torch.eye(k, device=x.device, dtype=x.dtype) * eps
    sigma = torch.linalg.pinv(hessian)

    se = torch.sqrt(torch.diag(sigma).clamp_min(eps))
    beta = head.linear.weight.squeeze(0)[active_idx]
    z = torch.abs(beta) / (se + eps)
    penalty = torch.relu(float(z_threshold) - z).pow(2).mean()
    return torch.nan_to_num(penalty, nan=0.0, posinf=0.0, neginf=0.0)


def evaluate_candidate_from_head(
    action_vector: np.ndarray,
    x_np: np.ndarray,
    y_np: np.ndarray,
    probs_np: np.ndarray,
    head: LogisticHead,
    fit_time_sec: float,
    cache: dict[str, dict[str, float | int | list[int]]],
) -> tuple[dict[str, float | int | list[int]], bool]:
    key = action_hash(action_vector)
    cached = cache.get(key)
    if cached is not None:
        metric_roc_auc = float(cached["metric_roc_auc"])
        metric_vif = float(cached["metric_vif"])
        metric_pvalues = float(cached["metric_pvalues"])
        return {
            "vector": list(cached["vector"]),
            "metric_roc_auc": metric_roc_auc,
            "metric_vif": metric_vif,
            "metric_pvalues": metric_pvalues,
            "reward": float(metric_roc_auc - metric_vif - metric_pvalues),
            "fit_time_sec": float(cached["fit_time_sec"]),
        }, True

    p = int(x_np.shape[1])
    active_idx = np.where(np.asarray(action_vector, dtype=int) != 0)[0]
    metric_roc_auc = safe_roc_auc(y_np, probs_np)
    metric_vif = 1e4
    metric_pvalues = float(p)

    if active_idx.size > 0:
        x_active = np.asarray(x_np[:, active_idx], dtype=float)

        if active_idx.size <= 1:
            metric_vif = 0.0
        else:
            try:
                metric_vif = max(variance_inflation_factor(x_active, i) for i in range(x_active.shape[1]))
                metric_vif = 1e4 if metric_vif == np.inf else float(metric_vif)
            except Exception:
                metric_vif = 1e4

        try:
            coef_full = head.linear.weight.detach().cpu().numpy().reshape(-1)
            beta_active = coef_full[active_idx]
            probs = np.clip(np.asarray(probs_np, dtype=float), NUMERIC_EPS, 1.0 - NUMERIC_EPS)
            w = np.clip(probs * (1.0 - probs), NUMERIC_EPS, None)
            h = x_active.T @ (x_active * w[:, None])
            h = h + np.eye(h.shape[0], dtype=float) * float(NUMERIC_EPS)
            sigma = np.linalg.pinv(h)
            se = np.sqrt(np.clip(np.diag(sigma), NUMERIC_EPS, None))
            z = np.abs(beta_active) / (se + float(NUMERIC_EPS))
            metric_pvalues = float((z < float(Z_THRESHOLD)).sum())
        except Exception:
            metric_pvalues = float(active_idx.size)

    out = {
        "vector": np.asarray(action_vector, dtype=int).tolist(),
        "metric_roc_auc": float(metric_roc_auc),
        "metric_vif": float(metric_vif),
        "metric_pvalues": float(metric_pvalues),
        "fit_time_sec": float(fit_time_sec),
    }
    cache[key] = out
    return {
        "vector": out["vector"],
        "metric_roc_auc": float(metric_roc_auc),
        "metric_vif": float(metric_vif),
        "metric_pvalues": float(metric_pvalues),
        "reward": float(metric_roc_auc - metric_vif - metric_pvalues),
        "fit_time_sec": float(fit_time_sec),
    }, False


def run_training(
    model,
    meta_features: np.ndarray,
    X_base: np.ndarray,
    y: np.ndarray,
    transform_map: dict[int, Callable[[np.ndarray], np.ndarray]],
):
    device = resolve_device(DEVICE)
    model = model.to(device)

    p = X_base.shape[1]
    a = max(transform_map.keys()) + 1

    meta_t = torch.tensor(meta_features, dtype=torch.float32, device=device)
    meta_batch = meta_t.unsqueeze(0).expand(BATCH_SIZE, -1, -1)  # [B,P,F]
    y_t = torch.tensor(y, dtype=torch.float32, device=device)
    y_np = np.asarray(y, dtype=int)
    feature_bank = build_action_feature_bank(
        X_base=X_base,
        transform_map=transform_map,
        n_actions=a,
        device=device,
    )

    selector_optimizer = torch.optim.LBFGS(
        model.parameters(),
        lr=LR,
        max_iter=SELECTOR_LBFGS_MAX_ITER,
        max_eval=25,
        tolerance_grad=1e-7,
        tolerance_change=1e-9,
        history_size=100,
        line_search_fn="strong_wolfe",
    )
    np_rng = np.random.default_rng(SEED)

    bce = nn.BCEWithLogitsLoss()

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
        step_t0 = time.perf_counter()
        lambda_penalty = float(np_rng.choice(np.asarray(LAMBDA_VALUES, dtype=float)))

        # Stage heads: selector frozen, heads are optimized on fixed sampled hard masks.
        heads_t0 = time.perf_counter()
        set_requires_grad(model, False)
        model.eval()
        with torch.no_grad():
            logits_single = model(meta_t.unsqueeze(0))  # [1,P,A]
            logits_batch = logits_single.expand(BATCH_SIZE, -1, -1)
            hard_onehot = F.gumbel_softmax(logits_batch, tau=GUMBEL_TAU, hard=True, dim=-1)
            sampled_actions = hard_onehot.argmax(dim=-1)  # [B,P]

        actions_np = sampled_actions.detach().cpu().numpy().astype(np.int16)
        heads: list[LogisticHead] = [LogisticHead(in_features=p).to(device) for _ in range(BATCH_SIZE)]
        head_losses: list[float] = []
        head_aucs: list[float] = []

        rewards: list[float] = []
        aucs: list[float] = []
        vifs: list[float] = []
        p_values: list[float] = []
        fit_times: list[float] = []
        cache_hits = 0

        for i in tqdm(range(BATCH_SIZE), leave=False):
            x_i = mix_features_single(hard_onehot[i], feature_bank).detach()
            x_i = torch.nan_to_num(x_i, nan=0.0, posinf=0.0, neginf=0.0)
            print(x_i)

            head_i = heads[i]
            head_i.train()
            head_fit_t0 = time.perf_counter()
            head_opt = torch.optim.LBFGS(
                head_i.parameters(),
                lr=HEAD_LBFGS_LR,
                max_iter=HEAD_LBFGS_MAX_ITER,
                max_eval=max(HEAD_LBFGS_MAX_ITER + 5, 10),
                tolerance_grad=1e-7,
                tolerance_change=1e-9,
                history_size=50,
                line_search_fn="strong_wolfe",
            )

            def head_closure() -> torch.Tensor:
                head_opt.zero_grad()
                logits_i = head_i(x_i)
                loss_i = bce(logits_i, y_t)
                loss_i.backward()
                return loss_i

            head_opt.step(head_closure)
            with torch.no_grad():
                logits_i = head_i(x_i)
                loss_i = bce(logits_i, y_t)
                prob_i = torch.sigmoid(logits_i).detach().cpu().numpy()
                x_i_np = x_i.detach().cpu().numpy()
            head_fit_time_i = float(time.perf_counter() - head_fit_t0)
            head_losses.append(float(loss_i.item()))
            head_aucs.append(safe_roc_auc(y_np, prob_i))

            metrics, from_cache = evaluate_candidate_from_head(
                action_vector=actions_np[i],
                x_np=x_i_np,
                y_np=y_np,
                probs_np=prob_i,
                head=head_i,
                fit_time_sec=head_fit_time_i,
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
        heads_stage_time_sec = float(time.perf_counter() - heads_t0)

        # Stage selector: fixed heads, same masks as in heads stage via ST forward.
        selector_t0 = time.perf_counter()
        set_requires_grad(model, True)
        model.train()
        for head in heads:
            head.eval()
            set_requires_grad(head, False)

        closure_state = {
            "total": None,
            "clf": None,
            "sparse": None,
            "corr": None,
            "stat": None,
            "active_mean": None,
        }

        def selector_closure() -> torch.Tensor:
            selector_optimizer.zero_grad()
            logits_current = model(meta_batch)  # [B,P,A]
            soft_current = torch.softmax(logits_current / max(GUMBEL_TAU, NUMERIC_EPS), dim=-1)
            action_weights = hard_onehot + soft_current - soft_current.detach()

            loss_clf_parts: list[torch.Tensor] = []
            corr_parts: list[torch.Tensor] = []
            stat_parts: list[torch.Tensor] = []
            active_parts: list[torch.Tensor] = []

            for i in range(BATCH_SIZE):
                x_i = mix_features_single(action_weights[i], feature_bank)
                x_i = torch.nan_to_num(x_i, nan=0.0, posinf=0.0, neginf=0.0)

                logits_i = heads[i](x_i)
                loss_clf_parts.append(bce(logits_i, y_t))

                non_drop = action_weights[i, :, 1:].sum(dim=-1).clamp(0.0, 1.0)
                active_parts.append(non_drop.sum())
                corr_parts.append(compute_corr_penalty(x_i, non_drop, CORR_TAU, NUMERIC_EPS))

                active_idx = (sampled_actions[i] != 0).nonzero(as_tuple=False).squeeze(-1)
                stat_parts.append(
                    compute_statistical_penalty(
                        x_full=x_i,
                        logits_full=logits_i,
                        head=heads[i],
                        active_idx=active_idx,
                        z_threshold=Z_THRESHOLD,
                        eps=NUMERIC_EPS,
                    )
                )

            loss_clf = torch.stack(loss_clf_parts).mean()
            loss_sparse = torch.stack(active_parts).mean() / float(max(p, 1))
            loss_corr = torch.stack(corr_parts).mean()
            loss_stat = torch.stack(stat_parts).mean()
            loss_total = (
                loss_clf
                + float(LAMBDA_SPARSE) * loss_sparse
                + float(LAMBDA_CORR) * loss_corr
                + float(LAMBDA_STAT) * loss_stat
            )

            loss_total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)

            closure_state["total"] = float(loss_total.item())
            closure_state["clf"] = float(loss_clf.item())
            closure_state["sparse"] = float(loss_sparse.item())
            closure_state["corr"] = float(loss_corr.item())
            closure_state["stat"] = float(loss_stat.item())
            closure_state["active_mean"] = float(torch.stack(active_parts).mean().item())
            return loss_total

        selector_optimizer.step(selector_closure)
        selector_stage_time_sec = float(time.perf_counter() - selector_t0)

        with torch.no_grad():
            logits_check = model(meta_batch)
            soft_check = torch.softmax(logits_check / max(GUMBEL_TAU, NUMERIC_EPS), dim=-1)
            st_check = hard_onehot + soft_check - soft_check.detach()
            masks_consistent = bool(torch.equal(st_check.argmax(dim=-1), sampled_actions))

        action_counts = np.bincount(actions_np.reshape(-1), minlength=a).astype(int)
        unique_candidates = int(np.unique(actions_np, axis=0).shape[0])

        logs.append(
            {
                "step": step,
                "lambda_penalty": lambda_penalty,
                "beta": None,
                "loss": float(closure_state["total"]),
                "policy_loss": None,
                "entropy": None,
                "lr": float(selector_optimizer.param_groups[0]["lr"]),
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
                "selector_loss_total": float(closure_state["total"]),
                "loss_clf": float(closure_state["clf"]),
                "loss_sparse": float(closure_state["sparse"]),
                "loss_corr": float(closure_state["corr"]),
                "loss_stat": float(closure_state["stat"]),
                "active_features_mean": float(closure_state["active_mean"]),
                "heads_bce_mean": float(np.mean(head_losses)),
                "heads_bce_std": float(np.std(head_losses)),
                "heads_auc_mean": float(np.mean(head_aucs)),
                "heads_auc_std": float(np.std(head_aucs)),
                "candidate_unique_count": unique_candidates,
                "selector_masks_consistent": masks_consistent,
                "heads_stage_time_sec": heads_stage_time_sec,
                "selector_stage_time_sec": selector_stage_time_sec,
                "step_time_sec": float(time.perf_counter() - step_t0),
                "device": str(device),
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
    device = next(model.parameters()).device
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
    out_dir = Path("results/transformer_e2e")
    out_dir.mkdir(parents=True, exist_ok=True)

    logs_df = pd.DataFrame(logs)
    logs_df.to_csv(out_dir / "transformer_policy_training_log.csv", index=False)

    summary = {
        "config": {
            "seed": SEED,
            "cv_splits": CV_SPLITS,
            "train_steps": TRAIN_STEPS,
            "batch_size": BATCH_SIZE,
            "device": DEVICE,
            "lambda_values": list(map(float, LAMBDA_VALUES)),
            "lambda_sparse": float(LAMBDA_SPARSE),
            "lambda_corr": float(LAMBDA_CORR),
            "lambda_stat": float(LAMBDA_STAT),
            "gumbel_tau": float(GUMBEL_TAU),
            "corr_tau": float(CORR_TAU),
            "z_threshold": float(Z_THRESHOLD),
            "numeric_eps": float(NUMERIC_EPS),
            "head_lbfgs_max_iter": int(HEAD_LBFGS_MAX_ITER),
            "selector_lbfgs_max_iter": int(SELECTOR_LBFGS_MAX_ITER),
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

