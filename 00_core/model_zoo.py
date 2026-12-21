"""Model design matrices, estimator factories and grouped resampling helpers.

Shared by 04_modeling/03_train_cv.py, 05_transfer/04_transfer.py,
06_calibration/05_calibration.py and 07_figures_tables/06_figures.py.

Model matrix (feature blocks are defined in 03_features/feature_dictionary.md):
    B0  constant prevalence           (DummyClassifier)
    B1  distance + angle              (logistic)
    B2  B1 + body part + pressure + first touch (logistic)
    B3  provider xG                   (read-only column, never trained)
    M1  B2 + path blocks              (logistic)
    M1N M1 + direction n-grams        (logistic; order-information test)
    M1C M1 + context block            (logistic; secondary)
    M2  M1 features                   (HistGradientBoosting)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (GroupKFold, RandomizedSearchCV,
                                     StratifiedGroupKFold)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import FEATURES_DIR, INTERIM, TABLES, load_config  # noqa: E402

BLOCKS = json.loads((FEATURES_DIR / "feature_blocks.json").read_text(encoding="utf-8"))
BLOCK = BLOCKS["blocks"]

FEATURE_SETS: dict[str, list[str]] = {
    "B1": ["distance_goal", "angle_goal"],
    "B2": ["distance_goal", "angle_goal", "is_header", "is_other_body_part",
           "under_pressure", "first_time"],
}
FEATURE_SETS["M1"] = FEATURE_SETS["B2"] + [c for b in ("path_struct", "last_pass", "rhythm")
                                           for c in BLOCK[b]]
FEATURE_SETS["M1N"] = FEATURE_SETS["M1"] + BLOCK["seq_ngram"]
FEATURE_SETS["M1C"] = FEATURE_SETS["M1"] + BLOCK["context"]
FEATURE_SETS["M2"] = FEATURE_SETS["M1"]

LOGISTIC_MODELS = {"B1", "B2", "M1", "M1N", "M1C"}
GBM_MODELS = {"M2"}
ALL_MODELS = ["B0", "B1", "B2", "M1", "M1N", "M1C", "M2"]


def load_shots(sample: str = "open_play", cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    df = pd.read_parquet(INTERIM / "features.parquet")
    if sample == "open_play":
        df = df[df["is_open_play"] == 1].copy()
    elif sample == "all":
        pass
    else:
        raise ValueError(sample)
    df = df.sort_values(["match_id", "shot_index"]).reset_index(drop=True)
    df["match_id"] = df["match_id"].astype(str)
    return df


def design_matrix(df: pd.DataFrame, name: str) -> np.ndarray:
    if name == "B0":  # constant model: any single column keeps the array shape valid
        return df[["distance_goal"]].astype("float32").to_numpy()
    if name == "B3":
        return df[["statsbomb_xg"]].astype("float32").to_numpy()
    cols = FEATURE_SETS[name]
    X = df[cols].astype("float32")
    return X.to_numpy()


# --------------------------------------------------------------------------- #
# estimators
# --------------------------------------------------------------------------- #
def make_estimator(name: str, params: dict | None = None, seed: int = 20261212):
    p = params or {}
    if name == "B0":
        return DummyClassifier(strategy="prior")
    if name in ("B1", "B2", "M1", "M1N", "M1C"):
        return Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(C=float(p.get("C", 1.0)), max_iter=3000,
                                       solver="lbfgs", random_state=seed)),
        ])
    if name == "M2":
        return Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("clf", HistGradientBoostingClassifier(
                learning_rate=float(p.get("learning_rate", 0.05)),
                max_leaf_nodes=int(p.get("max_leaf_nodes", 31)),
                l2_regularization=float(p.get("l2_regularization", 1.0)),
                max_iter=int(p.get("max_iter", 300)),
                early_stopping=True, validation_fraction=0.1,
                n_iter_no_change=25, random_state=seed)),
        ])
    raise ValueError(name)


def param_space(name: str, cfg: dict) -> dict:
    """Search space with pipeline-prefixed names (estimator step is called 'clf')."""
    g = cfg["cv"]["hyperparameter_grid"]
    if name in ("B1", "B2", "M1", "M1N", "M1C"):
        return {"clf__C": g["logistic_C"]}
    if name == "M2":
        return {"clf__learning_rate": g["gbm_learning_rate"],
                "clf__max_leaf_nodes": g["gbm_max_leaf_nodes"],
                "clf__l2_regularization": g["gbm_l2_regularization"],
                "clf__max_iter": g["gbm_max_iter"]}
    return {}


def strip_prefix(params: dict) -> dict:
    return {k.replace("clf__", ""): v for k, v in params.items()}


def make_search(name: str, cfg: dict, seed: int, n_iter: int) -> RandomizedSearchCV:
    sp = param_space(name, cfg)
    inner = GroupKFold(n_splits=cfg["cv"]["inner_folds"])
    return RandomizedSearchCV(
        make_estimator(name, seed=seed), param_distributions=sp,
        n_iter=min(n_iter, int(np.prod([len(v) for v in sp.values()]) or 1)),
        scoring="neg_log_loss", cv=inner, random_state=seed, refit=False, n_jobs=1,
    )


# --------------------------------------------------------------------------- #
# resampling
# --------------------------------------------------------------------------- #
def outer_splitter(n_splits: int, seed: int):
    return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def oof_predict(name: str, df: pd.DataFrame, y: np.ndarray, params: dict,
                n_splits: int, seed: int) -> np.ndarray:
    """Single-level grouped CV out-of-fold predictions."""
    X = design_matrix(df, name)
    groups = df["match_id"].to_numpy()
    oof = np.full(len(df), np.nan)
    splitter = outer_splitter(n_splits, seed)
    for tr, te in splitter.split(X, y, groups):
        est = make_estimator(name, params, seed)
        est.fit(X[tr], y[tr])
        oof[te] = est.predict_proba(X[te])[:, 1]
    return oof


def nested_oof(name: str, df: pd.DataFrame, y: np.ndarray, cfg: dict,
               seed: int, n_iter: int = 6) -> tuple[np.ndarray, list[dict]]:
    """Nested grouped CV: hyperparameters chosen strictly inside each outer train."""
    X = design_matrix(df, name)
    groups = df["match_id"].to_numpy()
    oof = np.full(len(df), np.nan)
    chosen: list[dict] = []
    splitter = outer_splitter(cfg["cv"]["outer_folds"], seed)
    for k, (tr, te) in enumerate(splitter.split(X, y, groups), 1):
        if name == "B0":
            params = {}
        else:
            search = make_search(name, cfg, seed + k, n_iter)
            search.fit(X[tr], y[tr], groups=groups[tr])
            params = strip_prefix(search.best_params_)
        est = make_estimator(name, params, seed)
        est.fit(X[tr], y[tr])
        oof[te] = est.predict_proba(X[te])[:, 1]
        chosen.append({"fold": k, "params": params})
        print(f"  [{name}] outer fold {k}: {params}", flush=True)
    return oof, chosen


# --------------------------------------------------------------------------- #
# style-confound test: add competition / team fixed effects
# --------------------------------------------------------------------------- #
def fixed_effect_frame(df: pd.DataFrame, top_teams_min: int = 150) -> pd.DataFrame:
    """One-hot competition plus team dummies (rare teams pooled)."""
    counts = df["team_id"].value_counts()
    keep = set(counts[counts >= top_teams_min].index)
    fe = pd.DataFrame({
        "fe_comp": df["competition_key"].astype(str),
        "fe_team": np.where(df["team_id"].isin(keep), df["team_id"].astype(str), "other"),
    })
    return fe


def make_fe_estimator(seed: int, num_cols: list[str], C: float = 1.0,
                      include_team: bool = True) -> Pipeline:
    """Numeric features (imputed + scaled) plus competition/team dummies."""
    transformers = [
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), num_cols),
        ("comp", OneHotEncoder(handle_unknown="ignore", min_frequency=50), ["fe_comp"]),
    ]
    if include_team:
        transformers.append(
            ("team", OneHotEncoder(handle_unknown="ignore", min_frequency=50), ["fe_team"]))
    return Pipeline([
        ("prep", ColumnTransformer(transformers)),
        ("clf", LogisticRegression(C=C, max_iter=4000, solver="lbfgs", random_state=seed)),
    ])


def oof_with_fe(df: pd.DataFrame, base_features: list[str], y: np.ndarray,
                n_splits: int, seed: int, C: float = 1.0,
                include_team: bool = True) -> np.ndarray:
    """OOF predictions for M1 features + fixed effects (style confound check)."""
    fe = fixed_effect_frame(df)
    X = pd.concat([df[base_features].reset_index(drop=True), fe], axis=1)
    groups = df["match_id"].to_numpy()
    oof = np.full(len(df), np.nan)
    for tr, te in outer_splitter(n_splits, seed).split(X, y, groups):
        est = make_fe_estimator(seed, base_features, C, include_team=include_team)
        est.fit(X.iloc[tr], y[tr])
        oof[te] = est.predict_proba(X.iloc[te])[:, 1]
    return oof
