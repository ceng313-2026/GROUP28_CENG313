from typing import Dict, Tuple
import numpy as np
import pandas as pd
import lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.metrics import log_loss, accuracy_score, f1_score


def apply_tta(probs_orig: np.ndarray, probs_swap: np.ndarray) -> np.ndarray:
    return 0.5 * probs_orig + 0.5 * probs_swap[:, [1, 0, 2]]


def evaluate_predictions(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, float]:
    preds = np.argmax(probs, axis=1)
    return {
        "log_loss": float(log_loss(y_true, probs)),
        "accuracy": float(accuracy_score(y_true, preds)),
        "macro_f1": float(f1_score(y_true, preds, average="macro")),
    }


def train_lightgbm_model(X_train, y_train, X_valid, y_valid, X_valid_swap, X_test, X_test_swap, random_state: int = 42):
    model = lgb.LGBMClassifier(
        objective="multiclass", num_class=3, n_estimators=2500, learning_rate=0.03,
        num_leaves=31, max_depth=6, min_child_samples=60, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.75, reg_alpha=1.0, reg_lambda=5.0, random_state=random_state, n_jobs=-1, verbose=-1
    )
    model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], eval_metric="multi_logloss", callbacks=[lgb.early_stopping(stopping_rounds=100, verbose=False)])
    val_probs_raw = model.predict_proba(X_valid)
    val_probs_tta = apply_tta(val_probs_raw, model.predict_proba(X_valid_swap))
    test_probs_tta = apply_tta(model.predict_proba(X_test), model.predict_proba(X_test_swap))
    return model, val_probs_raw, val_probs_tta, test_probs_tta


def train_catboost_model(X_train, y_train, X_valid, y_valid, X_valid_swap, X_test, X_test_swap, use_gpu: bool = False, random_state: int = 42):
    model = CatBoostClassifier(
        loss_function="MultiClass", eval_metric="MultiClass", iterations=2500, learning_rate=0.04,
        depth=6, l2_leaf_reg=6.0, random_seed=random_state, task_type="GPU" if use_gpu else "CPU", verbose=250
    )
    model.fit(X_train, y_train, eval_set=(X_valid, y_valid), early_stopping_rounds=120, verbose=250)
    val_probs_raw = model.predict_proba(X_valid)
    val_probs_tta = apply_tta(val_probs_raw, model.predict_proba(X_valid_swap))
    test_probs_tta = apply_tta(model.predict_proba(X_test), model.predict_proba(X_test_swap))
    return model, val_probs_raw, val_probs_tta, test_probs_tta
