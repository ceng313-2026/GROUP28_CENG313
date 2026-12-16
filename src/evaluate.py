import os
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import minimize
from sklearn.metrics import log_loss, accuracy_score, f1_score, confusion_matrix

CLASS_NAMES = ["Model A (0)", "Model B (1)", "Beraberlik (2)"]


def compute_metrics(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, float]:
    probs = np.clip(probs, 1e-15, 1.0 - 1e-15)
    probs = probs / probs.sum(axis=1, keepdims=True)
    preds = np.argmax(probs, axis=1)
    return {
        "Log Loss": round(float(log_loss(y_true, probs)), 4),
        "Accuracy (%)": round(float(accuracy_score(y_true, preds)) * 100, 2),
        "Macro-F1": round(float(f1_score(y_true, preds, average="macro")), 4),
    }


def optimize_ensemble_weights(
    y_true: np.ndarray,
    prob_list: List[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    SLSQP optimizasyonu ile doğrulama seti Log Loss değerini en aza indiren
    negatif olmayan ve toplamı 1 olan model ağırlıklarını bulur.
    """
    n_models = len(prob_list)
    init_weights = np.ones(n_models) / n_models

    def loss_func(weights: np.ndarray) -> float:
        blended = sum(w * p for w, p in zip(weights, prob_list))
        blended = blended / blended.sum(axis=1, keepdims=True)
        return float(log_loss(y_true, blended))

    constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    bounds = [(0.0, 1.0)] * n_models

    result = minimize(
        loss_func,
        init_weights,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
    )
    best_weights = result.x / np.sum(result.x)
    best_probs = sum(w * p for w, p in zip(best_weights, prob_list))
    best_probs = best_probs / best_probs.sum(axis=1, keepdims=True)
    return best_weights, best_probs


def plot_model_comparison(comparison_df: pd.DataFrame, save_path: str) -> None:
    plt.figure(figsize=(10, 4.5))
    colors = ["#95a5a6"] + ["#3498db"] * (len(comparison_df) - 2) + ["#2ecc71"]
    bars = plt.barh(comparison_df["Model / Deney"], comparison_df["Log Loss"], color=colors)
    plt.gca().invert_yaxis()
    plt.xlabel("Doğrulama Log Loss (Daha Düşük = Daha İyi)")
    plt.title("Ödev 1 Baseline vs. Ödev 2 Önerilen Çözüm Aşamaları (Log Loss)")
    plt.xlim(min(comparison_df["Log Loss"]) - 0.03, max(comparison_df["Log Loss"]) + 0.03)

    for bar, val in zip(bars, comparison_df["Log Loss"]):
        plt.text(val + 0.002, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", fontsize=9, fontweight="bold")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()


def plot_confusion_matrices(
    y_true: np.ndarray,
    baseline_probs: np.ndarray,
    final_probs: np.ndarray,
    save_path: str,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    for ax, probs, title in [
        (axes[0], baseline_probs, "Ödev 1 Baseline (DummyClassifier)"),
        (axes[1], final_probs, "Ödev 2 Önerilen Çözüm (Final Ensemble)"),
    ]:
        preds = np.argmax(probs, axis=1)
        cm = confusion_matrix(y_true, preds)
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=CLASS_NAMES,
            yticklabels=CLASS_NAMES,
            ax=ax,
            cbar=False,
        )
        ax.set_title(title)
        ax.set_xlabel("Tahmin Edilen Sınıf")
        ax.set_ylabel("Gerçek Sınıf")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()


def plot_feature_importance(feat_imp_df: pd.DataFrame, save_path: str, top_n: int = 15) -> None:
    top_df = feat_imp_df.head(top_n).iloc[::-1]
    plt.figure(figsize=(9, 5))
    plt.barh(top_df["feature"], top_df["importance"], color="#2b7bba")
    plt.xlabel("Bölünme Önemi (Split Importance)")
    plt.title(f"LightGBM En Önemli İlk {top_n} Özellik")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()


def run_error_analysis(
    valid_df: pd.DataFrame,
    y_true: np.ndarray,
    final_probs: np.ndarray,
    top_k: int = 8,
) -> pd.DataFrame:
    """En yüksek Log Loss üreten doğrulama örneklerini analiz tablosu olarak döndürür."""
    probs_clipped = np.clip(final_probs, 1e-15, 1.0 - 1e-15)
    sample_losses = -np.log(probs_clipped[np.arange(len(y_true)), y_true])
    preds = np.argmax(final_probs, axis=1)

    err_df = pd.DataFrame({
        "id": valid_df["id"].values,
        "turns": valid_df["prompt_turn_count"].values,
        "words_a": valid_df["response_a_text"].str.split().str.len().values,
        "words_b": valid_df["response_b_text"].str.split().str.len().values,
        "gercek": [CLASS_NAMES[i] for i in y_true],
        "tahmin": [CLASS_NAMES[i] for i in preds],
        "p_A": np.round(final_probs[:, 0], 3),
        "p_B": np.round(final_probs[:, 1], 3),
        "p_Tie": np.round(final_probs[:, 2], 3),
        "sample_loss": np.round(sample_losses, 4),
        "prompt_ozet": valid_df["prompt_text"].str.slice(0, 90).str.replace("\n", " ") + "...",
    })

    return err_df.sort_values("sample_loss", ascending=False).head(top_k).reset_index(drop=True)
