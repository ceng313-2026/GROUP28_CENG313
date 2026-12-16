import json
from typing import Tuple
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

TEXT_COLUMNS = ["prompt", "response_a", "response_b"]
TARGET_COLUMNS = ["winner_model_a", "winner_model_b", "winner_tie"]
LEAKAGE_COLUMNS = ["model_a", "model_b"]

LABEL_MAPPING = {
    "winner_model_a": 0,
    "winner_model_b": 1,
    "winner_tie": 2,
}

SWAP_TARGET_MAPPING = {
    0: 1,
    1: 0,
    2: 2,
}


def safe_join_turns(turns: list, sep: str = "\n\n") -> str:
    """Konuşma turlarını None değerlerde hata vermeden tek metne birleştirir."""
    return sep.join(t.strip() if isinstance(t, str) else "" for t in turns)


def get_last_turn(turns: list) -> str:
    """Konuşmadaki son geçerli turu döndürür."""
    if not turns:
        return ""
    last = turns[-1]
    return last.strip() if isinstance(last, str) else ""


def count_empty_or_null_turns(turns: list) -> int:
    """None veya sadece boşluktan oluşan tur sayısını hesaplar."""
    return sum(1 for t in turns if t is None or (isinstance(t, str) and t.strip() == ""))


def prepare_dataframe(df: pd.DataFrame, is_train: bool = True) -> pd.DataFrame:
    """
    Ham Kaggle veri çerçevesini (train veya test) temizler, JSON turlarını çözer,
    sızıntı yaratabilecek sütunları kaldırır ve hedef/grup sütunlarını oluşturur.
    """
    out = df.copy()
    out = out.drop(columns=LEAKAGE_COLUMNS, errors="ignore")

    for col in TEXT_COLUMNS:
        turns_series = out[col].apply(json.loads)
        out[f"{col}_turns"] = turns_series
        out[f"{col}_turn_count"] = turns_series.str.len()
        out[f"{col}_text"] = turns_series.apply(safe_join_turns)
        out[f"{col}_last"] = turns_series.apply(get_last_turn)
        out[f"{col}_null_count"] = turns_series.apply(count_empty_or_null_turns)

    if is_train:
        targets = out[TARGET_COLUMNS]
        valid_targets = targets.isin([0, 1]).all(axis=1) & targets.sum(axis=1).eq(1)
        if not valid_targets.all():
            raise ValueError("Geçersiz hedef etiketleri tespit edildi.")

        out["target"] = targets.idxmax(axis=1).map(LABEL_MAPPING).astype(int)
        out["prompt_group"] = out["prompt_turns"].apply(json.dumps)

    return out


def get_train_valid_split(
    prepared_df: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    1. ödevle birebir aynı GroupShuffleSplit bölünmesini uygular.
    Aynı prompt_group hiçbir zaman hem eğitimde hem doğrulamada yer almaz.
    """
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=test_size, random_state=random_state
    )
    train_idx, val_idx = next(
        splitter.split(prepared_df, groups=prepared_df["prompt_group"])
    )

    train_part = prepared_df.iloc[train_idx].reset_index(drop=True)
    valid_part = prepared_df.iloc[val_idx].reset_index(drop=True)
    return train_part, valid_part


def swap_ab_dataframe(df: pd.DataFrame, is_train: bool = True) -> pd.DataFrame:
    """
    Response A ve Response B ile ilgili tüm sütunların yerini değiştirir.
    is_train=True ise hedef etikette 0 <-> 1 takası yapar, 2 (beraberlik) sabit kalır.
    """
    swapped = df.copy()

    suffixes = ["", "_turns", "_turn_count", "_text", "_last", "_null_count"]
    for suffix in suffixes:
        col_a = f"response_a{suffix}"
        col_b = f"response_b{suffix}"
        if col_a in swapped.columns and col_b in swapped.columns:
            swapped[col_a] = df[col_b].values
            swapped[col_b] = df[col_a].values

    if is_train and "target" in swapped.columns:
        swapped["target"] = df["target"].map(SWAP_TARGET_MAPPING).astype(int)
        if "winner_model_a" in swapped.columns and "winner_model_b" in swapped.columns:
            swapped["winner_model_a"] = df["winner_model_b"].values
            swapped["winner_model_b"] = df["winner_model_a"].values

    return swapped


def augment_with_ab_swap(train_part: pd.DataFrame) -> pd.DataFrame:
    """
    Sadece eğitim kümesine A/B swap veri artırma uygular ve orijinalle birleştirir.
    """
    swapped_train = swap_ab_dataframe(train_part, is_train=True)
    augmented = pd.concat([train_part, swapped_train], ignore_index=True)
    return augmented
