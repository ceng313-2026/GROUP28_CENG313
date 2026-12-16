import re
from typing import Tuple
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

REFUSAL_PATTERNS = (
    "as an ai",
    "as a language model",
    "i cannot ",
    "i can't ",
    "i am unable to",
    "i'm sorry, but",
    "i apologize, but",
)


def _count_bullets(text: str) -> int:
    return len(re.findall(r"(?m)^\s*(?:[-*•]|\d+\.)\s+", text))


def _count_headings(text: str) -> int:
    return len(re.findall(r"(?m)^#{1,6}\s+", text))


def _count_refusals(text: str) -> int:
    lower = text.lower()
    return sum(lower.count(pat) for pat in REFUSAL_PATTERNS)


def extract_tabular_features(df: pd.DataFrame) -> pd.DataFrame:
    feats = pd.DataFrame(index=df.index)
    feats["prompt_turn_count"] = df["prompt_turn_count"].astype(np.float32)
    feats["resp_a_null_count"] = df["response_a_null_count"].astype(np.float32)
    feats["resp_b_null_count"] = df["response_b_null_count"].astype(np.float32)
    feats["null_count_diff_ab"] = feats["resp_a_null_count"] - feats["resp_b_null_count"]

    p_char = df["prompt_text"].str.len().astype(np.float32)
    a_char = df["response_a_text"].str.len().astype(np.float32)
    b_char = df["response_b_text"].str.len().astype(np.float32)

    p_word = df["prompt_text"].str.split().str.len().astype(np.float32)
    a_word = df["response_a_text"].str.split().str.len().astype(np.float32)
    b_word = df["response_b_text"].str.split().str.len().astype(np.float32)

    feats["p_char_len"] = p_char
    feats["a_char_len"] = a_char
    feats["b_char_len"] = b_char
    feats["char_diff_ab"] = a_char - b_char
    feats["abs_char_diff_ab"] = np.abs(a_char - b_char)
    feats["char_ratio_ab"] = (a_char + 1.0) / (b_char + 1.0)

    feats["p_word_len"] = p_word
    feats["a_word_len"] = a_word
    feats["b_word_len"] = b_word
    feats["word_diff_ab"] = a_word - b_word
    feats["abs_word_diff_ab"] = np.abs(a_word - b_word)
    feats["word_ratio_ab"] = (a_word + 1.0) / (b_word + 1.0)

    feats["a_to_p_word_ratio"] = (a_word + 1.0) / (p_word + 1.0)
    feats["b_to_p_word_ratio"] = (b_word + 1.0) / (p_word + 1.0)
    feats["a_is_empty"] = (a_char == 0).astype(np.float32)
    feats["b_is_empty"] = (b_char == 0).astype(np.float32)

    turns_safe = np.maximum(feats["prompt_turn_count"], 1.0)
    feats["a_words_per_turn"] = a_word / turns_safe
    feats["b_words_per_turn"] = b_word / turns_safe
    feats["words_per_turn_diff_ab"] = feats["a_words_per_turn"] - feats["b_words_per_turn"]

    a_last_word = df["response_a_last"].str.split().str.len().astype(np.float32)
    b_last_word = df["response_b_last"].str.split().str.len().astype(np.float32)
    feats["a_last_word_len"] = a_last_word
    feats["b_last_word_len"] = b_last_word
    feats["last_word_diff_ab"] = a_last_word - b_last_word
    feats["last_abs_word_diff_ab"] = np.abs(a_last_word - b_last_word)
    feats["last_word_ratio_ab"] = (a_last_word + 1.0) / (b_last_word + 1.0)

    a_nl = df["response_a_text"].str.count("\n").astype(np.float32)
    b_nl = df["response_b_text"].str.count("\n").astype(np.float32)
    feats["a_newlines"] = a_nl
    feats["b_newlines"] = b_nl
    feats["newlines_diff_ab"] = a_nl - b_nl

    a_code = (df["response_a_text"].str.count("```") // 2).astype(np.float32)
    b_code = (df["response_b_text"].str.count("```") // 2).astype(np.float32)
    feats["a_code_blocks"] = a_code
    feats["b_code_blocks"] = b_code
    feats["code_blocks_diff_ab"] = a_code - b_code

    a_bold = (df["response_a_text"].str.count(r"\*\*") // 2).astype(np.float32)
    b_bold = (df["response_b_text"].str.count(r"\*\*") // 2).astype(np.float32)
    feats["a_bold"] = a_bold
    feats["b_bold"] = b_bold
    feats["bold_diff_ab"] = a_bold - b_bold

    a_bullets = df["response_a_text"].apply(_count_bullets).astype(np.float32)
    b_bullets = df["response_b_text"].apply(_count_bullets).astype(np.float32)
    feats["a_bullets"] = a_bullets
    feats["b_bullets"] = b_bullets
    feats["bullets_diff_ab"] = a_bullets - b_bullets

    a_headings = df["response_a_text"].apply(_count_headings).astype(np.float32)
    b_headings = df["response_b_text"].apply(_count_headings).astype(np.float32)
    feats["headings_diff_ab"] = a_headings - b_headings

    a_qmark = df["response_a_text"].str.count(r"\?").astype(np.float32)
    b_qmark = df["response_b_text"].str.count(r"\?").astype(np.float32)
    feats["qmark_diff_ab"] = a_qmark - b_qmark

    a_refusal = df["response_a_text"].apply(_count_refusals).astype(np.float32)
    b_refusal = df["response_b_text"].apply(_count_refusals).astype(np.float32)
    feats["a_refusals"] = a_refusal
    feats["b_refusals"] = b_refusal
    feats["refusals_diff_ab"] = a_refusal - b_refusal
    return feats


class TfidfSimilarityExtractor:
    def __init__(self, max_features_full: int = 25000, max_features_last: int = 15000):
        self.vec_full = TfidfVectorizer(max_features=max_features_full, ngram_range=(1, 2), sublinear_tf=True, dtype=np.float32)
        self.vec_last = TfidfVectorizer(max_features=max_features_last, ngram_range=(1, 2), sublinear_tf=True, dtype=np.float32)

    def fit(self, train_df: pd.DataFrame) -> "TfidfSimilarityExtractor":
        full_corpus = pd.concat([train_df["prompt_text"], train_df["response_a_text"], train_df["response_b_text"]], ignore_index=True)
        last_corpus = pd.concat([train_df["prompt_last"], train_df["response_a_last"], train_df["response_b_last"]], ignore_index=True)
        self.vec_full.fit(full_corpus)
        self.vec_last.fit(last_corpus)
        return self

    @staticmethod
    def _row_cosine(mat1, mat2) -> np.ndarray:
        return np.asarray(mat1.multiply(mat2).sum(axis=1), dtype=np.float32).ravel()

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        sim = pd.DataFrame(index=df.index)
        p_full, a_full, b_full = self.vec_full.transform(df["prompt_text"]), self.vec_full.transform(df["response_a_text"]), self.vec_full.transform(df["response_b_text"])
        sim["tfidf_cos_pa"] = self._row_cosine(p_full, a_full)
        sim["tfidf_cos_pb"] = self._row_cosine(p_full, b_full)
        sim["tfidf_cos_pa_pb_diff"] = sim["tfidf_cos_pa"] - sim["tfidf_cos_pb"]
        sim["tfidf_cos_ab"] = self._row_cosine(a_full, b_full)

        p_last, a_last, b_last = self.vec_last.transform(df["prompt_last"]), self.vec_last.transform(df["response_a_last"]), self.vec_last.transform(df["response_b_last"])
        sim["tfidf_last_cos_pa"] = self._row_cosine(p_last, a_last)
        sim["tfidf_last_cos_pb"] = self._row_cosine(p_last, b_last)
        sim["tfidf_last_cos_pa_pb_diff"] = sim["tfidf_last_cos_pa"] - sim["tfidf_last_cos_pb"]
        sim["tfidf_last_cos_ab"] = self._row_cosine(a_last, b_last)
        return sim


def build_feature_matrices(train_part, train_aug, valid_part, valid_swap, test_df, test_swap):
    tfidf_ext = TfidfSimilarityExtractor().fit(train_part)
    def _make(df_split):
        return pd.concat([extract_tabular_features(df_split), tfidf_ext.transform(df_split)], axis=1)
    return _make(train_aug), _make(valid_part), _make(valid_swap), _make(test_df), _make(test_swap)
