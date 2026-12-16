import os
from typing import Dict, List
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_cosine_schedule_with_warmup
from sklearn.metrics import log_loss, accuracy_score, f1_score
from tqdm.auto import tqdm


def _head_tail_slice(token_ids: List[int], max_tokens: int) -> List[int]:
    """Metin bütçeyi aşıyorsa ilk yarısını ve son yarısını koruyarak kırpar."""
    if len(token_ids) <= max_tokens:
        return token_ids
    head = max_tokens // 2
    tail = max_tokens - head
    return token_ids[:head] + token_ids[-tail:]


class PairwisePreferenceDataset(Dataset):
    """
    [CLS] Prompt [SEP] Response A [SEP] Response B [SEP] yapısında
    bölüm bazlı token bütçesi uygulayan veri kümesi.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        tokenizer,
        is_train: bool = True,
        prompt_budget: int = 96,
        resp_budget: int = 144,
    ):
        self.labels = df["target"].to_numpy(dtype=np.int64) if is_train else None
        self.cls_id = tokenizer.cls_token_id
        self.sep_id = tokenizer.sep_token_id

        prompts = df["prompt_text"].tolist()
        resps_a = df["response_a_text"].tolist()
        resps_b = df["response_b_text"].tolist()

        p_enc = tokenizer(prompts, add_special_tokens=False, truncation=False)["input_ids"]
        a_enc = tokenizer(resps_a, add_special_tokens=False, truncation=False)["input_ids"]
        b_enc = tokenizer(resps_b, add_special_tokens=False, truncation=False)["input_ids"]

        self.samples: List[List[int]] = []
        for p_ids, a_ids, b_ids in zip(p_enc, a_enc, b_enc):
            p_cut = _head_tail_slice(p_ids, prompt_budget)
            a_cut = _head_tail_slice(a_ids, resp_budget)
            b_cut = _head_tail_slice(b_ids, resp_budget)
            seq = [self.cls_id] + p_cut + [self.sep_id] + a_cut + [self.sep_id] + b_cut + [self.sep_id]
            self.samples.append(seq)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        if self.labels is not None:
            return self.samples[idx], int(self.labels[idx])
        return self.samples[idx], None


def make_collate_fn(pad_token_id: int):
    def collate_fn(batch):
        max_len = max(len(item[0]) for item in batch)
        input_ids = []
        attention_mask = []
        labels = []
        has_labels = batch[0][1] is not None

        for seq, label in batch:
            pad_len = max_len - len(seq)
            input_ids.append(seq + [pad_token_id] * pad_len)
            attention_mask.append([1] * len(seq) + [0] * pad_len)
            if has_labels:
                labels.append(label)

        out = {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }
        if has_labels:
            out["labels"] = torch.tensor(labels, dtype=torch.long)
        return out

    return collate_fn


@torch.no_grad()
def predict_probs(model, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    all_probs = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            probs = torch.softmax(logits.float(), dim=-1)
        all_probs.append(probs.cpu().numpy())
    return np.vstack(all_probs)


def apply_tta(probs_orig: np.ndarray, probs_swap: np.ndarray) -> np.ndarray:
    return 0.5 * probs_orig + 0.5 * probs_swap[:, [1, 0, 2]]


def train_and_evaluate_deberta(
    train_aug: pd.DataFrame,
    valid_part: pd.DataFrame,
    valid_swap: pd.DataFrame,
    test_df: pd.DataFrame,
    test_swap: pd.DataFrame,
    out_dir: str,
    model_name: str = "roberta-base",
    epochs: int = 1,
    batch_size: int = 32,
    grad_accum_steps: int = 1,
    lr: float = 2e-5,
    seed: int = 42,
) -> Dict[str, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Tokenizer ve {model_name} yükleniyor...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=3)
    model.to(device)

    print("Veri kümeleri tokenleştiriliyor (Head+Tail truncation)...")
    train_ds = PairwisePreferenceDataset(train_aug, tokenizer, is_train=True)
    valid_ds = PairwisePreferenceDataset(valid_part, tokenizer, is_train=False)
    valid_swap_ds = PairwisePreferenceDataset(valid_swap, tokenizer, is_train=False)
    test_ds = PairwisePreferenceDataset(test_df, tokenizer, is_train=False)
    test_swap_ds = PairwisePreferenceDataset(test_swap, tokenizer, is_train=False)

    collate = make_collate_fn(tokenizer.pad_token_id)
    # num_workers=0 Colab multiprocessing kilitlenmesini önler
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate, num_workers=0, pin_memory=True)
    valid_loader = DataLoader(valid_ds, batch_size=batch_size * 2, shuffle=False, collate_fn=collate, num_workers=0, pin_memory=True)
    valid_swap_loader = DataLoader(valid_swap_ds, batch_size=batch_size * 2, shuffle=False, collate_fn=collate, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size * 2, shuffle=False, collate_fn=collate, num_workers=0)
    test_swap_loader = DataLoader(test_swap_ds, batch_size=batch_size * 2, shuffle=False, collate_fn=collate, num_workers=0)

    y_valid = valid_part["target"].to_numpy()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = (len(train_loader) // grad_accum_steps) * epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=int(total_steps * 0.1), num_training_steps=total_steps
    )
    scaler = torch.amp.GradScaler("cuda")

    best_loss = float("inf")
    best_metrics: Dict[str, float] = {}
    mid_step = len(train_loader) // 2

    def _run_validation(tag: str):
        nonlocal best_loss, best_metrics
        val_raw = predict_probs(model, valid_loader, device)
        val_swap_p = predict_probs(model, valid_swap_loader, device)
        val_tta = apply_tta(val_raw, val_swap_p)

        raw_loss = float(log_loss(y_valid, val_raw))
        tta_loss = float(log_loss(y_valid, val_tta))
        tta_preds = np.argmax(val_tta, axis=1)
        tta_acc = float(accuracy_score(y_valid, tta_preds))
        tta_f1 = float(f1_score(y_valid, tta_preds, average="macro"))

        print(
            f"\n[{tag}] Val Log Loss (Ham): {raw_loss:.4f} | "
            f"Val Log Loss (TTA): {tta_loss:.4f} | Accuracy: {tta_acc*100:.2f}% | Macro-F1: {tta_f1:.4f}"
        )

        if tta_loss < best_loss:
            best_loss = tta_loss
            best_metrics = {
                "raw_log_loss": raw_loss,
                "tta_log_loss": tta_loss,
                "accuracy": tta_acc,
                "macro_f1": tta_f1,
            }
            test_raw = predict_probs(model, test_loader, device)
            test_swap_p = predict_probs(model, test_swap_loader, device)
            test_tta = apply_tta(test_raw, test_swap_p)

            np.save(os.path.join(out_dir, "val_probs_deb_raw.npy"), val_raw)
            np.save(os.path.join(out_dir, "val_probs_deb_tta.npy"), val_tta)
            np.save(os.path.join(out_dir, "test_probs_deb_tta.npy"), test_tta)
            print(f"-> En iyi model tahminleri Drive'a kaydedildi (Log Loss: {best_loss:.4f}).")
        model.train()

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        running_loss = 0.0

        pbar = tqdm(enumerate(train_loader, start=1), total=len(train_loader), desc=f"Epoch {epoch}/{epochs}")
        for step, batch in pbar:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.float16):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss / grad_accum_steps

            scaler.scale(loss).backward()
            running_loss += loss.item() * grad_accum_steps

            if step % grad_accum_steps == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()

            if step % 200 == 0:
                pbar.set_postfix({"train_loss": f"{running_loss / step:.4f}"})

            if step == mid_step:
                _run_validation(f"Epoch {epoch} - Ara Kayıt (%50)")

        _run_validation(f"Epoch {epoch} - Tamamlandı")

    return best_metrics
