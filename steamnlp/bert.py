"""DistilBERT utilities: head + tail truncation, length-sorted batches,
frozen review embeddings, zero-shot sentiment scores and fine-tuning.

Runs on CPU. Batches are padded only to their longest review and grouped
by length, which keeps CPU time and memory low.
"""
import os
os.environ.setdefault("USE_TF", "0")      # skip TensorFlow when transformers loads

import time

import numpy as np
import pandas as pd

BASE_MODEL = "distilbert-base-uncased"
SST2_MODEL = "distilbert-base-uncased-finetuned-sst-2-english"


# Encoding

def head_tail_ids(tok, texts, max_length=256, head=64):
    """Token ids per text with [CLS]/[SEP]. Long texts keep the first `head`
    tokens and the last (max_length - 2 - head) tokens (Sun et al., 2019)."""
    tail = max_length - 2 - head
    raw = tok(list(map(str, texts)), add_special_tokens=False, truncation=False,
              verbose=False)["input_ids"]
    out = []
    for ids in raw:
        if len(ids) > max_length - 2:
            ids = ids[:head] + ids[-tail:]
        out.append(tok.build_inputs_with_special_tokens(ids))
    return out


def length_batches(ids_list, batch_size, shuffle=False, seed=0):
    """Index batches of similar length. shuffle=True randomises batch order (training)."""
    order = np.argsort([len(x) for x in ids_list], kind="stable")
    batches = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
    if shuffle:
        np.random.default_rng(seed).shuffle(batches)
    return batches


def collate(ids_list, idx, pad_id):
    """Pad one batch to its longest member; returns (input_ids, attention_mask) tensors."""
    import torch
    seqs = [ids_list[i] for i in idx]
    width = max(map(len, seqs))
    ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for r, s in enumerate(seqs):
        ids[r, :len(s)] = torch.tensor(s, dtype=torch.long)
        mask[r, :len(s)] = 1
    return ids, mask


def _progress(done, total, start, label):
    rate = (time.time() - start) / max(done, 1)
    print(f"\r{label}: {done}/{total} | elapsed {(time.time() - start) / 60:.1f} min | "
          f"left ~{rate * (total - done) / 60:.1f} min", end="", flush=True)


# Frozen embeddings

def embed(texts, model_name=BASE_MODEL, max_length=256, head=64, batch_size=16, label="embedding"):
    """Mean-pooled last-layer DistilBERT vectors (no training). Returns (n, 768) array."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).eval()
    ids_list = head_tail_ids(tok, texts, max_length, head)
    out = np.zeros((len(ids_list), model.config.dim), dtype=np.float32)
    batches, start = length_batches(ids_list, batch_size), time.time()
    with torch.no_grad():
        for b, idx in enumerate(batches, 1):
            ids, mask = collate(ids_list, idx, tok.pad_token_id)
            hidden = model(input_ids=ids, attention_mask=mask).last_hidden_state
            m = mask.unsqueeze(-1).float()
            out[idx] = ((hidden * m).sum(1) / m.sum(1)).numpy()
            _progress(b, len(batches), start, label)
    print()
    return out


# Zero-shot sentiment model

def class_scores(texts, model_name, max_length=256, head=64, batch_size=16,
                 negative_label="NEGATIVE", label="scoring", model=None, tok=None):
    """Probability of the negative class from a sequence classification model."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = tok or AutoTokenizer.from_pretrained(model_name)
    model = (model or AutoModelForSequenceClassification.from_pretrained(model_name)).eval()
    neg = {v.upper(): k for k, v in model.config.id2label.items()}.get(negative_label, 1)
    ids_list = head_tail_ids(tok, texts, max_length, head)
    out = np.zeros(len(ids_list), dtype=np.float32)
    batches, start = length_batches(ids_list, batch_size), time.time()
    with torch.no_grad():
        for b, idx in enumerate(batches, 1):
            ids, mask = collate(ids_list, idx, tok.pad_token_id)
            probs = torch.softmax(model(input_ids=ids, attention_mask=mask).logits, dim=-1)
            out[idx] = probs[:, neg].numpy()
            _progress(b, len(batches), start, label)
    print()
    return out


# Cache

def cached_arrays(path, compute):
    """Load arrays from an .npz file, or compute {name: array} and save it."""
    if path.exists():
        with np.load(path) as f:
            return {k: f[k] for k in f.files}
    arrays = compute()
    np.savez_compressed(path, **arrays)
    return arrays


def as_frame(arrays, frames):
    """Stack arrays from several sets into one DataFrame indexed by review_key."""
    return pd.concat([pd.DataFrame(arrays[name], index=df["review_key"].values)
                      for name, df in frames.items()])


# Fine-tuning

def negative_index(model):
    """Output index of the negative / Not Recommended class (1 unless the model names one)."""
    return {v.upper(): k for k, v in model.config.id2label.items()}.get("NEGATIVE", 1)


def fine_tune(train_texts, train_labels, model_name=BASE_MODEL, val_texts=None, val_labels=None,
              epochs=3, lr=2e-5, batch_size=8, max_length=256, head=64, weight_decay=0.01,
              warmup=0.1, max_grad_norm=1.0, seed=5851, label="fine-tune"):
    """Fine-tune a sequence classifier on reviews (label 1 = Not Recommended).

    With validation data, scores it after every epoch and keeps the weights of
    the best epoch (macro-F1, then ROC-AUC). Returns (model, tokenizer, history).
    """
    import copy
    import torch
    from sklearn.metrics import f1_score, roc_auc_score
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              get_linear_schedule_with_warmup)

    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    if "NEGATIVE" not in {v.upper() for v in model.config.id2label.values()}:
        model.config.id2label = {0: "POSITIVE", 1: "NEGATIVE"}
        model.config.label2id = {"POSITIVE": 0, "NEGATIVE": 1}
    neg = negative_index(model)
    y = np.asarray(train_labels).astype(int)
    targets = torch.tensor(np.where(y == 1, neg, 1 - neg), dtype=torch.long)

    ids_list = head_tail_ids(tok, train_texts, max_length, head)
    steps = epochs * int(np.ceil(len(ids_list) / batch_size))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = get_linear_schedule_with_warmup(opt, int(warmup * steps), steps)

    history, best, best_key = [], None, None
    for epoch in range(1, epochs + 1):
        model.train()
        batches, start, total = length_batches(ids_list, batch_size, shuffle=True, seed=seed + epoch), time.time(), 0.0
        for b, idx in enumerate(batches, 1):
            ids, mask = collate(ids_list, idx, tok.pad_token_id)
            loss = model(input_ids=ids, attention_mask=mask, labels=targets[idx]).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            opt.step(); sched.step(); opt.zero_grad()
            total += loss.item()
            _progress(b, len(batches), start, f"{label} epoch {epoch}/{epochs}")
        print()
        row = {"epoch": epoch, "train loss": round(total / len(batches), 4),
               "minutes": round((time.time() - start) / 60, 1)}
        if val_texts is not None:
            score = class_scores(val_texts, model_name, max_length, head, model=model, tok=tok,
                                 label=f"{label} validation")
            yv = np.asarray(val_labels).astype(int)
            row["val macro F1"] = round(f1_score(yv, (score >= 0.5).astype(int), average="macro"), 4)
            row["val ROC-AUC"] = round(roc_auc_score(yv, score), 4)
            key = (row["val macro F1"], row["val ROC-AUC"])
            if best_key is None or key > best_key:
                best_key, best = key, copy.deepcopy(model.state_dict())
                row["kept"] = True
        history.append(row)
    if best is not None:
        model.load_state_dict(best)
    return model.eval(), tok, pd.DataFrame(history)
