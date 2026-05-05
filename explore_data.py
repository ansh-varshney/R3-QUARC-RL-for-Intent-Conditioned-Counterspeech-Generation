"""
Phase 1 verification script.
Run: python explore_data.py
Prints dataset statistics and verifies DataLoader outputs correctly.
"""

import yaml
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import Counter
from transformers import AutoTokenizer

from src.data.dataset import IntentCONANDataset, INTENT_LABELS
from src.data.dataloader import get_dataloaders

CONFIG_PATH = "configs/config.yaml"


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def print_split_stats(name, csv_path):
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["hatespeech", "counterspeech", "csType"])
    df = df[df["csType"].isin(INTENT_LABELS)]

    print(f"\n{'='*50}")
    print(f"  {name.upper()} SPLIT  ({len(df)} rows)")
    print(f"{'='*50}")

    intent_counts = Counter(df["csType"])
    print("\nIntent distribution:")
    for intent in INTENT_LABELS:
        count = intent_counts.get(intent, 0)
        bar   = "█" * (count // 50)
        print(f"  {intent:<15} {count:>5}  {bar}")

    hs_lens = df["hatespeech"].str.split().str.len()
    cs_lens = df["counterspeech"].str.split().str.len()
    print(f"\nHate speech length  — mean: {hs_lens.mean():.1f}  max: {hs_lens.max()}")
    print(f"Counterspeech length — mean: {cs_lens.mean():.1f}  max: {cs_lens.max()}")

    if "hatespeechTarget" in df.columns:
        target_counts = Counter(df["hatespeechTarget"].fillna("unknown"))
        print("\nTop 5 targets:")
        for tgt, cnt in target_counts.most_common(5):
            print(f"  {tgt:<30} {cnt}")

    return df


def verify_dataloader(config, mode):
    print(f"\n{'='*50}")
    print(f"  DATALOADER VERIFICATION  (mode={mode})")
    print(f"{'='*50}")

    train_loader, val_loader, test_loader, tokenizer = get_dataloaders(config, mode=mode)

    print(f"  train batches : {len(train_loader)}")
    print(f"  val   batches : {len(val_loader)}")
    print(f"  test  batches : {len(test_loader)}")

    batch = next(iter(train_loader))
    print(f"\n  Sample batch keys : {list(batch.keys())}")
    for k, v in batch.items():
        print(f"    {k:<20} shape={tuple(v.shape)}  dtype={v.dtype}")

    # Decode first example
    if mode == "actor":
        ids    = batch["input_ids"][0]
        labels = batch["labels"][0]
        labels = labels.clone()
        labels[labels == -100] = tokenizer.pad_token_id
        print(f"\n  [Actor] Decoded input  : {tokenizer.decode(ids, skip_special_tokens=True)[:120]}")
        print(f"  [Actor] Decoded target : {tokenizer.decode(labels, skip_special_tokens=True)[:120]}")
    else:
        ids       = batch["input_ids"][0]
        label_id  = batch["labels"][0].item()
        print(f"\n  [Critic] Decoded input : {tokenizer.decode(ids, skip_special_tokens=True)[:120]}")
        print(f"  [Critic] Label         : {INTENT_LABELS[label_id]}")


def save_plots(dfs, names):
    fig, axes = plt.subplots(1, len(dfs), figsize=(14, 4))
    for ax, df, name in zip(axes, dfs, names):
        counts = [Counter(df["csType"]).get(i, 0) for i in INTENT_LABELS]
        ax.bar(INTENT_LABELS, counts, color=["#4C72B0", "#DD8452", "#55A868", "#C44E52"])
        ax.set_title(name)
        ax.set_ylabel("Count")
        ax.tick_params(axis="x", rotation=20)
    plt.tight_layout()
    plt.savefig("outputs/results/intent_distribution.png", dpi=120)
    print("\n  Saved: outputs/results/intent_distribution.png")


if __name__ == "__main__":
    config = load_config(CONFIG_PATH)

    splits = [
        ("Train",      config["data"]["train_path"]),
        ("Validation", config["data"]["val_path"]),
        ("Test",       config["data"]["test_path"]),
    ]

    dfs   = []
    names = []
    for name, path in splits:
        df = print_split_stats(name, path)
        dfs.append(df)
        names.append(name)

    save_plots(dfs, names)

    verify_dataloader(config, mode="actor")
    verify_dataloader(config, mode="critic")

    print("\n\nPhase 1 complete. DataLoaders verified.\n")
