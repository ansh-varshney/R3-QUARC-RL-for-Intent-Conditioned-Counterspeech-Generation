"""
Phase 2 — Supervised fine-tuning of the Actor (T5-small).
Run: python train_actor.py
"""

import yaml
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.models.actor import Actor
from src.data.dataloader import get_dataloaders
from src.training.supervised import train_actor

CONFIG_PATH = "configs/config.yaml"


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def plot_losses(history, save_path):
    epochs     = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss   = [h["val_loss"] for h in history]

    plt.figure(figsize=(8, 4))
    plt.plot(epochs, train_loss, label="Train Loss", marker="o")
    plt.plot(epochs, val_loss,   label="Val Loss",   marker="s")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Actor (T5-small) Training")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    print(f"Loss plot saved to {save_path}")


def run_sample_inference(model, tokenizer, device, n=3):
    """Generate a few examples from the test set to eyeball quality."""
    import pandas as pd
    from src.data.dataset import _build_actor_prompt, INTENT_LABELS

    df      = pd.read_csv("data/intentconan_test.csv").dropna(subset=["hatespeech", "csType"])
    df      = df[df["csType"].isin(INTENT_LABELS)].head(n)
    model.eval()

    print("\n" + "="*60)
    print("SAMPLE INFERENCE")
    print("="*60)

    for _, row in df.iterrows():
        prompt = _build_actor_prompt(row["hatespeech"], row["csType"])
        enc    = tokenizer(prompt, return_tensors="pt",
                           max_length=128, truncation=True).to(device)

        with torch.no_grad():
            out = model.generate(enc["input_ids"], enc["attention_mask"])

        generated = tokenizer.decode(out[0], skip_special_tokens=True)

        print(f"\nIntent  : {row['csType']}")
        print(f"HS      : {row['hatespeech'][:100]}")
        print(f"Target  : {row['counterspeech'][:100]}")
        print(f"Generated: {generated[:100]}")


if __name__ == "__main__":
    config = load_config(CONFIG_PATH)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    # Load data and model
    train_loader, val_loader, _, tokenizer = get_dataloaders(config, mode="actor")
    model = Actor(model_name=config["actor"]["model_name"])
    print(f"Actor parameters: {sum(p.numel() for p in model.parameters()):,}\n")

    # Train
    history = train_actor(model, train_loader, val_loader, config, device, tokenizer=tokenizer)

    # Plot losses
    plot_losses(history, "outputs/results/actor_loss.png")

    # Load best checkpoint and run sample inference
    from transformers import AutoTokenizer
    best_ckpt = "outputs/checkpoints/actor"
    model     = Actor.load(best_ckpt)
    model.to(device)
    tokenizer = AutoTokenizer.from_pretrained(best_ckpt)
    tokenizer.save_pretrained(best_ckpt)

    run_sample_inference(model, tokenizer, device)

    print("\nPhase 2 complete.")
