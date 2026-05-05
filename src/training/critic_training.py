import os
import json
import torch
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix
from transformers import get_linear_schedule_with_warmup

from src.data.dataset import INTENT_LABELS


def train_critic(model, train_loader, val_loader, config, device, tokenizer=None):
    """
    Fine-tuning loop for the Critic (DistilBERT intent classifier).
    Saves best checkpoint based on validation accuracy.
    Returns training history.
    """
    cfg      = config["critic"]
    epochs   = cfg["epochs"]
    lr       = cfg["lr"]
    wd       = cfg["weight_decay"]
    ckpt_dir = os.path.join(config["outputs"]["checkpoint_dir"], "critic")
    os.makedirs(ckpt_dir, exist_ok=True)

    optimizer    = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    total_steps  = len(train_loader) * epochs
    warmup_steps = int(total_steps * 0.1)
    scheduler    = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    model.to(device)
    best_val_acc = 0.0
    history      = []

    for epoch in range(1, epochs + 1):
        # ── Train ──────────────────────────────────────────────────────
        model.train()
        train_loss, correct, total = 0.0, 0, 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs} [train]", leave=False)
        for batch in pbar:
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["labels"].to(device)

            optimizer.zero_grad()
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss    = outputs.loss
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            train_loss += loss.item()
            preds       = outputs.logits.argmax(dim=-1)
            correct    += (preds == labels).sum().item()
            total      += labels.size(0)
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        avg_train_loss = train_loss / len(train_loader)
        train_acc      = correct / total

        # ── Validate ───────────────────────────────────────────────────
        val_loss, val_correct, val_total = 0.0, 0, 0
        model.eval()

        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Epoch {epoch}/{epochs} [val]  ", leave=False):
                input_ids      = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels         = batch["labels"].to(device)

                outputs     = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                val_loss   += outputs.loss.item()
                preds       = outputs.logits.argmax(dim=-1)
                val_correct += (preds == labels).sum().item()
                val_total   += labels.size(0)

        avg_val_loss = val_loss / len(val_loader)
        val_acc      = val_correct / val_total

        print(f"Epoch {epoch:>2}/{epochs}  "
              f"train_loss={avg_train_loss:.4f}  train_acc={train_acc:.4f}  "
              f"val_loss={avg_val_loss:.4f}  val_acc={val_acc:.4f}")

        history.append({
            "epoch": epoch,
            "train_loss": avg_train_loss, "train_acc": train_acc,
            "val_loss":   avg_val_loss,   "val_acc":   val_acc,
        })

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            model.save(ckpt_dir, tokenizer=tokenizer)
            print(f"  ✓ Saved best checkpoint (val_acc={best_val_acc:.4f})")

    history_path = os.path.join(config["outputs"]["results_dir"], "critic_training_history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"\nTraining history saved to {history_path}")

    return history


def evaluate_critic(model, test_loader, device):
    """
    Full evaluation on the test set.
    Prints classification report + confusion matrix per intent.
    """
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating critic on test set"):
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["labels"].to(device)

            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            preds  = logits.argmax(dim=-1)

            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    print("\n" + "="*60)
    print("CRITIC TEST SET EVALUATION")
    print("="*60)
    print(classification_report(all_labels, all_preds, target_names=INTENT_LABELS, digits=4))

    cm = confusion_matrix(all_labels, all_preds)
    print("Confusion Matrix (rows=actual, cols=predicted):")
    print(f"{'':>15}", "  ".join(f"{l[:4]:>6}" for l in INTENT_LABELS))
    for i, row in enumerate(cm):
        print(f"{INTENT_LABELS[i]:>15}", "  ".join(f"{v:>6}" for v in row))

    overall_acc = sum(p == l for p, l in zip(all_preds, all_labels)) / len(all_labels)
    print(f"\nOverall Accuracy: {overall_acc:.4f}")
    return overall_acc, all_preds, all_labels
