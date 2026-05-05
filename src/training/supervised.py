import os
import json
import torch
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup


def train_actor(model, train_loader, val_loader, config, device, tokenizer=None):
    """
    Supervised fine-tuning loop for the Actor (T5-small).
    Saves the best checkpoint based on validation loss.
    Returns training history as a list of dicts.
    """
    cfg        = config["actor"]
    epochs     = cfg["epochs"]
    lr         = cfg["lr"]
    wd         = cfg["weight_decay"]
    warmup_r   = cfg["warmup_ratio"]
    max_grad   = cfg["max_grad_norm"]
    ckpt_dir   = os.path.join(config["outputs"]["checkpoint_dir"], "actor")
    os.makedirs(ckpt_dir, exist_ok=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    total_steps  = len(train_loader) * epochs
    warmup_steps = int(total_steps * warmup_r)
    scheduler    = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    model.to(device)
    best_val_loss = float("inf")
    history       = []

    for epoch in range(1, epochs + 1):
        # ── Train ──────────────────────────────────────────────────────
        model.train()
        train_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs} [train]", leave=False)
        for batch in pbar:
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["labels"].to(device)

            optimizer.zero_grad()
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss    = outputs.loss
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad)
            optimizer.step()
            scheduler.step()

            train_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        avg_train_loss = train_loss / len(train_loader)

        # ── Validate ───────────────────────────────────────────────────
        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Epoch {epoch}/{epochs} [val]  ", leave=False):
                input_ids      = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels         = batch["labels"].to(device)

                outputs   = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                val_loss += outputs.loss.item()

        avg_val_loss = val_loss / len(val_loader)

        print(f"Epoch {epoch:>2}/{epochs}  "
              f"train_loss={avg_train_loss:.4f}  "
              f"val_loss={avg_val_loss:.4f}")

        history.append({"epoch": epoch, "train_loss": avg_train_loss, "val_loss": avg_val_loss})

        # ── Save best ──────────────────────────────────────────────────
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            model.save(ckpt_dir, tokenizer=tokenizer)
            print(f"  ✓ Saved best checkpoint (val_loss={best_val_loss:.4f})")

    # Save training history
    history_path = os.path.join(config["outputs"]["results_dir"], "actor_training_history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"\nTraining history saved to {history_path}")

    return history
