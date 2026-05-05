import os
import json
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

from src.data.dataset import INTENT_LABELS


def get_sequence_logprobs(model, input_ids, attention_mask, generated_ids, pad_token_id):
    """
    Compute per-sample log probability of generated sequences under the actor.
    Uses teacher-forced forward pass on the generated tokens.
    Returns shape: (batch_size,)
    """
    labels = generated_ids.clone()
    labels[labels == pad_token_id] = -100

    # decoder_input_ids is generated_ids shifted right (T5 handles this internally via labels)
    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
    )
    # outputs.logits: (batch, seq_len, vocab_size)
    logits = outputs.logits
    log_probs = F.log_softmax(logits, dim=-1)

    # Gather log prob of each generated token
    # generated_ids: (batch, seq_len)
    gen_ids_clamped = generated_ids.clone()
    gen_ids_clamped[gen_ids_clamped < 0] = 0   # avoid negative index from -100

    token_log_probs = log_probs.gather(
        2, gen_ids_clamped.unsqueeze(-1)
    ).squeeze(-1)                               # (batch, seq_len)

    mask = (generated_ids != pad_token_id).float()
    seq_log_probs = (token_log_probs * mask).sum(dim=-1)  # (batch,)
    return seq_log_probs


def compute_intent_reward(critic, critic_tokenizer, hate_speeches_text,
                          generated_texts, desired_intent_ids, device, max_len=128):
    """
    Ask the critic: given (hate speech, generated CS), how likely is the desired intent?
    Returns reward tensor of shape (batch_size,).
    """
    enc = critic_tokenizer(
        hate_speeches_text,
        generated_texts,
        max_length=max_len,
        padding='max_length',
        truncation=True,
        return_tensors='pt',
    ).to(device)

    with torch.no_grad():
        logits = critic(
            input_ids=enc['input_ids'],
            attention_mask=enc['attention_mask'],
        ).logits
    probs = F.softmax(logits, dim=-1)           # (batch, 4)
    # Pick prob of desired intent per sample
    rewards = probs[torch.arange(len(desired_intent_ids)), desired_intent_ids]
    return rewards                               # (batch,)


def train_rl(actor, critic, actor_tokenizer, critic_tokenizer,
             train_loader, val_loader, config, device):
    """
    REINFORCE fine-tuning of the Actor using the Critic as reward model.

    Reward = intent_reward (critic score for desired intent)
    Loss   = -mean(log_probs * (rewards - baseline)) + supervised_weight * CE_loss
    """
    cfg             = config['rl']
    epochs          = cfg['epochs']
    lr              = cfg['lr']
    sup_weight      = cfg['supervised_loss_weight']
    max_grad        = cfg['max_grad_norm'] if 'max_grad_norm' in cfg else 1.0
    ckpt_dir        = os.path.join(config['outputs']['checkpoint_dir'], 'actor_rl')
    os.makedirs(ckpt_dir, exist_ok=True)

    optimizer   = torch.optim.AdamW(actor.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler   = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(total_steps * 0.05),
        num_training_steps=total_steps
    )

    actor.to(device)
    critic.to(device)
    critic.eval()           # critic weights are frozen throughout RL

    history      = []
    best_val_reward = -1.0
    baseline     = 0.5      # running mean baseline for REINFORCE variance reduction

    for epoch in range(1, epochs + 1):
        actor.train()
        epoch_rl_loss, epoch_sup_loss, epoch_reward = 0.0, 0.0, 0.0

        pbar = tqdm(train_loader, desc=f'RL Epoch {epoch}/{epochs}', leave=True)

        for batch in pbar:
            input_ids      = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels         = batch['labels'].to(device)          # reference CS tokens
            intent_ids     = batch['intent_id'].to(device)       # desired intent ids

            # ── Step 1: Sample from actor ──────────────────────────────────
            actor.eval()
            with torch.no_grad():
                generated_ids = actor.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=64,
                    do_sample=True,
                    temperature=0.9,
                    top_p=0.95,
                )
            actor.train()

            # Pad/trim generated_ids to fixed length for batch processing
            gen_len    = 64
            pad_id     = actor_tokenizer.pad_token_id
            batch_size = input_ids.size(0)

            if generated_ids.size(1) < gen_len:
                pad = torch.full(
                    (batch_size, gen_len - generated_ids.size(1)),
                    pad_id, device=device
                )
                generated_ids = torch.cat([generated_ids, pad], dim=1)
            else:
                generated_ids = generated_ids[:, :gen_len]

            # ── Step 2: Decode generated text for critic ───────────────────
            generated_texts  = actor_tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
            input_texts      = actor_tokenizer.batch_decode(input_ids,     skip_special_tokens=True)
            # Strip the prompt prefix to get raw hate speech
            hate_speeches    = [
                t.replace(f'generate {INTENT_LABELS[iid].lower()} counterspeech: ', '')
                for t, iid in zip(input_texts, intent_ids.tolist())
            ]

            # ── Step 3: Compute critic reward ──────────────────────────────
            rewards = compute_intent_reward(
                critic, critic_tokenizer,
                hate_speeches, generated_texts,
                intent_ids, device
            )                                                    # (batch,)

            # ── Step 4: Compute sequence log-probs ────────────────────────
            seq_log_probs = get_sequence_logprobs(
                actor, input_ids, attention_mask, generated_ids, pad_id
            )                                                    # (batch,)

            # ── Step 5: REINFORCE loss with baseline ───────────────────────
            mean_reward = rewards.mean().item()
            baseline    = 0.9 * baseline + 0.1 * mean_reward    # exponential moving avg
            advantages  = rewards - baseline
            rl_loss     = -(seq_log_probs * advantages.detach()).mean()

            # ── Step 6: Supervised loss (prevent forgetting) ───────────────
            sup_out  = actor(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            sup_loss = sup_out.loss

            # ── Step 7: Combined loss & update ─────────────────────────────
            loss = rl_loss + sup_weight * sup_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), max_grad)
            optimizer.step()
            scheduler.step()

            epoch_rl_loss  += rl_loss.item()
            epoch_sup_loss += sup_loss.item()
            epoch_reward   += mean_reward
            pbar.set_postfix(rl=f'{rl_loss.item():.3f}',
                             sup=f'{sup_loss.item():.3f}',
                             rew=f'{mean_reward:.3f}')

        n = len(train_loader)
        avg_rl    = epoch_rl_loss  / n
        avg_sup   = epoch_sup_loss / n
        avg_rew   = epoch_reward   / n

        # ── Validation: measure avg critic reward on val set ───────────────
        val_reward = _validate_rl(actor, critic, actor_tokenizer, critic_tokenizer,
                                  val_loader, device)

        print(f'RL Epoch {epoch}/{epochs}  '
              f'rl_loss={avg_rl:.4f}  sup_loss={avg_sup:.4f}  '
              f'train_reward={avg_rew:.4f}  val_reward={val_reward:.4f}')

        history.append({
            'epoch': epoch,
            'rl_loss': avg_rl, 'sup_loss': avg_sup,
            'train_reward': avg_rew, 'val_reward': val_reward,
        })

        if val_reward > best_val_reward:
            best_val_reward = val_reward
            actor.save(ckpt_dir, tokenizer=actor_tokenizer)
            print(f'  ✓ Saved best RL checkpoint (val_reward={best_val_reward:.4f})')

    history_path = os.path.join(config['outputs']['results_dir'], 'rl_training_history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    print(f'RL history saved to {history_path}')
    return history


def _validate_rl(actor, critic, actor_tokenizer, critic_tokenizer,
                 val_loader, device, max_batches=20):
    """Quick validation: average critic reward over first max_batches val batches."""
    actor.eval()
    total_reward, count = 0.0, 0

    with torch.no_grad():
        for i, batch in enumerate(val_loader):
            if i >= max_batches:
                break
            input_ids      = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            intent_ids     = batch['intent_id'].to(device)

            generated_ids = actor.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=64,
                num_beams=2,
            )
            generated_texts = actor_tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
            input_texts     = actor_tokenizer.batch_decode(input_ids,     skip_special_tokens=True)
            hate_speeches   = [
                t.replace(f'generate {INTENT_LABELS[iid].lower()} counterspeech: ', '')
                for t, iid in zip(input_texts, intent_ids.tolist())
            ]

            rewards      = compute_intent_reward(
                critic, critic_tokenizer,
                hate_speeches, generated_texts,
                intent_ids, device
            )
            total_reward += rewards.mean().item()
            count        += 1

    actor.train()
    return total_reward / max(count, 1)
