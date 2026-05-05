"""
All evaluation metrics used in the paper + extras.

Paper Table 3: R1, R2, RL, METEOR, SS (cosine), BS (BERTScore), CA (category accuracy)
Paper Table 4: Diversity, Novelty
"""

import re
from collections import Counter
from rouge_score import rouge_scorer
from nltk.translate.meteor_score import meteor_score
from nltk.tokenize import word_tokenize
import nltk
nltk.download('wordnet', quiet=True)
nltk.download('punkt',   quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('omw-1-4', quiet=True)


# ── ROUGE ─────────────────────────────────────────────────────────────────────

def compute_rouge(predictions, references):
    """Returns dict with rouge1, rouge2, rougeL f-measures (mean over samples)."""
    scorer  = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    r1, r2, rl = [], [], []
    for pred, ref in zip(predictions, references):
        scores = scorer.score(ref, pred)
        r1.append(scores['rouge1'].fmeasure)
        r2.append(scores['rouge2'].fmeasure)
        rl.append(scores['rougeL'].fmeasure)
    return {
        'ROUGE-1': round(sum(r1) / len(r1), 4),
        'ROUGE-2': round(sum(r2) / len(r2), 4),
        'ROUGE-L': round(sum(rl) / len(rl), 4),
    }


# ── METEOR ────────────────────────────────────────────────────────────────────

def compute_meteor(predictions, references):
    """Returns mean METEOR score."""
    scores = []
    for pred, ref in zip(predictions, references):
        score = meteor_score([word_tokenize(ref)], word_tokenize(pred))
        scores.append(score)
    return {'METEOR': round(sum(scores) / len(scores), 4)}


# ── BERTScore ─────────────────────────────────────────────────────────────────

def compute_bertscore(predictions, references, device='cpu'):
    """Returns mean BERTScore F1."""
    from bert_score import score as bert_score
    _, _, F = bert_score(predictions, references, lang='en',
                         device=device, verbose=False)
    return {'BERTScore': round(F.mean().item(), 4)}


# ── Cosine Similarity (Sentence Transformers) ─────────────────────────────────

def compute_cosine_similarity(predictions, references, device='cpu'):
    """Returns mean cosine similarity using all-MiniLM-L6-v2."""
    from sentence_transformers import SentenceTransformer, util
    model  = SentenceTransformer('all-MiniLM-L6-v2', device=device)
    pred_emb = model.encode(predictions, convert_to_tensor=True, show_progress_bar=False)
    ref_emb  = model.encode(references,  convert_to_tensor=True, show_progress_bar=False)
    sims = util.cos_sim(pred_emb, ref_emb).diagonal()
    return {'CosineSim': round(sims.mean().item(), 4)}


# ── Category Accuracy ─────────────────────────────────────────────────────────

def compute_category_accuracy(predictions, desired_intents, critic, critic_tokenizer,
                               hate_speeches, device='cpu', batch_size=64):
    """
    Uses the trained critic to classify each generated CS.
    Returns accuracy of predicted intent matching desired intent.
    Also returns per-intent accuracy.
    """
    import torch
    import torch.nn.functional as F
    from src.data.dataset import INTENT_LABELS, INTENT_TO_ID

    correct   = 0
    per_intent_correct = Counter()
    per_intent_total   = Counter()

    critic.eval()
    critic.to(device)

    for i in range(0, len(predictions), batch_size):
        batch_preds  = predictions[i:i+batch_size]
        batch_hs     = hate_speeches[i:i+batch_size]
        batch_intents= desired_intents[i:i+batch_size]

        enc = critic_tokenizer(
            batch_hs, batch_preds,
            max_length=128, padding='max_length',
            truncation=True, return_tensors='pt'
        ).to(device)

        with torch.no_grad():
            logits = critic(input_ids=enc['input_ids'],
                            attention_mask=enc['attention_mask']).logits
        pred_ids = logits.argmax(dim=-1).cpu().tolist()

        for pred_id, desired in zip(pred_ids, batch_intents):
            desired_id = INTENT_TO_ID[desired] if isinstance(desired, str) else desired
            per_intent_total[desired_id]   += 1
            if pred_id == desired_id:
                correct += 1
                per_intent_correct[desired_id] += 1

    overall_ca = correct / len(predictions)
    per_intent_ca = {
        INTENT_LABELS[k]: round(per_intent_correct[k] / per_intent_total[k], 4)
        for k in per_intent_total
    }
    return {'CategoryAccuracy': round(overall_ca, 4), 'PerIntentCA': per_intent_ca}


# ── Diversity & Novelty ───────────────────────────────────────────────────────

def _tokenize(text):
    return re.findall(r'\b\w+\b', text.lower())


def compute_diversity(predictions):
    """
    Diversity: inter-sample lexical dissimilarity.
    Measures how different generated outputs are from each other.
    Higher = more varied outputs.
    """
    all_bigrams = []
    for pred in predictions:
        tokens  = _tokenize(pred)
        bigrams = list(zip(tokens, tokens[1:]))
        all_bigrams.extend(bigrams)

    if not all_bigrams:
        return {'Diversity': 0.0}

    counts     = Counter(all_bigrams)
    unique     = len(counts)
    total      = len(all_bigrams)
    diversity  = unique / total if total > 0 else 0.0
    return {'Diversity': round(diversity, 4)}


def compute_novelty(predictions, train_references):
    """
    Novelty: lexical dissimilarity vs training corpus.
    Measures how much generated text differs from training data.
    Higher = more original outputs.
    """
    train_bigrams = set()
    for ref in train_references:
        tokens  = _tokenize(ref)
        bigrams = list(zip(tokens, tokens[1:]))
        train_bigrams.update(bigrams)

    novel_counts = []
    for pred in predictions:
        tokens  = _tokenize(pred)
        bigrams = list(zip(tokens, tokens[1:]))
        if not bigrams:
            novel_counts.append(0.0)
            continue
        novel = sum(1 for b in bigrams if b not in train_bigrams)
        novel_counts.append(novel / len(bigrams))

    return {'Novelty': round(sum(novel_counts) / len(novel_counts), 4)}


# ── All metrics combined ──────────────────────────────────────────────────────

def compute_all_metrics(predictions, references, hate_speeches, desired_intents,
                        train_references, critic, critic_tokenizer, device='cpu'):
    """Compute all metrics and return as a single dict."""
    results = {}
    print('  Computing ROUGE...')
    results.update(compute_rouge(predictions, references))
    print('  Computing METEOR...')
    results.update(compute_meteor(predictions, references))
    print('  Computing BERTScore...')
    results.update(compute_bertscore(predictions, references, device=device))
    print('  Computing Cosine Similarity...')
    results.update(compute_cosine_similarity(predictions, references, device=device))
    print('  Computing Category Accuracy...')
    results.update(compute_category_accuracy(
        predictions, desired_intents, critic, critic_tokenizer, hate_speeches, device=device
    ))
    print('  Computing Diversity & Novelty...')
    results.update(compute_diversity(predictions))
    results.update(compute_novelty(predictions, train_references))
    return results
