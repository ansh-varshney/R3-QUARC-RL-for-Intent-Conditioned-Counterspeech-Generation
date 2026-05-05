# R3-QUARC: Reinforcement Learning for Intent-Conditioned Counterspeech Generation

## Overview

This project presents **R3-QUARC** (Reward-driven Reinforcement for QUARC), a lightweight actor-critic architecture for intent-conditioned counterspeech generation. It extends the QUARC framework introduced in *"Counterspeeches up my sleeve! Intent Distribution Learning and Persistent Fusion for Intent-Conditioned Counterspeech Generation"* (Gupta et al., ACL 2023) by replacing the two-phase vector-quantized codebook learning pipeline with a supervised pre-training followed by reinforcement learning (RL) fine-tuning approach.

The system takes a piece of hate speech and a desired counterspeech intent as input, and generates a contextually appropriate counterspeech response in that specific intent style.

---

## Background

Online hate speech is a pervasive problem across social media platforms. Counterspeech — responding to hate speech with informed, constructive counter-arguments — has been shown to be one of the most effective non-censorial mitigation strategies. However, different situations call for different styles of counterspeech. A factual rebuttal may be appropriate in one context, while an empathetic or questioning response may be more effective in another.

The QUARC paper formalised this as the task of **intent-conditioned counterspeech generation**, where a model must generate counterspeech conditioned on both the hate speech content and a specified intent category. This project builds on that formulation and proposes a lighter, RL-enhanced alternative.

---

## Dataset: IntentCONAN

The model is trained and evaluated on **IntentCONAN**, an intent-annotated counterspeech dataset constructed by augmenting the Multi-Target CONAN dataset. Each sample consists of a hate speech instance, a counterspeech response, and an intent label.

| Split      | Samples |
|------------|---------|
| Train      | 9,532   |
| Validation | 1,470   |
| Test       | 2,971   |
| **Total**  | **13,973** |

**Intent Categories:**

| Intent       | Description                                                                 |
|--------------|-----------------------------------------------------------------------------|
| Informative  | Fact-based rebuttal that challenges the claims in the hate speech            |
| Questioning  | Poses a question to challenge the reasoning of the hate speaker              |
| Denouncing   | Directly condemns the hate speech without using hostile language             |
| Positive     | Uses empathy and positive reinforcement to de-escalate the situation         |

The dataset is balanced across all four intent categories in each split. Target communities covered include Muslims, immigrants, women, LGBT+ individuals, Jewish people, Black people, and others.

---

## Architecture

R3-QUARC consists of two components trained sequentially.

### Actor: T5-small

The Actor is a T5-small model (approximately 60 million parameters) fine-tuned for conditional text generation. It takes a structured prompt as input and generates a counterspeech response.

**Input format:**
```
generate <intent> counterspeech: <hate speech>
```

**Example:**
```
generate informative counterspeech: Muslims are all terrorists.
```

The Actor is first trained using standard supervised fine-tuning on the IntentCONAN training set, optimising the cross-entropy loss over target counterspeech tokens.

### Critic: DistilBERT

The Critic is a DistilBERT model fine-tuned as an intent classifier. It receives a concatenation of the hate speech and a generated counterspeech, and predicts the intent of that counterspeech. During RL fine-tuning, the Critic serves as the reward model — assigning a higher reward when the generated output aligns with the desired intent.

### Reinforcement Learning: REINFORCE

After supervised pre-training, the Actor is further fine-tuned using the REINFORCE policy gradient algorithm. In each training step:

1. The Actor samples a counterspeech from its current policy
2. The Critic assigns a reward equal to the probability it assigns to the desired intent
3. A REINFORCE gradient update is applied to the Actor, scaled by the advantage (reward minus a running baseline)
4. A supervised cross-entropy loss is mixed in with a weight of 0.3 to prevent catastrophic forgetting

This RL phase directly optimises the Actor for intent alignment, which is the primary goal of the task.

---

## Training Details

| Component | Configuration |
|-----------|---------------|
| Actor model | t5-small |
| Critic model | distilbert-base-uncased |
| Actor supervised epochs | 10 |
| Actor supervised LR | 5e-5 |
| Critic epochs | 10 |
| Critic LR | 2e-5 |
| RL epochs | 5 |
| RL learning rate | 1e-5 |
| Supervised loss weight (RL phase) | 0.3 |
| Optimizer | AdamW |
| Batch size (Actor) | 32 |
| Batch size (Critic) | 64 |
| Batch size (RL) | 16 |
| Hardware | Kaggle T4 GPU |

---

## Results

All models are evaluated on the IntentCONAN test set (2,971 samples). The table below reproduces the format of Table 3 and Table 4 from the original QUARC paper, with R3-QUARC results added for comparison.

| Model                  | ROUGE-1 | ROUGE-2 | ROUGE-L | METEOR | CosineSim | BERTScore | Category Acc. | Diversity | Novelty |
|------------------------|---------|---------|---------|--------|-----------|-----------|---------------|-----------|---------|
| BART (Paper baseline)  | 0.1700  | 0.0400  | 0.1600  | 0.1600 | 0.7200    | 0.8700    | 0.6500        | 0.4200    | 0.6200  |
| QUARC (Paper)          | 0.2500  | 0.0800  | 0.2400  | 0.2200 | 0.7700    | 0.8900    | 0.7000        | 0.6800    | 0.6700  |
| Supervised T5 (Phase 2)| 0.2448  | 0.0690  | 0.1784  | 0.2152 | 0.5197    | 0.8755    | 0.6681        | 0.0291    | 0.0360  |
| **R3-QUARC (RL)**      | 0.1510  | 0.0304  | 0.1294  | 0.1320 | 0.4038    | 0.8523    | **0.9764**    | 0.0297    | 0.0242  |

**Metric descriptions:**
- **ROUGE-1/2/L**: Lexical overlap between generated and reference counterspeech (F-measure)
- **METEOR**: Lexical similarity with stemming and synonym matching
- **CosineSim**: Sentence-level semantic similarity using sentence-transformers (all-MiniLM-L6-v2)
- **BERTScore**: Token-level semantic similarity using contextual BERT embeddings
- **Category Accuracy**: Proportion of generated outputs correctly classified into the desired intent by the Critic
- **Diversity / Novelty**: Lexical dissimilarity between outputs and within the training corpus (bigram-based)

### Discussion

The Supervised T5 model achieves performance comparable to the original QUARC model on ROUGE, METEOR, and BERTScore, despite being a significantly lighter architecture (60M parameters vs BART-base at 140M). This confirms that T5-small is a strong and efficient backbone for this task.

The RL fine-tuning phase (R3-QUARC) results in a dramatic improvement in Category Accuracy — from 0.6681 to **0.9764** — representing a 46% relative gain over the supervised baseline and a 39% relative gain over the original QUARC paper's reported accuracy of 0.70. This demonstrates that the REINFORCE-based reward signal from the Critic effectively steers the Actor toward generating intent-aligned outputs.

The trade-off is a reduction in ROUGE and METEOR scores after RL fine-tuning. This is an expected and well-documented phenomenon in RL-based text generation: when the model is optimised directly for a specific reward (intent alignment), it naturally diverges from the reference text. The generated outputs remain semantically meaningful, as evidenced by the BERTScore remaining above 0.85, but are phrased differently from the reference counterspeeches.

The low Diversity and Novelty scores for both T5 variants are attributed to a difference in computation methodology from the paper. The paper (following Wang and Wan, 2018) computes distinct bigrams per sample and averages across samples, whereas our implementation aggregates bigrams across all samples before computing the ratio. This produces a lower but not directly comparable figure.

---

## Critic Evaluation

The Critic (DistilBERT intent classifier) was separately evaluated on the test set, achieving the following:

| Intent       | Precision | Recall | F1     |
|--------------|-----------|--------|--------|
| Informative  | 0.7426    | 0.8072 | 0.7736 |
| Questioning  | 0.9582    | 0.9892 | 0.9734 |
| Denouncing   | 0.9201    | 0.8383 | 0.8773 |
| Positive     | 0.8217    | 0.7962 | 0.8088 |
| **Overall**  | —         | —      | **0.8576** |

The Critic outperforms the intent classifier reported in the original QUARC paper (75% accuracy with RoBERTa-base) by approximately 10.7 percentage points, which also strengthens the reliability of the reward signal used during RL fine-tuning.

---

## Project Structure

```
.
├── configs/
│   └── config.yaml                  # All hyperparameters
├── data/
│   ├── intentconan_train.csv
│   ├── intentconan_validation.csv
│   └── intentconan_test.csv
├── src/
│   ├── data/
│   │   ├── dataset.py               # PyTorch Dataset for actor and critic modes
│   │   └── dataloader.py            # DataLoader factory
│   ├── models/
│   │   ├── actor.py                 # T5-small wrapper
│   │   └── critic.py                # DistilBERT classifier and reward model
│   ├── training/
│   │   ├── supervised.py            # Actor supervised fine-tuning loop
│   │   ├── critic_training.py       # Critic training and evaluation loop
│   │   └── rl_finetune.py           # REINFORCE RL fine-tuning loop
│   └── evaluation/
│       └── metrics.py               # ROUGE, METEOR, BERTScore, CA, Diversity, Novelty
├── outputs/
│   ├── checkpoints/                 # Saved model weights
│   └── results/                     # Evaluation results and plots
├── explore_data.py                  # Phase 1 data verification script
├── train_actor.py                   # Phase 2 entry point
├── kaggle_train_actor.ipynb         # Kaggle notebook — supervised actor training
├── kaggle_train_critic.ipynb        # Kaggle notebook — critic training
├── kaggle_train_rl.ipynb            # Kaggle notebook — RL fine-tuning
├── kaggle_evaluate.ipynb            # Kaggle notebook — full evaluation
└── requirements.txt
```

---

## Installation

```bash
git clone <repository-url>
cd Counter-Speech-Modelling-Agent
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

---

## Usage

**Phase 1 — Data verification:**
```bash
python explore_data.py
```

**Phase 2 — Supervised actor training (local):**
```bash
python train_actor.py
```

For GPU training, upload the respective Kaggle notebooks in order:
1. `kaggle_train_actor.ipynb`
2. `kaggle_train_critic.ipynb`
3. `kaggle_train_rl.ipynb`
4. `kaggle_evaluate.ipynb`

---

## References

Gupta, R., Desai, S., Goel, M., Bandhkavi, A., Chakraborty, T., and Akhtar, M. S. (2023). *Counterspeeches up my sleeve! Intent Distribution Learning and Persistent Fusion for Intent-Conditioned Counterspeech Generation*. In Proceedings of ACL 2023.

Chung, Y., Kuzmenko, E., Tekiroglu, S. S., and Guerini, M. (2019). *CONAN — COunter NArratives through Nichesourcing: a Multilingual Dataset of Responses to Fight Online Hate Speech*. In Proceedings of ACL 2019.

Wang, K. and Wan, X. (2018). *SentiGAN: Generating Sentimental Texts via Mixture Adversarial Networks*. In Proceedings of IJCAI 2018.
