import pandas as pd
import torch
from torch.utils.data import Dataset

INTENT_LABELS = ["Informative", "Questioning", "Denouncing", "Positive"]
INTENT_TO_ID  = {label: idx for idx, label in enumerate(INTENT_LABELS)}
ID_TO_INTENT  = {idx: label for label, idx in INTENT_TO_ID.items()}

# Columns we actually use from the CSV
_HS_COL   = "hatespeech"
_CS_COL   = "counterspeech"
_TYPE_COL = "csType"
_TGT_COL  = "hatespeechTarget"


def _build_actor_prompt(hate_speech: str, intent: str) -> str:
    """Format input for T5: 'generate <intent> counterspeech: <hate speech>'"""
    return f"generate {intent.lower()} counterspeech: {hate_speech.strip()}"


class IntentCONANDataset(Dataset):
    """
    PyTorch Dataset for IntentCONAN.

    Actor mode  (for T5):
        input_text  = "generate <intent> counterspeech: <hate speech>"
        target_text = counterspeech

    Critic mode (for DistilBERT):
        input_text  = hate speech + " [SEP] " + counterspeech
        label       = intent id (0-3)
    """

    def __init__(self, csv_path: str, tokenizer, mode: str = "actor",
                 max_input_length: int = 128, max_target_length: int = 128):
        assert mode in ("actor", "critic"), "mode must be 'actor' or 'critic'"

        self.mode             = mode
        self.tokenizer        = tokenizer
        self.max_input_length = max_input_length
        self.max_target_len   = max_target_length

        df = pd.read_csv(csv_path)
        # drop rows with missing core fields
        df = df.dropna(subset=[_HS_COL, _CS_COL, _TYPE_COL])
        # keep only known intents
        df = df[df[_TYPE_COL].isin(INTENT_LABELS)].reset_index(drop=True)

        self.hate_speeches   = df[_HS_COL].tolist()
        self.counterspeeches = df[_CS_COL].tolist()
        self.intents         = df[_TYPE_COL].tolist()
        self.intent_ids      = [INTENT_TO_ID[i] for i in self.intents]
        self.targets         = df[_TGT_COL].fillna("unknown").tolist()

    # ------------------------------------------------------------------
    def __len__(self):
        return len(self.hate_speeches)

    # ------------------------------------------------------------------
    def __getitem__(self, idx):
        hs      = self.hate_speeches[idx]
        cs      = self.counterspeeches[idx]
        intent  = self.intents[idx]
        int_id  = self.intent_ids[idx]

        if self.mode == "actor":
            return self._actor_item(hs, cs, intent, int_id)
        return self._critic_item(hs, cs, int_id)

    # ------------------------------------------------------------------
    def _actor_item(self, hs, cs, intent, int_id):
        prompt = _build_actor_prompt(hs, intent)

        enc = self.tokenizer(
            prompt,
            max_length=self.max_input_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        dec = self.tokenizer(
            text_target=cs,
            max_length=self.max_target_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        labels = dec["input_ids"].squeeze()
        # T5 convention: replace pad token id with -100 so loss ignores padding
        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            "input_ids":      enc["input_ids"].squeeze(),
            "attention_mask": enc["attention_mask"].squeeze(),
            "labels":         labels,
            "intent_id":      torch.tensor(int_id, dtype=torch.long),
        }

    # ------------------------------------------------------------------
    def _critic_item(self, hs, cs, int_id):
        enc = self.tokenizer(
            hs,
            cs,
            max_length=self.max_input_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        return {
            "input_ids":      enc["input_ids"].squeeze(),
            "attention_mask": enc["attention_mask"].squeeze(),
            "labels":         torch.tensor(int_id, dtype=torch.long),
        }
