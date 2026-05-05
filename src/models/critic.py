import torch
import torch.nn as nn
from transformers import DistilBertForSequenceClassification, AutoTokenizer


class Critic(nn.Module):
    """
    DistilBERT fine-tuned as an intent classifier.
    Input  : hate speech + [SEP] + counterspeech
    Output : intent logits over 4 classes
             (Informative, Questioning, Denouncing, Positive)

    Used as the reward model during RL fine-tuning:
      reward = softmax(logits)[desired_intent_id]
    """

    def __init__(self, model_name: str = "distilbert-base-uncased", num_labels: int = 4):
        super().__init__()
        self.model = DistilBertForSequenceClassification.from_pretrained(
            model_name, num_labels=num_labels
        )
        self.num_labels = num_labels

    def forward(self, input_ids, attention_mask, labels=None):
        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )

    def predict_proba(self, input_ids, attention_mask):
        """Returns softmax probabilities over intent classes."""
        with torch.no_grad():
            logits = self.model(input_ids=input_ids, attention_mask=attention_mask).logits
        return torch.softmax(logits, dim=-1)

    def reward(self, input_ids, attention_mask, desired_intent_ids):
        """
        Returns scalar reward per sample = probability assigned to the desired intent.
        Used during RL fine-tuning.
        """
        proba = self.predict_proba(input_ids, attention_mask)
        return proba[torch.arange(len(desired_intent_ids)), desired_intent_ids]

    def save(self, path: str, tokenizer=None):
        self.model.save_pretrained(path)
        if tokenizer is not None:
            tokenizer.save_pretrained(path)

    @classmethod
    def load(cls, path: str, num_labels: int = 4):
        instance = cls.__new__(cls)
        super(Critic, instance).__init__()
        instance.model = DistilBertForSequenceClassification.from_pretrained(
            path, num_labels=num_labels
        )
        instance.num_labels = num_labels
        return instance
