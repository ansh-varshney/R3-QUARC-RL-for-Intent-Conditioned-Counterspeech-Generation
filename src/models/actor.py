import torch
import torch.nn as nn
from transformers import T5ForConditionalGeneration, AutoTokenizer


class Actor(nn.Module):
    """
    T5-small fine-tuned for intent-conditioned counterspeech generation.
    Input  : "generate <intent> counterspeech: <hate speech>"
    Output : counterspeech tokens
    """

    def __init__(self, model_name: str = "t5-small"):
        super().__init__()
        self.model = T5ForConditionalGeneration.from_pretrained(model_name)
        self.config = self.model.config

    def forward(self, input_ids, attention_mask, labels=None):
        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )

    def generate(self, input_ids, attention_mask, max_new_tokens: int = 128,
                 num_beams: int = 4, early_stopping: bool = True):
        return self.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            early_stopping=early_stopping,
        )

    def save(self, path: str, tokenizer=None):
        self.model.save_pretrained(path)
        if tokenizer is not None:
            tokenizer.save_pretrained(path)

    @classmethod
    def load(cls, path: str):
        instance = cls.__new__(cls)
        super(Actor, instance).__init__()
        instance.model = T5ForConditionalGeneration.from_pretrained(path)
        instance.config = instance.model.config
        return instance
