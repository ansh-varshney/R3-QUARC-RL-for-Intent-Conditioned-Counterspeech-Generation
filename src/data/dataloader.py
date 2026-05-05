import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from src.data.dataset import IntentCONANDataset

_PIN_MEMORY = torch.cuda.is_available()


def get_dataloaders(config: dict, mode: str = "actor"):
    """
    Returns (train_loader, val_loader, test_loader) for the given mode.

    mode = "actor"  -> uses T5 tokenizer, seq2seq format
    mode = "critic" -> uses DistilBERT tokenizer, classification format
    """
    if mode == "actor":
        tok_name   = config["actor"]["model_name"]
        batch_size = config["actor"]["batch_size"]
    else:
        tok_name   = config["critic"]["model_name"]
        batch_size = config["critic"]["batch_size"]

    tokenizer = AutoTokenizer.from_pretrained(tok_name)

    max_in  = config["data"]["max_input_length"]
    max_out = config["data"]["max_target_length"]

    train_ds = IntentCONANDataset(config["data"]["train_path"], tokenizer, mode, max_in, max_out)
    val_ds   = IntentCONANDataset(config["data"]["val_path"],   tokenizer, mode, max_in, max_out)
    test_ds  = IntentCONANDataset(config["data"]["test_path"],  tokenizer, mode, max_in, max_out)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0, pin_memory=_PIN_MEMORY)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=_PIN_MEMORY)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=_PIN_MEMORY)

    return train_loader, val_loader, test_loader, tokenizer
