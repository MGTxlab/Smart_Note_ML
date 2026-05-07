"""
Dataset PyTorch pour la tâche de régression de score d'examen.
"""
from typing import List

import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase


class ExamScoringDataset(Dataset):
    """
    Dataset PyTorch qui tokenise les paires (question, réponse)
    et retourne les tenseurs nécessaires au Trainer Hugging Face.
    """

    def __init__(
        self,
        texts: List[str],
        scores: List[float],
        tokenizer: PreTrainedTokenizerBase,
        max_length: int = 128,
    ):
        self.texts = texts
        self.scores = scores
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict:
        encoding = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            # float pour la régression MSELoss
            "labels": torch.tensor(self.scores[idx], dtype=torch.float),
        }
