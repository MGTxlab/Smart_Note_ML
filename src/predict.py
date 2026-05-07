"""
Prédiction d'une note pour une question/réponse donnée.
Usage en ligne de commande :
    python src/predict.py
"""
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import MODEL_SAVE_DIR, MAX_LENGTH, MIN_SCORE, MAX_SCORE, NIVEAU_SEUILS


def get_niveau(score: float) -> tuple:
    """Retourne (niveau, commentaire) selon le score."""
    for low, high, niveau, commentaire in NIVEAU_SEUILS:
        if low <= score <= high:
            return niveau, commentaire
    return "Insuffisant", "Réponse absente ou hors sujet."


def predict_score(question: str, reponse: str, model=None, tokenizer=None) -> dict:
    """
    Prédit un score pour une paire (question, réponse).
    Si model/tokenizer ne sont pas fournis, ils sont chargés depuis MODEL_SAVE_DIR.
    """
    if model is None or tokenizer is None:
        if not MODEL_SAVE_DIR.exists():
            raise FileNotFoundError(
                f"Aucun modèle trouvé dans '{MODEL_SAVE_DIR}'. "
                "Entraînez d'abord le modèle : python src/train.py"
            )
        tokenizer = AutoTokenizer.from_pretrained(str(MODEL_SAVE_DIR))
        model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_SAVE_DIR))
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        model.eval()

    device = next(model.parameters()).device

    texte_final = f"Question : {question} Réponse : {reponse}"
    encoding = tokenizer(
        texte_final,
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )
    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)

    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        raw_score = outputs.logits.squeeze().item()

    note = float(np.clip(raw_score, MIN_SCORE, MAX_SCORE))
    note_arrondie = float(np.clip(round(note), MIN_SCORE, MAX_SCORE))
    niveau, commentaire = get_niveau(note)

    return {
        "note_predite":      round(note, 2),
        "note_arrondie":     note_arrondie,
        "note_sur_5":        f"{round(note, 2)} / 5",
        "niveau":            niveau,
        "commentaire":       commentaire,
    }


if __name__ == "__main__":
    print("=" * 60)
    print("  PRÉDICTION INTERACTIVE")
    print("=" * 60)
    print("Chargement du modèle...")

    try:
        tokenizer = AutoTokenizer.from_pretrained(str(MODEL_SAVE_DIR))
        model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_SAVE_DIR))
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        model.eval()
        print(f"Modèle chargé sur {device.upper()}.\n")
    except Exception as e:
        print(f"Erreur lors du chargement : {e}")
        sys.exit(1)

    while True:
        print("-" * 40)
        question = input("Question (ou 'q' pour quitter) : ").strip()
        if question.lower() == "q":
            break
        reponse = input("Réponse de l'étudiant        : ").strip()

        result = predict_score(question, reponse, model=model, tokenizer=tokenizer)
        print(f"\n  Note prédite : {result['note_sur_5']}")
        print(f"  Niveau       : {result['niveau']}")
        print(f"  Commentaire  : {result['commentaire']}\n")
