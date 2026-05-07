"""
Chargement unique du modèle au démarrage Django.
Le modèle est mis en cache dans _MODEL_CACHE pour éviter
de le recharger à chaque requête HTTP.
"""
import logging
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

logger = logging.getLogger(__name__)

# Chemin vers le modèle entraîné (relatif à la racine du projet Django)
_MODEL_DIR = Path(__file__).resolve().parent / "saved_model"

# Cache en mémoire : chargé une seule fois au premier appel
_MODEL_CACHE: dict = {}


def _load_model():
    """Charge modèle et tokenizer depuis saved_model/ une seule fois."""
    if "model" in _MODEL_CACHE:
        return _MODEL_CACHE["model"], _MODEL_CACHE["tokenizer"], _MODEL_CACHE["device"]

    if not _MODEL_DIR.exists():
        raise FileNotFoundError(
            f"Aucun modèle trouvé dans '{_MODEL_DIR}'. "
            "Entraînez le modèle avec : python src/train.py"
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Chargement du modèle sur {device.upper()}...")

    tokenizer = AutoTokenizer.from_pretrained(str(_MODEL_DIR))
    model = AutoModelForSequenceClassification.from_pretrained(str(_MODEL_DIR))
    model.to(device)
    model.eval()

    _MODEL_CACHE["model"] = model
    _MODEL_CACHE["tokenizer"] = tokenizer
    _MODEL_CACHE["device"] = device

    logger.info("Modèle chargé et mis en cache.")
    return model, tokenizer, device


def predict(question: str, reponse: str) -> dict:
    """
    Prédit le score pour une paire (question, réponse).
    Retourne un dictionnaire avec la note, le niveau et un commentaire.
    """
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.predict import predict_score

    model, tokenizer, _ = _load_model()
    return predict_score(question, reponse, model=model, tokenizer=tokenizer)


def is_model_available() -> bool:
    """Retourne True si le modèle entraîné existe."""
    return _MODEL_DIR.exists() and any(_MODEL_DIR.iterdir())
