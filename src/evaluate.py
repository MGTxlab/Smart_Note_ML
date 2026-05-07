"""
Évaluation du modèle sur le jeu de test.
Exécuter avec : python src/evaluate.py
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import (
    MODEL_SAVE_DIR,
    TEST_FILE,
    RESULTS_DIR,
    FIGURES_DIR,
    MAX_LENGTH,
    EVAL_BATCH_SIZE,
    MIN_SCORE,
    MAX_SCORE,
)
from src.dataset import ExamScoringDataset
from src.metrics import compute_all_metrics


def run_inference(model, dataset, device: str, batch_size: int = 32) -> np.ndarray:
    """Retourne les prédictions brutes (non clippées)."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, pin_memory=(device == "cuda"))
    model.eval()
    preds = []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits.squeeze(-1).cpu().numpy()
            preds.extend(logits.tolist())
    return np.array(preds)


def plot_score_distribution(y_true, y_pred, save_path: Path):
    fig, ax = plt.subplots(figsize=(10, 5))
    bins = np.arange(MIN_SCORE - 0.5, MAX_SCORE + 1.5, 1)
    ax.hist(y_true, bins=bins, alpha=0.6, label="Scores réels", color="steelblue")
    ax.hist(y_pred, bins=bins, alpha=0.6, label="Scores prédits (arrondis)", color="coral")
    ax.set_xlabel("Score")
    ax.set_ylabel("Fréquence")
    ax.set_title("Distribution des scores réels vs prédits")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Graphique sauvegardé : {save_path.name}")


def plot_predicted_vs_real(y_true, y_pred, save_path: Path):
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(y_true, y_pred, alpha=0.3, s=10, color="steelblue")
    lim = [MIN_SCORE - 0.2, MAX_SCORE + 0.2]
    ax.plot(lim, lim, "r--", linewidth=1.5, label="Prédiction parfaite")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Score réel")
    ax.set_ylabel("Score prédit")
    ax.set_title("Score prédit vs Score réel")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Graphique sauvegardé : {save_path.name}")


def plot_errors_by_score(y_true, errors, save_path: Path):
    fig, ax = plt.subplots(figsize=(10, 5))
    scores = sorted(set(y_true))
    means = [np.mean(np.abs(errors[y_true == s])) for s in scores]
    ax.bar([str(s) for s in scores], means, color="coral")
    ax.set_xlabel("Score réel")
    ax.set_ylabel("Erreur absolue moyenne")
    ax.set_title("Erreur absolue moyenne par score réel")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Graphique sauvegardé : {save_path.name}")


def main():
    print("=" * 60)
    print("  ÉVALUATION DU MODÈLE")
    print("=" * 60)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    if not MODEL_SAVE_DIR.exists():
        print(f"ERREUR : Aucun modèle trouvé dans '{MODEL_SAVE_DIR}'.")
        print("  → Entraînez d'abord le modèle : python src/train.py")
        sys.exit(1)

    if not TEST_FILE.exists():
        print(f"ERREUR : '{TEST_FILE}' introuvable.")
        print("  → Préparez les données : python src/prepare_data.py")
        sys.exit(1)

    # Dispositif
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nDispositif : {device.upper()}")

    # Chargement modèle & tokenizer
    print(f"Chargement du modèle depuis '{MODEL_SAVE_DIR}'...")
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_SAVE_DIR))
    model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_SAVE_DIR))
    model.to(device)

    # Données de test
    df_test = pd.read_json(TEST_FILE, lines=True)
    print(f"Données de test : {len(df_test)} exemples")

    test_dataset = ExamScoringDataset(
        texts=df_test["texte_final"].tolist(),
        scores=df_test["score"].tolist(),
        tokenizer=tokenizer,
        max_length=MAX_LENGTH,
    )

    # Inférence
    print("Inférence en cours...")
    y_pred_raw = run_inference(model, test_dataset, device, batch_size=EVAL_BATCH_SIZE)
    y_pred = np.clip(y_pred_raw, MIN_SCORE, MAX_SCORE)
    y_pred_rounded = np.clip(np.round(y_pred), MIN_SCORE, MAX_SCORE).astype(int)
    y_true = df_test["score"].values

    # Métriques
    metrics = compute_all_metrics(y_true, y_pred)
    print("\nMétriques sur le jeu de test :")
    for k, v in metrics.items():
        print(f"  {k.upper():10s} : {v:.4f}")

    # Sauvegarde métriques
    metrics_path = RESULTS_DIR / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"\n  Métriques sauvegardées : {metrics_path.name}")

    # CSV des prédictions
    errors = y_pred - y_true
    df_results = pd.DataFrame({
        "question":            df_test["question"].values,
        "reponse":             df_test["reponse"].values,
        "score_reel":          y_true,
        "score_predit":        np.round(y_pred, 4),
        "score_predit_arrondi": y_pred_rounded,
        "erreur":              np.round(errors, 4),
    })
    pred_path = RESULTS_DIR / "predictions_test.csv"
    df_results.to_csv(pred_path, index=False, encoding="utf-8-sig")
    print(f"  Prédictions sauvegardées : {pred_path.name}")

    # Analyse des erreurs
    error_path = RESULTS_DIR / "error_analysis.csv"
    df_results.sort_values("erreur", key=abs, ascending=False).to_csv(
        error_path, index=False, encoding="utf-8-sig"
    )
    print(f"  Analyse erreurs sauvegardée : {error_path.name}")

    # Graphiques
    print("\nGénération des graphiques...")
    y_true_int = np.clip(np.round(y_true).astype(int), MIN_SCORE, MAX_SCORE)
    plot_score_distribution(y_true_int, y_pred_rounded, FIGURES_DIR / "score_distribution.png")
    plot_predicted_vs_real(y_true, y_pred, FIGURES_DIR / "predicted_vs_real.png")
    plot_errors_by_score(y_true_int, errors, FIGURES_DIR / "errors_by_question.png")

    print("\nÉvaluation terminée.")


if __name__ == "__main__":
    main()
