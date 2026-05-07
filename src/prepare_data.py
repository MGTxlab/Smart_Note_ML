"""
Préparation et split du dataset.
Exécuter avec : python src/prepare_data.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import (
    RAW_DATASET,
    TRAIN_FILE,
    VALIDATION_FILE,
    TEST_FILE,
    DATA_PROCESSED_DIR,
    MIN_SCORE,
    MAX_SCORE,
)


def load_dataset(path: Path) -> pd.DataFrame:
    print(f"Chargement du dataset : {path}")
    if not path.exists():
        print(f"\nERREUR : Le fichier '{path}' est introuvable.")
        print(f"  → Placez votre fichier JSONL dans : {path.parent}/")
        sys.exit(1)

    df = pd.read_json(path, lines=True)
    print(f"  {len(df)} lignes chargées, {len(df.columns)} colonnes.")
    return df


def validate_columns(df: pd.DataFrame) -> pd.DataFrame:
    required = ["question", "reponse", "score"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        print(f"ERREUR : Colonnes manquantes : {missing}")
        print(f"  Colonnes disponibles : {list(df.columns)}")
        sys.exit(1)

    initial = len(df)
    df = df.dropna(subset=required)
    df["question"] = df["question"].astype(str).str.strip()
    df["reponse"] = df["reponse"].astype(str).str.strip()
    df = df[df["question"] != ""]
    df = df[df["reponse"] != ""]
    removed = initial - len(df)
    if removed:
        print(f"  {removed} lignes vides supprimées.")
    return df


def validate_scores(df: pd.DataFrame) -> pd.DataFrame:
    df["score"] = pd.to_numeric(df["score"], errors="coerce")
    n_invalid = df["score"].isna().sum()
    if n_invalid:
        print(f"  {n_invalid} scores non numériques supprimés.")
        df = df.dropna(subset=["score"])

    out_of_range = df[(df["score"] < MIN_SCORE) | (df["score"] > MAX_SCORE)]
    if len(out_of_range):
        print(f"  {len(out_of_range)} scores hors plage [{MIN_SCORE}, {MAX_SCORE}] supprimés.")
        df = df[(df["score"] >= MIN_SCORE) & (df["score"] <= MAX_SCORE)]

    return df


def build_text(df: pd.DataFrame) -> pd.DataFrame:
    df["texte_final"] = "Question : " + df["question"] + " Réponse : " + df["reponse"]
    return df


def split_dataset(df: pd.DataFrame) -> dict:
    if "split" not in df.columns:
        print("  Colonne 'split' absente → split automatique 80/10/10")
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)
        n = len(df)
        splits = {
            "train": df.iloc[: int(n * 0.8)],
            "validation": df.iloc[int(n * 0.8) : int(n * 0.9)],
            "test": df.iloc[int(n * 0.9) :],
        }
    else:
        df["split"] = df["split"].str.strip().str.lower()
        splits = {
            "train": df[df["split"] == "train"],
            "validation": df[df["split"] == "validation"],
            "test": df[df["split"] == "test"],
        }

    # Vérification que chaque split est non vide
    for name, subset in splits.items():
        if len(subset) == 0:
            print(f"AVERTISSEMENT : le split '{name}' est vide.")

    return splits


def save_splits(splits: dict):
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    output_map = {
        "train": TRAIN_FILE,
        "validation": VALIDATION_FILE,
        "test": TEST_FILE,
    }
    cols = ["question", "reponse", "score", "texte_final"]

    for name, df in splits.items():
        out_path = output_map[name]
        # Garder uniquement les colonnes utiles
        cols_present = [c for c in cols if c in df.columns]
        df[cols_present].to_json(out_path, orient="records", lines=True, force_ascii=False)
        print(f"  → {out_path.name} : {len(df)} exemples")


def main():
    print("=" * 60)
    print("  PRÉPARATION DU DATASET")
    print("=" * 60)

    df = load_dataset(RAW_DATASET)
    df = validate_columns(df)
    df = validate_scores(df)
    df = build_text(df)
    splits = split_dataset(df)

    print("\nSauvegarde des splits :")
    save_splits(splits)

    print("\nRésumé :")
    total = sum(len(s) for s in splits.values())
    for name, subset in splits.items():
        pct = len(subset) / total * 100 if total else 0
        score_mean = subset["score"].mean()
        print(f"  {name:12s} : {len(subset):5d} exemples ({pct:.1f}%) | score moyen = {score_mean:.2f}")

    print("\nPréparation terminée avec succès.")


if __name__ == "__main__":
    main()
