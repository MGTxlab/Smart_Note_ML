"""
Entraînement du modèle CamemBERT pour la régression de score.
Exécuter avec : python src/train.py
"""
import sys
from pathlib import Path

import pandas as pd
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import (
    MODEL_NAME,
    MAX_LENGTH,
    BATCH_SIZE,
    EVAL_BATCH_SIZE,
    NUM_EPOCHS,
    LEARNING_RATE,
    WEIGHT_DECAY,
    WARMUP_RATIO,
    GRADIENT_ACCUMULATION_STEPS,
    SAVE_STRATEGY,
    EVAL_STRATEGY,
    LOAD_BEST_MODEL_AT_END,
    METRIC_FOR_BEST_MODEL,
    GREATER_IS_BETTER,
    FP16,
    SEED,
    TRAIN_FILE,
    VALIDATION_FILE,
    MODEL_SAVE_DIR,
    LOGS_DIR,
)
from src.dataset import ExamScoringDataset
from src.metrics import compute_metrics_for_trainer


def load_split(path: Path) -> pd.DataFrame:
    if not path.exists():
        print(f"ERREUR : '{path}' introuvable. Exécutez d'abord : python src/prepare_data.py")
        sys.exit(1)
    return pd.read_json(path, lines=True)


def main():
    print("=" * 60)
    print("  ENTRAÎNEMENT CAMEMBERT")
    print("=" * 60)

    # Création des dossiers de sortie
    MODEL_SAVE_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    # Détection CUDA
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_fp16 = FP16 and device == "cuda"
    print(f"\nDispositif : {device.upper()}")
    if device == "cuda":
        print(f"GPU        : {torch.cuda.get_device_name(0)}")
        free, total = torch.cuda.mem_get_info(0)
        print(f"VRAM libre : {free/(1024**3):.2f} Go / {total/(1024**3):.2f} Go")
    print(f"fp16       : {use_fp16}")

    # Chargement des données
    print(f"\nChargement des données...")
    df_train = load_split(TRAIN_FILE)
    df_val = load_split(VALIDATION_FILE)
    print(f"  Train      : {len(df_train)} exemples")
    print(f"  Validation : {len(df_val)} exemples")

    # Tokenizer
    print(f"\nChargement du tokenizer '{MODEL_NAME}'...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # Datasets PyTorch
    train_dataset = ExamScoringDataset(
        texts=df_train["texte_final"].tolist(),
        scores=df_train["score"].tolist(),
        tokenizer=tokenizer,
        max_length=MAX_LENGTH,
    )
    val_dataset = ExamScoringDataset(
        texts=df_val["texte_final"].tolist(),
        scores=df_val["score"].tolist(),
        tokenizer=tokenizer,
        max_length=MAX_LENGTH,
    )

    # Modèle
    print(f"\nChargement du modèle '{MODEL_NAME}'...")
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=1,
        problem_type="regression",
    )

    # Calcul du nombre de warmup steps (équivalent à warmup_ratio)
    steps_per_epoch = max(1, len(train_dataset) // (BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS))
    warmup_steps = int(steps_per_epoch * NUM_EPOCHS * WARMUP_RATIO)

    # Arguments d'entraînement
    training_args = TrainingArguments(
        output_dir=str(MODEL_SAVE_DIR),
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        warmup_steps=warmup_steps,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        fp16=use_fp16,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=LOAD_BEST_MODEL_AT_END,
        metric_for_best_model=METRIC_FOR_BEST_MODEL,
        greater_is_better=GREATER_IS_BETTER,
        logging_steps=50,
        save_total_limit=2,
        seed=SEED,
        report_to="none",
        dataloader_pin_memory=(device == "cuda"),
    )

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics_for_trainer,
        processing_class=tokenizer,
    )

    # Entraînement
    print("\nDébut de l'entraînement...")
    train_result = trainer.train()

    # Sauvegarde finale
    print(f"\nSauvegarde du meilleur modèle dans : {MODEL_SAVE_DIR}")
    trainer.save_model(str(MODEL_SAVE_DIR))
    tokenizer.save_pretrained(str(MODEL_SAVE_DIR))

    # Résultats
    metrics = train_result.metrics
    print("\nRésultats d'entraînement :")
    for k, v in metrics.items():
        print(f"  {k:35s} : {v:.4f}" if isinstance(v, float) else f"  {k:35s} : {v}")

    print("\nEntraînement terminé avec succès.")
    print(f"Modèle sauvegardé dans : {MODEL_SAVE_DIR}")


if __name__ == "__main__":
    main()
