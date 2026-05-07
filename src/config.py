"""
Configuration centrale du projet de notation automatique.
Modifier ces valeurs pour adapter l'entraînement à votre GPU.
"""
from pathlib import Path

# === Chemins du projet ===
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODEL_SAVE_DIR = BASE_DIR / "ml_model" / "saved_model"
LOGS_DIR = BASE_DIR / "outputs" / "logs"
RESULTS_DIR = BASE_DIR / "outputs" / "results"
FIGURES_DIR = BASE_DIR / "outputs" / "figures"

# Fichiers de données
RAW_DATASET = DATA_RAW_DIR / "dataset_20000.jsonl"
TRAIN_FILE = DATA_PROCESSED_DIR / "train.jsonl"
VALIDATION_FILE = DATA_PROCESSED_DIR / "validation.jsonl"
TEST_FILE = DATA_PROCESSED_DIR / "test.jsonl"

# === Modèle ===
MODEL_NAME = "camembert-base"

# === Paramètres d'entraînement ===
# Si votre GPU a peu de VRAM (< 8 Go), réduisez BATCH_SIZE à 4 et MAX_LENGTH à 128
MAX_LENGTH = 128
BATCH_SIZE = 8           # Réduire à 4 si CUDA out of memory
EVAL_BATCH_SIZE = 16     # Peut être plus grand car pas de gradient
NUM_EPOCHS = 3
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
GRADIENT_ACCUMULATION_STEPS = 1  # Augmenter à 2 si peu de VRAM

# Stratégie de sauvegarde
SAVE_STRATEGY = "epoch"
EVAL_STRATEGY = "epoch"
LOAD_BEST_MODEL_AT_END = True
METRIC_FOR_BEST_MODEL = "rmse"
GREATER_IS_BETTER = False

# Mixed precision (fp16) — activé automatiquement si CUDA disponible
FP16 = True

# Seed pour la reproductibilité
SEED = 42

# === Paramètres de notation ===
MIN_SCORE = 0.0
MAX_SCORE = 5.0

# Seuils des niveaux de notation
NIVEAU_SEUILS = [
    (4.5, 5.0, "Excellent",     "Réponse complète, précise et bien structurée."),
    (3.5, 4.5, "Bon",           "Bonne réponse avec quelques points à améliorer."),
    (2.5, 3.5, "Correct",       "Réponse acceptable mais incomplète."),
    (1.5, 2.5, "Moyen",         "Réponse partielle avec des lacunes importantes."),
    (0.5, 1.5, "Faible",        "Réponse très insuffisante."),
    (0.0, 0.5, "Insuffisant",   "Réponse absente ou hors sujet."),
]
