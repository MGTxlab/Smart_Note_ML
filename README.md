# Notation Automatique des Examens avec BERT

Système de notation automatique des réponses d'examen utilisant **CamemBERT** (fine-tuning, régression de score 0–5), **PyTorch + CUDA**, et une interface web **Django**.

---

## Technologies

| Composant        | Technologie                          |
|-----------------|--------------------------------------|
| Modèle NLP       | CamemBERT (`camembert-base`)         |
| Deep Learning    | PyTorch + CUDA (NVIDIA RTX)          |
| Fine-tuning      | Hugging Face Transformers + Trainer  |
| Données          | Pandas, JSON Lines                   |
| Métriques        | Scikit-learn, SciPy (RMSE, MAE, QWK)|
| Interface web    | Django 5 + Bootstrap 5               |
| Visualisation    | Matplotlib                           |

---

## Structure du projet

```
SMART_NOTE_ML/
├── data/
│   ├── raw/dataset_20000.jsonl        ← Placez votre dataset ici
│   └── processed/                     ← Généré par prepare_data.py
├── src/
│   ├── config.py                      ← Configuration centrale
│   ├── check_cuda.py                  ← Vérification GPU
│   ├── prepare_data.py                ← Préparation du dataset
│   ├── dataset.py                     ← Dataset PyTorch
│   ├── train.py                       ← Entraînement CamemBERT
│   ├── evaluate.py                    ← Évaluation + graphiques
│   ├── predict.py                     ← Prédiction individuelle
│   └── metrics.py                     ← RMSE, MAE, R2, Pearson, QWK
├── ml_model/
│   ├── predict_model.py               ← Chargement modèle pour Django
│   └── saved_model/                   ← Modèle entraîné (généré)
├── notation_project/                  ← Paramètres Django
├── notation_app/                      ← Application Django
├── outputs/                           ← Logs, résultats, graphiques
├── manage.py
└── requirements.txt
```

---

## Installation

### 1. Créer l'environnement virtuel

```powershell
python -m venv venv
venv\Scripts\activate
pip install --upgrade pip
```

### 2. Installer PyTorch avec CUDA

> **Choisissez la commande selon votre version CUDA :**

**CUDA 12.1 (recommandé pour RTX 30xx/40xx) :**
```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

**CUDA 11.8 (RTX 20xx ou drivers plus anciens) :**
```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

> Pour connaître votre version CUDA : `nvidia-smi`

### 3. Installer les dépendances

```powershell
pip install -r requirements.txt
```

---

## Placement du dataset

Placez votre fichier JSONL ici :

```
data/raw/dataset_20000.jsonl
```

Format attendu (une ligne JSON par exemple) :
```json
{"question": "...", "reponse": "...", "score": 4, "split": "train"}
```

---

## Commandes à exécuter dans l'ordre

```powershell
# 1. Vérifier CUDA
python src/check_cuda.py

# 2. Préparer le dataset
python src/prepare_data.py

# 3. Entraîner le modèle
python src/train.py

# 4. Évaluer le modèle
python src/evaluate.py

# 5. Migrer Django et lancer le serveur
python manage.py migrate
python manage.py runserver
```

Ouvrez ensuite : **http://127.0.0.1:8000**

---

## Prédiction interactive (terminal)

```powershell
python src/predict.py
```

---

## Configuration GPU (src/config.py)

Ajustez selon votre VRAM :

| VRAM GPU   | BATCH_SIZE | MAX_LENGTH | GRAD_ACCUM |
|-----------|------------|------------|------------|
| >= 16 Go  | 16         | 256        | 1          |
| 8-16 Go   | 8          | 128        | 1          |
| 4-8 Go    | 4          | 128        | 2          |
| < 4 Go    | 2          | 64         | 4          |

---

## Metriques d'evaluation

| Metrique | Description                          |
|---------|--------------------------------------|
| RMSE    | Erreur quadratique moyenne           |
| MAE     | Erreur absolue moyenne               |
| R2      | Coefficient de determination         |
| Pearson | Correlation de Pearson               |
| QWK     | Quadratic Weighted Kappa             |

---

## Resultats

Apres evaluation, les fichiers suivants sont generes :

- `outputs/results/metrics.json`
- `outputs/results/predictions_test.csv`
- `outputs/figures/score_distribution.png`
- `outputs/figures/predicted_vs_real.png`
- `outputs/figures/errors_by_question.png`

---

## Problemes courants

**CUDA not available :**
```
Reinstallez PyTorch : pip install torch --index-url https://download.pytorch.org/whl/cu121
Mettez a jour les drivers NVIDIA
```

**CUDA out of memory :**
```
Dans src/config.py : reduisez BATCH_SIZE a 4, MAX_LENGTH a 128
Augmentez GRADIENT_ACCUMULATION_STEPS a 2
```

**Modele introuvable dans Django :**
```
Entrainez d'abord : python src/train.py
Le modele doit etre dans : ml_model/saved_model/
```

**ModuleNotFoundError :**
```
Verifiez que votre venv est active : venv\Scripts\activate
Reinstallez : pip install -r requirements.txt
```

---

## Docker

Docker n'est **pas recommande** pour ce projet sur Windows avec NVIDIA RTX.
Utilisez directement l'environnement `venv` Python local — plus fiable et sans friction CUDA.
