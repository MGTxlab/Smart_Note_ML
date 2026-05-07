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
Voici un README complet que tu peux copier directement dans ton fichier :

# Smart Note ML — Système de notation automatique des examens avec CamemBERT

## 1. Présentation du projet

**Smart Note ML** est une application de Machine Learning permettant de noter automatiquement des réponses d’examen à l’aide d’un modèle de type BERT, plus précisément **CamemBERT**, adapté au traitement automatique du français.

L’objectif du projet est de prédire automatiquement une note entre **0 et 5** à partir d’une question d’examen et de la réponse donnée par un étudiant.

Le projet utilise :

- **CamemBERT** pour l’analyse du texte en français ;
- **PyTorch** et **Hugging Face Transformers** pour l’entraînement du modèle ;
- **CUDA** pour accélérer l’entraînement avec une carte graphique NVIDIA RTX ;
- **Django** pour afficher une interface web locale ;
- **JSON Lines** comme format de dataset.

---

## 2. Fonctionnalités principales

L’application permet de :

- charger un dataset au format JSON Lines ;
- préparer les données d’entraînement, validation et test ;
- fine-tuner CamemBERT sur des réponses d’examen notées ;
- évaluer le modèle avec plusieurs métriques ;
- sauvegarder le modèle entraîné ;
- lancer une interface web avec Django ;
- saisir une question et une réponse ;
- obtenir automatiquement une note prédite sur 5 ;
- afficher un niveau d’appréciation : Excellent, Bon, Correct, Moyen, Faible ou Insuffisant.

---

## 3. Technologies utilisées

- Python
- PyTorch
- CUDA
- Hugging Face Transformers
- CamemBERT
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Django
- HTML / CSS
- Bootstrap
- JSON Lines

---
---
## 4. Structure du projet

```
Smart_Note_ML/
│
├── data/
│   ├── raw/
│   │   └── dataset_20000.jsonl
│   │
│   └── processed/
│       ├── train.jsonl
│       ├── validation.jsonl
│       └── test.jsonl
│
├── src/
│   ├── config.py
│   ├── check_cuda.py
│   ├── prepare_data.py
│   ├── dataset.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   └── metrics.py
│
├── ml_model/
│   ├── predict_model.py
│   └── saved_model/
│
├── notation_project/
│   ├── settings.py
│   ├── urls.py
│   ├── asgi.py
│   └── wsgi.py
│
├── notation_app/
│   ├── templates/
│   │   └── notation_app/
│   │       ├── base.html
│   │       ├── index.html
│   │       ├── predict.html
│   │       └── result.html
│   │
│   ├── static/
│   │   └── notation_app/
│   │       └── style.css
│   │
│   ├── forms.py
│   ├── views.py
│   ├── urls.py
│   └── apps.py
│
├── outputs/
│   ├── logs/
│   ├── results/
│   │   ├── metrics.json
│   │   ├── predictions_test.csv
│   │   └── error_analysis.csv
│   │
│   └── figures/
│       ├── score_distribution.png
│       ├── predicted_vs_real.png
│       └── errors_by_question.png
│
├── manage.py
├── requirements.txt
├── README.md
└── .gitignore
```

---
5. Description du dataset
Le dataset utilisé est au format JSON Lines.

Chaque ligne correspond à une réponse d’étudiant notée.

Exemple :

{
  "id": 1,
  "question_id": 1,
  "theme": "Intelligence artificielle",
  "question": "Qu'est-ce que l'intelligence artificielle ?",
  "reponse": "L'intelligence artificielle permet aux machines d'apprendre et de prendre des décisions.",
  "score": 5,
  "niveau": "Excellent",
  "split": "train"
}

Colonnes principales utilisées :

Colonne	Description
question	Question posée à l’étudiant
reponse	Réponse donnée par l’étudiant
score	Note humaine entre 0 et 5
split	Partie du dataset : train, validation ou test

Le modèle reçoit un texte final sous la forme :

Question : ... Réponse : ...

Cela permet au modèle de noter la réponse en tenant compte de la question posée.

6. Installation du projet
6.1. Ouvrir le dossier du projet
cd C:\Users\PC\Desktop\Smart_Note_ML
6.2. Créer l’environnement virtuel
python -m venv venv
6.3. Activer l’environnement virtuel
venv\Scripts\activate

Après activation, le terminal doit afficher :

(venv)
6.4. Mettre à jour pip
python -m pip install --upgrade pip
7. Installation de PyTorch avec CUDA

Le projet utilise une carte graphique NVIDIA RTX avec CUDA.

Installation de PyTorch avec CUDA 12.6 :

pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126

Vérification de CUDA :

python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA non disponible')"

Résultat attendu :

True
NVIDIA GeForce RTX 3050 Ti Laptop GPU
8. Installation des autres dépendances
pip install -r requirements.txt
9. Vérification CUDA avec le script du projet
python src/check_cuda.py

Ce script affiche :

si CUDA est disponible ;
le nom du GPU ;
la mémoire GPU disponible ;
la version CUDA utilisée par PyTorch.
10. Préparation du dataset

Le fichier JSON Lines doit être placé ici :

data\raw\dataset_20000.jsonl

Pour préparer les données :

python src/prepare_data.py

Cette commande génère :

data\processed\train.jsonl
data\processed\validation.jsonl
data\processed\test.jsonl
11. Configuration de l’entraînement

Les paramètres se trouvent dans :

src\config.py

Configuration recommandée pour une RTX 3050 Ti avec 4 Go de VRAM :

MAX_LENGTH = 128
BATCH_SIZE = 2
EVAL_BATCH_SIZE = 4
NUM_EPOCHS = 2
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
GRADIENT_ACCUMULATION_STEPS = 4

Cette configuration permet d’éviter les erreurs de mémoire GPU.

12. Entraînement du modèle

Pour lancer l’entraînement de CamemBERT :

python src/train.py

Pendant l’entraînement, il est possible de surveiller le GPU avec :

nvidia-smi

À la fin, le modèle est sauvegardé dans :

ml_model\saved_model

Ce dossier contient notamment :

config.json
model.safetensors
tokenizer_config.json
special_tokens_map.json
sentencepiece.bpe.model
13. Évaluation du modèle

Après l’entraînement, lancer :

python src/evaluate.py

Cette commande génère les fichiers suivants :

outputs\results\metrics.json
outputs\results\predictions_test.csv
outputs\results\error_analysis.csv

Elle génère aussi des graphiques dans :

outputs\figures
14. Métriques utilisées

Le modèle est évalué avec les métriques suivantes :

Métrique	Description
RMSE	Erreur quadratique moyenne
MAE	Erreur absolue moyenne
R2	Qualité globale de la régression
Pearson	Corrélation entre notes réelles et notes prédites
QWK	Quadratic Weighted Kappa, métrique importante pour la notation automatique

La métrique QWK est particulièrement utile car elle mesure l’accord entre les notes humaines et les notes prédites par le modèle.

15. Lancement de l’application Django

Avant de lancer le serveur, appliquer les migrations :

python manage.py migrate

Puis lancer le serveur Django :

python manage.py runserver

Ouvrir ensuite le navigateur à l’adresse :

http://127.0.0.1:8000
16. Utilisation de l’application

Dans l’interface web :

saisir une question d’examen ;
saisir la réponse de l’étudiant ;
cliquer sur le bouton de notation ;
consulter la note prédite sur 5 ;
consulter le niveau et le commentaire automatique.

Exemple :

Question :
Qu'est-ce que le Machine Learning ?

Réponse :
Le Machine Learning permet à une machine d'apprendre à partir des données pour faire des prédictions.

Résultat attendu :

Note prédite : 4.8 / 5
Niveau : Excellent
17. Commandes complètes depuis zéro
cd C:\Users\PC\Desktop\Smart_Note_ML

python -m venv venv

venv\Scripts\activate

python -m pip install --upgrade pip

pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126

pip install -r requirements.txt

python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA non disponible')"

python src/check_cuda.py

python src/prepare_data.py

python src/train.py

python src/evaluate.py

python manage.py migrate

python manage.py runserver

Puis ouvrir :

http://127.0.0.1:8000
18. Commandes pour lancer le projet après installation

Si le modèle est déjà entraîné, il suffit de faire :

cd C:\Users\PC\Desktop\Smart_Note_ML

venv\Scripts\activate

python manage.py runserver

Puis ouvrir :

http://127.0.0.1:8000

Il n’est pas nécessaire de relancer l’entraînement à chaque fois.

19. En cas d’erreur CUDA out of memory

Si une erreur mémoire GPU apparaît, modifier src/config.py :

BATCH_SIZE = 1
EVAL_BATCH_SIZE = 2
GRADIENT_ACCUMULATION_STEPS = 8
MAX_LENGTH = 128
NUM_EPOCHS = 2

Puis relancer :

python src/train.py
20. En cas d’erreur liée au dataset

Vérifier que le fichier existe bien :

dir data\raw

Le fichier doit être :

dataset_20000.jsonl

Si le nom du fichier est différent, il faut soit le renommer, soit modifier le chemin dans :

src\config.py

Puis relancer :

python src/prepare_data.py
21. En cas d’erreur Django liée au modèle

Vérifier que le modèle entraîné est bien présent :

dir ml_model\saved_model

Si le dossier est vide, relancer l’entraînement :

python src/train.py

Puis relancer Django :

python manage.py runserver
22. Résultats obtenus

Lors de l’entraînement sur le dataset synthétique, le modèle a obtenu de très bons résultats sur l’ensemble de validation, avec des métriques élevées comme RMSE faible, R2 proche de 1, Pearson proche de 1 et QWK proche de 1.

Ces résultats montrent que le modèle apprend correctement la structure du dataset.

Cependant, il faut noter que le dataset utilisé est synthétique. Pour une utilisation réelle, il serait nécessaire de tester le système sur des réponses authentiques d’étudiants corrigées par des enseignants.

23. Limites du projet

Le projet présente certaines limites :

le dataset utilisé est synthétique ;
les réponses réelles d’étudiants peuvent être plus variées ;
le modèle peut être sensible aux fautes, aux réponses ambiguës ou hors sujet ;
une validation avec des enseignants serait nécessaire ;
un plus grand dataset réel améliorerait la fiabilité du système.
24. Améliorations possibles

Plusieurs améliorations sont possibles :

utiliser un dataset réel d’examen ;
ajouter plusieurs correcteurs humains pour mesurer l’accord inter-annotateurs ;
améliorer le barème de notation ;
ajouter une explication de la note prédite ;
créer un tableau de bord pour suivre les résultats ;
ajouter un historique des corrections ;
intégrer un système d’authentification ;
déployer l’application sur un serveur ;
tester d’autres modèles comme FlauBERT, DistilCamemBERT ou XLM-RoBERTa.
25. Conclusion

Smart Note ML est un projet complet de Machine Learning appliqué au traitement automatique du langage naturel.

Il combine :

un dataset structuré ;
un modèle CamemBERT fine-tuné ;
une accélération GPU avec CUDA ;
une évaluation avec des métriques adaptées ;
une interface web Django.

Le système permet de démontrer comment l’intelligence artificielle peut être utilisée pour assister la correction automatique des réponses d’examen.