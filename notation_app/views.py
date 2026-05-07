import json
import logging

from django.db.models import Avg, Count, Max, Min
from django.shortcuts import render, get_object_or_404
from django.views.decorators.http import require_http_methods

from .forms import NotationForm
from .models import Prediction

logger = logging.getLogger(__name__)

_BADGE_COLORS = {
    "Excellent":   "success",
    "Bon":         "primary",
    "Correct":     "info",
    "Moyen":       "warning",
    "Faible":      "danger",
    "Insuffisant": "dark",
}

_NIVEAU_ICONS = {
    "Excellent":   "⭐⭐⭐",
    "Bon":         "⭐⭐",
    "Correct":     "⭐",
    "Moyen":       "🔶",
    "Faible":      "🔴",
    "Insuffisant": "❌",
}

_NIVEAU_ORDER = ["Insuffisant", "Faible", "Moyen", "Correct", "Bon", "Excellent"]


def _build_explanation(reponse: str, note: float) -> dict:
    """Génère une explication structurée de la note prédite."""
    mots = reponse.split()
    nb_mots = len(mots)

    # Analyse de la longueur
    if nb_mots < 10:
        longueur_label = "Très courte"
        longueur_impact = "negative"
        longueur_detail = f"La réponse ne contient que {nb_mots} mot(s). Une réponse développée est attendue."
    elif nb_mots < 30:
        longueur_label = "Courte"
        longueur_impact = "warning"
        longueur_detail = f"La réponse contient {nb_mots} mots. Davantage de développement améliorerait la note."
    elif nb_mots <= 80:
        longueur_label = "Idéale"
        longueur_impact = "positive"
        longueur_detail = f"La réponse contient {nb_mots} mots, une longueur adaptée."
    elif nb_mots <= 150:
        longueur_label = "Détaillée"
        longueur_impact = "positive"
        longueur_detail = f"La réponse est bien développée ({nb_mots} mots)."
    else:
        longueur_label = "Très longue"
        longueur_impact = "warning"
        longueur_detail = f"La réponse est très longue ({nb_mots} mots). La concision est aussi une qualité."

    # Score de cohérence approximatif (basé sur la note)
    if note >= 4.5:
        coherence = ("Excellente", "positive", "Le contenu correspond parfaitement aux attentes.")
        precision = ("Très précise", "positive", "Les concepts clés sont présents et bien utilisés.")
        structure = ("Bien structurée", "positive", "La réponse est organisée et claire.")
    elif note >= 3.5:
        coherence = ("Bonne", "positive", "Le contenu est globalement correct avec quelques imprécisions.")
        precision = ("Bonne", "positive", "La plupart des concepts attendus sont abordés.")
        structure = ("Correcte", "positive", "La structure est satisfaisante.")
    elif note >= 2.5:
        coherence = ("Partielle", "warning", "Le contenu est partiellement correct mais manque de profondeur.")
        precision = ("Moyenne", "warning", "Certains concepts clés sont absents ou imprécis.")
        structure = ("À améliorer", "warning", "La réponse pourrait être mieux organisée.")
    elif note >= 1.5:
        coherence = ("Insuffisante", "negative", "Le contenu présente des lacunes importantes.")
        precision = ("Faible", "negative", "Les concepts essentiels sont mal maîtrisés.")
        structure = ("Désorganisée", "negative", "La réponse manque de structure et de cohérence.")
    else:
        coherence = ("Très insuffisante", "negative", "La réponse ne répond pas à la question posée.")
        precision = ("Très faible", "negative", "Les concepts attendus sont absents.")
        structure = ("Absente", "negative", "Aucune structure claire détectée.")

    return {
        "nb_mots":        nb_mots,
        "longueur_label": longueur_label,
        "longueur_impact": longueur_impact,
        "longueur_detail": longueur_detail,
        "coherence":      coherence,
        "precision":      precision,
        "structure":      structure,
    }


def index(request):
    stats = Prediction.objects.aggregate(
        total=Count("id"),
        moyenne=Avg("note_predite"),
    )
    return render(request, "notation_app/index.html", {
        "form":    NotationForm(),
        "stats":   stats,
    })


@require_http_methods(["GET", "POST"])
def predict(request):
    if request.method == "GET":
        return render(request, "notation_app/predict.html", {"form": NotationForm()})

    form = NotationForm(request.POST)
    if not form.is_valid():
        return render(request, "notation_app/predict.html", {"form": form})

    question = form.cleaned_data["question"].strip()
    reponse  = form.cleaned_data["reponse"].strip()

    try:
        from ml_model.predict_model import predict as ml_predict, is_model_available

        if not is_model_available():
            return render(request, "notation_app/predict.html", {
                "form":  form,
                "error": "Le modèle n'est pas encore entraîné. Exécutez : python src/train.py",
            })

        result = ml_predict(question, reponse)

    except FileNotFoundError as e:
        logger.error(f"Modèle introuvable : {e}")
        return render(request, "notation_app/predict.html", {"form": form, "error": str(e)})
    except Exception as e:
        logger.exception(f"Erreur prédiction : {e}")
        return render(request, "notation_app/predict.html", {
            "form": form, "error": f"Erreur inattendue : {e}",
        })

    note    = result.get("note_predite")
    niveau  = result.get("niveau", "Inconnu")
    nb_mots = len(reponse.split())

    # Sauvegarde en base de données
    pred_obj = Prediction.objects.create(
        question      = question,
        reponse       = reponse,
        note_predite  = note,
        note_arrondie = result.get("note_arrondie"),
        niveau        = niveau,
        commentaire   = result.get("commentaire"),
        nb_mots       = nb_mots,
    )

    explication = _build_explanation(reponse, note)

    context = {
        "pred_id":       pred_obj.id,
        "question":      question,
        "reponse":       reponse,
        "note_predite":  note,
        "note_arrondie": result.get("note_arrondie"),
        "note_sur_5":    result.get("note_sur_5"),
        "niveau":        niveau,
        "commentaire":   result.get("commentaire"),
        "badge_color":   _BADGE_COLORS.get(niveau, "secondary"),
        "niveau_icon":   _NIVEAU_ICONS.get(niveau, ""),
        "score_pct":     int(note / 5 * 100),
        "explication":   explication,
        "form":          NotationForm(),
    }
    return render(request, "notation_app/result.html", context)


def dashboard(request):
    qs = Prediction.objects.all()
    total = qs.count()

    if total == 0:
        return render(request, "notation_app/dashboard.html", {"total": 0})

    agg = qs.aggregate(
        moyenne=Avg("note_predite"),
        maximum=Max("note_predite"),
        minimum=Min("note_predite"),
        mots_moy=Avg("nb_mots"),
    )

    _NIVEAU_COLORS = {
        "Insuffisant": "#6c757d",
        "Faible":      "#dc3545",
        "Moyen":       "#ffc107",
        "Correct":     "#0dcaf0",
        "Bon":         "#0d6efd",
        "Excellent":   "#198754",
    }

    # Distribution des niveaux — liste ordonnée pour Chart.js
    niveau_counts_raw = dict(qs.values_list("niveau").annotate(n=Count("id")))
    niveau_labels  = _NIVEAU_ORDER
    niveau_data    = [niveau_counts_raw.get(n, 0) for n in _NIVEAU_ORDER]
    niveau_clrs    = [_NIVEAU_COLORS[n] for n in _NIVEAU_ORDER]

    # Pour les barres horizontales dans le template
    niveau_rows = [
        {"nom": n, "count": niveau_counts_raw.get(n, 0), "color": _NIVEAU_COLORS[n]}
        for n in _NIVEAU_ORDER
    ]

    # Distribution des scores arrondis (0–5)
    score_dist_raw = dict(qs.values_list("note_arrondie").annotate(n=Count("id")))
    score_labels = ["0", "1", "2", "3", "4", "5"]
    score_data   = [score_dist_raw.get(s, 0) for s in range(6)]

    # 10 dernières prédictions
    recent = list(qs[:10])
    for p in recent:
        p.badge_color = _BADGE_COLORS.get(p.niveau, "secondary")

    context = {
        "total":       total,
        "agg":         agg,
        "niveau_rows": niveau_rows,
        # JSON pré-sérialisé pour Chart.js (injecté avec |safe dans le template)
        "chart_niveau_labels": json.dumps(niveau_labels,  ensure_ascii=False),
        "chart_niveau_data":   json.dumps(niveau_data),
        "chart_niveau_colors": json.dumps(niveau_clrs),
        "chart_score_labels":  json.dumps(score_labels),
        "chart_score_data":    json.dumps(score_data),
        "recent":      recent,
    }
    return render(request, "notation_app/dashboard.html", context)


def history(request):
    niveau_filter = request.GET.get("niveau", "")
    search        = request.GET.get("q", "").strip()

    qs = Prediction.objects.all()
    if niveau_filter and niveau_filter in _NIVEAU_ORDER:
        qs = qs.filter(niveau=niveau_filter)
    if search:
        qs = qs.filter(question__icontains=search) | qs.filter(reponse__icontains=search)

    for p in qs:
        p.badge_color = _BADGE_COLORS.get(p.niveau, "secondary")
        p.niveau_icon = _NIVEAU_ICONS.get(p.niveau, "")

    context = {
        "predictions":    qs,
        "niveaux":        _NIVEAU_ORDER,
        "niveau_filter":  niveau_filter,
        "search":         search,
        "total":          qs.count(),
        "badge_colors":   _BADGE_COLORS,
    }
    return render(request, "notation_app/history.html", context)


def prediction_detail(request, pk):
    pred = get_object_or_404(Prediction, pk=pk)
    explication = _build_explanation(pred.reponse, pred.note_predite)
    context = {
        "pred":          pred,
        "badge_color":   _BADGE_COLORS.get(pred.niveau, "secondary"),
        "niveau_icon":   _NIVEAU_ICONS.get(pred.niveau, ""),
        "score_pct":     pred.score_pct,
        "explication":   explication,
    }
    return render(request, "notation_app/detail.html", context)
