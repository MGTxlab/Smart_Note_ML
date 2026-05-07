import logging

from django.shortcuts import render
from django.views.decorators.http import require_http_methods

from .forms import NotationForm

logger = logging.getLogger(__name__)

# Badge CSS Bootstrap selon le niveau
_BADGE_COLORS = {
    "Excellent":    "success",
    "Bon":          "primary",
    "Correct":      "info",
    "Moyen":        "warning",
    "Faible":       "danger",
    "Insuffisant":  "dark",
}

# Icônes selon le niveau
_NIVEAU_ICONS = {
    "Excellent":    "⭐⭐⭐",
    "Bon":          "⭐⭐",
    "Correct":      "⭐",
    "Moyen":        "🔶",
    "Faible":       "🔴",
    "Insuffisant":  "❌",
}


def index(request):
    """Page d'accueil avec le formulaire de notation."""
    form = NotationForm()
    return render(request, "notation_app/index.html", {"form": form})


@require_http_methods(["GET", "POST"])
def predict(request):
    """Traite le formulaire et affiche la prédiction."""
    if request.method == "GET":
        form = NotationForm()
        return render(request, "notation_app/predict.html", {"form": form})

    form = NotationForm(request.POST)
    if not form.is_valid():
        return render(request, "notation_app/predict.html", {"form": form})

    question = form.cleaned_data["question"].strip()
    reponse  = form.cleaned_data["reponse"].strip()

    try:
        from ml_model.predict_model import predict as ml_predict, is_model_available

        if not is_model_available():
            error_msg = (
                "Le modèle n'est pas encore entraîné. "
                "Exécutez : python src/train.py"
            )
            return render(request, "notation_app/predict.html", {
                "form": form,
                "error": error_msg,
            })

        result = ml_predict(question, reponse)

    except FileNotFoundError as e:
        logger.error(f"Modèle introuvable : {e}")
        return render(request, "notation_app/predict.html", {
            "form": form,
            "error": str(e),
        })
    except Exception as e:
        logger.exception(f"Erreur lors de la prédiction : {e}")
        return render(request, "notation_app/predict.html", {
            "form": form,
            "error": f"Erreur inattendue : {e}",
        })

    niveau = result.get("niveau", "Inconnu")
    context = {
        "question":       question,
        "reponse":        reponse,
        "note_predite":   result.get("note_predite"),
        "note_arrondie":  result.get("note_arrondie"),
        "note_sur_5":     result.get("note_sur_5"),
        "niveau":         niveau,
        "commentaire":    result.get("commentaire"),
        "badge_color":    _BADGE_COLORS.get(niveau, "secondary"),
        "niveau_icon":    _NIVEAU_ICONS.get(niveau, ""),
        # Pourcentage pour la barre de progression (score / 5 * 100)
        "score_pct":      int(result.get("note_predite", 0) / 5 * 100),
        "form":           NotationForm(),  # Formulaire vide pour retenter
    }
    return render(request, "notation_app/result.html", context)
