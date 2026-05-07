from django import forms


class NotationForm(forms.Form):
    question = forms.CharField(
        label="Question d'examen",
        widget=forms.Textarea(attrs={
            "class": "form-control",
            "rows": 4,
            "placeholder": "Ex : Qu'est-ce que l'intelligence artificielle ?",
        }),
        max_length=1000,
        help_text="Saisissez la question posée à l'étudiant.",
    )
    reponse = forms.CharField(
        label="Réponse de l'étudiant",
        widget=forms.Textarea(attrs={
            "class": "form-control",
            "rows": 6,
            "placeholder": "Ex : L'intelligence artificielle est une branche...",
        }),
        max_length=2000,
        help_text="Saisissez la réponse rédigée par l'étudiant.",
    )
