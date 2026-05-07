from django.db import models


class Prediction(models.Model):
    question      = models.TextField()
    reponse       = models.TextField()
    note_predite  = models.FloatField()
    note_arrondie = models.IntegerField()
    niveau        = models.CharField(max_length=20)
    commentaire   = models.TextField()
    nb_mots       = models.IntegerField(default=0)
    created_at    = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"{self.created_at:%Y-%m-%d %H:%M} — {self.note_predite:.2f}/5 ({self.niveau})"

    @property
    def note_sur_5(self):
        return f"{self.note_predite:.2f} / 5"

    @property
    def score_pct(self):
        return int(self.note_predite / 5 * 100)
