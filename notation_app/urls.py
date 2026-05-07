from django.urls import path
from . import views

app_name = "notation_app"

urlpatterns = [
    path("",                    views.index,             name="index"),
    path("predict/",            views.predict,           name="predict"),
    path("dashboard/",          views.dashboard,         name="dashboard"),
    path("history/",            views.history,           name="history"),
    path("history/<int:pk>/",   views.prediction_detail, name="detail"),
]
