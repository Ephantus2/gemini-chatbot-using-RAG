from django.urls import path
from . import views

urlpatterns = [
    path("chat/", views.ChatbotAPIView.as_view())
]