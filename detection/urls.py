from django.urls import path
from . import views

urlpatterns = [
    path("", views.index, name="home"),        # home page with upload
    path("result/", views.result, name="result"),
    path("about/", views.about, name="about"),
    path("contact/", views.contact, name="contact"),
]
