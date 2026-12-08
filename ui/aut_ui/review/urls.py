from django.urls import path

from aut_ui.review import views

urlpatterns = [
    path("", views.index, name="catalog"),
    path("row/<str:udf_key>/", views.row, name="row"),
    path("row/<str:udf_key>/decide/", views.decide, name="decide"),
    path("row/<str:udf_key>/annotate/", views.annotate, name="annotate"),
    path("export/", views.export, name="export"),
    path("api/rows", views.api_rows, name="api_rows"),
    path("api/rows/<str:udf_key>", views.api_row, name="api_row"),
]
