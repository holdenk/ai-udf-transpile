from django.apps import AppConfig
from django.db.models.signals import post_migrate

from aut_ui.review.access import REVIEWERS


def _create_reviewers(using, **kwargs):
    from django.contrib.auth.models import Group

    Group.objects.using(using).get_or_create(name=REVIEWERS)


class ReviewConfig(AppConfig):
    name = "aut_ui.review"
    label = "review"

    def ready(self):
        # This app has no models, so it never gets its own post_migrate; ride auth's.
        post_migrate.connect(_create_reviewers, sender=self.apps.get_app_config("auth"))
