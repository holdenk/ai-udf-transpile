from functools import wraps

from django.core.exceptions import PermissionDenied

REVIEWERS = "reviewers"


def is_reviewer(user):
    return user.is_authenticated and (user.is_superuser or user.groups.filter(name=REVIEWERS).exists())


def reviewer_only(view):
    @wraps(view)
    def wrapped(request, *args, **kwargs):
        if not is_reviewer(request.user):
            raise PermissionDenied("reviewers only")
        return view(request, *args, **kwargs)

    return wrapped


def review_context(request):
    return {"can_review": is_reviewer(request.user)}
