# SPDX-License-Identifier: Apache-2.0
"""Who may approve from the dashboard. Read-only unless we can name the reviewer."""

from __future__ import annotations

import os
from typing import Any, Mapping, Optional

TRUST_HEADER_ENV = "AI_UDF_TRANSPILE_TRUST_HEADER"
REVIEWERS_ENV = "AI_UDF_TRANSPILE_REVIEWERS"


def resolve_reviewer(
    headers: Mapping[str, str], user: Any = None, env: Optional[Mapping[str, str]] = None
) -> Optional[str]:
    """The reviewer to record, or None (read-only).

    Identity comes from the header named by ``AI_UDF_TRANSPILE_TRUST_HEADER`` (set
    it only behind a proxy that overwrites it on every request) or a logged-in
    ``st.login`` user (matched on verified email). ``AI_UDF_TRANSPILE_REVIEWERS``
    (comma-separated) limits who counts; a login user is refused without it, since
    any account at the IdP can log in.
    """
    env = os.environ if env is None else env
    allowed = {r.strip().lower() for r in (env.get(REVIEWERS_ENV) or "").split(",") if r.strip()}
    name = (env.get(TRUST_HEADER_ENV) or "").strip().lower()
    if name:
        lowered = {k.lower(): v for k, v in headers.items()}
        who = (lowered.get(name) or "").strip()
        if who:
            return who if not allowed or who.lower() in allowed else None
    # Only a verified email counts: a missing claim is unverified, and some IdPs send "false".
    if user is not None and getattr(user, "is_logged_in", False):
        if str(getattr(user, "email_verified", "")).lower() == "true":
            email = (getattr(user, "email", None) or "").strip()
            if email and email.lower() in allowed:
                return email
    return None
