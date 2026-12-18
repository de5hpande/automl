"""Shared-secret check between the Node gateway and this API.

The gateway authenticates users; this API only checks that the caller is
the gateway (X-Internal-Token header). With AI_API_TOKEN empty the check
is off - for local development only.
"""

import hmac
from typing import Annotated

from fastapi import Header, HTTPException, status

from app.core.config import get_settings


def verify_token(x_internal_token: Annotated[str | None, Header()] = None) -> None:
    expected = get_settings().api_token
    if expected is None:
        return
    if x_internal_token is None or not hmac.compare_digest(x_internal_token, expected.get_secret_value()):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or missing X-Internal-Token")
