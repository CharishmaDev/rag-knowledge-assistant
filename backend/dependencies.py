import hashlib
from typing import Annotated

from fastapi import Header, Request


def session_id(x_session_token: Annotated[str, Header(pattern=r"^[0-9a-f]{64}$")]) -> str:
    return hashlib.sha256(x_session_token.encode()).hexdigest()


def services(request: Request):
    return request.app.state.services
