import json
import os
from secrets import compare_digest
from typing import Annotated, Literal

from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel


class Identity(BaseModel):
    user_id: str
    tenant_id: str
    role: Literal["user", "operator"]

    @property
    def owner(self) -> tuple[str, str]:
        return self.tenant_id, self.user_id


def load_credentials(identities: list[dict]) -> list[tuple[bytes, Identity]]:
    users = {entry["user_id"]: Identity.model_validate(entry) for entry in identities}
    tokens = json.loads(os.environ.get("NIMBUSDESK_TOKENS", "{}"))
    if not isinstance(tokens, dict) or set(tokens) != users.keys():
        raise ValueError("NIMBUSDESK_TOKENS must define a token for each fixture identity")
    if any(not isinstance(token, str) or not token or not token.isascii() or not token.isprintable()
           or any(character.isspace() for character in token) for token in tokens.values()):
        raise ValueError("NIMBUSDESK_TOKENS must contain nonempty ASCII bearer tokens")
    if len(set(tokens.values())) != len(tokens):
        raise ValueError("NIMBUSDESK_TOKENS contains duplicated tokens")
    return [(token.encode(), users[user]) for user, token in tokens.items()]


bearer = HTTPBearer(auto_error=False)


def authenticate(request: Request, credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]) -> Identity:
    if credentials is not None:
        supplied = credentials.credentials.encode()
        for token, identity in request.app.state.credentials:
            if compare_digest(token, supplied):
                return identity
    raise HTTPException(401, "Bearer token required", headers={"WWW-Authenticate": "Bearer"})


Caller = Annotated[Identity, Depends(authenticate)]
