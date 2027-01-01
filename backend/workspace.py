"""Optional HTTP Basic authentication for a single-process, trusted deployment."""
import base64
from contextvars import ContextVar
import hmac
import json
import os
from pathlib import Path
import re
from starlette.responses import PlainTextResponse

current = ContextVar("workspace", default=None)


def accounts():
    config = os.getenv("REPOMIND_USERS_FILE")
    if config is not None:
        data = json.loads(Path(config).read_text(encoding="utf-8-sig"))
    elif "REPOMIND_ACCESS_TOKEN" in os.environ:
        data = {"owner": os.environ["REPOMIND_ACCESS_TOKEN"]}
    elif any(os.getenv(k) for k in ("RENDER_EXTERNAL_HOSTNAME", "REPOMIND_HOST",
                                    "RAILWAY_ENVIRONMENT_ID", "RAILWAY_PUBLIC_DOMAIN")):
        raise ValueError("Hosted mode requires REPOMIND_ACCESS_TOKEN or REPOMIND_USERS_FILE")
    else:
        return {}
    if not isinstance(data, dict) or not data or any(
            not re.fullmatch("[a-z0-9][a-z0-9_-]{0,39}", user) or not isinstance(secret,str)
            or len(secret)<16 or not secret.isascii() for user,secret in data.items()):
        raise ValueError("Expected lowercase account IDs and ASCII access tokens of at least 16 characters")
    return data


class WorkspaceAuth:
    def __init__(self,app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if (scope["type"] != "http" or not self.app_state(scope)
                or (scope["method"] == "GET" and scope["path"] in ("/readyz", "/demo"))):
            return await self.app(scope,receive,send)
        users = self.app_state(scope)
        user, key = "", ""
        try:
            scheme, encoded = dict(scope["headers"]).get(b"authorization",b"").split(b" ",1)
            if scheme.lower() == b"basic":
                user,key = base64.b64decode(encoded,validate=True).decode("ascii").split(":",1)
        except (ValueError,UnicodeError):
            pass
        if not hmac.compare_digest(users.get(user,""),key) or user not in users:
            return await PlainTextResponse("Sign in to RepoMind",401,
                headers={"WWW-Authenticate":'Basic realm="RepoMind"', "Cache-Control":"no-store"})(scope,receive,send)
        token = current.set(user)
        try:
            await self.app(scope,receive,send)
        finally:
            current.reset(token)

    @staticmethod
    def app_state(scope):
        return scope["app"].state.accounts
