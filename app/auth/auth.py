"""
Authentication layer.

Deliberately simple for the demo (shared API key header) but isolated in
its own module with a FastAPI dependency, so it can be swapped for
OAuth2/JWT + per-tenant RBAC (Q64 multi-tenancy) without touching route
handlers — only this dependency changes.
"""
from fastapi import Header, HTTPException, status
from app.config import get_settings


def verify_api_key(x_api_key: str = Header(...)):
    settings = get_settings()
    if x_api_key != settings.api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key",
        )
    return True
