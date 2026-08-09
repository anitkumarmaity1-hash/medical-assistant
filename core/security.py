# core/security.py
# FastAPI dependency that turns "Authorization: Bearer <token>" into
# {"username", "role"} for any protected route. Used by /chat and
# /upload instead of the old per-request username+password body.

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from auth.jwt_handler import decode_access_token

# auto_error=False so we can raise our own, friendlier 401 message
bearer_scheme = HTTPBearer(auto_error=False)


def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(bearer_scheme)
) -> dict:
    """Every protected route depends on this. Requires a valid bearer JWT."""
    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing bearer token. Log in via /auth/login first."
        )
    return decode_access_token(credentials.credentials)


def require_admin(user: dict = Depends(get_current_user)) -> dict:
    """Same as get_current_user, but 403s anyone who isn't admin."""
    if user["role"] != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin role required."
        )
    return user
