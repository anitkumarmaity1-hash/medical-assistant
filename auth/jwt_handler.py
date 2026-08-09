# auth/jwt_handler.py
# JWT issuing + verification.
#
# Replaces the old design where /chat and /upload re-verified
# username+password on EVERY single request. Now:
#   - Login happens once at /auth/login (or /auth/admin-login).
#   - The server returns a signed JWT (username + role + expiry).
#   - The client stores it and sends "Authorization: Bearer <token>"
#     on every subsequent /chat and /upload call.
#   - The server just verifies the signature — no DB hit, no bcrypt,
#     on every chat message.
#
# AUDIT FIX (item 5-6): for a system gating access to role-tiered
# medical content, a single long-lived (60 min) token was too coarse —
# a compromised or demoted account stayed valid until it naturally
# expired, with no way to cut it off sooner. This now issues TWO
# tokens:
#   - access token:  short-lived (default 15 min), used for /chat and
#                     /upload on every request, same as before.
#   - refresh token:  longer-lived (default 7 days), used ONLY to mint
#                     a new access token via /auth/refresh — never
#                     accepted directly by get_current_user().
# Both carry a unique `jti` (JWT id) and are checked against a
# server-side revocation list (database/db_handler.revoke_token /
# is_token_revoked) on every decode — so calling /auth/logout (or an
# admin revoking a specific session) takes effect immediately, without
# waiting out the token's expiry.
#
# HS256 is intentionally kept (not upgraded to RS256) — this is a
# single-backend deployment, so there's no need for asymmetric keys
# unless multiple independent services need to verify tokens without
# holding the signing secret.

import os
import uuid
from datetime import datetime, timedelta, timezone
from jose import jwt, JWTError
from fastapi import HTTPException, status

JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY", "")
JWT_ALGORITHM = "HS256"
JWT_EXPIRY_MINUTES = int(os.getenv("JWT_EXPIRY_MINUTES", "15"))
JWT_REFRESH_EXPIRY_DAYS = int(os.getenv("JWT_REFRESH_EXPIRY_DAYS", "7"))


def _require_secret():
    if not JWT_SECRET_KEY:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="JWT_SECRET_KEY is not configured on this server."
        )


def _encode(username: str, role: str, expiry: timedelta, token_type: str) -> tuple:
    """Returns (token, jti, expires_at) for a token of the given type."""
    now = datetime.now(timezone.utc)
    jti = uuid.uuid4().hex
    expires_at = now + expiry
    payload = {
        "sub": username,
        "role": role,
        "type": token_type,
        "jti": jti,
        "iat": now,
        "exp": expires_at,
    }
    token = jwt.encode(payload, JWT_SECRET_KEY, algorithm=JWT_ALGORITHM)
    return token, jti, expires_at


def create_access_token(username: str, role: str) -> str:
    """Issues a short-lived signed access JWT. Used for /chat and /upload."""
    _require_secret()
    token, _, _ = _encode(username, role, timedelta(minutes=JWT_EXPIRY_MINUTES), "access")
    return token


def create_refresh_token(username: str, role: str) -> str:
    """Issues a longer-lived refresh JWT, used ONLY to mint new access tokens."""
    _require_secret()
    token, _, _ = _encode(username, role, timedelta(days=JWT_REFRESH_EXPIRY_DAYS), "refresh")
    return token


def _decode_raw(token: str) -> dict:
    _require_secret()
    try:
        return jwt.decode(token, JWT_SECRET_KEY, algorithms=[JWT_ALGORITHM])
    except JWTError:
        # Covers expired signature, bad signature, malformed token — all
        # treated the same way from the client's point of view.
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session expired or invalid. Please log in again."
        )


def decode_access_token(token: str) -> dict:
    """
    Verifies signature + expiry + revocation status, and that this is
    actually an ACCESS token (not a refresh token presented where an
    access token was expected). Returns {'username', 'role', 'jti'}.
    """
    from database.db_handler import is_token_revoked

    payload = _decode_raw(token)
    if payload.get("type") != "access":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="A refresh token cannot be used directly — call /auth/refresh first."
        )
    if is_token_revoked(payload["jti"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session has been revoked. Please log in again."
        )
    return {"username": payload["sub"], "role": payload["role"], "jti": payload["jti"]}


def decode_refresh_token(token: str) -> dict:
    """Verifies a refresh token and returns {'username', 'role', 'jti'}."""
    from database.db_handler import is_token_revoked

    payload = _decode_raw(token)
    if payload.get("type") != "refresh":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="An access token cannot be used as a refresh token."
        )
    if is_token_revoked(payload["jti"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session has been revoked. Please log in again."
        )
    return {"username": payload["sub"], "role": payload["role"], "jti": payload["jti"]}