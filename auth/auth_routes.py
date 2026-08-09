# auth/auth_routes.py
# HTTP routes for signup / login / admin-login / refresh / logout.
#
# CHANGED: /login and /admin-login now issue BOTH a short-lived
# access_token and a longer-lived refresh_token (audit item 5-6). The
# client uses access_token as "Authorization: Bearer <token>" for every
# /chat and /upload call, and calls /auth/refresh with refresh_token to
# get a new access_token once it expires — without re-sending the
# password. /auth/logout revokes both tokens server-side immediately.

from fastapi import APIRouter, Request, Depends, HTTPException, status
from pydantic import BaseModel
from auth.auth_handler import signup_user, login_user, admin_login
from auth.jwt_handler import (
    create_access_token, create_refresh_token, decode_refresh_token
)
from core.limiter import limiter
from core.security import get_current_user

router = APIRouter(prefix="/auth", tags=["Authentication"])


class SignupRequest(BaseModel):
    username: str
    password: str
    role: str


class LoginRequest(BaseModel):
    username: str
    password: str


class AdminLoginRequest(BaseModel):
    username: str
    password: str


class RefreshRequest(BaseModel):
    refresh_token: str


class LogoutRequest(BaseModel):
    # Optional — older clients that only send the access token still work;
    # the access token gets revoked either way. Sending this too lets
    # logout kill the refresh token as well (see /auth/logout below).
    refresh_token: str | None = None


class TokenResponse(BaseModel):
    message: str
    username: str
    role: str
    access_token: str
    refresh_token: str
    token_type: str = "bearer"


class AccessTokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


def _issue_tokens(result: dict) -> dict:
    access = create_access_token(result["username"], result["role"])
    refresh = create_refresh_token(result["username"], result["role"])
    return {**result, "access_token": access, "refresh_token": refresh, "token_type": "bearer"}


@router.post("/signup")
# throttle brute-force account creation
@limiter.limit("5/minute")
def signup(request: Request, body: SignupRequest):
    """
    Register a new user. Role must be doctor / nurse / patient.
    Admin accounts cannot be created here — see /auth/admin-login.
    """
    return signup_user(body.username, body.password, body.role)


@router.post("/login", response_model=TokenResponse)
# throttle brute-force password guessing
@limiter.limit("10/minute")
def login(request: Request, body: LoginRequest):
    """Verifies credentials ONCE and returns an access+refresh token pair."""
    result = login_user(body.username, body.password)
    return _issue_tokens(result)


@router.post("/admin-login", response_model=TokenResponse)
@limiter.limit("5/minute")
def admin_login_route(request: Request, body: AdminLoginRequest):
    """
    Admin-only login, validated against ADMIN_USERNAME / ADMIN_PASSWORD
    env vars. Returns an access+refresh token pair with role="admin".
    """
    result = admin_login(body.username, body.password)
    return _issue_tokens(result)


@router.post("/refresh", response_model=AccessTokenResponse)
@limiter.limit("30/minute")
def refresh_access_token(request: Request, body: RefreshRequest):
    """
    Exchanges a valid, non-revoked refresh token for a new short-lived
    access token — item 5-6. The refresh token itself is left valid
    (not rotated) for simplicity; call /auth/logout to revoke it early.

    AUDIT FIX: previously trusted `role` from the refresh token's OWN
    payload — a role frozen at login time. Since the refresh token can
    live up to JWT_REFRESH_EXPIRY_DAYS (default 7 days), a demoted or
    disabled account could keep minting valid access tokens carrying
    its OLD role for up to 7 days after the change. Role is now
    re-read from the database on every refresh, so a role change (or
    an account being deleted) takes effect on the very next refresh
    instead of waiting out the refresh token's lifetime.
    """
    payload = decode_refresh_token(body.refresh_token)

    from database.db_handler import get_user
    current_user = get_user(payload["username"])
    if not current_user:
        # Account no longer exists (or DB is unreachable) — don't hand
        # out a fresh access token for a stale identity.
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Account no longer available. Please log in again."
        )

    new_access = create_access_token(payload["username"], current_user["role"])
    return {"access_token": new_access, "token_type": "bearer"}


@router.post("/logout")
@limiter.limit("30/minute")
def logout(request: Request, body: LogoutRequest = LogoutRequest(),
           user: dict = Depends(get_current_user)):
    """
    Revokes the CURRENT access token immediately (item 5-6) — a
    compromised or demoted account can be cut off without waiting for
    natural token expiry.

    AUDIT FIX: previously only the access token was revoked — a
    refresh token the client failed to discard (or that had already
    been copied off-device) stayed valid and could keep minting new
    access tokens even after "logout". If the client sends its
    refresh_token in the request body too, it's decoded and revoked
    here as well. Decode failures (expired/malformed/already-revoked)
    are swallowed — logout should never itself fail just because the
    refresh token was already unusable.
    """
    from database.db_handler import revoke_token
    from datetime import datetime, timezone, timedelta
    from auth.jwt_handler import (
        JWT_EXPIRY_MINUTES, JWT_REFRESH_EXPIRY_DAYS, decode_refresh_token as _decode_refresh
    )

    revoke_token(user["jti"], datetime.now(timezone.utc) + timedelta(minutes=JWT_EXPIRY_MINUTES))

    revoked_refresh = False
    if body.refresh_token:
        try:
            refresh_payload = _decode_refresh(body.refresh_token)
            revoke_token(
                refresh_payload["jti"],
                datetime.now(timezone.utc) + timedelta(days=JWT_REFRESH_EXPIRY_DAYS)
            )
            revoked_refresh = True
        except HTTPException:
            pass  # already invalid/expired/revoked — nothing more to do

    return {
        "message": "Logged out. Access token revoked."
        + (" Refresh token revoked." if revoked_refresh else
           " Refresh token was not provided — discard it client-side.")
    }