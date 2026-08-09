# auth/auth_handler.py
# Password hashing + all login/signup business logic.
#
# CHANGED: the old authenticate_user() — which /chat and /upload used
# to call on EVERY request to re-verify username+password — is gone.
# Credentials are now verified exactly once, at /auth/login or
# /auth/admin-login, which issue a JWT (see auth/jwt_handler.py).
# Every later request just presents that token.

import os
import re
# direct bcrypt use (passlib conflicts with newer bcrypt versions)
import bcrypt
# constant-time comparisons for admin credentials
import secrets
from fastapi import HTTPException, status
from database.db_handler import (
    create_user, get_user, record_failed_login, reset_failed_login, is_account_locked
)

# single hardcoded admin account, from env only
ADMIN_USERNAME = os.getenv("ADMIN_USERNAME")
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD")

# item 3-4: pin the bcrypt cost factor explicitly for auditability
# rather than relying on the library default, which can silently change
# between bcrypt versions.
BCRYPT_ROUNDS = int(os.getenv("BCRYPT_ROUNDS", "12"))

# item 7-8: a small blocklist of the most common breached/trivial
# passwords, checked at signup. This isn't a substitute for a real
# breached-password service (e.g. HaveIBeenPwned's k-anonymity API) —
# this deployment's network egress allowlist doesn't currently include
# api.pwnedpasswords.com — but it stops the most trivial "12345678" /
# "password1" class of signups cheaply and locally. Swap this for a
# real HIBP k-anonymity check if/when that domain is added to the
# egress allowlist.
COMMON_WEAK_PASSWORDS = {
    "password", "password1", "password123", "12345678", "123456789",
    "qwerty123", "letmein123", "welcome123", "admin1234", "changeme123",
    "iloveyou1", "monkey123", "football1", "abc123456", "passw0rd",
}


def hash_password(plain_password: str) -> str:
    """Converts a plain password into a secure bcrypt hash for storage."""
    password_bytes = plain_password.encode('utf-8')
    # random salt per password, explicit cost factor (item 3-4)
    salt = bcrypt.gensalt(rounds=BCRYPT_ROUNDS)
    hashed = bcrypt.hashpw(password_bytes, salt)
    return hashed.decode('utf-8')


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Checks a typed password against its stored bcrypt hash."""
    return bcrypt.checkpw(
        plain_password.encode('utf-8'),
        hashed_password.encode('utf-8')
    )


# Only these roles can self-register — "admin" is never one of them.
VALID_ROLES = ["doctor", "nurse", "patient"]


def _validate_password_strength(password: str) -> None:
    """
    item 7-8: raised minimum length (was 6) plus a basic composition
    check and a common-password blocklist. Not a full zxcvbn-style
    entropy estimate, but stops the weakest signups cheaply.
    """
    if len(password) < 10:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Password must be at least 10 characters."
        )
    if password.lower() in COMMON_WEAK_PASSWORDS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="This password is too common. Please choose a stronger one."
        )
    has_letter = bool(re.search(r"[A-Za-z]", password))
    has_digit = bool(re.search(r"\d", password))
    if not (has_letter and has_digit):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Password must contain at least one letter and one number."
        )


def signup_user(username: str, password: str, role: str) -> dict:
    """Validates input, hashes the password, and inserts a new user."""
    if role not in VALID_ROLES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid role '{role}'. Choose from: {VALID_ROLES}"
        )
    _validate_password_strength(password)

    hashed = hash_password(password)
    result = create_user(username, hashed, role)

    if "error" in result:                                       # e.g. username already taken
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=result["error"]
        )
    return {
        "message": f"✅ User '{username}' registered successfully!",
        "role": role
    }


def login_user(username: str, password: str) -> dict:
    """Looks up a regular (non-admin) user and verifies their password.

    item 7-8: adds PER-ACCOUNT failed-login tracking on top of the
    existing per-IP rate limit on the /auth/login route — a distributed
    brute-force attempt (many IPs, one target account) is invisible to
    an IP-based limiter alone.
    """
    if is_account_locked(username):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many failed login attempts. Please try again later."
        )

    user = get_user(username)
    if not user or not verify_password(password, user["password"]):
        # Same error whether the user doesn't exist or the password is
        # wrong — don't leak which one it was.
        if user:
            record_failed_login(username)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password."
        )

    reset_failed_login(username)
    return {
        "message": f"✅ Welcome back, {username}!",
        "username": username,
        "role": user["role"]
    }


def admin_login(username: str, password: str) -> dict:
    """
    Validates admin credentials against ADMIN_USERNAME / ADMIN_PASSWORD
    env vars only. The admin account is never stored in the database
    and cannot be created via /auth/signup.
    """
    if not ADMIN_USERNAME or not ADMIN_PASSWORD:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Admin login is not configured on this server."
        )

    valid_user = secrets.compare_digest(username, ADMIN_USERNAME)
    valid_pass = secrets.compare_digest(password, ADMIN_PASSWORD)

    if not (valid_user and valid_pass):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid admin credentials."
        )

    return {
        "message": "✅ Welcome back, admin!",
        "username": username,
        "role": "admin"
    }