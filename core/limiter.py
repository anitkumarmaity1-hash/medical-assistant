# core/limiter.py
# One shared rate-limiter instance, imported by every router that needs
# per-endpoint request throttling (auth routes, chat routes).

from slowapi import Limiter
# rate-limits by client IP
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)
