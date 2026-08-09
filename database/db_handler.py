# database/db_handler.py
# MongoDB connection + all user-collection and conversation-history CRUD.
#
# Connection is lazy and self-healing: get_database() is called fresh
# on every DB access (never cached at import time), so a cold-start
# connection failure doesn't permanently disable chat memory for the
# life of the process. Every function below gets its own collection
# handle by CALLING _users_collection()/_conversations_collection()
# — there is no module-level `users_collection` / `conversations_collection`
# variable anywhere in this file. If you see either of those names as a
# bare assignment (`conversations_collection = ...`) outside these two
# getter functions, that's a leftover from a partial edit — delete it.

from pymongo import MongoClient, ASCENDING
from pymongo.errors import PyMongoError
import certifi
import os
import uuid
import threading
import time
from datetime import datetime, timezone
from dotenv import load_dotenv

load_dotenv()

MONGO_URI = os.getenv("MONGO_URI")
DB_NAME = os.getenv("DB_NAME", "medical_chatbot")

CONVERSATION_TTL_HOURS = int(os.getenv("CONVERSATION_TTL_HOURS", "24"))
MAX_HISTORY_TURNS = int(os.getenv("MAX_HISTORY_TURNS", "3"))
# AUDIT FIX (item 1-2): how often the background health-check pings
# Mongo. Previously a dropped connection was only noticed on the NEXT
# incoming request, which paid the full 5s serverSelectionTimeoutMS
# cost before falling back. The watchdog below detects a drop within
# this interval instead, so the fallback path is already primed by the
# time a real request arrives.
HEALTH_CHECK_INTERVAL_SECONDS = int(os.getenv("DB_HEALTH_CHECK_INTERVAL", "30"))

_client = None
_db = None
_indexes_ready = False
_watchdog_started = False
_watchdog_lock = threading.Lock()


def get_database():
    """Returns the cached DB handle, or attempts a fresh connection.
    Also starts the background health-check watchdog on first successful
    connection (item 1-2)."""
    global _client, _db
    if _db is not None:
        return _db
    if not MONGO_URI:
        print("❌ MongoDB connection failed: MONGO_URI is empty — "
              "check the Colab Secret name/toggle or your .env file")
        return None
    try:
        _client = MongoClient(
            MONGO_URI,
            serverSelectionTimeoutMS=5000,
            tlsCAFile=certifi.where(),
        )
        _client.admin.command("ping")
        print("✅ MongoDB connected successfully!")
        _db = _client[DB_NAME]
        _ensure_indexes(_db)
        _start_health_check_watchdog()
        return _db
    except Exception as e:
        # item 1-2: broad `except Exception` here is deliberate, not
        # sloppy — ANY failure to connect (network error, DNS failure,
        # auth error, or a raw PyMongoError) should degrade the exact
        # same way: log it and return None so callers fall back
        # gracefully, rather than only catching PyMongo's own exception
        # hierarchy and letting anything else propagate as a 500.
        print(f"❌ MongoDB connection failed: {type(e).__name__}: {e}")
        _client = None
        _db = None
        return None


def _start_health_check_watchdog():
    """
    item 1-2: a lightweight background thread that pings Mongo every
    HEALTH_CHECK_INTERVAL_SECONDS and, on failure, proactively clears
    the cached client/db so the NEXT call to get_database() reconnects
    immediately instead of returning a dead handle that fails deeper
    inside a query. Started once per process, on the first successful
    connection — daemon thread, so it never blocks process shutdown.
    """
    global _watchdog_started
    with _watchdog_lock:
        if _watchdog_started:
            return
        _watchdog_started = True

    def _loop():
        global _client, _db
        while True:
            time.sleep(HEALTH_CHECK_INTERVAL_SECONDS)
            if _client is None:
                continue
            try:
                _client.admin.command("ping")
            except Exception as e:
                print(f"⚠️  MongoDB health-check failed ({e}) — "
                      f"will reconnect on next access")
                _client = None
                _db = None

    thread = threading.Thread(target=_loop, daemon=True, name="mongo-health-check")
    thread.start()


def _ensure_indexes(db):
    global _indexes_ready
    if _indexes_ready:
        return
    try:
        coll = db["conversations"]
        coll.create_index("created_at", expireAfterSeconds=CONVERSATION_TTL_HOURS * 3600)
        coll.create_index([("session_id", ASCENDING), ("created_at", ASCENDING)])
        coll.create_index([("username", ASCENDING), ("created_at", ASCENDING)])
        # AUDIT FIX: moved out of revoke_token() — that function used to
        # call create_index() on every single logout, an unnecessary
        # round-trip on a hot path. Created once here instead.
        db["revoked_tokens"].create_index("expires_at", expireAfterSeconds=0)
        _indexes_ready = True
    except Exception as e:
        print(f"⚠️  Could not create conversation indexes: {e}")


def _users_collection():
    """Returns a live users Collection object, or None. ALWAYS call this
    with parentheses — never assign it to a variable without calling it."""
    db = get_database()
    return db["users"] if db is not None else None


def _conversations_collection():
    """Returns a live conversations Collection object, or None. ALWAYS
    call this with parentheses — never assign it to a variable without
    calling it (that's what produces 'function object has no attribute
    find/insert_one')."""
    db = get_database()
    return db["conversations"] if db is not None else None


# ─────────────────────────────────────────────────────────────────
# USERS
# ─────────────────────────────────────────────────────────────────

def create_user(username: str, hashed_password: str, role: str) -> dict:
    """Inserts a new user document. Returns a success dict or an error dict."""
    coll = _users_collection()
    if coll is None:
        return {"error": "Database unavailable — please try again shortly."}
    try:
        if coll.find_one({"username": username}):
            return {"error": f"User '{username}' already exists."}

        user_doc = {
            "username": username,
            "password": hashed_password,
            "role": role
        }

        result = coll.insert_one(user_doc)
        return {
            "success": True,
            "message": f"User '{username}' created!",
            "id": str(result.inserted_id)
        }
    except Exception as e:
        return {"error": str(e)}


def get_user(username: str) -> dict | None:
    """Finds a single user by username. Returns None if not found."""
    coll = _users_collection()
    if coll is None:
        return None
    try:
        return coll.find_one({"username": username}, {"_id": 0})
    except Exception as e:
        print(f"❌ Error finding user: {e}")
        return None


def get_all_users() -> list:
    """Returns all users, with passwords stripped. Admin/debug use only."""
    coll = _users_collection()
    if coll is None:
        return []
    try:
        return list(coll.find({}, {"_id": 0, "password": 0}))
    except Exception as e:
        print(f"❌ Error fetching users: {e}")
        return []


# ─────────────────────────────────────────────────────────────────
# PER-ACCOUNT FAILED-LOGIN TRACKING (audit item 7-8)
# ─────────────────────────────────────────────────────────────────
# The existing @limiter.limit("10/minute") on /auth/login only throttles
# by client IP — a distributed brute-force attempt (many IPs, one
# target account) is invisible to it. These helpers add a PER-ACCOUNT
# counter so a single username can be locked out regardless of how many
# different IPs are trying it.

FAILED_LOGIN_LOCKOUT_THRESHOLD = int(os.getenv("FAILED_LOGIN_LOCKOUT_THRESHOLD", "5"))
FAILED_LOGIN_LOCKOUT_MINUTES = int(os.getenv("FAILED_LOGIN_LOCKOUT_MINUTES", "15"))


def record_failed_login(username: str) -> None:
    """Increments the failed-attempt counter for a username; locks the
    account for FAILED_LOGIN_LOCKOUT_MINUTES once the threshold is hit."""
    coll = _users_collection()
    if coll is None:
        return
    try:
        user = coll.find_one({"username": username}, {"failed_login_count": 1})
        new_count = (user.get("failed_login_count", 0) if user else 0) + 1
        update = {"$set": {"failed_login_count": new_count}}
        if new_count >= FAILED_LOGIN_LOCKOUT_THRESHOLD:
            from datetime import timedelta
            update["$set"]["locked_until"] = datetime.now(timezone.utc) + timedelta(
                minutes=FAILED_LOGIN_LOCKOUT_MINUTES)
        coll.update_one({"username": username}, update)
    except Exception as e:
        print(f"⚠️  Could not record failed login for '{username}': {e}")


def reset_failed_login(username: str) -> None:
    """Clears the failed-attempt counter/lockout after a successful login."""
    coll = _users_collection()
    if coll is None:
        return
    try:
        coll.update_one(
            {"username": username},
            {"$set": {"failed_login_count": 0}, "$unset": {"locked_until": ""}}
        )
    except Exception as e:
        print(f"⚠️  Could not reset failed-login state for '{username}': {e}")


def is_account_locked(username: str) -> bool:
    """True if this account is currently within its lockout window."""
    coll = _users_collection()
    if coll is None:
        return False
    try:
        user = coll.find_one({"username": username}, {"locked_until": 1})
        if not user or not user.get("locked_until"):
            return False
        locked_until = user["locked_until"]
        if locked_until.tzinfo is None:
            locked_until = locked_until.replace(tzinfo=timezone.utc)
        return datetime.now(timezone.utc) < locked_until
    except Exception as e:
        print(f"⚠️  Could not check lockout state for '{username}': {e}")
        return False


# ─────────────────────────────────────────────────────────────────
# JWT REVOCATION LIST (audit item 5-6)
# ─────────────────────────────────────────────────────────────────
# A simple Mongo collection of revoked token ids (jti), checked on every
# decode_access_token() call — so a compromised or demoted account can
# be cut off immediately rather than waiting out the token's natural
# expiry window. TTL-indexed so revoked entries clean themselves up
# once the token would have expired anyway.

def revoke_token(jti: str, expires_at: datetime) -> None:
    """Marks a token id as revoked until its natural expiry."""
    db = get_database()
    if db is None:
        return
    try:
        coll = db["revoked_tokens"]
        coll.update_one(
            {"jti": jti},
            {"$set": {"jti": jti, "expires_at": expires_at,
                      "revoked_at": datetime.now(timezone.utc)}},
            upsert=True
        )
    except Exception as e:
        print(f"⚠️  Could not revoke token: {e}")


def is_token_revoked(jti: str) -> bool:
    """True if this token id has been explicitly revoked (logout, demotion, etc)."""
    db = get_database()
    if db is None:
        # Fail OPEN on a DB outage — an auth backend outage shouldn't
        # lock every currently-logged-in user out; the token's own
        # signature+expiry check still applies.
        return False
    try:
        return db["revoked_tokens"].find_one({"jti": jti}) is not None
    except Exception as e:
        print(f"⚠️  Could not check token revocation: {e}")
        return False


# ─────────────────────────────────────────────────────────────────
# CONVERSATION HISTORY (multi-turn memory)
# ─────────────────────────────────────────────────────────────────

def new_session_id() -> str:
    """Generates a fresh opaque session id for a new chat thread."""
    return uuid.uuid4().hex


def save_turn(session_id: str, username: str, role: str,
              question: str, answer: str) -> None:
    """Persists one Q/A exchange. Silently no-ops if Mongo is unavailable."""
    coll = _conversations_collection()
    if coll is None:
        return
    try:
        coll.insert_one({
            "session_id": session_id,
            "username": username,
            "role": role,
            "question": question,
            "answer": answer,
            "created_at": datetime.now(timezone.utc)
        })
    except Exception as e:
        print(f"⚠️  Could not save conversation turn: {e}")


def get_recent_turns(session_id: str, limit: int = MAX_HISTORY_TURNS) -> list:
    """Returns up to `limit` most recent Q/A turns for a session, oldest first."""
    coll = _conversations_collection()
    if coll is None:
        return []
    try:
        cursor = coll.find(
            {"session_id": session_id},
            {"_id": 0, "question": 1, "answer": 1}
        ).sort("created_at", -1).limit(limit)
        turns = list(cursor)
        turns.reverse()
        return turns
    except Exception as e:
        print(f"⚠️  Could not fetch conversation history: {e}")
        return []


def get_user_sessions(username: str, limit: int = 30) -> list:
    """
    Returns this user's conversation threads, most-recently-active
    first — one row per session_id, with a title (first question) and
    turn count. Backs GET /chat/sessions / the "Chat History" tab.
    """
    coll = _conversations_collection()
    if coll is None:
        return []
    try:
        pipeline = [
            {"$match": {"username": username}},
            {"$sort": {"created_at": 1}},
            {"$group": {
                "_id": "$session_id",
                "first_question": {"$first": "$question"},
                "turn_count": {"$sum": 1},
                "last_active": {"$last": "$created_at"},
            }},
            {"$sort": {"last_active": -1}},
            {"$limit": limit},
        ]
        rows = list(coll.aggregate(pipeline))
        return [
            {
                "session_id": r["_id"],
                "title": (r["first_question"] or "")[:60],
                "turn_count": r["turn_count"],
                "last_active": r["last_active"].isoformat() if r.get("last_active") else "",
            }
            for r in rows
        ]
    except Exception as e:
        print(f"⚠️  Could not list sessions: {e}")
        return []


def get_full_session(session_id: str, username: str):
    """
    Full transcript for one thread, oldest first, scoped to `username`
    so one user can never pull another user's session by guessing an
    id. Returns None if the session doesn't exist or isn't theirs.
    """
    coll = _conversations_collection()
    if coll is None:
        return None
    try:
        cursor = coll.find(
            {"session_id": session_id, "username": username},
            {"_id": 0, "question": 1, "answer": 1, "created_at": 1}
        ).sort("created_at", 1)
        turns = list(cursor)
        return turns if turns else None
    except Exception as e:
        print(f"⚠️  Could not fetch session: {e}")
        return None