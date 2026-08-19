# streamlit_app.py
# Streamlit frontend for the RBAC Medical Chatbot.
# Talks to the FastAPI backend (main.py) over HTTP with a JWT bearer
# token. Login state, active session_id, and role are mirrored into
# the URL's query params so a browser refresh (or Streamlit's own
# free-tier cold restarts) doesn't silently wipe the conversation —
# see sync_from_query_params() / persist_to_query_params() below.

import os
import time
import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")

# Site-wide Basic Auth gate credentials — must match SITE_USERNAME/SITE_PASSWORD
# set on the backend. If either is unset here, SITE_AUTH is None and requests
# are sent without Basic Auth (matches backend's "gate skipped" behavior).
SITE_USERNAME = os.getenv("SITE_USERNAME")
SITE_PASSWORD = os.getenv("SITE_PASSWORD")
SITE_AUTH_HEADERS = {
    "X-Site-Auth": f"{SITE_USERNAME}:{SITE_PASSWORD}"} if SITE_USERNAME and SITE_PASSWORD else {}

# Fix #3 — single source of truth for the emergency banner text/order
EMERGENCY_TEXT = "🚨 This is an emergency call 112/911 immediately."

st.set_page_config(page_title="MediAssist — RBAC Medical Chatbot",
                   page_icon="⚕️", layout="wide")

ROLE_COLORS = {
    "patient": "#b5651d",
    "nurse": "#2563eb",
    "doctor": "#7c3aed",
    "admin": "#dc2626",
}

CUSTOM_CSS = """
<style>
:root {
  --ma-bg: #0b0f19;
  --ma-panel: #131826;
  --ma-panel-2: #171d2c;
  --ma-border: #232a3b;
  --ma-accent: #17c199;
  --ma-text: #e7e9ee;
  --ma-text-dim: #8b93a7;
}
[data-testid="stAppViewContainer"] { background: var(--ma-bg); }
[data-testid="stSidebar"] { background: var(--ma-panel); border-right: 1px solid var(--ma-border); }
[data-testid="stHeader"] { background: transparent; }

.ma-card {
  background: var(--ma-panel-2); border: 1px solid var(--ma-border);
  border-radius: 12px; padding: 14px 16px; margin-bottom: 10px;
}
.ma-notice {
  background: rgba(23,193,153,0.08); border: 1px solid rgba(23,193,153,0.25);
  border-radius: 10px; padding: 10px 12px; font-size: 0.82rem; color: var(--ma-text-dim);
}
.ma-badge {
  display: inline-block; padding: 3px 12px; border-radius: 999px;
  font-size: 0.72rem; font-weight: 700; letter-spacing: .03em;
}
.ma-badge-role { background: rgba(23,193,153,0.15); color: var(--ma-accent); }
.ma-badge-connected { background: rgba(23,193,153,0.15); color: var(--ma-accent); }
.ma-badge-disconnected { background: rgba(220,38,38,0.15); color: #f87171; }
.ma-dot { display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:6px; }
.ma-dot-green { background: var(--ma-accent); }
.ma-dot-red { background:#f87171; }

.ma-avatar-row { display:flex; align-items:center; gap:10px; margin: 6px 0 18px 0; }
.ma-avatar {
  min-width: 40px; height: 40px; border-radius: 50%;
  color: white; display: flex; align-items: center; justify-content: center;
  font-weight: 700; font-size: 0.85rem;
}
.ma-nav-label {
  color: var(--ma-text-dim); font-size: 0.72rem; font-weight: 700;
  letter-spacing: .08em; margin: 14px 0 6px 2px;
}
.ma-backend-pill {
  font-size: 0.72rem; color: var(--ma-text-dim); background: var(--ma-panel-2);
  border: 1px solid var(--ma-border); border-radius: 8px; padding: 8px 10px;
  overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
}
.ma-welcome-icon {
  width: 64px; height: 64px; border-radius: 16px; background: rgba(23,193,153,0.12);
  display:flex; align-items:center; justify-content:center; font-size: 1.8rem; margin: 0 auto 14px auto;
}
.ma-footnote { text-align:center; color: var(--ma-text-dim); font-size: 0.75rem; margin-top: 6px; }

div[data-testid="stButton"] button {
  border-radius: 10px; border: 1px solid var(--ma-border); background: var(--ma-panel-2);
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────────────────────────

defaults = {
    "token": None,
    "refresh_token": None,    # AUDIT FIX: was never stored client-side before,
    # so /auth/logout could only ever revoke the
    # access token — the refresh token stayed
    # valid indefinitely. Now stored so logout()
    # can revoke both server-side.
    "username": None,
    "role": None,
    "session_id": None,       # server-issued conversation-thread id
    "messages": [],           # local display history for the active thread
    "view": "chat",           # "chat" or "history"
    "pending_question": None,  # set by a suggestion-chip click
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


def auth_headers() -> dict:
    return {"Authorization": f"Bearer {st.session_state.token}"}


def logout():
    """
    AUDIT FIX: previously this only cleared local session_state — the
    server never learned the session had ended, so the access token
    stayed valid (usable by anyone who'd captured it) until it expired
    naturally, and the refresh token could keep minting new ones for up
    to 7 days. Now calls POST /auth/logout with both tokens so the
    server revokes them immediately. Best-effort: if the API is
    unreachable or the token's already invalid, we still clear local
    state — a user must always be able to log out locally.
    """
    if st.session_state.token:
        try:
            requests.post(
                f"{API_BASE_URL}/auth/logout",
                headers={**SITE_AUTH_HEADERS, **auth_headers()},
                json={"refresh_token": st.session_state.refresh_token},
                timeout=10,
            )
        except requests.exceptions.RequestException:
            pass  # API unreachable — local logout still proceeds below

    for key in defaults:
        st.session_state[key] = defaults[key]
    st.query_params.clear()


# ─────────────────────────────────────────────────────────────────
# PERSISTENCE ACROSS REFRESH — mirror login + thread into the URL
# ─────────────────────────────────────────────────────────────────

def sync_from_query_params():
    """Runs once per script execution. Rehydrates st.session_state from
    the URL on a fresh browser tab/refresh, and reloads that thread's
    full transcript from the server (not just what happened to still
    be sitting in local session_state).

    NOTE: refresh_token is deliberately NOT round-tripped through the
    URL (unlike token/username/role below) — it's longer-lived (days,
    vs. the access token's minutes), so putting it in the URL/browser
    history would widen an already-known exposure window (see
    persist_to_query_params). Practical effect: after a hard page
    refresh, logout() can still revoke the access token but has no
    refresh_token to revoke — same as this project's original
    behavior, just not made worse."""
    qp = st.query_params
    if st.session_state.token is None and qp.get("token"):
        st.session_state.token = qp.get("token")
        st.session_state.username = qp.get("username")
        st.session_state.role = qp.get("role")
        sid = qp.get("session_id") or None
        if sid:
            load_session_transcript(sid, set_view=False)


def persist_to_query_params():
    if st.session_state.token:
        params = {
            "token": st.session_state.token,
            "username": st.session_state.username or "",
            "role": st.session_state.role or "",
        }
        if st.session_state.session_id:
            params["session_id"] = st.session_state.session_id
        st.query_params.update(params)
    else:
        st.query_params.clear()


# ─────────────────────────────────────────────────────────────────
# API HELPERS
# ─────────────────────────────────────────────────────────────────

def api_post(path: str, **kwargs):
    headers = {**SITE_AUTH_HEADERS, **kwargs.pop("headers", {})}
    try:
        return requests.post(f"{API_BASE_URL}{path}", timeout=60, headers=headers, **kwargs)
    except requests.exceptions.RequestException as e:
        st.error(f"Could not reach the API at {API_BASE_URL}: {e}")
        return None


def api_get(path: str, **kwargs):
    headers = {**SITE_AUTH_HEADERS, **kwargs.pop("headers", {})}
    try:
        return requests.get(f"{API_BASE_URL}{path}", timeout=30, headers=headers, **kwargs)
    except requests.exceptions.RequestException as e:
        st.error(f"Could not reach the API at {API_BASE_URL}: {e}")
        return None


def safe_json(resp, fallback: str) -> dict:
    """resp.json() blindly assumes the body is JSON. If the backend ever
    returns something else — an HTML error page from a cold-starting
    Render service, a plain-text 500, a 502 from the proxy — that raises
    requests.exceptions.JSONDecodeError and crashes the whole Streamlit
    script (this was the root cause of the login/signup crash: an
    unwired rate limiter made the backend return a plain-text 500).
    This never raises: on a bad body it falls back to a message that
    includes the actual status code so the real problem is visible."""
    try:
        return resp.json()
    except ValueError:
        snippet = resp.text.strip().replace("\n", " ")
        if len(snippet) > 160:
            snippet = snippet[:160] + "…"
        return {
            "detail": f"{fallback} (server returned HTTP {resp.status_code}"
            f"{': ' + snippet if snippet else ' with an empty body'})"
        }


@st.cache_data(ttl=15, show_spinner=False)
def check_backend_status(base_url: str) -> bool:
    try:
        r = requests.get(f"{base_url}/", timeout=4, headers=SITE_AUTH_HEADERS)
        return r.status_code == 200
    except requests.exceptions.RequestException:
        return False


def try_login(username, password, admin=False):
    path = "/auth/admin-login" if admin else "/auth/login"
    resp = api_post(path, json={"username": username, "password": password})
    if resp is None:
        return
    data = safe_json(resp, "Login failed.")
    if resp.status_code == 200:
        st.session_state.token = data["access_token"]
        st.session_state.refresh_token = data["refresh_token"]
        st.session_state.username = data["username"]
        st.session_state.role = data["role"]
        st.session_state.session_id = None
        st.session_state.messages = []
        persist_to_query_params()
        st.rerun()
    else:
        st.error(data.get("detail", "Login failed."))


def try_signup(username, password, role):
    resp = api_post(
        "/auth/signup", json={"username": username, "password": password, "role": role})
    if resp is None:
        return
    data = safe_json(resp, "Signup failed.")
    if resp.status_code == 200:
        st.success(data.get("message", "Signed up! You can now log in."))
    else:
        st.error(data.get("detail", "Signup failed."))


def send_chat(question: str):
    resp = api_post(
        "/chat",
        headers=auth_headers(),
        json={"question": question, "session_id": st.session_state.session_id}
    )
    if resp is None:
        return None
    if resp.status_code == 401:
        st.warning("Your session expired — please log in again.")
        logout()
        st.rerun()
        return None
    if resp.status_code != 200:
        st.error(safe_json(resp, "Something went wrong.").get(
            "detail", "Something went wrong."))
        return None
    data = safe_json(resp, "Something went wrong.")
    # keep multi-turn memory going
    st.session_state.session_id = data["session_id"]
    persist_to_query_params()
    return data


def stream_words(text: str):
    """Yields the answer word-by-word (with a longer pause at sentence
    ends), so st.write_stream renders it as if it's being typed live —
    word to sentence to paragraph — instead of dumping it all at once."""
    words = text.split(" ")
    for i, word in enumerate(words):
        yield word + (" " if i < len(words) - 1 else "")
        if word.endswith((".", "!", "?", ":")):
            time.sleep(0.16)
        else:
            time.sleep(0.035)


def send_upload(file, role_tag: str):
    files = {"file": (file.name, file.getvalue(), "application/pdf")}
    resp = api_post("/upload", headers=auth_headers(),
                    data={"role_tag": role_tag}, files=files)
    if resp is None:
        return
    data = safe_json(resp, "Upload failed.")
    if resp.status_code == 200:
        st.success(data.get("message", "Uploaded!"))
    else:
        st.error(data.get("detail", "Upload failed."))


def list_sessions() -> list:
    resp = api_get("/chat/sessions", headers=auth_headers())
    if resp is None or resp.status_code != 200:
        return []
    return safe_json(resp, "Could not load sessions.").get("sessions", [])


def load_session_transcript(session_id: str, set_view: bool = True):
    resp = api_get(f"/chat/sessions/{session_id}", headers=auth_headers())
    if resp is None or resp.status_code != 200:
        return
    turns = safe_json(resp, "Could not load conversation.").get("turns", [])
    messages = []
    for t in turns:
        messages.append({"role": "user", "content": t["question"]})
        messages.append({"role": "assistant", "content": t["answer"]})
    st.session_state.messages = messages
    st.session_state.session_id = session_id
    if set_view:
        st.session_state.view = "chat"


# ─────────────────────────────────────────────────────────────────
# LOGIN / REGISTER SCREEN
# ─────────────────────────────────────────────────────────────────

def render_login():
    _, mid, _ = st.columns([1, 1.2, 1])
    with mid:
        st.markdown(
            '<div style="display:flex;align-items:center;gap:10px;margin-bottom:2px;">'
            '<div class="ma-welcome-icon" style="width:38px;height:38px;border-radius:10px;font-size:1.1rem;margin:0;">⚕️</div>'
            '<div><div style="font-weight:800;font-size:1.3rem;">MediAssist</div>'
            '<div style="color:var(--ma-text-dim);font-size:0.8rem;">RBAC Medical Knowledge System</div></div>'
            '</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="ma-notice">🎓 Student/academic project — for evaluation purposes only, '
            'not a certified medical product.</div><br/>',
            unsafe_allow_html=True,
        )

        tab_login, tab_signup = st.tabs(["Sign In", "Register"])

        with tab_login:
            st.caption("Sign in with your username and password.")
            with st.form("login_form"):
                u = st.text_input("Username", key="login_u")
                p = st.text_input("Password", type="password", key="login_p")
                if st.form_submit_button("Sign In", use_container_width=True):
                    try_login(u, p)
            st.markdown(
                '<div class="ma-footnote">New here? Click <b>Register</b> above to create an account.</div>',
                unsafe_allow_html=True,
            )

        with tab_signup:
            with st.form("signup_form"):
                u = st.text_input("Username", key="signup_u")
                p = st.text_input("Password (min 6 chars)",
                                  type="password", key="signup_p")
                role = st.selectbox("Role", ["patient", "nurse", "doctor"])
                if st.form_submit_button("Create account", use_container_width=True):
                    try_signup(u, p, role)

        st.divider()
        with st.expander("👤 Admin Login"):
            with st.form("admin_form"):
                u = st.text_input("Admin username", key="admin_u")
                p = st.text_input("Admin password",
                                  type="password", key="admin_p")
                if st.form_submit_button("Admin Sign In", use_container_width=True):
                    try_login(u, p, admin=True)


# ─────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────

sync_from_query_params()

if SITE_USERNAME and SITE_PASSWORD and not st.session_state.get("site_ok"):
    st.title("🔒 Restricted Access")
    with st.form("site_gate"):
        su = st.text_input("Site Username")
        sp = st.text_input("Site Password", type="password")
        if st.form_submit_button("Enter"):
            import secrets as _s
            if _s.compare_digest(su, SITE_USERNAME) and _s.compare_digest(sp, SITE_PASSWORD):
                st.session_state.site_ok = True
                st.rerun()
            else:
                st.error("Invalid site credentials.")
    st.stop()

if not st.session_state.token:
    render_login()
    st.stop()

# ─── SIDEBAR ────────────────────────────────────────────────────

with st.sidebar:
    st.markdown(
        '<div style="display:flex;align-items:center;gap:8px;font-weight:800;font-size:1.05rem;">'
        '⚕️ MediAssist</div><br/>',
        unsafe_allow_html=True,
    )

    initials = (st.session_state.username or "??")[:2].upper()
    avatar_color = ROLE_COLORS.get(st.session_state.role, "#b5651d")
    st.markdown(
        f'<div class="ma-avatar-row">'
        f'<div class="ma-avatar" style="background:{avatar_color};">{initials}</div>'
        f'<div><div style="font-weight:700;">{st.session_state.username}</div>'
        f'<span class="ma-badge ma-badge-role">{st.session_state.role.upper()}</span></div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="ma-nav-label">NAVIGATION</div>',
                unsafe_allow_html=True)
    if st.button("💬  Chat", use_container_width=True,
                 type="primary" if st.session_state.view == "chat" else "secondary"):
        st.session_state.view = "chat"
        st.rerun()

    history_count = len(
        list_sessions()) if st.session_state.view == "history" else None
    history_label = "🕐  Chat History" + \
        (f"  ({history_count})" if history_count is not None else "")
    if st.button(history_label, use_container_width=True,
                 type="primary" if st.session_state.view == "history" else "secondary"):
        st.session_state.view = "history"
        st.rerun()

    st.markdown('<div class="ma-nav-label">SYSTEM</div>',
                unsafe_allow_html=True)
    st.markdown(
        '<div class="ma-notice">🎓 Student/academic project — for evaluation purposes only, '
        'not a certified medical product.</div>',
        unsafe_allow_html=True,
    )

    if st.session_state.role == "admin":
        st.markdown('<div class="ma-nav-label">ADMIN</div>',
                    unsafe_allow_html=True)
        with st.expander("📄 Upload a medical PDF"):
            with st.form("upload_form", clear_on_submit=True):
                pdf_file = st.file_uploader("PDF file", type=["pdf"])
                role_tag = st.selectbox(
                    "Visible to role", ["admin", "doctor", "nurse", "patient"])
                if st.form_submit_button("Upload & index"):
                    if pdf_file is None:
                        st.warning("Choose a PDF first.")
                    else:
                        with st.spinner("Embedding and indexing into Pinecone..."):
                            send_upload(pdf_file, role_tag)

    st.markdown("<br/>", unsafe_allow_html=True)
    connected = check_backend_status(API_BASE_URL)
    dot_class = "ma-dot-green" if connected else "ma-dot-red"
    st.markdown(
        f'<div class="ma-backend-pill"><span class="ma-dot {dot_class}"></span>{API_BASE_URL}</div>',
        unsafe_allow_html=True,
    )
    if st.button("↪  Sign Out", use_container_width=True):
        logout()
        st.rerun()

# ─── CHAT HISTORY VIEW ──────────────────────────────────────────

if st.session_state.view == "history":
    st.header("Chat History")
    sessions = list_sessions()
    if not sessions:
        st.info(
            "No past conversations yet. Note: threads are kept for a limited "
            "time (see CONVERSATION_TTL_HOURS on the backend) before they age out."
        )
    for s in sessions:
        cols = st.columns([5, 2, 2])
        cols[0].write(f"**{s['title'] or '(untitled)'}**")
        cols[1].caption(f"{s['turn_count']} turns")
        if cols[2].button("Open", key=f"open_{s['session_id']}"):
            load_session_transcript(s["session_id"])
            persist_to_query_params()
            st.rerun()
    st.stop()

# ─── MAIN CHAT VIEW ─────────────────────────────────────────────

top_l, top_r = st.columns([4, 2])
with top_l:
    st.header("Chat")
with top_r:
    connected = check_backend_status(API_BASE_URL)
    status_class = "ma-badge-connected" if connected else "ma-badge-disconnected"
    status_text = "Connected" if connected else "Disconnected"
    st.markdown(
        f'<div style="text-align:right;padding-top:18px;">'
        f'<span class="ma-badge {status_class}">● {status_text}</span>&nbsp;'
        f'<span class="ma-badge ma-badge-role">{st.session_state.role.title()}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

if not st.session_state.messages:
    st.markdown('<div class="ma-welcome-icon">🩺</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div style="text-align:center;font-weight:800;font-size:1.4rem;">Welcome to MediAssist</div>'
        f'<div style="text-align:center;color:var(--ma-text-dim);margin:6px 0 18px 0;">'
        f'Hello {st.session_state.username}! Signed in as {st.session_state.role.title()}. '
        f'Your answers are tailored to your role and access level.</div>',
        unsafe_allow_html=True,
    )
    suggestions = [
        "What is a heart attack?",
        "How to control blood pressure naturally?",
        "Warning signs of a stroke?",
        "What should I do if I have fever?",
    ]
    grid = st.columns(2)
    for i, s in enumerate(suggestions):
        with grid[i % 2]:
            if st.button(f"💬  {s}", key=f"sugg_{i}", use_container_width=True):
                st.session_state.pending_question = s
                st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg.get("is_emergency"):
            st.error(EMERGENCY_TEXT)
        st.markdown(msg["content"])
        if msg.get("reasoning"):
            with st.expander("Show reasoning (doctor/admin only)"):
                st.markdown(msg["reasoning"])


question = st.chat_input("Ask a medical question...")
if st.session_state.pending_question:
    question = st.session_state.pending_question
    st.session_state.pending_question = None

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            data = send_chat(question)
        if data:
            if data.get("is_emergency"):
                st.error(EMERGENCY_TEXT)
            st.write_stream(stream_words(data["answer"]))
            if data.get("reasoning"):
                with st.expander("Show reasoning (doctor/admin only)"):
                    st.markdown(data["reasoning"])
            st.session_state.messages.append({
                "role": "assistant",
                "content": data["answer"],
                "is_emergency": data.get("is_emergency", False),
                "reasoning": data.get("reasoning", ""),
            })
    st.rerun()

st.markdown(
    '<div class="ma-footnote">Enter to send · Shift+Enter for new line · '
    'Answers sourced from medical textbooks</div>',
    unsafe_allow_html=True,
)
