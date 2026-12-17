"""
FedSolace chat app (Streamlit).

Pages: Chat, Analytics, History, Assessment.
Colours and the font are set in .streamlit/config.toml next to this file, so
start the app from this folder (see the README).
"""

import html
import json
import os
from datetime import datetime, timezone

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from dotenv import load_dotenv

# Load environment variables
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), '..', '.env'))
API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(
    page_title="FedSolace",
    page_icon=":material/chat_bubble:",
    layout="centered",
    initial_sidebar_state="expanded",
)

# Colours used in charts. The same values are in the CSS below.
INK = "#23211F"
MUTED = "#716D67"
ACCENT = "#2F6F62"
GRID = "rgba(35, 33, 31, 0.07)"

CSS = """
<style>
:root {
    --fs-ink: #23211F;
    --fs-secondary: #55514C;
    --fs-muted: #716D67;
    --fs-line: rgba(35, 33, 31, 0.10);
    --fs-raised: #ECEAE4;
    --fs-card: #FFFFFF;
    --fs-accent: #2F6F62;
    --fs-negative: #B4534A;
    --fs-positive: #3E8E6B;
    --fs-caution: #B7791F;
    --fs-unknown: #A39F99;
    --fs-warm: #FBF2EA;
    --fs-warm-line: #E5CBB5;
}
[data-testid="stMainBlockContainer"] { max-width: 776px; padding-top: 72px; }
[data-testid="stBottomBlockContainer"] { max-width: 776px; }

/* Conversation */
.fs-exchange { display: flex; flex-direction: column; gap: 8px; }
.fs-row { display: flex; }
.fs-row.user { justify-content: flex-end; }
.fs-bubble {
    max-width: 80%;
    padding: 12px 16px;
    border-radius: 16px;
    font-size: 1rem;
    line-height: 1.5;
    color: var(--fs-ink);
    overflow-wrap: anywhere;
}
.fs-bubble.user { background: var(--fs-raised); border-bottom-right-radius: 4px; }
.fs-bubble.bot { background: var(--fs-card); border: 1px solid var(--fs-line); border-bottom-left-radius: 4px; }
.fs-bubble.crisis { background: var(--fs-warm); border: 1px solid var(--fs-warm-line); border-bottom-left-radius: 4px; }
.fs-meta {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 0.8125rem;
    line-height: 1.25rem;
    color: var(--fs-muted);
}
.fs-meta.user { justify-content: flex-end; margin-bottom: 4px; }
.fs-dot { width: 8px; height: 8px; border-radius: 50%; flex: none; background: var(--fs-unknown); }
.fs-dot.negative { background: var(--fs-negative); }
.fs-dot.positive { background: var(--fs-positive); }
.fs-dot.caution { background: var(--fs-caution); }
.fs-dot.unclear { background: transparent; box-shadow: inset 0 0 0 1.5px var(--fs-unknown); }
.fs-typing { display: inline-flex; gap: 4px; padding: 4px 0; }
.fs-typing span {
    width: 6px; height: 6px; border-radius: 50%;
    background: var(--fs-muted);
    animation: fs-typing 1.2s ease-in-out infinite;
}
.fs-typing span:nth-child(2) { animation-delay: 0.15s; }
.fs-typing span:nth-child(3) { animation-delay: 0.3s; }
@keyframes fs-typing { 0%, 60%, 100% { opacity: 0.25; } 30% { opacity: 1; } }
.fs-ask { font-size: 0.8125rem; line-height: 1.25rem; color: var(--fs-muted); }

/* First screen of the chat */
.fs-empty { padding: 96px 0 8px; }
.fs-empty h2 { font-size: 1.5rem; font-weight: 600; margin: 0 0 8px; padding: 0; color: var(--fs-ink); }
.fs-empty p { font-size: 1rem; line-height: 1.5; color: var(--fs-secondary); margin: 0; }

/* Page headings and small labels */
.fs-title { font-size: 1.5rem; font-weight: 600; line-height: 2rem; color: var(--fs-ink); margin: 0 0 4px; }
.fs-lead { font-size: 1rem; line-height: 1.5; color: var(--fs-secondary); margin: 0; }
.fs-label { font-size: 0.875rem; font-weight: 500; line-height: 1.25rem; color: var(--fs-ink); margin: 0 0 8px; }
.fs-note { font-size: 0.8125rem; line-height: 1.25rem; color: var(--fs-muted); margin: 0; }

/* Numbers */
.fs-stats { display: grid; grid-template-columns: repeat(var(--fs-cols, 4), 1fr); gap: 12px; }
.fs-stat { background: var(--fs-card); border: 1px solid var(--fs-line); border-radius: 12px; padding: 16px; }
.fs-stat-label { font-size: 0.8125rem; line-height: 1.25rem; color: var(--fs-muted); }
.fs-stat-value {
    display: flex; align-items: center; gap: 8px;
    font-size: 1.375rem; font-weight: 500; line-height: 2rem;
    color: var(--fs-ink); font-variant-numeric: tabular-nums;
}
.fs-stat-value small { font-size: 0.875rem; font-weight: 400; color: var(--fs-muted); }

/* Ranked lists with thin bars */
.fs-bars { background: var(--fs-card); border: 1px solid var(--fs-line); border-radius: 12px; padding: 16px; }
.fs-bar-row { display: grid; grid-template-columns: 88px 1fr 24px; align-items: center; gap: 12px; height: 28px; }
.fs-bar-name { font-size: 0.875rem; color: var(--fs-secondary); }
.fs-bar-track { height: 4px; border-radius: 2px; background: var(--fs-raised); }
.fs-bar-fill { display: block; height: 4px; border-radius: 2px; background: var(--fs-unknown); }
.fs-bar-row.top .fs-bar-fill { background: var(--fs-accent); }
.fs-bar-count { font-size: 0.875rem; color: var(--fs-ink); text-align: right; font-variant-numeric: tabular-nums; }

/* Helplines */
.fs-help { background: var(--fs-warm); border: 1px solid var(--fs-warm-line); border-radius: 12px; padding: 16px; }
.fs-help p { font-size: 0.9375rem; line-height: 1.5; color: var(--fs-ink); margin: 0 0 8px; }
.fs-help p:last-child { margin-bottom: 0; }
.fs-help .fs-help-lead { font-weight: 500; }

/* Sidebar */
[data-testid="stSidebarUserContent"] [data-testid="stVerticalBlock"] { gap: 8px; }
[data-testid="stSidebarUserContent"] .fs-label { margin: 16px 0 0; }
[data-testid="stSidebarUserContent"] hr { margin: 16px 0 8px; }
.fs-brand { font-size: 1.125rem; font-weight: 600; line-height: 1.5rem; color: var(--fs-ink); margin: 0 0 4px; }
.fs-side-text { font-size: 0.8125rem; line-height: 1.25rem; color: var(--fs-secondary); margin: 0 0 8px; }
.fs-side-text:last-child { margin-bottom: 0; }

@media (max-width: 640px) {
    .fs-stats { grid-template-columns: repeat(2, 1fr); }
    .fs-bubble { max-width: 88%; }
    .fs-empty { padding-top: 48px; }
}
</style>
"""
st.html(CSS)

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
defaults = {
    "token": None,
    "username": None,
    "chat_history": [],
    "questionnaire_started": False,
    "phq9_answers": [],
    "gad7_answers": [],
    "assessment_result": None,
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = [] if isinstance(value, list) else value

# ---------------------------------------------------------------------------
# Talking to the backend
# ---------------------------------------------------------------------------
class SessionExpired(Exception):
    pass

def api(method: str, path: str, timeout: int = 60, **kwargs):
    """Calls the backend with the login token. Returns the JSON body."""
    headers = {}
    if st.session_state.token:
        headers["Authorization"] = f"Bearer {st.session_state.token}"
    resp = requests.request(method, f"{API_URL}{path}", headers=headers, timeout=timeout, **kwargs)
    if resp.status_code == 401 and st.session_state.token:
        raise SessionExpired()
    if resp.status_code >= 400:
        try:
            detail = resp.json().get("detail", resp.text)
        except ValueError:
            detail = resp.text
        raise RuntimeError(detail)
    return resp.json()

def clear_session():
    for key, value in defaults.items():
        st.session_state[key] = [] if isinstance(value, list) else value

def log_out(message: str = None):
    clear_session()
    if message:
        st.session_state["login_notice"] = message
    st.rerun()

def to_local_time(utc_text: str) -> datetime:
    """SQLite stores UTC timestamps; show them in the computer's local time."""
    try:
        return datetime.strptime(utc_text, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).astimezone().replace(tzinfo=None)
    except (TypeError, ValueError):
        return datetime.now()

def load_history():
    """Loads the saved conversation of the logged-in user from the backend."""
    data = api("GET", "/history")
    st.session_state.chat_history = [
        {
            "message_id": m["message_id"],
            "user": m["message"],
            "bot": m["reply"],
            "emotion": m.get("emotion") or "not recorded",
            "sentiment": m.get("sentiment") or "not recorded",
            "mood_clear": m.get("mood_clear", True),
            "crisis": m.get("crisis", False),
            "reply_source": m.get("reply_source"),
            "label": m.get("label"),
            "timestamp": to_local_time(m.get("timestamp")),
        }
        for m in data["messages"]
    ]

@st.cache_data(ttl=30)
def fetch_public_info(api_url: str):
    """Model and helpline information. Cached for 30 seconds."""
    info = {"model": None, "support": None}
    try:
        info["model"] = requests.get(f"{api_url}/model_info", timeout=10).json()
        info["support"] = requests.get(f"{api_url}/support_info", timeout=10).json()
    except Exception:
        pass
    return info

@st.cache_data(ttl=3600)
def fetch_questions(api_url: str):
    """The PHQ-9 and GAD-7 questions, in the backend's full wording."""
    return requests.get(f"{api_url}/get_questions", timeout=10).json()

def send_message(text: str):
    """Sends one message to the chatbot and adds the answer to the conversation."""
    data = api("POST", "/ask", json={"message": text, "local_only": st.session_state.get("local_only", False)})
    st.session_state.chat_history.append({
        "message_id": data.get("message_id"),
        "user": text,
        "bot": data["reply"],
        "emotion": data.get("emotion", "neutral"),
        "sentiment": data.get("sentiment", "neutral"),
        "mood_clear": data.get("mood_clear", True),
        "crisis": data.get("crisis", False),
        "reply_source": data.get("reply_source"),
        "label": None,
        "timestamp": datetime.now(),
    })

def as_html(text: str) -> str:
    """Message text is shown inside HTML, so it is escaped first."""
    return html.escape(text or "").replace("\n", "<br>")

def paragraphs(text: str) -> str:
    """Escaped text, one <p> per line."""
    return "".join(f"<p>{html.escape(line)}</p>" for line in (text or "").split("\n") if line.strip())

def page_title(title: str, lead: str = None):
    lead_html = f'<p class="fs-lead">{html.escape(lead)}</p>' if lead else ""
    st.html(f'<h1 class="fs-title">{html.escape(title)}</h1>{lead_html}')

def stat_cards(items: list):
    """A row of numbers. items: (label, value, small text after the value, dot class or None)."""
    cards = ""
    for label, value, unit, dot in items:
        dot_html = f'<span class="fs-dot {dot}"></span>' if dot else ""
        unit_html = f" <small>{html.escape(unit)}</small>" if unit else ""
        cards += (
            f'<div class="fs-stat"><div class="fs-stat-label">{html.escape(label)}</div>'
            f'<div class="fs-stat-value">{dot_html}<span>{html.escape(str(value))}{unit_html}</span></div></div>'
        )
    st.html(f'<div class="fs-stats" style="--fs-cols: {len(items)}">{cards}</div>')

def help_box(lead: str, resources: str):
    st.html(f'<div class="fs-help"><p class="fs-help-lead">{html.escape(lead)}</p>{paragraphs(resources)}</div>')

# ---------------------------------------------------------------------------
# Start: the backend, demo mode, log in
# ---------------------------------------------------------------------------
public_info = fetch_public_info(API_URL)
model_info = public_info.get("model") or {}
support_info = public_info.get("support") or {}
gemini_enabled = model_info.get("gemini_enabled", False)
demo_mode = bool(model_info.get("demo_mode"))

if public_info.get("model") is None:
    page_title("FedSolace", f"The app cannot reach its backend at {API_URL}. Start the backend, then try again.")
    if st.button("Try again", type="primary"):
        fetch_public_info.clear()
        st.rerun()
    st.stop()

if st.session_state.pop("session_expired", False):
    clear_session()
    if not demo_mode:
        st.session_state["login_notice"] = "Your session has expired. Please log in again."

if not st.session_state.token and demo_mode:
    # Demo mode: no login screen. The backend opens one shared demo account.
    try:
        data = api("POST", "/demo")
        st.session_state.token, st.session_state.username = data["token"], data["username"]
        load_history()
    except (RuntimeError, requests.RequestException):
        clear_session()
        page_title("FedSolace", "The demo account could not be opened. Check that the backend is running, then try again.")
        if st.button("Try again", type="primary"):
            fetch_public_info.clear()
            st.rerun()
        st.stop()

def login_page():
    page_title("FedSolace", "A private place to talk and check in with yourself")
    notice = st.session_state.pop("login_notice", None)
    if notice:
        st.info(notice, icon=":material/info:")

    left, right = st.columns([5, 4], gap="large")
    with left:
        login_tab, register_tab = st.tabs(["Log in", "Create account"])
        with login_tab:
            with st.form("login_form", border=False):
                username = st.text_input("Username")
                password = st.text_input("Password", type="password")
                submitted = st.form_submit_button("Log in", type="primary", width="stretch")
            if submitted:
                try:
                    data = api("POST", "/login", json={"username": username, "password": password})
                    st.session_state.token, st.session_state.username = data["token"], data["username"]
                    load_history()
                    st.rerun()
                except RuntimeError as e:
                    st.error(str(e), icon=":material/error:")
                except requests.RequestException:
                    st.error("Cannot reach the backend. Is it running?", icon=":material/error:")
        with register_tab:
            with st.form("register_form", border=False):
                new_username = st.text_input("Choose a username", help="3 to 32 characters: letters, digits, dot, dash or underscore")
                new_password = st.text_input("Choose a password", type="password", help="At least 8 characters")
                repeat_password = st.text_input("Repeat the password", type="password")
                created = st.form_submit_button("Create account", type="primary", width="stretch")
            if created:
                if new_password != repeat_password:
                    st.error("The two passwords are different.", icon=":material/error:")
                else:
                    try:
                        data = api("POST", "/register", json={"username": new_username, "password": new_password})
                        st.session_state.token, st.session_state.username = data["token"], data["username"]
                        load_history()
                        st.rerun()
                    except RuntimeError as e:
                        st.error(str(e), icon=":material/error:")
                    except requests.RequestException:
                        st.error("Cannot reach the backend. Is it running?", icon=":material/error:")
    with right:
        st.html(
            '<p class="fs-label">Before you start</p>'
            '<p class="fs-side-text">Your messages are stored encrypted on this device.</p>'
            '<p class="fs-side-text">Your account keeps your conversation separate from other people who use this device.</p>'
            '<p class="fs-side-text">After you log in, one switch keeps every message on this device.</p>'
        )
        if support_info.get("resources"):
            help_box("Need help right now?", support_info["resources"])
        if support_info.get("note"):
            st.html(f'<p class="fs-note">{html.escape(support_info["note"])}</p>')

if not st.session_state.token:
    login_page()
    st.stop()

# ---------------------------------------------------------------------------
# Sidebar: privacy switch and helplines
# ---------------------------------------------------------------------------
with st.sidebar:
    st.html(
        '<p class="fs-brand">FedSolace</p>'
        '<p class="fs-side-text">A private place to talk and check in with yourself</p>'
    )

    st.html('<p class="fs-label">Privacy</p>')
    if gemini_enabled:
        st.toggle(
            "Keep messages on this device",
            key="local_only",
            help="On: replies are short ones written on this device, and nothing is sent to Google. "
                 "Off: replies are written by Google Gemini.",
        )
        if st.session_state.get("local_only"):
            privacy_text = "Replies are written on this device. Nothing is sent to Google."
        else:
            privacy_text = ("Replies are written by Google Gemini. Your message and the recent conversation "
                            "are sent to Google for that, after email addresses, links and phone numbers are removed.")
    else:
        st.session_state["local_only"] = True
        privacy_text = "Gemini is switched off on this server. Replies are written on this device and nothing is sent to Google."
    st.html(
        f'<p class="fs-side-text">{html.escape(privacy_text)}</p>'
        '<p class="fs-side-text">Your conversation is stored encrypted on this device. Mood is always read on this device.</p>'
    )

    if support_info.get("resources"):
        st.html('<p class="fs-label">Need help now</p>' + "".join(
            f'<p class="fs-side-text">{html.escape(line)}</p>' for line in support_info["resources"].split("\n") if line.strip()
        ))

    st.divider()
    if demo_mode:
        st.html('<p class="fs-side-text">Demo mode: no login, one shared demo conversation</p>')
    else:
        st.html(f'<p class="fs-side-text">Signed in as {html.escape(st.session_state.username)}</p>')
        if st.button("Log out", icon=":material/logout:", width="stretch"):
            try:
                api("POST", "/logout")
            except Exception:
                pass
            log_out()
    if support_info.get("note"):
        st.html(f'<p class="fs-note">{html.escape(support_info["note"])}</p>')

# ---------------------------------------------------------------------------
# Chat
# ---------------------------------------------------------------------------
CHAT_LIMIT = 20       # the Chat page shows the latest messages; all of them are in History
FEEDBACK_LIMIT = 2    # the "was that right?" question is shown for the latest messages

# Short buttons on the first screen, and the message each one sends
STARTERS = {
    "I'm doing well": "I'm feeling great today",
    "I'm stressed": "I've been feeling stressed lately",
    "I'm sad": "I've been feeling down",
    "I'm anxious": "I'm feeling anxious and worried",
}

def use_starter():
    choice = st.session_state.get("starter")
    if choice:
        st.session_state["pending_message"] = STARTERS[choice]
    st.session_state["starter"] = None

def mood_line(entry: dict) -> str:
    """The small line under a message: a dot and the mood read from it."""
    emotion, sentiment = entry.get("emotion") or "", entry.get("sentiment") or ""
    if sentiment not in ("positive", "negative"):
        return ""
    if entry.get("mood_clear", True):
        dot, text = sentiment, f"Read as {emotion} · {sentiment}"
    else:
        dot, text = "unclear", f"Read as {sentiment}, not sure"
    if entry.get("label") is not None:
        label_name = "positive" if entry["label"] == 1 else "negative"
        text += " · confirmed by you" if label_name == sentiment else f" · you corrected it to {label_name}"
    return f'<div class="fs-meta user"><span class="fs-dot {dot}"></span><span>{html.escape(text)}</span></div>'

def exchange_html(entry: dict) -> str:
    bubble = "crisis" if entry.get("crisis") else "bot"
    source_note = {"local": "Written on this device", "crisis": "Safety message"}.get(entry.get("reply_source"), "")
    source_html = f'<div class="fs-meta">{source_note}</div>' if source_note else ""
    return (
        '<div class="fs-exchange">'
        f'<div class="fs-row user"><div class="fs-bubble user">{as_html(entry.get("user", ""))}</div></div>'
        f'{mood_line(entry)}'
        f'<div class="fs-row"><div class="fs-bubble {bubble}">{as_html(entry.get("bot", ""))}</div></div>'
        f'{source_html}'
        '</div>'
    )

def save_feedback(message_id: int):
    """Called when a thumb is pressed. The answer becomes the label for local training."""
    value = st.session_state.get(f"feedback_{message_id}")
    entry = next((e for e in st.session_state.chat_history if e.get("message_id") == message_id), None)
    if value is None or entry is None:
        return
    try:
        data = api("POST", "/feedback", json={"message_id": message_id, "correct": value == 1})
        entry["label"] = data["label"]
    except SessionExpired:
        st.session_state["session_expired"] = True
    except Exception as e:
        st.session_state["chat_error"] = f"Could not save your answer: {e}"

def chat_page():
    history = st.session_state.chat_history
    typed = st.chat_input("Message", key="chat_box")
    pending = (typed or st.session_state.pop("pending_message", None) or "").strip()

    if not history and not pending:
        st.html(
            '<div class="fs-empty"><h2>What\'s on your mind?</h2>'
            '<p>Write a message below, or start with one of these</p></div>'
        )
        st.pills("Start with", list(STARTERS), key="starter", on_change=use_starter, label_visibility="collapsed")

    if len(history) > CHAT_LIMIT:
        st.html(f'<p class="fs-note">Showing the latest {CHAT_LIMIT} messages. All {len(history)} are in History.</p>')
    shown = history[-CHAT_LIMIT:]
    for position, entry in enumerate(shown):
        st.html(exchange_html(entry))
        # The user's answer becomes the label for local training
        is_recent = position >= len(shown) - FEEDBACK_LIMIT
        can_label = entry.get("message_id") and not entry.get("crisis") and entry.get("sentiment") in ("positive", "negative")
        if is_recent and can_label and entry.get("label") is None and not pending:
            with st.container(horizontal=True, vertical_alignment="center", gap="small"):
                st.html(f'<span class="fs-ask">Was {html.escape(entry["sentiment"])} the right read?</span>', width="content")
                st.feedback("thumbs", key=f"feedback_{entry['message_id']}", on_change=save_feedback, args=(entry["message_id"],))

    error = st.session_state.pop("chat_error", None)
    if error:
        st.error(error, icon=":material/error:")

    if pending:
        st.html(
            '<div class="fs-exchange">'
            f'<div class="fs-row user"><div class="fs-bubble user">{as_html(pending)}</div></div>'
            '<div class="fs-row"><div class="fs-bubble bot"><span class="fs-typing"><span></span><span></span><span></span></span></div></div>'
            '</div>'
        )
        try:
            send_message(pending)
        except SessionExpired:
            st.session_state["session_expired"] = True
        except requests.RequestException:
            st.session_state["chat_error"] = "Cannot reach the backend. Your message was not sent."
        except Exception as e:
            st.session_state["chat_error"] = f"Your message was not sent: {e}"
        st.rerun()

# ---------------------------------------------------------------------------
# Analytics
# ---------------------------------------------------------------------------
# Mood level of each emotion, for the chart
MOOD_LEVEL = {
    "joy": 5, "happy": 5, "positive": 5,
    "love": 4,
    "neutral": 3, "surprise": 3,
    "angry": 2, "anger": 2, "anxious": 2, "fear": 2, "scared": 2,
    "sad": 1, "sadness": 1, "negative": 1,
}

def ranked_bars(title: str, counts: pd.Series) -> str:
    """A list with one thin bar per value, largest first."""
    largest = counts.max()
    rows = ""
    for position, (name, count) in enumerate(counts.items()):
        rows += (
            f'<div class="fs-bar-row{" top" if position == 0 else ""}">'
            f'<span class="fs-bar-name">{html.escape(str(name))}</span>'
            f'<span class="fs-bar-track"><span class="fs-bar-fill" style="width: {count / largest:.0%}"></span></span>'
            f'<span class="fs-bar-count">{count}</span></div>'
        )
    return f'<div class="fs-bars"><p class="fs-label">{html.escape(title)}</p>{rows}</div>'

def analytics_page():
    history = st.session_state.chat_history
    page_title("Analytics", "The mood read from each message you sent, on this device")
    if not history:
        st.html('<p class="fs-note">Nothing to show yet. Send a message in Chat first.</p>')
        return

    emotions = [e.get("emotion", "neutral") for e in history]
    sentiments = [e.get("sentiment", "neutral") for e in history]
    levels = [MOOD_LEVEL.get(str(e).lower(), 3) for e in emotions]
    emotion_counts = pd.Series(emotions).value_counts()
    sentiment_counts = pd.Series(sentiments).value_counts()

    stat_cards([
        ("Messages", len(history), None, None),
        ("Top emotion", emotion_counts.idxmax(), None, None),
        ("Average mood", f"{sum(levels) / len(levels):.1f}", "of 5", None),
        ("Top sentiment", sentiment_counts.idxmax(), None, None),
    ])

    st.html('<p class="fs-label">Mood across your messages</p>')
    numbers = list(range(1, len(history) + 1))
    fig = go.Figure(go.Scatter(
        x=numbers,
        y=levels,
        mode="lines+markers",
        line=dict(color=ACCENT, width=2),
        marker=dict(size=7, color=ACCENT),
        customdata=[
            [e.get("emotion", ""), e.get("sentiment", ""), e["timestamp"].strftime("%d %b, %H:%M")]
            for e in history
        ],
        hovertemplate="Message %{x}<br>%{customdata[0]} · %{customdata[1]}<br>%{customdata[2]}<extra></extra>",
    ))
    fig.update_layout(
        height=280,
        margin=dict(l=56, r=16, t=16, b=48),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Figtree, system-ui, sans-serif", size=13, color=MUTED),
        showlegend=False,
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor="#E2E0DB", font=dict(family="Figtree, system-ui, sans-serif", color=INK)),
        xaxis=dict(
            title=dict(text="Message", font=dict(size=13, color=MUTED)),
            showgrid=False, zeroline=False, linecolor="#E2E0DB", ticks="",
            tickmode="linear" if len(history) <= 16 else "auto", dtick=1,
            range=[0.5, max(len(history), 2) + 0.5],
        ),
        yaxis=dict(
            range=[0.5, 5.5], tickvals=[1, 2, 3, 4, 5], ticktext=["1 low", "2", "3", "4", "5 high"],
            gridcolor=GRID, zeroline=False, ticks="",
        ),
    )
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})
    st.html(
        '<p class="fs-note">The level comes from the emotion read in each message: '
        'joy 5, love 4, surprise 3, anger and fear 2, sadness 1.</p>'
    )

    left, right = st.columns(2)
    with left:
        st.html(ranked_bars("Emotions", emotion_counts))
    with right:
        st.html(ranked_bars("Sentiment", sentiment_counts))

    st.html('<p class="fs-label">Every message</p>')
    st.dataframe(
        pd.DataFrame([
            {
                "Message": i + 1,
                "Time": e["timestamp"].strftime("%d %b %Y, %H:%M"),
                "Emotion": e.get("emotion", ""),
                "Sentiment": e.get("sentiment", ""),
            }
            for i, e in enumerate(history)
        ]),
        width="stretch",
        hide_index=True,
    )

    sentiment_model = model_info.get("sentiment_model") or {}
    if sentiment_model.get("source") == "federated":
        note = "Sentiment is read by the federated model"
        if sentiment_model.get("rounds"):
            note += f", trained in {sentiment_model['rounds']} rounds by {sentiment_model.get('clients')} clients"
        accuracy, baseline = sentiment_model.get("test_accuracy"), sentiment_model.get("baseline_accuracy")
        if accuracy is not None and baseline is not None:
            note += f". Server test accuracy {accuracy:.1%}, original model {baseline:.1%}"
        note += "."
    elif sentiment_model:
        note = f"Sentiment is read by the original model ({sentiment_model.get('reason', '')})."
    else:
        note = ""
    st.html(
        f'<p class="fs-note">{html.escape(note)} Emotion is read by a second model. '
        'Both run on this device, and the page is built from your saved conversation.</p>'
    )

# ---------------------------------------------------------------------------
# History
# ---------------------------------------------------------------------------
@st.dialog("Delete this conversation?")
def confirm_delete():
    st.write("Every saved message is removed from this device. This cannot be undone.")
    cancel, delete = st.columns(2)
    if cancel.button("Keep it", width="stretch"):
        st.rerun()
    if delete.button("Delete", type="primary", width="stretch"):
        try:
            api("DELETE", "/history")
            st.session_state.chat_history = []
        except SessionExpired:
            st.session_state["session_expired"] = True
        except Exception as e:
            st.session_state["history_error"] = f"Could not delete: {e}"
        st.rerun()

def history_page():
    history = st.session_state.chat_history
    page_title("History", "Your conversation, stored encrypted on this device")
    error = st.session_state.pop("history_error", None)
    if error:
        st.error(error, icon=":material/error:")
    if not history:
        st.html('<p class="fs-note">No messages yet. Send one in Chat first.</p>')
        return

    export_rows = [
        {
            "User Message": e.get("user", ""),
            "Bot Reply": e.get("bot", ""),
            "Emotion": e.get("emotion", "N/A"),
            "Sentiment": e.get("sentiment", "N/A"),
            "Timestamp": str(e.get("timestamp", "N/A")),
        }
        for e in history
    ]
    with st.container(horizontal=True, gap="small"):
        st.download_button(
            "JSON", icon=":material/download:",
            data=json.dumps(export_rows, indent=2),
            file_name="chat_history.json", mime="application/json",
        )
        st.download_button(
            "CSV", icon=":material/download:",
            data=pd.DataFrame(export_rows).to_csv(index=False),
            file_name="chat_history.csv", mime="text/csv",
        )
        if st.button("Delete", icon=":material/delete:"):
            confirm_delete()

    for entry in reversed(history):
        first_line = " ".join(entry["user"].split())
        if len(first_line) > 56:
            first_line = first_line[:56].rstrip() + "…"
        with st.expander(f"{entry['timestamp'].strftime('%d %b, %H:%M')} · {first_line}"):
            st.html(exchange_html(entry))

# ---------------------------------------------------------------------------
# Assessment (PHQ-9 and GAD-7)
# ---------------------------------------------------------------------------
# Used only if the backend's wording cannot be loaded
PHQ9_FALLBACK = [
    "Little interest or pleasure in doing things",
    "Feeling down, depressed, or hopeless",
    "Trouble falling or staying asleep, or sleeping too much",
    "Feeling tired or having little energy",
    "Poor appetite or overeating",
    "Feeling bad about yourself",
    "Trouble concentrating on things",
    "Moving or speaking so slowly that others have noticed, or the opposite",
    "Thoughts that you would be better off dead",
]
GAD7_FALLBACK = [
    "Feeling nervous, anxious, or on edge",
    "Not being able to stop or control worrying",
    "Worrying too much about different things",
    "Trouble relaxing",
    "Being so restless that it's hard to sit still",
    "Becoming easily annoyed or irritable",
    "Feeling afraid as if something awful might happen",
]
ANSWER_OPTIONS = ["Not at all", "Several days", "More than half the days", "Nearly every day"]  # scores 0 to 3

def reset_assessment(started: bool):
    st.session_state.questionnaire_started = started
    st.session_state.phq9_answers = []
    st.session_state.gad7_answers = []
    st.session_state.assessment_result = None

def assessment_page():
    try:
        questions = fetch_questions(API_URL)
        phq9_questions, gad7_questions = questions["phq9"], questions["gad7"]
    except Exception:
        phq9_questions, gad7_questions = PHQ9_FALLBACK, GAD7_FALLBACK
    total = len(phq9_questions) + len(gad7_questions)
    phq9_answers, gad7_answers = st.session_state.phq9_answers, st.session_state.gad7_answers

    if not st.session_state.questionnaire_started:
        page_title("Assessment", "The PHQ-9 and GAD-7 questionnaires: a self-check for depression and anxiety")
        st.html(
            f'<p class="fs-note">{total} questions about the last 2 weeks. '
            'It is a screening questionnaire, not a diagnosis.</p>'
        )
        if st.button("Start", type="primary", icon=":material/arrow_forward:", icon_position="right"):
            reset_assessment(True)
            st.rerun()
        return

    in_phq9 = len(phq9_answers) < len(phq9_questions)
    if in_phq9 or len(gad7_answers) < len(gad7_questions):
        if in_phq9:
            name, idx, group = "PHQ-9", len(phq9_answers), phq9_questions
        else:
            name, idx, group = "GAD-7", len(gad7_answers), gad7_questions
        done = len(phq9_answers) + len(gad7_answers)
        st.progress(done / total)
        st.html(
            f'<p class="fs-note">{name} · question {idx + 1} of {len(group)}</p>'
            f'<h1 class="fs-title">{html.escape(group[idx])}</h1>'
        )
        answer = st.radio(
            "Over the last 2 weeks, how often have you been bothered by this?",
            ANSWER_OPTIONS,
            key=f"{name}_{idx}",
        )
        with st.container(horizontal=True, gap="small"):
            if st.button("Back", icon=":material/arrow_back:", disabled=done == 0):
                # From the first GAD-7 question, go back to the last PHQ-9 question
                (gad7_answers if gad7_answers else phq9_answers).pop()
                st.rerun()
            last = done == total - 1
            if st.button("Finish" if last else "Next", type="primary", icon=":material/arrow_forward:", icon_position="right"):
                (phq9_answers if in_phq9 else gad7_answers).append(ANSWER_OPTIONS.index(answer))
                st.rerun()
        return

    # Results
    page_title("Your result", "From your answers about the last 2 weeks")
    try:
        # Send the answers once, not on every refresh of the page
        if st.session_state.assessment_result is None:
            st.session_state.assessment_result = api(
                "POST", "/score", json={"answers": {"phq9": phq9_answers, "gad7": gad7_answers}}, timeout=10
            )
        data = st.session_state.assessment_result
    except SessionExpired:
        st.session_state["session_expired"] = True
        st.rerun()
    except Exception as e:
        st.error(f"Could not get your score: {e}", icon=":material/error:")
        return

    risk_level = data["risk_level"].capitalize()
    risk_dot = {"Low": "positive", "Moderate": "caution", "High": "negative"}.get(risk_level, "unclear")
    if data.get("self_harm_flag") and risk_level == "Low":
        risk_dot = "caution"
    stat_cards([
        ("PHQ-9, depression screening", data["phq9_score"], "of 27", None),
        ("GAD-7, anxiety screening", data["gad7_score"], "of 21", None),
        ("Risk level, from the totals", risk_level, None, risk_dot),
    ])
    if data.get("resources"):
        lead = "You do not have to deal with this alone."
        if data.get("self_harm_flag"):
            lead += (" You said you have had thoughts that you would be better off dead. "
                     "That matters whatever your total score is. Please talk to someone.")
        help_box(lead, data["resources"])
    if data.get("note"):
        st.html(f'<p class="fs-note">{html.escape(data["note"])}</p>')
    if st.button("Start again", icon=":material/refresh:"):
        reset_assessment(False)
        st.rerun()

# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
page = st.navigation(
    [
        st.Page(chat_page, title="Chat", icon=":material/chat_bubble:", default=True),
        st.Page(analytics_page, title="Analytics", icon=":material/show_chart:", url_path="analytics"),
        st.Page(history_page, title="History", icon=":material/history:", url_path="history"),
        st.Page(assessment_page, title="Assessment", icon=":material/checklist:", url_path="assessment"),
    ],
    position="top",
)
page.run()
