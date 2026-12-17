"""
FastAPI backend for NLP, diagnosis, and encrypted data handling.
"""

import os
import sys
# Add project root to Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

import json
import re
import secrets
from datetime import datetime, timedelta, timezone

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
from typing import List, Dict, Any, Optional
from common.models import Gemini

# Load environment variables from the project root
env_path = os.path.join(os.path.dirname(__file__), '..', '.env')
print(f"[DEBUG] Loading .env from: {os.path.abspath(env_path)}")
load_dotenv(dotenv_path=env_path)
ENCRYPTION_KEY = os.getenv("ENCRYPTION_KEY")
if not ENCRYPTION_KEY:
    raise RuntimeError("ENCRYPTION_KEY is not set. Copy .env.example to .env and fill it in (see the README).")
MODEL_PATH = os.getenv("MODEL_PATH", "distilbert-base-uncased")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
print(f"[DEBUG] GEMINI_API_KEY loaded: {'Yes (length: ' + str(len(GEMINI_API_KEY)) + ')' if GEMINI_API_KEY else 'NO - API KEY IS MISSING!'}")

GEMINI_MODEL_ID = os.getenv("GEMINI_MODEL_ID", "gemini-3.5-flash")
print(f"[DEBUG] GEMINI_MODEL_ID: {GEMINI_MODEL_ID}")
# Models to ask when the first one is out of quota, too slow or failing. Comma-separated.
GEMINI_FALLBACK_MODELS = [m.strip() for m in os.getenv("GEMINI_FALLBACK_MODELS", "").split(",") if m.strip()]

# LOCAL_ONLY=true means no message text is ever sent to Gemini.
LOCAL_ONLY = os.getenv("LOCAL_ONLY", "false").strip().lower() in ("1", "true", "yes")
SESSION_DAYS = 7
# DEMO_MODE=true opens the chat app without a login, as one shared demo user.
DEMO_MODE = os.getenv("DEMO_MODE", "false").strip().lower() in ("1", "true", "yes")
DEMO_USERNAME = "demo"

gemini_agent = None
if GEMINI_API_KEY and not LOCAL_ONLY:
    try:
        gemini_agent = Gemini(
            api_key=GEMINI_API_KEY, id=GEMINI_MODEL_ID, temperature=0.8, fallback_ids=GEMINI_FALLBACK_MODELS
        )
        print(f"[DEBUG] Gemini agent initialized successfully")
    except Exception as e:
        print(f"[ERROR] Failed to initialize Gemini agent: {e}")
elif LOCAL_ONLY:
    print(f"[INFO] LOCAL_ONLY is on - replies are written on this device, nothing is sent to Gemini")
else:
    print(f"[WARNING] No GEMINI_API_KEY found - chatbot will use fallback responses")

# Import encryption utilities
from common.crypto_utils import (
    encrypt_data, decrypt_data, lookup_key, hash_password, verify_password, hash_token,
)

from common.models import (
    get_sentiment_pipeline, get_emotion_pipeline, classify_sentiment,
    refresh_sentiment_model, sentiment_model_info,
)
from common.safety import detect_crisis, crisis_reply, crisis_resources, redact_pii
from common.replies import (
    CAREFUL_NOTE, HISTORY_TURNS, SYSTEM_INSTRUCTION, build_contents, local_reply, mood_is_clear, tidy_reply,
)
from common import storage
from common.storage import init_db, save_chat_message, save_questionnaire_response

app = FastAPI(title="Mental Health Diagnosis API")

@app.on_event("startup")
async def on_startup():
    """Ensure the database is initialized when the application starts."""
    init_db()
    # Rows saved by older versions have no lookup key yet
    updated = storage.backfill_user_keys(decrypt_user_data, user_lookup_key)
    if updated:
        print(f"[Database] Added lookup keys to {updated} older rows")

# Load sentiment and emotion pipelines from common.models
print("\n[DEBUG] Initializing sentiment pipeline...")
try:
    sentiment_pipeline = get_sentiment_pipeline()
    HAS_SENTIMENT = True
    print(f"[DEBUG] Sentiment model in use: {sentiment_model_info()}")
except Exception as e:
    sentiment_pipeline = None
    HAS_SENTIMENT = False
    print(f"[DEBUG] Failed to load sentiment pipeline: {str(e)}")
    import traceback
    print(f"[DEBUG] Error details: {traceback.format_exc()}")

try:
    emotion_pipeline = get_emotion_pipeline()
    HAS_EMOTION = True
except Exception:
    emotion_pipeline = None
    HAS_EMOTION = False

# Encryption helper functions
def encrypt_user_data(data: str) -> str:
    """Encrypt sensitive user data"""
    try:
        encrypted_bytes = encrypt_data(data.encode('utf-8'), ENCRYPTION_KEY)
        return encrypted_bytes.hex()  # Convert to hex string for storage
    except Exception as e:
        print(f"Encryption error: {e}")
        return data  # Return original data if encryption fails

def decrypt_user_data(encrypted_hex: str) -> str:
    """Decrypt sensitive user data"""
    try:
        encrypted_bytes = bytes.fromhex(encrypted_hex)
        decrypted_bytes = decrypt_data(encrypted_bytes, ENCRYPTION_KEY)
        return decrypted_bytes.decode('utf-8')
    except Exception as e:
        print(f"Decryption error: {e}")
        return encrypted_hex  # Return original data if decryption fails

def user_lookup_key(user_id: str) -> str:
    """Keyed hash of the user id, used to find that user's rows."""
    return lookup_key(user_id, ENCRYPTION_KEY)

def read_meta(encrypted_meta: Optional[str]) -> dict:
    """Decrypts the metadata stored with a chat message."""
    if not encrypted_meta:
        return {}
    try:
        return json.loads(decrypt_data(bytes.fromhex(encrypted_meta), ENCRYPTION_KEY).decode("utf-8"))
    except Exception:
        return {}

# PHQ-9 and GAD-7 questions (static for now)
PHQ9_QUESTIONS = [
    "Little interest or pleasure in doing things",
    "Feeling down, depressed, or hopeless",
    "Trouble falling or staying asleep, or sleeping too much",
    "Feeling tired or having little energy",
    "Poor appetite or overeating",
    "Feeling bad about yourself - or that you are a failure or have let yourself or your family down",
    "Trouble concentrating on things, such as reading the newspaper or watching television",
    "Moving or speaking so slowly that other people could have noticed? Or the opposite - being so fidgety or restless that you have been moving around a lot more than usual",
    "Thoughts that you would be better off dead, or thoughts of hurting yourself in some way"
]

GAD7_QUESTIONS = [
    "Feeling nervous, anxious, or on edge",
    "Not being able to stop or control worrying",
    "Worrying too much about different things",
    "Trouble relaxing",
    "Being so restless that it is hard to sit still",
    "Becoming easily annoyed or irritable",
    "Feeling afraid as if something awful might happen"
]

SCOPE_NOTE = (
    "FedSolace is a support and self-check tool. It does not diagnose "
    "and does not replace professional care."
)

# ---------------------------------------------------------------------------
# Accounts
# ---------------------------------------------------------------------------

USERNAME_REGEX = re.compile(r"^[a-z0-9_.-]{3,32}$")

class Credentials(BaseModel):
    username: str
    password: str

class AuthResponse(BaseModel):
    token: str
    username: str

def _new_session(username: str) -> str:
    token = secrets.token_urlsafe(32)
    expires_at = (datetime.now(timezone.utc) + timedelta(days=SESSION_DAYS)).isoformat()
    storage.create_session(hash_token(token), username, expires_at)
    return token

def _bearer_token(authorization: Optional[str]) -> str:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Please log in.")
    return authorization[7:].strip()

def current_user(authorization: Optional[str] = Header(None)) -> str:
    """Returns the logged-in username, or answers 401."""
    token = _bearer_token(authorization)
    session = storage.get_session(hash_token(token))
    if not session:
        raise HTTPException(status_code=401, detail="Please log in.")
    if datetime.fromisoformat(session["expires_at"]) < datetime.now(timezone.utc):
        storage.delete_session(hash_token(token))
        raise HTTPException(status_code=401, detail="Your session has expired. Please log in again.")
    return session["username"]

@app.post("/register", response_model=AuthResponse, status_code=201)
def register(credentials: Credentials):
    """Creates an account and logs it in."""
    username = credentials.username.strip().lower()
    if not USERNAME_REGEX.match(username):
        raise HTTPException(
            status_code=422,
            detail="Username must be 3 to 32 characters: letters, digits, dot, dash or underscore.",
        )
    if username == DEMO_USERNAME:
        raise HTTPException(status_code=409, detail="That username is already taken.")
    if len(credentials.password) < 8:
        raise HTTPException(status_code=422, detail="Password must be at least 8 characters.")
    salt, password_hash = hash_password(credentials.password)
    if not storage.create_user(username, salt, password_hash):
        raise HTTPException(status_code=409, detail="That username is already taken.")
    return AuthResponse(token=_new_session(username), username=username)

@app.post("/login", response_model=AuthResponse)
def login(credentials: Credentials):
    username = credentials.username.strip().lower()
    user = storage.get_user(username)
    if not user or not verify_password(credentials.password, user["password_salt"], user["password_hash"]):
        raise HTTPException(status_code=401, detail="Wrong username or password.")
    return AuthResponse(token=_new_session(username), username=username)

@app.post("/demo", response_model=AuthResponse)
def demo_login():
    """Opens the shared demo account without a password. Only when DEMO_MODE is on."""
    if not DEMO_MODE:
        raise HTTPException(status_code=404, detail="Demo mode is off.")
    return AuthResponse(token=_new_session(DEMO_USERNAME), username=DEMO_USERNAME)

@app.post("/logout")
def logout(authorization: Optional[str] = Header(None)):
    storage.delete_session(hash_token(_bearer_token(authorization)))
    return {"logged_out": True}

@app.get("/me")
def me(username: str = Depends(current_user)):
    return {"username": username}

# ---------------------------------------------------------------------------
# Chat
# ---------------------------------------------------------------------------

class AskRequest(BaseModel):
    message: str
    user_id: Optional[str] = None  # Ignored: the user comes from the login token
    local_only: bool = False       # True: do not send this message to Gemini

class AskResponse(BaseModel):
    reply: str
    emotion: str
    sentiment: str
    encrypted_reply: str = None  # Optional encrypted version
    encrypted_message: str = None  # Optional encrypted user message
    message_id: Optional[int] = None
    crisis: bool = False
    reply_source: str = "local"      # gemini, local or crisis
    sentiment_model: str = "base"    # base or federated
    mood_clear: bool = True          # False: the two mood models were unsure or disagreed

class ScoreRequest(BaseModel):
    answers: Dict[str, List[int]]  # {"phq9": [...], "gad7": [...]}
    user_id: Optional[str] = None  # Ignored: the user comes from the login token

class ScoreResponse(BaseModel):
    phq9_score: int
    gad7_score: int
    risk_level: str
    self_harm_flag: bool = False
    resources: Optional[str] = None
    note: str = SCOPE_NOTE

class FeedbackRequest(BaseModel):
    message_id: int
    correct: bool  # True: the detected sentiment was right. False: it was wrong.

@app.get("/get_questions")
def get_questions():
    """Return PHQ-9 and GAD-7 question sets."""
    return {"phq9": PHQ9_QUESTIONS, "gad7": GAD7_QUESTIONS}

@app.get("/support_info")
def support_info():
    """Helpline numbers and the scope note, shown in the chat app."""
    return {"resources": crisis_resources(), "note": SCOPE_NOTE}

@app.get("/model_info")
def model_info():
    """Which sentiment model the chatbot is using, and whether Gemini is on."""
    info = refresh_sentiment_model()
    return {
        "sentiment_model": info,
        "emotion_model": "bhadresh-savani/distilbert-base-uncased-emotion",
        "demo_mode": DEMO_MODE,
        "gemini_enabled": gemini_agent is not None,
        "gemini_model": GEMINI_MODEL_ID if gemini_agent is not None else None,
        "gemini_fallback_models": gemini_agent.model_ids[1:] if gemini_agent is not None else [],
    }

@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest, username: str = Depends(current_user)):
    """
    Accepts user response and returns chatbot reply with emotion/sentiment.
    Sentiment and emotion are read from the user's message on this machine.
    The reply comes from Gemini, or from a local template if Gemini is off,
    fails, or the user asked to keep the message on the device.
    A message about suicide or self-harm always gets the fixed crisis reply.
    User data is encrypted for privacy. Message text is never written to the log.
    """
    user_message = request.message.strip()
    if not user_message:
        raise HTTPException(status_code=422, detail="The message is empty.")

    sentiment = "neutral"
    emotion = "neutral"
    sentiment_score = None
    emotion_score = None

    # Sentiment analysis on the USER'S message (base or federated model)
    if HAS_SENTIMENT:
        try:
            sentiment, sentiment_score = classify_sentiment(user_message)
            print(f"[Sentiment Analysis] {sentiment} (confidence: {sentiment_score:.4f})")
        except Exception as e:
            print(f"[Error in sentiment analysis]: {type(e).__name__}: {e}")
            sentiment = "error"

    # Emotion analysis on the user's message
    if HAS_EMOTION and emotion_pipeline:
        try:
            emotion_result = emotion_pipeline(user_message, truncation=True, max_length=512, top_k=1)
            if emotion_result and isinstance(emotion_result, list) and isinstance(emotion_result[0], dict):
                emotion = str(emotion_result[0].get('label', 'neutral')).lower()
                emotion_score = float(emotion_result[0].get('score', 0.0))
                print(f"[Emotion Analysis] {emotion} (confidence: {emotion_score:.4f})")
        except Exception as e:
            print(f"[Error in emotion analysis]: {type(e).__name__}: {e}")
            emotion = "error"

    # Unclear: the two models were unsure or contradicted each other
    mood_clear = mood_is_clear(sentiment, sentiment_score, emotion, emotion_score)

    # The recent conversation, so replies can follow on from it
    recent = []
    for row in storage.get_chat_rows(user_lookup_key(username))[-HISTORY_TURNS:]:
        recent.append((row, read_meta(row["encrypted_meta"])))

    # Decide who writes the reply
    crisis = detect_crisis(user_message)
    reply = None
    reply_source = "local"
    reply_model = None
    if crisis:
        # Fixed, hand-written reply. Nothing is sent to Gemini.
        reply = crisis_reply()
        reply_source = "crisis"
        print("[Safety] Crisis phrase detected - fixed reply with helpline numbers returned")
    elif gemini_agent is not None and not request.local_only:
        try:
            text_for_gemini, removed = redact_pii(user_message)
            if removed:
                print(f"[Privacy] Removed {removed} personal detail(s) before sending to Gemini")
            # Only exchanges that Gemini already saw are sent again as context.
            # Crisis messages and messages kept on the device are left out.
            earlier = [
                (redact_pii(decrypt_user_data(row["encrypted_message"]))[0], decrypt_user_data(row["encrypted_reply"]))
                for row, meta in recent if meta.get("reply_source") == "gemini"
            ]
            instruction = SYSTEM_INSTRUCTION
            if any(meta.get("crisis") for _, meta in recent[-3:]):
                instruction += CAREFUL_NOTE
            print("[Gemini] Generating reply...")
            response = gemini_agent.generate(build_contents(earlier, text_for_gemini), instruction)
            reply = tidy_reply(response.text)
            if reply:
                reply_source = "gemini"
                reply_model = response.model_id
        except Exception as e:
            print(f"[ERROR] Gemini generation failed: {type(e).__name__}")
            reply = None

    if not reply:
        recent_replies = [decrypt_user_data(row["encrypted_reply"]) for row, _ in recent[-3:]]
        # With an unclear reading the reply does not assume a mood
        reply = local_reply(emotion if mood_clear else None, recent_replies)
        reply_source = "local"

    # Encrypt everything that is stored
    encrypted_message = encrypt_user_data(user_message)
    encrypted_reply = encrypt_user_data(reply)
    encrypted_user_id = encrypt_user_data(username)
    model_source = sentiment_model_info().get("source", "base")
    meta = {
        "sentiment": sentiment,
        "sentiment_score": sentiment_score,
        "emotion": emotion,
        "emotion_score": emotion_score,
        "mood_clear": mood_clear,
        "reply_source": reply_source,
        "reply_model": reply_model,
        "crisis": crisis,
        "sentiment_model": model_source,
        "label": None,          # 0 = negative, 1 = positive. Set by the user's feedback.
        "label_source": None,
    }

    # Save the encrypted conversation to the database
    message_id = None
    try:
        message_id = save_chat_message(
            user_id=encrypted_user_id,
            encrypted_message=encrypted_message,
            encrypted_reply=encrypted_reply,
            user_key=user_lookup_key(username),
            encrypted_meta=encrypt_user_data(json.dumps(meta)),
        )
    except Exception as e:
        print(f"[Database Error] Failed to save chat message: {e}")

    # Return response with both plain and encrypted data
    return AskResponse(
        reply=reply,
        emotion=emotion,
        sentiment=sentiment,
        encrypted_reply=encrypted_reply,
        encrypted_message=encrypted_message,
        message_id=message_id,
        crisis=crisis,
        reply_source=reply_source,
        sentiment_model=model_source,
        mood_clear=mood_clear,
    )

@app.get("/history")
def history(username: str = Depends(current_user)):
    """Returns the logged-in user's saved conversation, decrypted, oldest first."""
    items = []
    for row in storage.get_chat_rows(user_lookup_key(username)):
        meta = read_meta(row["encrypted_meta"])
        items.append({
            "message_id": row["id"],
            "message": decrypt_user_data(row["encrypted_message"]),
            "reply": decrypt_user_data(row["encrypted_reply"]),
            "sentiment": meta.get("sentiment"),
            "emotion": meta.get("emotion"),
            "mood_clear": meta.get("mood_clear", True),   # older rows did not record it
            "crisis": bool(meta.get("crisis")),
            "reply_source": meta.get("reply_source"),
            "label": meta.get("label"),
            "label_source": meta.get("label_source"),
            "timestamp": row["timestamp"],  # UTC, as stored by SQLite
        })
    return {"messages": items}

@app.delete("/history")
def delete_history(username: str = Depends(current_user)):
    """Deletes the logged-in user's saved conversation from this device."""
    deleted = storage.delete_chat_rows(user_lookup_key(username))
    return {"deleted": deleted}

@app.post("/feedback")
def feedback(request: FeedbackRequest, username: str = Depends(current_user)):
    """
    The user says whether the detected sentiment was right. This gives the
    message a label (0 = negative, 1 = positive) that local federated
    training can learn from. The label stays in this device's database.
    """
    row = storage.get_chat_row(request.message_id, user_lookup_key(username))
    if not row:
        raise HTTPException(status_code=404, detail="Message not found.")
    meta = read_meta(row["encrypted_meta"])
    detected = meta.get("sentiment")
    if detected not in ("positive", "negative"):
        raise HTTPException(status_code=409, detail="This message has no detected sentiment to confirm.")
    detected_label = 1 if detected == "positive" else 0
    meta["label"] = detected_label if request.correct else 1 - detected_label
    meta["label_source"] = "user"
    storage.update_chat_meta(row["id"], encrypt_user_data(json.dumps(meta)))
    return {"message_id": row["id"], "label": meta["label"], "label_source": "user"}

@app.post("/score", response_model=ScoreResponse)
def score(request: ScoreRequest, username: str = Depends(current_user)):
    """
    Returns depression/anxiety risk scores based on answers.
    Questionnaire data is encrypted for privacy.
    """
    phq9_answers = request.answers.get("phq9", [])
    gad7_answers = request.answers.get("gad7", [])
    if any(a not in (0, 1, 2, 3) for a in phq9_answers + gad7_answers):
        raise HTTPException(status_code=422, detail="Each answer must be 0, 1, 2 or 3.")

    # Encrypt user ID and answers for secure storage
    encrypted_user_id = encrypt_user_data(username)
    encrypted_answers = encrypt_user_data(str(request.answers))

    phq9_score = sum(phq9_answers)
    gad7_score = sum(gad7_answers)

    # Simple risk logic (to be improved)
    risk_level = "low"
    if phq9_score >= 15 or gad7_score >= 15:
        risk_level = "high"
    elif phq9_score >= 10 or gad7_score >= 10:
        risk_level = "moderate"

    # PHQ-9 question 9 asks about thoughts of being better off dead or of self-harm.
    # Any answer above "Not at all" shows the helpline numbers, whatever the total score.
    self_harm_flag = len(phq9_answers) >= 9 and phq9_answers[8] > 0
    resources = crisis_resources() if (self_harm_flag or risk_level == "high") else None

    # Encrypt risk assessment for secure storage
    encrypted_risk = encrypt_user_data(f"PHQ9:{phq9_score}, GAD7:{gad7_score}, Risk:{risk_level}")

    # Save the encrypted questionnaire response to the database
    try:
        save_questionnaire_response(
            user_id=encrypted_user_id,
            encrypted_answers=encrypted_answers,
            encrypted_risk=encrypted_risk,
            user_key=user_lookup_key(username),
        )
    except Exception as e:
        print(f"[Database Error] Failed to save questionnaire response: {e}")

    return ScoreResponse(
        phq9_score=phq9_score,
        gad7_score=gad7_score,
        risk_level=risk_level,
        self_harm_flag=self_harm_flag,
        resources=resources,
    )
