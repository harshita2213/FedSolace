"""
Shared model loading and utility functions (e.g., BERT/DistilBERT).
"""

# Shared model loading logic for Gemini, HuggingFace sentiment, and emotion models
from google import genai
import json
import os
import re
import threading
import torch
from typing import Dict, Any, Optional
from transformers import pipeline

# Determine device for model inference (GPU if available, else CPU)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[DEBUG] Using device: {DEVICE}")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# --- The sentiment model and its federated version --- #
SENTIMENT_MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"
FEDERATED_MODEL_DIR = os.path.join(PROJECT_ROOT, "saved_models")
FEDERATED_MODEL_PATH = os.path.join(FEDERATED_MODEL_DIR, "federated_model.pt")
FEDERATED_METADATA_PATH = os.path.join(FEDERATED_MODEL_DIR, "metadata.json")
# Version 2 means: label 0 = negative, label 1 = positive (the same as the base
# model). Files saved by the first version of the project used label 1 for
# "distress" and must not be loaded into the chatbot.
FEDERATED_FORMAT_VERSION = 2
LABEL_MAP = {0: "negative", 1: "positive"}


def read_federated_metadata() -> Optional[dict]:
    """Returns the metadata saved next to the federated model, or None."""
    try:
        with open(FEDERATED_METADATA_PATH, "r") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def federated_model_status() -> tuple:
    """
    Decides whether the saved federated model may be used by the chatbot.
    Returns (usable, reason, metadata).

    The server only writes federated_model.pt when the new model did at least
    as well on its test set as the model it started from, and records that as
    "approved" in metadata.json.

    USE_FEDERATED_MODEL in .env:
      auto  (default) use the saved model if it is approved
      off   never use it
    """
    mode = os.getenv("USE_FEDERATED_MODEL", "auto").strip().lower()
    if mode == "off":
        return False, "USE_FEDERATED_MODEL is off", None
    if not os.path.exists(FEDERATED_MODEL_PATH):
        return False, "no federated model has been saved yet", None
    metadata = read_federated_metadata()
    if not metadata or metadata.get("format_version", 1) < FEDERATED_FORMAT_VERSION:
        return False, "the saved model comes from an older version of the project", metadata
    if not metadata.get("approved"):
        return False, "the saved model was not approved by the server's test", metadata
    return True, "approved by the server's test", metadata


def _federated_signature():
    """Changes whenever the saved model or its metadata changes."""
    signature = [os.getenv("USE_FEDERATED_MODEL", "auto")]
    for path in (FEDERATED_MODEL_PATH, FEDERATED_METADATA_PATH):
        signature.append(os.path.getmtime(path) if os.path.exists(path) else None)
    return tuple(signature)


# HuggingFace Sentiment Pipeline Loader
_sentiment_pipeline = None
_sentiment_lock = threading.Lock()
_sentiment_signature = None
_sentiment_info = {"source": "base", "model_name": SENTIMENT_MODEL_NAME, "reason": "not loaded yet"}


def get_sentiment_pipeline():
    """
    Initializes and returns a sentiment analysis pipeline.
    Handles truncation for long inputs.
    """
    global _sentiment_pipeline
    if _sentiment_pipeline is None:
        _sentiment_pipeline = pipeline(
            "text-classification",
            model=SENTIMENT_MODEL_NAME,
            tokenizer=SENTIMENT_MODEL_NAME,
            device=0 if DEVICE == "cuda" else -1,
            truncation=True  # Handle texts longer than the model's max length
        )
        refresh_sentiment_model()
    return _sentiment_pipeline


def refresh_sentiment_model() -> dict:
    """
    Puts the right weights into the sentiment pipeline: the federated model if
    one is saved and usable, otherwise the base model. It only does work when
    the saved files have changed, so it is cheap to call before every message.
    """
    global _sentiment_signature, _sentiment_info
    if _sentiment_pipeline is None:
        return _sentiment_info
    with _sentiment_lock:
        signature = _federated_signature()
        if signature == _sentiment_signature:
            return _sentiment_info
        usable, reason, metadata = federated_model_status()
        if usable:
            try:
                state_dict = torch.load(FEDERATED_MODEL_PATH, map_location="cpu")
                _sentiment_pipeline.model.load_state_dict(state_dict, strict=True)
                _sentiment_pipeline.model.eval()
                _sentiment_info = {
                    "source": "federated",
                    "model_name": SENTIMENT_MODEL_NAME,
                    "reason": reason,
                    "saved_at": metadata.get("saved_at"),
                    "rounds": metadata.get("rounds"),
                    "clients": metadata.get("clients"),
                    "test_accuracy": (metadata.get("metrics") or {}).get("accuracy"),
                    "baseline_accuracy": (metadata.get("baseline") or {}).get("accuracy"),
                    "everyday_check": (metadata.get("metrics") or {}).get("everyday_check"),
                    "baseline_everyday_check": (metadata.get("baseline") or {}).get("everyday_check"),
                }
                print(f"[Sentiment] Using the federated model saved at {metadata.get('saved_at')}")
            except Exception as e:
                usable, reason = False, f"could not load the saved model: {e}"
        if not usable:
            if _sentiment_info.get("source") == "federated":
                # Put the original weights back
                from transformers import AutoModelForSequenceClassification
                base = AutoModelForSequenceClassification.from_pretrained(SENTIMENT_MODEL_NAME)
                _sentiment_pipeline.model.load_state_dict(base.state_dict(), strict=True)
                _sentiment_pipeline.model.eval()
            _sentiment_info = {"source": "base", "model_name": SENTIMENT_MODEL_NAME, "reason": reason}
            print(f"[Sentiment] Using the base model ({reason})")
        _sentiment_signature = signature
        return _sentiment_info


def sentiment_model_info() -> dict:
    """Which weights the sentiment pipeline is using right now."""
    return dict(_sentiment_info)


def classify_sentiment(text: str) -> tuple:
    """Returns (label, confidence) with label 'positive' or 'negative'."""
    sentiment_pipeline = get_sentiment_pipeline()
    refresh_sentiment_model()
    with _sentiment_lock:
        result = sentiment_pipeline(text, truncation=True, max_length=512, top_k=None)
    scores = {str(item.get("label", "")).lower(): float(item.get("score", 0.0)) for item in result}
    label = max(scores.items(), key=lambda x: x[1])[0]
    return label, scores[label]


# HuggingFace Emotion Pipeline Loader
_emotion_pipeline = None
def get_emotion_pipeline():
    global _emotion_pipeline
    if _emotion_pipeline is None:
        _emotion_pipeline = pipeline(
            "text-classification",
            model="bhadresh-savani/distilbert-base-uncased-emotion"
        )
    return _emotion_pipeline


def gemini_rest_seconds(code, details_text: str = "") -> float:
    """
    How long a Gemini model is left alone after it failed, in seconds.

    429 (quota or rate limit): as long as Google's answer says to wait
        ("retryDelay"), at least 30 seconds. A used-up daily quota gives a
        wait of many hours.
    5xx or a timeout: 5 minutes, so one slow model does not slow down every reply.
    Anything else (for example the model name is wrong): 1 hour.
    """
    if code == 429:
        match = re.search(r'"retryDelay":\s*"(\d+(?:\.\d+)?)s"', details_text or "")
        return max(float(match.group(1)), 30.0) if match else 60.0
    if code is None or code >= 500:
        return 300.0
    return 3600.0


class Gemini:
    """
    Wrapper class for Google Gemini API using the modern google-genai SDK.

    It can be given more than one model. If the first one is out of quota,
    too slow or failing, the next one is asked, and the failing model is left
    alone for a while (see gemini_rest_seconds).
    """
    REQUEST_TIMEOUT_MS = 12000     # give up on one model after 12 seconds
    TOTAL_BUDGET_SECONDS = 30      # stop trying further models after this long

    def __init__(self, api_key: str, id: str, temperature: float = 0.2, fallback_ids=(), **kwargs):
        # Initialize the client with API key using new google-genai SDK
        self.client = genai.Client(
            api_key=api_key, http_options=genai.types.HttpOptions(timeout=self.REQUEST_TIMEOUT_MS)
        )
        self.model_id = id
        self.model_ids = [id] + [m for m in fallback_ids if m and m != id]
        self.temperature = temperature
        self._resting_until = {}   # model id -> time before which it is not asked again
        print(f"[Gemini] ✅ Successfully initialized Gemini with models: {', '.join(self.model_ids)}")

    def generate(self, contents, system_instruction: str = None):
        """
        Generate content, trying the models in order.

        Args:
            contents: The message, or the conversation as a list of turns
            system_instruction: How the model should write

        Returns:
            GeminiResponse: A wrapper object with the model's response
        """
        import time

        started = time.time()
        last_error = None
        for model_id in self.model_ids:
            if time.time() < self._resting_until.get(model_id, 0):
                continue
            if time.time() - started > self.TOTAL_BUDGET_SECONDS:
                break
            try:
                print(f"[Gemini] Sending prompt to {model_id}...")
                response = self.client.models.generate_content(
                    model=model_id,
                    contents=contents,
                    config=genai.types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        temperature=self.temperature,
                        max_output_tokens=1024,
                        # A chat reply does not need long reasoning, and this answers faster
                        thinking_config=genai.types.ThinkingConfig(thinking_level="LOW")
                    )
                )
                print(f"[Gemini] ✅ Response received from {model_id} in {time.time() - started:.1f} s")
                return GeminiResponse(response, model_id)
            except Exception as e:
                last_error = e
                code = getattr(e, "code", None)
                rest = gemini_rest_seconds(code, json.dumps(getattr(e, "details", None), default=str))
                self._resting_until[model_id] = time.time() + rest
                # The error text is not logged: only its type and code
                print(f"[Gemini] ❌ {model_id} failed ({type(e).__name__}, code {code}). "
                      f"Not asked again for {rest:.0f} seconds.")
        if last_error is not None:
            raise last_error
        raise RuntimeError("No Gemini model is available right now")


class GeminiResponse:
    """
    Wrapper class for Gemini responses to provide a consistent interface.
    The text of a reply is never written to the log.
    """

    def __init__(self, response, model_id: str = None):
        """
        Initialize with a raw Gemini response

        Args:
            response: The raw response from the Gemini model
            model_id: The model that wrote it
        """
        self.raw_response = response
        self.model_id = model_id

    @property
    def text(self) -> str:
        """
        Get the text content of the response.

        Returns:
            The text content as a string.
        """
        try:
            # First, try direct text property (most common)
            if hasattr(self.raw_response, 'text') and self.raw_response.text:
                text_content = str(self.raw_response.text).strip()
                if text_content and text_content != "None":
                    return text_content

            # Check if response is blocked by safety filters
            if hasattr(self.raw_response, 'prompt_feedback'):
                feedback = self.raw_response.prompt_feedback
                if hasattr(feedback, 'block_reason') and feedback.block_reason:
                    print(f"[WARNING] Response blocked by safety filter: {feedback.block_reason}")
                    return ""

            # Check candidates (alternate structure)
            if hasattr(self.raw_response, 'candidates') and self.raw_response.candidates:
                for idx, candidate in enumerate(self.raw_response.candidates):
                    finish_reason = getattr(candidate, 'finish_reason', 'UNKNOWN')
                    print(f"[GeminiResponse] Candidate {idx}: finish_reason = {finish_reason}")

                    # Try to extract content
                    if hasattr(candidate, 'content') and candidate.content:
                        content = candidate.content
                        if hasattr(content, 'parts') and content.parts:
                            texts = []
                            for part in content.parts:
                                if hasattr(part, 'text'):
                                    part_text = str(part.text).strip()
                                    if part_text and part_text != "None":
                                        texts.append(part_text)
                            if texts:
                                return "".join(texts)

            print(f"[GeminiResponse] ❌ Could not extract text from response")
            return ""

        except Exception as e:
            print(f"[GeminiResponse] ❌ Exception while extracting text: {type(e).__name__}")
            return ""

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert the response to a dictionary

        Returns:
            Dictionary representation of the response
        """
        return {
            "text": self.text,
            # Add more properties as needed
            }
