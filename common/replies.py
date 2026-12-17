"""
How the chatbot writes.

1. SYSTEM_INSTRUCTION: what Gemini is told about tone and limits.
2. build_contents: the recent conversation, so a reply can follow on from it.
3. tidy_reply: removes Markdown that a model sometimes adds anyway.
4. mood_is_clear: whether the two mood models gave a reading worth acting on.
5. local_reply: short replies written on the device, with nothing sent anywhere.
"""

import random
import re

HISTORY_TURNS = 6   # how many earlier exchanges Gemini sees

SYSTEM_INSTRUCTION = """\
You are FedSolace, a chat companion for students and young people having a hard day. \
Write the way a kind, level-headed friend texts.

How to write:
- 1 to 3 short sentences, usually under 40 words in total.
- Respond to the specific thing they said. Do not repeat their message back to them.
- Ask at most one question, and skip the question when a plain response is enough.
- Use everyday words and contractions. Reply in the language they use: English, Hindi or Hinglish.
- Follow on from the earlier messages. Do not greet them again or restart the conversation.
- If they share good news, just be happy for them.
- No lists, bold text, headings or dashes between clauses. Use an emoji only if they used one first.
- No exclamation marks, except when you are happy for them.
- Do not use stock support phrases such as "I'm here for you", "I'm here to support you", \
"I'm really sorry to hear that", "it's completely understandable", "your feelings are valid", \
"take your time", "safe space" or "that takes courage".

When to give advice:
- Only when they ask, or once you know what is going on. Then offer one small thing they can do now, not a menu of options.

Limits:
- You are a chatbot, not a therapist or a doctor. Say so if they ask. Do not diagnose and do not advise on medicines.
- If they sound at risk of hurting themselves or someone else, stop being casual. Say plainly that you are worried, \
and ask them to call Tele-MANAS on 14416 or, in an emergency, 112 (India)."""

# Added for a few messages after a crisis message. It does not say what was written.
CAREFUL_NOTE = (
    "\n\nFor this reply: be especially gentle and serious. No jokes. "
    "Encourage them to talk to someone they trust or to call Tele-MANAS on 14416."
)


def build_contents(earlier: list, message: str) -> list:
    """
    The conversation in the format the Gemini SDK expects.
    earlier: list of (user message, bot reply), oldest first.
    """
    contents = []
    for user_text, bot_text in earlier[-HISTORY_TURNS:]:
        contents.append({"role": "user", "parts": [{"text": user_text}]})
        contents.append({"role": "model", "parts": [{"text": bot_text}]})
    contents.append({"role": "user", "parts": [{"text": message}]})
    return contents


def tidy_reply(text: str) -> str:
    """Plain chat text: no Markdown, no long dashes, no big gaps."""
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text or "")
    text = re.sub(r"(?m)^\s*(?:[*\-•]|#{1,6})\s+", "", text)
    text = re.sub(r"\s*—\s*", ", ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


_LOCAL_REPLIES = {
    "sadness": [
        "That sounds heavy. What's been the hardest part of today?",
        "Ugh, I'm sorry. Has it been like this for a while, or did something happen?",
        "That's a lot to carry around. Do you want to tell me more about it?",
        "Some days are just rough. Have you managed to eat or rest today?",
    ],
    "fear": [
        "That would make me nervous too. What's the bit you keep coming back to?",
        "Okay, let's slow it down. What's the next thing you actually have to do?",
        "Worry gets loud at times like this. Is it one thing, or lots of things at once?",
        "Try letting one slow breath out first. Then tell me what's worrying you most.",
    ],
    "anger": [
        "Yeah, that would annoy me too. What happened?",
        "That sounds really frustrating. Was it something today, or has it been building up?",
        "Fair enough. What do you wish had gone differently?",
    ],
    "joy": [
        "Oh nice! What made it good?",
        "Love that. Tell me more.",
        "That's great to hear. Who are you telling first?",
    ],
    "love": [
        "That's really sweet. What did they do?",
        "Aw, that's a good one to hold on to. Tell me more.",
    ],
    "surprise": [
        "Wait, really? How do you feel about it?",
        "Didn't see that coming. Is it the good kind of surprise?",
    ],
}
# Used when the mood reading is unclear. They do not assume a mood.
_DEFAULT_REPLIES = [
    "Got it. Tell me a bit more?",
    "I'm listening. What's going on?",
    "Okay. What's on your mind right now?",
    "Go on, I'm here. What happened?",
]

# Which sentiment each emotion goes with. "surprise" can be either.
EMOTION_SENTIMENT = {
    "sadness": "negative", "anger": "negative", "fear": "negative",
    "joy": "positive", "love": "positive",
}
MIN_SENTIMENT_SCORE = 0.75
MIN_EMOTION_SCORE = 0.5


def mood_is_clear(sentiment: str, sentiment_score, emotion: str, emotion_score) -> bool:
    """
    The sentiment model and the emotion model read each message separately.
    The reading counts as clear when both are fairly sure and do not
    contradict each other (for example "joy" with "negative" is a contradiction).
    An unclear reading is shown as unclear, and the on-device reply does not
    assume a mood.
    """
    if sentiment not in ("positive", "negative") or (emotion or "").lower() not in _LOCAL_REPLIES:
        return False
    if sentiment_score is None or emotion_score is None:
        return False
    if sentiment_score < MIN_SENTIMENT_SCORE or emotion_score < MIN_EMOTION_SCORE:
        return False
    expected = EMOTION_SENTIMENT.get(emotion.lower())
    return expected is None or expected == sentiment


def local_reply(emotion: str, recent_replies=()) -> str:
    """
    A short reply chosen from the detected emotion, avoiding ones used recently.
    Pass emotion=None when the mood reading is unclear.
    """
    options = _LOCAL_REPLIES.get((emotion or "").lower(), _DEFAULT_REPLIES)
    fresh = [text for text in options if text not in recent_replies]
    return random.choice(fresh or options)
