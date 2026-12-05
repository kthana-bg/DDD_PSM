import base64
import io
import os
import time
import wave

import streamlit as st
from utils.html_embed import embed

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VOICE_DIR = os.path.join(_ROOT, "assets", "voice")
CLIPS_DIR = os.path.join(VOICE_DIR, "clips")
MODEL_PATH = os.path.join(VOICE_DIR, "visionmate-voice.onnx")
DEFAULT_LENGTH_SCALE = 0.92

DEFAULT_VOLUME = 90

MESSAGES = {
    ("Warning", "eyes"): [
        "Your eyes keep closing. Take a rest soon.",
        "I can see your eyelids getting heavy. Plan a break soon.",
        "You are blinking slowly. Find a safe place to rest.",
    ],
    ("Warning", "yawn"): [
        "You are yawning too much. Take a rest soon.",
        "That is a lot of yawning. A short break would help.",
        "You look tired. Think about stopping soon.",
    ],
    ("Warning", "nod"): [
        "Your head keeps dropping. Take a rest soon.",
        "Your head is nodding forward. Plan a break soon.",
        "You are losing focus. Find a safe place to rest.",
    ],
    ("Warning", "mixed"): [
        "You are showing signs of tiredness. Take a rest soon.",
        "You seem tired. A short break would help.",
        "Your alertness is dropping. Plan a rest stop soon.",
    ],
    ("Warning", "hidden"): [
        "I cannot see your face. Sit upright so I can keep watching.",
        "Your face is out of view. Please face the camera.",
        "I lost sight of you. Check that the camera can see your face.",
    ],
    ("Danger", "eyes"): [
        "Danger! Your eyes have been closed too long. Pull over safely and rest now!",
        "Danger! You are falling asleep. Stop the car when it is safe!",
        "Wake up! Your eyes are closing. Pull over now!",
    ],
    ("Danger", "yawn"): [
        "Danger! You are exhausted. Pull over safely and rest now!",
        "Danger! You are too tired to drive. Stop when it is safe!",
        "Danger! Heavy yawning. Pull over and rest now!",
    ],
    ("Danger", "nod"): [
        "Danger! Your head is dropping. Pull over safely and rest now!",
        "Danger! You are nodding off. Stop the car when it is safe!",
        "Wake up! Your head is falling. Pull over now!",
    ],
    ("Danger", "mixed"): [
        "Danger! You are too tired to drive. Pull over safely and rest now!",
        "Danger! You could fall asleep at any moment. Stop when it is safe!",
        "Wake up! You are very drowsy. Pull over now!",
    ],
}
REMINDERS = {
    "Warning": [
        ["Please take a rest soon.", "A short break would help.", "Stay with me. Rest soon."],
        ["You are still tired. Find a safe place to stop.", "Look for the next rest area.", "A fifteen minute nap can help you stay safe."],
        ["You have been drowsy for a while. Please stop at the next safe spot.", "Do not push on. Pull in somewhere safe and rest.", "Your tiredness is not going away. Take a proper break."],
    ],
    "Danger": [
        ["Pull over safely and rest now!", "Stop the car when it is safe!", "Do not keep driving!"],
        ["Find a safe place to stop right now!", "Slow down and pull over!", "You must stop and rest!"],
        ["Danger! Slow down and stop safely!", "Please stop driving now!", "Pull over now. Your life matters!"],
    ],
}
HIDDEN_REMINDERS = ["Please face the camera.", "I still cannot see you. Sit upright.", "Adjust the camera so I can see your face."]
VOICE_GAP_DEFAULT = {"Warning": 20, "Danger": 7}
STAGE_SIZE = {"Warning": 2, "Danger": 3}
TEST_MESSAGE = "Voice guidance is on. I will tell you when you need to rest, and why."
CLIP_KEYS = [f"{lvl.lower()}_{cause}" for (lvl, cause) in MESSAGES] + ["test"]
LEVEL_RANK = {"Alert": 0, "Warning": 1, "Danger": 2}


def classify_cause(reasons):
    text = " ".join(reasons or []).lower()
    if "not visible" in text:
        return "hidden"
    if "microsleep" in text:
        return "eyes"
    found = [k for k, words in (("eyes", ("eye",)), ("yawn", ("yawn",)), ("nod", ("nod",)))
             if any(w in text for w in words)]
    return found[0] if len(found) == 1 else "mixed"


def build_message(level, name=None, reasons=None):
    if level not in ("Warning", "Danger"):
        return None
    cause = classify_cause(reasons)
    if level == "Danger" and cause == "hidden":
        cause = "mixed"
    return MESSAGES[(level, cause)][0]


def clip_key(level, reasons=None):
    cause = classify_cause(reasons)
    if level == "Danger" and cause == "hidden":
        cause = "mixed"
    return f"{level.lower()}_{cause}"


def missing_clips():
    return [k for k in CLIP_KEYS if not os.path.isfile(os.path.join(CLIPS_DIR, f"{k}.wav"))]


def clips_available():
    try:
        return any(f.lower().endswith(".wav") for f in os.listdir(CLIPS_DIR))
    except OSError:
        return False


@st.cache_resource(show_spinner="Loading voice model...")
def _load_voice():
    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(MODEL_PATH)
    from piper import PiperVoice
    return PiperVoice.load(MODEL_PATH)


def _onnx_error():
    if not os.path.isfile(MODEL_PATH):
        return "visionmate-voice.onnx is not in assets/voice/."
    try:
        _load_voice()
        return None
    except ImportError:
        return "The piper-tts package is not installed."
    except Exception as e:
        return f"The voice model could not be loaded: {e}"


def voice_error():
    if _onnx_error() is None or clips_available():
        return None
    return "No voice found. Put visionmate-voice.onnx (and its .json) in assets/voice/, or wav clips in assets/voice/clips/."


@st.cache_data(show_spinner=False, max_entries=160)
def _synthesize_b64(text, length_scale):
    from piper import SynthesisConfig
    voice = _load_voice()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        voice.synthesize_wav(text, wf, syn_config=SynthesisConfig(length_scale=length_scale))
    return base64.b64encode(buf.getvalue()).decode("ascii")


@st.cache_data(show_spinner=False, max_entries=16)
def _clip_b64(key):
    path = os.path.join(CLIPS_DIR, f"{key}.wav")
    if not os.path.isfile(path):
        return None
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


def build_player_html(b64_wav, volume=0.9, delay_ms=400):
    vol = max(0.0, min(1.0, float(volume)))
    return f"""
    <script>
    (function() {{
      try {{
        var host = window;
        try {{ if (window.parent && window.parent.document) {{ host = window.parent; }} }} catch (e) {{ host = window; }}
        if (host.__dgVoice) {{ try {{ host.__dgVoice.pause(); }} catch (e) {{}} }}
        var a = new host.Audio("data:audio/wav;base64,{b64_wav}");
        a.volume = {vol};
        host.__dgVoice = a;
        setTimeout(function() {{
          a.play().catch(function(err) {{ console.log("VisionMate voice blocked by browser:", err); }});
        }}, {int(delay_ms)});
      }} catch (e) {{ console.log("VisionMate voice error:", e); }}
    }})();
    </script>
    """


def _setting(key, default):
    return st.session_state.get(key, default)


def speak_clip(key, force_volume=None):
    b64 = _clip_b64(key)
    if b64 is None:
        return False
    volume = (force_volume if force_volume is not None else _setting("voice_volume", DEFAULT_VOLUME)) / 100.0
    embed(build_player_html(b64, volume), height=0)
    return True


def speak_text(text, force_volume=None):
    if _onnx_error() is not None:
        return False
    try:
        b64 = _synthesize_b64(text, float(_setting("voice_length_scale", DEFAULT_LENGTH_SCALE)))
    except Exception as e:
        print(f"[VOICE] synthesis failed: {e}")
        return False
    volume = (force_volume if force_volume is not None else _setting("voice_volume", DEFAULT_VOLUME)) / 100.0
    embed(build_player_html(b64, volume), height=0)
    return True


def _say(level, reasons, key, text):
    return speak_text(text) or speak_clip(key)


def warm_up_voice():
    if _onnx_error() is not None or st.session_state.get("voice_warmed"):
        return
    length = float(_setting("voice_length_scale", DEFAULT_LENGTH_SCALE))
    texts = [v[0] for v in MESSAGES.values()] + [v[0][0] for v in REMINDERS.values()] + [TEST_MESSAGE]
    for text in texts:
        try:
            _synthesize_b64(text, length)
        except Exception as e:
            print(f"[VOICE] warm-up failed: {e}")
            return
    st.session_state["voice_warmed"] = True


def pick_line(level, cause, escalated, episode, spoken):
    if escalated:
        pool = MESSAGES[(level, cause)]
        return pool[episode % len(pool)]
    if cause == "hidden":
        return HIDDEN_REMINDERS[spoken % len(HIDDEN_REMINDERS)]
    stages = REMINDERS[level]
    stage = min(len(stages) - 1, spoken // STAGE_SIZE[level])
    pool = stages[stage]
    return pool[spoken % len(pool)]


def maybe_speak_alert(level, full_name=None, reasons=None, now=None):
    if level not in ("Warning", "Danger") or not _setting("voice_enabled", True):
        return False
    now = time.time() if now is None else now
    last_level = _setting("voice_last_level", "Alert")
    escalated = LEVEL_RANK[level] > LEVEL_RANK.get(last_level, 0)
    if last_level == "Alert":
        st.session_state["voice_spoken"] = 0
    gap = float(_setting(f"voice_gap_{level.lower()}", VOICE_GAP_DEFAULT[level]))
    last_t = float(_setting("voice_last_spoken", 0) or 0)
    if not escalated and last_t and now - last_t < gap - 0.6:
        return False
    cause = classify_cause(reasons)
    if level == "Danger" and cause == "hidden":
        cause = "mixed"
    episode = _setting("voice_episode", 0)
    spoken = _setting("voice_spoken", 0)
    text = pick_line(level, cause, escalated, episode, spoken)
    key = clip_key(level, reasons)
    if not _say(level, reasons, key, text):
        return False
    if escalated:
        st.session_state["voice_episode"] = episode + 1
        st.session_state["voice_spoken"] = 0
    else:
        st.session_state["voice_spoken"] = spoken + 1
    st.session_state["voice_last_text"] = text
    st.session_state["voice_last_level"] = level
    st.session_state["voice_last_spoken"] = now
    st.session_state["voice_msg_counter"] = _setting("voice_msg_counter", 0) + 1
    return True


def render_voice_controls():
    with st.expander("Voice guidance", expanded=False):
        err = voice_error()
        if err:
            st.session_state["voice_enabled"] = False
            st.warning(f"Voice guidance is unavailable. {err} The beep alert still works.")
            return
        if _onnx_error() is None:
            st.caption("Voice: visionmate-voice.onnx")
            warm_up_voice()
            st.slider("Speaking speed (lower is faster)", 0.7, 1.3, DEFAULT_LENGTH_SCALE, 0.02,
                      key="voice_length_scale")
        else:
            st.caption("Voice: pre-recorded clips")
            missing = missing_clips()
            if missing:
                st.warning("Some voice clips are missing: " + ", ".join(missing))

        st.toggle("Speak drowsiness alerts", value=True, key="voice_enabled")
        st.slider("Volume", 0, 100, DEFAULT_VOLUME, key="voice_volume")
        st.slider("Seconds between spoken reminders during a Warning", 10, 60, VOICE_GAP_DEFAULT["Warning"], 5, key="voice_gap_warning")
        st.slider("Seconds between spoken reminders during Danger", 4, 20, VOICE_GAP_DEFAULT["Danger"], 1, key="voice_gap_danger")

        if st.button("Test voice", key="voice_test"):
            speak_text(TEST_MESSAGE) or speak_clip("test")

        last = st.session_state.get("voice_last_text")
        if last:
            st.caption(f"Last message: {last}")
