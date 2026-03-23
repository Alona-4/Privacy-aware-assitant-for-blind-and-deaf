import streamlit as st
import os
import cv2
import json
import numpy as np
import ollama
import speech_recognition as sr
import pyttsx3
from PIL import Image

from fps import SignState, process_frame
from intent_router import detect_intent
from file_actions import create_file, delete_file, open_file
from file_utils import extract_filename, get_file_path
from rag import extract_text
from memory_manager import (
    get_from_memory, add_to_memory,
    get_file_summary, store_file_summary,
    load_memory, save_memory
)

# ── CONFIG ──────────────────────────────────────────────────────────────────
MODEL_NAME  = "mistral:latest"
MEMORY_FILE = "memory.json"
MAX_TURNS   = 20
FILES_FOLDER = "."

# ── PAGE CONFIG ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NEXUS AI",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── GLOBAL STYLES ────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;800&family=JetBrains+Mono:wght@300;400;500&display=swap');

/* ── Root variables ── */
:root {
  --bg:       #060810;
  --bg2:      #0c0f1a;
  --surface:  rgba(255,255,255,0.04);
  --border:   rgba(255,255,255,0.08);
  --accent:   #00e5ff;
  --accent2:  #7c3aed;
  --green:    #00ffa3;
  --red:      #ff4466;
  --text:     #e8eaf0;
  --muted:    #5a6080;
  --font:     'Syne', sans-serif;
  --mono:     'JetBrains Mono', monospace;
}

/* ── Base ── */
html, body, [class*="css"] { background: var(--bg) !important; color: var(--text) !important; font-family: var(--font) !important; }
.stApp { background: var(--bg) !important; }

/* Remove default streamlit padding weirdness */
.block-container { padding-top: 1.5rem !important; max-width: 1400px !important; }
header[data-testid="stHeader"] { background: transparent !important; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
  background: var(--bg2) !important;
  border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] .stMarkdown p { color: var(--muted) !important; font-size: 0.78rem; }

/* ── HEADER BANNER ── */
.nexus-header {
  display: flex; align-items: center; gap: 16px;
  padding: 20px 28px;
  background: linear-gradient(135deg, rgba(0,229,255,0.06) 0%, rgba(124,58,237,0.08) 100%);
  border: 1px solid var(--border);
  border-radius: 16px;
  margin-bottom: 24px;
  position: relative; overflow: hidden;
}
.nexus-header::before {
  content: '';
  position: absolute; top: 0; left: -40%; width: 40%; height: 1px;
  background: linear-gradient(90deg, transparent, var(--accent), transparent);
  animation: scanline 3s linear infinite;
}
@keyframes scanline { to { left: 140%; } }
.nexus-logo { font-size: 2.4rem; font-weight: 800; letter-spacing: -1px;
  background: linear-gradient(135deg, var(--accent), var(--accent2));
  -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.nexus-sub { color: var(--muted); font-size: 0.75rem; font-family: var(--mono); letter-spacing: 2px; text-transform: uppercase; margin-top: 2px; }
.status-dot { width: 8px; height: 8px; border-radius: 50%; background: var(--green);
  box-shadow: 0 0 12px var(--green); animation: pulse 2s ease-in-out infinite; }
@keyframes pulse { 0%,100%{opacity:1;transform:scale(1)} 50%{opacity:.5;transform:scale(.8)} }

/* ── Mode tabs ── */
.mode-tabs { display: flex; gap: 8px; margin-bottom: 20px; }
.mode-tab {
  flex: 1; padding: 10px 0; text-align: center; border-radius: 10px;
  border: 1px solid var(--border); background: var(--surface);
  color: var(--muted); font-size: 0.82rem; font-family: var(--mono);
  cursor: pointer; transition: all .2s;
}
.mode-tab.active {
  border-color: var(--accent); color: var(--accent);
  background: rgba(0,229,255,0.08);
  box-shadow: 0 0 20px rgba(0,229,255,0.15);
}

/* ── Chat area ── */
.chat-wrap {
  background: var(--bg2);
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 20px;
  min-height: 400px;
  max-height: 500px;
  overflow-y: auto;
  margin-bottom: 16px;
}
.chat-wrap::-webkit-scrollbar { width: 4px; }
.chat-wrap::-webkit-scrollbar-track { background: transparent; }
.chat-wrap::-webkit-scrollbar-thumb { background: var(--border); border-radius: 2px; }

.msg { display: flex; gap: 12px; margin-bottom: 16px; align-items: flex-start; }
.msg.user { flex-direction: row-reverse; }
.msg-avatar {
  width: 32px; height: 32px; border-radius: 8px; flex-shrink: 0;
  display: flex; align-items: center; justify-content: center;
  font-size: 0.8rem; font-weight: 700;
}
.msg.user .msg-avatar { background: rgba(0,229,255,0.15); color: var(--accent); }
.msg.assistant .msg-avatar { background: rgba(124,58,237,0.2); color: #a78bfa; }
.msg-bubble {
  max-width: 75%; padding: 12px 16px; border-radius: 12px;
  font-size: 0.88rem; line-height: 1.6;
}
.msg.user .msg-bubble {
  background: rgba(0,229,255,0.08); border: 1px solid rgba(0,229,255,0.15);
  color: var(--text);
}
.msg.assistant .msg-bubble {
  background: rgba(255,255,255,0.04); border: 1px solid var(--border);
  color: var(--text);
}

/* ── Glass card ── */
.glass-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 20px;
}

/* ── Sign panel ── */
.sign-symbol {
  font-size: 5rem; font-weight: 800; text-align: center;
  background: linear-gradient(135deg, var(--accent), var(--green));
  -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  line-height: 1; margin: 8px 0;
}
.sign-sentence {
  font-family: var(--mono); font-size: 1rem; color: var(--text);
  background: rgba(0,0,0,0.3); border: 1px solid var(--border);
  border-radius: 8px; padding: 12px 16px; min-height: 48px;
  letter-spacing: 0.05em;
}
.suggestion-pill {
  display: inline-block; padding: 4px 12px;
  background: rgba(124,58,237,0.15); border: 1px solid rgba(124,58,237,0.3);
  border-radius: 100px; font-size: 0.78rem; color: #a78bfa;
  margin: 3px; cursor: pointer; transition: all .15s;
}
.suggestion-pill:hover { background: rgba(124,58,237,0.3); }

/* ── Streamlit overrides ── */
.stButton > button {
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  color: var(--text) !important;
  border-radius: 10px !important;
  font-family: var(--mono) !important;
  font-size: 0.82rem !important;
  transition: all .2s !important;
}
.stButton > button:hover {
  border-color: var(--accent) !important;
  color: var(--accent) !important;
  box-shadow: 0 0 16px rgba(0,229,255,0.15) !important;
}
.stTextInput > div > div > input {
  background: var(--bg2) !important;
  border: 1px solid var(--border) !important;
  border-radius: 10px !important;
  color: var(--text) !important;
  font-family: var(--mono) !important;
  font-size: 0.9rem !important;
}
.stTextInput > div > div > input:focus {
  border-color: var(--accent) !important;
  box-shadow: 0 0 0 2px rgba(0,229,255,0.1) !important;
}
div[data-testid="stChatInput"] textarea {
  background: var(--bg2) !important;
  border: 1px solid var(--border) !important;
  border-radius: 12px !important;
  color: var(--text) !important;
  font-family: var(--mono) !important;
}
div[data-testid="stChatInput"] textarea:focus {
  border-color: var(--accent) !important;
}
.stSelectbox > div > div {
  background: var(--bg2) !important;
  border-color: var(--border) !important;
  color: var(--text) !important;
}
.stInfo { background: rgba(0,229,255,0.06) !important; border-color: rgba(0,229,255,0.2) !important; color: var(--accent) !important; }
.stSuccess { background: rgba(0,255,163,0.06) !important; border-color: rgba(0,255,163,0.2) !important; }
.stWarning { background: rgba(255,165,0,0.06) !important; border-color: rgba(255,165,0,0.2) !important; }
.stError { background: rgba(255,68,102,0.06) !important; border-color: rgba(255,68,102,0.2) !important; }

/* Metric cards */
[data-testid="metric-container"] {
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 12px !important;
  padding: 12px !important;
}
[data-testid="stMetricValue"] { color: var(--accent) !important; font-family: var(--mono) !important; }
[data-testid="stMetricLabel"] { color: var(--muted) !important; font-size: 0.75rem !important; }

/* Divider */
hr { border-color: var(--border) !important; }

/* Sidebar buttons */
[data-testid="stSidebar"] .stButton > button {
  width: 100% !important; text-align: left !important;
}
</style>
""", unsafe_allow_html=True)


# ── SESSION STATE ────────────────────────────────────────────────────────────
for key, default in {
    "chat_history": [],
    "mode": "text",
    "sign_state": None,
    "sign_running": False,
    "sign_cap": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


# ── HELPERS ──────────────────────────────────────────────────────────────────
def speak(text):
    engine = pyttsx3.init()
    engine.say(text)
    engine.runAndWait()

def listen():
    r = sr.Recognizer()
    with sr.Microphone() as source:
        audio = r.listen(source, timeout=6, phrase_time_limit=10)
    try:
        return r.recognize_google(audio)
    except:
        return ""

def ask_llm(messages):
    response = ollama.chat(model=MODEL_NAME, messages=messages)
    return response["message"]["content"]

def _load_memory():
    if os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE, "r") as f:
            return json.load(f)
    return {"history": [], "summary": ""}

def _save_memory(memory):
    with open(MEMORY_FILE, "w") as f:
        json.dump(memory, f, indent=2)

def _add_to_memory(role, content):
    memory = _load_memory()
    memory["history"].append({"role": role, "content": content})
    if len(memory["history"]) > MAX_TURNS * 2:
        memory["history"] = memory["history"][-MAX_TURNS * 2:]
    _save_memory(memory)

def build_messages(user_input):
    memory = _load_memory()
    messages = []
    if memory.get("summary"):
        messages.append({"role": "system", "content": f"Conversation summary: {memory['summary']}"})
    messages.extend(memory["history"][-6:])
    messages.append({"role": "user", "content": user_input})
    return messages

def process_input(user_input):
    intent = detect_intent(user_input)
    if intent == "create_file":
        filename = extract_filename(user_input)
        return create_file(filename)
    elif intent == "delete_file":
        filename = extract_filename(user_input)
        return delete_file(filename)
    elif intent == "open_file":
        filename = extract_filename(user_input)
        return open_file(filename)
    elif intent == "file_summary":
        filename = extract_filename(user_input)
        stored = get_file_summary(filename)
        if stored:
            return stored
        filepath = get_file_path(filename)
        if not filepath:
            return "File not found."
        text = extract_text(filepath)
        prompt = f"Summarise this document:\n{text[:5000]}"
        reply = ask_llm([{"role": "user", "content": prompt}])
        store_file_summary(filename, reply)
        return reply
    else:
        stored_reply = get_from_memory(user_input)
        if stored_reply:
            return stored_reply
        messages = build_messages(user_input)
        reply = ask_llm(messages)
        _add_to_memory("user", user_input)
        _add_to_memory("assistant", reply)
        return reply


# ── HEADER ───────────────────────────────────────────────────────────────────
st.markdown("""
<div class="nexus-header">
  <div>
    <div class="nexus-logo">LOCAL ASSISTANT</div>
    <div class="nexus-sub">Local AI · v2.0 · Offline Ready</div>
  </div>
  <div style="margin-left:auto; display:flex; align-items:center; gap:8px;">
    <div class="status-dot"></div>
    
  </div>
</div>
""", unsafe_allow_html=True)#<span style="font-family:var(--mono); font-size:0.75rem; color:#5a6080;">OFFLINE</span>


# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("<div style='font-family:var(--mono); font-size:0.65rem; letter-spacing:2px; color:#5a6080; margin-bottom:12px;'>WORKSPACE</div>", unsafe_allow_html=True)

    files = [f for f in os.listdir(FILES_FOLDER) if os.path.isfile(f) and not f.startswith(".")]
    if files:
        for f in files[:12]:
            ext = f.rsplit(".", 1)[-1].upper() if "." in f else "FILE"
            st.markdown(f"""
            <div style='display:flex;align-items:center;gap:8px;padding:6px 8px;border-radius:6px;
                        border:1px solid var(--border);background:var(--surface);margin-bottom:4px;'>
              <span style='font-family:var(--mono);font-size:0.65rem;color:var(--accent2);
                           background:rgba(124,58,237,0.15);padding:2px 5px;border-radius:4px;'>{ext}</span>
              <span style='font-size:0.78rem;color:var(--muted);overflow:hidden;text-overflow:ellipsis;white-space:nowrap;'>{f}</span>
            </div>""", unsafe_allow_html=True)
    else:
        st.markdown("<p style='color:var(--muted);font-size:0.78rem;'>No files found</p>", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("<div style='font-family:var(--mono); font-size:0.65rem; letter-spacing:2px; color:#5a6080; margin-bottom:10px;'>MEMORY</div>", unsafe_allow_html=True)

    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("🗑 Clear", use_container_width=True):
            _save_memory({"history": [], "summary": ""})
            st.session_state.chat_history = []
            st.rerun()
    with col_b:
        if st.button("📝 Summarize", use_container_width=True):
            memory = _load_memory()
            if memory["history"]:
                prompt = f"Summarise this conversation briefly under 120 words:\n{memory['history']}"
                summary = ask_llm([{"role": "user", "content": prompt}])
                memory["summary"] = summary
                _save_memory(memory)
                st.success("Saved!")
                st.caption(summary)

    st.markdown("---")
    st.markdown("<div style='font-family:var(--mono); font-size:0.65rem; letter-spacing:2px; color:#5a6080; margin-bottom:10px;'>STATS</div>", unsafe_allow_html=True)
    memory = _load_memory()
    turns = len(memory.get("history", [])) // 2
    st.metric("Turns", turns)
    has_summary = "✓" if memory.get("summary") else "—"
    st.metric("Summary", has_summary)
    st.metric("Model", MODEL_NAME.split(":")[0])


# ── MAIN LAYOUT ───────────────────────────────────────────────────────────────
left_col, right_col = st.columns([2, 1], gap="large")

with left_col:
    # Mode selector
    m1, m2, m3 = st.columns(3)
    modes = {"text": ("💬", "Text"), "voice": ("🎤", "Voice"), "sign": ("✋", "Sign")}
    for col, (mode_key, (icon, label)) in zip([m1, m2, m3], modes.items()):
        with col:
            active = st.session_state.mode == mode_key
            if st.button(
                f"{icon}  {label}",
                use_container_width=True,
                type="primary" if active else "secondary",
                key=f"mode_{mode_key}"
            ):
                st.session_state.mode = mode_key
                if mode_key != "sign":
                    st.session_state.sign_running = False
                st.rerun()

    st.markdown("")

    # ── CHAT DISPLAY ──
    chat_html = '<div class="chat-wrap">'
    if not st.session_state.chat_history:
        chat_html += """
        <div style='height:100%;display:flex;flex-direction:column;align-items:center;
                    justify-content:center;padding:40px 0;'>
          <div style='font-size:2.5rem;margin-bottom:12px;opacity:.3;'>✦</div>
          <div style='color:var(--muted);font-size:0.85rem;font-family:var(--mono);'>
            Start a conversation
          </div>
        </div>"""
    else:
        for role, message in st.session_state.chat_history:
            avatar = "U" if role == "user" else "AI"
            chat_html += f"""
            <div class="msg {role}">
              <div class="msg-avatar">{avatar}</div>
              <div class="msg-bubble">{message}</div>
            </div>"""
    chat_html += "</div>"
    st.markdown(chat_html, unsafe_allow_html=True)

    # ── INPUT AREA ──
    mode = st.session_state.mode

    if mode == "text":
        user_input = st.chat_input("Ask anything...")
        if user_input:
            st.session_state.chat_history.append(("user", user_input))
            with st.spinner(""):
                reply = process_input(user_input)
            st.session_state.chat_history.append(("assistant", reply))
            speak(reply)
            st.rerun()

    elif mode == "voice":
        st.markdown("")
        v1, v2 = st.columns([1, 3])
        with v1:
            if st.button("🎙 Speak", use_container_width=True):
                with st.spinner("Listening..."):
                    user_input = listen()
                if user_input:
                    st.session_state.chat_history.append(("user", user_input))
                    with st.spinner(""):
                        reply = process_input(user_input)
                    st.session_state.chat_history.append(("assistant", reply))
                    speak(reply)
                    st.rerun()
                else:
                    st.warning("Didn't catch that — try again")

    elif mode == "sign":
        # Sign input shown in right panel, submit button here
        if st.session_state.sign_state and st.session_state.sign_state.str.strip():
            captured = st.session_state.sign_state.str.strip()
            st.markdown(f"""
            <div style='background:rgba(0,229,255,0.05);border:1px solid rgba(0,229,255,0.2);
                        border-radius:10px;padding:12px 16px;margin-bottom:12px;
                        font-family:var(--mono);font-size:0.9rem;'>
              <span style='color:var(--muted);font-size:0.7rem;'>Captured → </span>
              <span style='color:var(--accent);'>{captured}</span>
            </div>""", unsafe_allow_html=True)

            if st.button("✦ Send to AI", use_container_width=True):
                st.session_state.chat_history.append(("user", f"[Sign] {captured}"))
                with st.spinner(""):
                    reply = process_input(captured)
                st.session_state.chat_history.append(("assistant", reply))
                speak(reply)
                st.session_state.sign_state.str = " "
                st.rerun()


with right_col:
    if st.session_state.mode == "sign":
        st.markdown("""
        <div style='font-family:var(--mono);font-size:0.65rem;letter-spacing:2px;
                    color:#5a6080;margin-bottom:12px;'>SIGN RECOGNITION</div>
        """, unsafe_allow_html=True)

        ctrl1, ctrl2 = st.columns(2)
        with ctrl1:
            if st.button("▶ Start Camera", use_container_width=True):
                st.session_state.sign_running = True
                st.session_state.sign_state = SignState()
                if st.session_state.sign_cap is None:
                    st.session_state.sign_cap = cv2.VideoCapture(0)
        with ctrl2:
            if st.button("⏹ Stop", use_container_width=True):
                st.session_state.sign_running = False
                if st.session_state.sign_cap:
                    st.session_state.sign_cap.release()
                    st.session_state.sign_cap = None

        cam_placeholder    = st.empty()
        skeleton_placeholder = st.empty()
        symbol_placeholder   = st.empty()
        sentence_placeholder = st.empty()
        suggest_placeholder  = st.empty()

        if st.session_state.sign_running and st.session_state.sign_cap:
            cap   = st.session_state.sign_cap
            state = st.session_state.sign_state

            # ── tight loop — never calls st.rerun() ──────────────────────
            import time
            while st.session_state.sign_running:
                ok, frame = cap.read()
                if not ok:
                    break

                rgb_frame, skeleton = process_frame(frame, state)

                # camera feed
                cam_placeholder.image(
                    rgb_frame, channels="RGB", use_column_width=True
                )

                # skeleton
                if skeleton is not None:
                    skeleton_placeholder.image(
                        skeleton, channels="RGB",
                        use_column_width=True, caption="Hand skeleton"
                    )
                else:
                    skeleton_placeholder.markdown("""
                    <div style='background:var(--bg2);border:1px dashed var(--border);
                                border-radius:10px;height:80px;display:flex;
                                align-items:center;justify-content:center;
                                color:var(--muted);font-size:0.78rem;font-family:var(--mono);'>
                      No hand detected
                    </div>""", unsafe_allow_html=True)

                # current symbol
                sym = str(state.current_symbol) if state.current_symbol else "—"
                symbol_placeholder.markdown(f"""
                <div class="glass-card" style="text-align:center;padding:12px;">
                  <div style='color:var(--muted);font-family:var(--mono);
                               font-size:0.6rem;letter-spacing:2px;'>CURRENT SIGN</div>
                  <div class="sign-symbol">{sym}</div>
                </div>""", unsafe_allow_html=True)

                # sentence — only re-render when it changes
                sentence_placeholder.markdown(f"""
                <div style='margin-top:8px;'>
                  <div style='color:var(--muted);font-family:var(--mono);
                               font-size:0.6rem;letter-spacing:2px;margin-bottom:4px;'>SENTENCE</div>
                  <div class="sign-sentence">{state.str if state.str.strip() else '&nbsp;'}</div>
                </div>""", unsafe_allow_html=True)

                # suggestions
                suggestions = [s for s in state.get_suggestions() if s.strip()]
                if suggestions:
                    pills = "".join(
                        f"<span class='suggestion-pill'>{s}</span>"
                        for s in suggestions
                    )
                    suggest_placeholder.markdown(f"""
                    <div style='margin-top:8px;'>
                      <div style='color:var(--muted);font-family:var(--mono);
                                   font-size:0.6rem;letter-spacing:2px;margin-bottom:6px;'>
                        SUGGESTIONS
                      </div>
                      {pills}
                    </div>""", unsafe_allow_html=True)

                time.sleep(0.03)   # ~30 fps cap, prevents CPU spinning

        else:
            cam_placeholder.markdown("""
            <div style='background:var(--bg2);border:1px dashed var(--border);
                        border-radius:14px;height:220px;display:flex;flex-direction:column;
                        align-items:center;justify-content:center;gap:8px;'>
              <div style='font-size:2rem;opacity:.3;'>📷</div>
              <div style='color:var(--muted);font-family:var(--mono);font-size:0.78rem;'>
                Press ▶ Start Camera
              </div>
            </div>""", unsafe_allow_html=True)

    else:
        # ── INFO PANEL ──
        st.markdown("""
        <div class='glass-card'>
          <div style='font-family:var(--mono);font-size:0.65rem;letter-spacing:2px;color:#5a6080;margin-bottom:16px;'>CAPABILITIES</div>
        """, unsafe_allow_html=True)

        caps = [
            ("💬", "Natural Language", "Chat with your local LLM"),
            ("🎤", "Voice Input", "Speak your queries aloud"),
            ("✋", "Sign Language", "ASL recognition via webcam"),
            ("📄", "File Analysis", "Summarize & query documents"),
            ("🧠", "Memory", "Persistent conversation context"),
        ]
        for icon, title, desc in caps:
            st.markdown(f"""
            <div style='display:flex;gap:12px;align-items:flex-start;padding:10px 0;
                        border-bottom:1px solid var(--border);'>
              <span style='font-size:1.2rem;margin-top:2px;'>{icon}</span>
              <div>
                <div style='font-size:0.85rem;font-weight:600;color:var(--text);'>{title}</div>
                <div style='font-size:0.75rem;color:var(--muted);margin-top:2px;'>{desc}</div>
              </div>
            </div>""", unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Quick tips
        st.markdown("""
        <div class='glass-card'>
          <div style='font-family:var(--mono);font-size:0.65rem;letter-spacing:2px;color:#5a6080;margin-bottom:12px;'>SIGN GESTURES</div>
          <div style='font-size:0.78rem;color:var(--muted);line-height:1.8;font-family:var(--mono);'>
            <span style='color:var(--accent);'>NEXT</span> → Confirm letter (flat B palm)<br>
            <span style='color:var(--accent);'>SPACE</span> → Two-finger V sideways<br>
            <span style='color:var(--accent);'>BACKSPACE</span> → Thumb-up gesture<br>
          </div>
        </div>""", unsafe_allow_html=True)