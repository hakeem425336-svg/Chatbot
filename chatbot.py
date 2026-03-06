import streamlit as st
import os
import json
import time
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables.history import RunnableWithMessageHistory

# ── load env ──────────────────────────────────────────────────────────────────
load_dotenv()
ENV_GROQ_API_KEY = os.getenv("API_KEY", "").strip()

# ── page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Groq AI Chat",
    page_icon="⚡",
    layout="centered",
    initial_sidebar_state="expanded",
)

# ── DARK MODERN CSS ───────────────────────────────────────────────────────────
st.markdown("""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap" rel="stylesheet">

<style>
/* ═══════════════════════════════════════════
   CORE VARIABLES & RESET
═══════════════════════════════════════════ */
:root {
    --bg-base:       #0a0a0f;
    --bg-surface:    #111118;
    --bg-elevated:   #1a1a26;
    --bg-hover:      #22223a;
    --accent:        #7c6af7;
    --accent-bright: #9d8fff;
    --accent-glow:   rgba(124,106,247,0.25);
    --accent-dim:    rgba(124,106,247,0.12);
    --cyan:          #00d4e8;
    --cyan-glow:     rgba(0,212,232,0.2);
    --border:        rgba(124,106,247,0.18);
    --border-subtle: rgba(255,255,255,0.06);
    --text-primary:  #e8e6ff;
    --text-secondary:#9896b8;
    --text-muted:    #5c5a7a;
    --user-bubble:   #1d1b38;
    --ai-bubble:     #131320;
    --radius:        14px;
    --radius-sm:     8px;
    --font-mono:     'Space Mono', monospace;
    --font-sans:     'DM Sans', sans-serif;
}

/* ── Global ── */
html, body, [class*="css"] {
    font-family: var(--font-sans) !important;
    background-color: var(--bg-base) !important;
    color: var(--text-primary) !important;
}

/* Remove default Streamlit padding */
.block-container {
    padding: 2rem 2rem 5rem !important;
    max-width: 860px !important;
}

/* ═══════════════════════════════════════════
   HEADER / HERO
═══════════════════════════════════════════ */
.chat-hero {
    text-align: center;
    padding: 2.2rem 0 1.6rem;
    margin-bottom: 0.5rem;
    position: relative;
}

.chat-hero::before {
    content: '';
    position: absolute;
    top: 0; left: 50%;
    transform: translateX(-50%);
    width: 340px; height: 120px;
    background: radial-gradient(ellipse, var(--accent-glow) 0%, transparent 70%);
    pointer-events: none;
    z-index: 0;
}

.chat-hero h1 {
    font-family: var(--font-mono) !important;
    font-size: 2rem !important;
    font-weight: 700 !important;
    letter-spacing: -0.02em;
    background: linear-gradient(135deg, #fff 20%, var(--accent-bright) 60%, var(--cyan) 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0 0 0.4rem !important;
    position: relative; z-index: 1;
}

.chat-hero p {
    color: var(--text-secondary) !important;
    font-size: 0.82rem !important;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    font-weight: 500;
    margin: 0 !important;
    position: relative; z-index: 1;
}

.status-dot {
    display: inline-block;
    width: 7px; height: 7px;
    background: var(--cyan);
    border-radius: 50%;
    margin-right: 6px;
    animation: pulse 2s infinite;
    vertical-align: middle;
}

@keyframes pulse {
    0%, 100% { opacity: 1; box-shadow: 0 0 0 0 var(--cyan-glow); }
    50%       { opacity: 0.7; box-shadow: 0 0 0 5px transparent; }
}

/* ═══════════════════════════════════════════
   SIDEBAR
═══════════════════════════════════════════ */
[data-testid="stSidebar"] {
    background: var(--bg-surface) !important;
    border-right: 1px solid var(--border) !important;
}

[data-testid="stSidebar"] > div:first-child {
    padding: 1.4rem 1.2rem !important;
}

/* Sidebar heading */
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    font-family: var(--font-mono) !important;
    font-size: 0.78rem !important;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: var(--accent-bright) !important;
    margin-bottom: 0.8rem !important;
    padding-bottom: 0.5rem;
    border-bottom: 1px solid var(--border);
}

/* Selectbox */
[data-testid="stSelectbox"] > div > div {
    background: var(--bg-elevated) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--text-primary) !important;
    font-size: 0.84rem !important;
}

[data-testid="stSelectbox"] > div > div:hover {
    border-color: var(--accent) !important;
}

/* Text input */
[data-testid="stTextInput"] input,
[data-baseweb="input"] input {
    background: var(--bg-elevated) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--text-primary) !important;
    font-family: var(--font-mono) !important;
    font-size: 0.82rem !important;
    letter-spacing: 0.04em;
}

[data-testid="stTextInput"] input:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px var(--accent-dim) !important;
}

/* Slider */
[data-testid="stSlider"] {
    padding: 0.2rem 0;
}

[data-testid="stSlider"] [role="slider"] {
    background: var(--accent) !important;
    border: 2px solid var(--accent-bright) !important;
    box-shadow: 0 0 10px var(--accent-glow) !important;
}

[data-testid="stSlider"] [data-testid="stSliderTrack"] > div:first-child {
    background: var(--bg-hover) !important;
}

[data-testid="stSlider"] [data-testid="stSliderTrack"] > div:nth-child(2) {
    background: linear-gradient(90deg, var(--accent), var(--cyan)) !important;
}

/* Slider label */
[data-testid="stSlider"] label {
    font-size: 0.78rem !important;
    color: var(--text-secondary) !important;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}

/* Text area */
[data-testid="stTextArea"] textarea {
    background: var(--bg-elevated) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--text-primary) !important;
    font-size: 0.82rem !important;
    line-height: 1.6 !important;
    resize: vertical !important;
}

[data-testid="stTextArea"] textarea:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px var(--accent-dim) !important;
}

/* ═══════════════════════════════════════════
   BUTTONS
═══════════════════════════════════════════ */
[data-testid="stButton"] > button {
    background: var(--bg-elevated) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-sm) !important;
    font-family: var(--font-sans) !important;
    font-size: 0.78rem !important;
    font-weight: 500;
    padding: 0.4rem 0.8rem !important;
    transition: all 0.2s ease !important;
    letter-spacing: 0.02em;
}

[data-testid="stButton"] > button:hover {
    background: var(--accent-dim) !important;
    border-color: var(--accent) !important;
    color: var(--accent-bright) !important;
    box-shadow: 0 0 12px var(--accent-glow) !important;
    transform: translateY(-1px);
}

/* Clear Chat button - danger style */
[data-testid="stButton"] > button[kind="secondary"] {
    border-color: rgba(255,80,80,0.3) !important;
    color: #ff8080 !important;
}

[data-testid="stButton"] > button[kind="secondary"]:hover {
    background: rgba(255,80,80,0.1) !important;
    border-color: #ff6060 !important;
    color: #ff6060 !important;
    box-shadow: 0 0 12px rgba(255,80,80,0.2) !important;
}

/* Download buttons */
[data-testid="stDownloadButton"] > button {
    background: linear-gradient(135deg, var(--accent-dim), var(--bg-elevated)) !important;
    color: var(--accent-bright) !important;
    border: 1px solid var(--accent) !important;
    border-radius: var(--radius-sm) !important;
    font-family: var(--font-sans) !important;
    font-size: 0.82rem !important;
    font-weight: 500;
    padding: 0.5rem 1.2rem !important;
    width: 100% !important;
    transition: all 0.2s ease !important;
    letter-spacing: 0.04em;
}

[data-testid="stDownloadButton"] > button:hover {
    background: linear-gradient(135deg, rgba(124,106,247,0.2), var(--bg-hover)) !important;
    box-shadow: 0 0 18px var(--accent-glow) !important;
    transform: translateY(-1px);
}

/* Checkbox */
[data-testid="stCheckbox"] {
    font-size: 0.82rem !important;
    color: var(--text-secondary) !important;
}

[data-testid="stCheckbox"] [role="checkbox"] {
    background: var(--bg-elevated) !important;
    border-color: var(--border) !important;
}

[data-testid="stCheckbox"] [data-checked="true"] {
    background: var(--accent) !important;
    border-color: var(--accent) !important;
}

/* ═══════════════════════════════════════════
   CHAT MESSAGES
═══════════════════════════════════════════ */
[data-testid="stChatMessage"] {
    background: transparent !important;
    border: none !important;
    padding: 0.3rem 0 !important;
    animation: fadeSlide 0.3s ease forwards;
}

@keyframes fadeSlide {
    from { opacity: 0; transform: translateY(8px); }
    to   { opacity: 1; transform: translateY(0); }
}

/* User message */
[data-testid="stChatMessage"][data-testid*="user"],
.stChatMessage:has([data-testid="chatAvatarIcon-user"]) {
    display: flex;
    justify-content: flex-end;
}

[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p {
    font-size: 0.9rem !important;
    line-height: 1.7 !important;
    color: var(--text-primary) !important;
}

/* Avatar icons */
[data-testid="chatAvatarIcon-user"] {
    background: linear-gradient(135deg, var(--accent), #5b4fd4) !important;
    border: 1px solid var(--accent) !important;
    box-shadow: 0 0 10px var(--accent-glow) !important;
}

[data-testid="chatAvatarIcon-assistant"] {
    background: linear-gradient(135deg, #1a1a2e, #2d2b5a) !important;
    border: 1px solid var(--border) !important;
}

/* Message container styling */
.stChatMessage {
    background: var(--bg-surface) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: var(--radius) !important;
    padding: 0.9rem 1.1rem !important;
    margin: 0.35rem 0 !important;
    transition: border-color 0.2s;
}

.stChatMessage:hover {
    border-color: var(--border) !important;
}

/* Code blocks inside chat */
.stChatMessage code {
    background: var(--bg-base) !important;
    color: var(--cyan) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 4px;
    padding: 0.15em 0.4em;
    font-family: var(--font-mono) !important;
    font-size: 0.8em;
}

.stChatMessage pre {
    background: var(--bg-base) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-sm) !important;
    padding: 1rem !important;
}

.stChatMessage pre code {
    border: none !important;
    padding: 0 !important;
    background: transparent !important;
    font-size: 0.82rem !important;
}

/* ═══════════════════════════════════════════
   CHAT INPUT
═══════════════════════════════════════════ */
[data-testid="stChatInput"] {
    background: var(--bg-surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    box-shadow: 0 0 30px rgba(124,106,247,0.08) !important;
    transition: border-color 0.2s, box-shadow 0.2s !important;
}

[data-testid="stChatInput"]:focus-within {
    border-color: var(--accent) !important;
    box-shadow: 0 0 30px var(--accent-glow) !important;
}

[data-testid="stChatInput"] textarea {
    background: transparent !important;
    color: var(--text-primary) !important;
    font-family: var(--font-sans) !important;
    font-size: 0.9rem !important;
    caret-color: var(--accent-bright) !important;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: var(--text-muted) !important;
    font-style: italic;
}

[data-testid="stChatInput"] button {
    color: var(--accent) !important;
}

[data-testid="stChatInput"] button:hover {
    color: var(--accent-bright) !important;
}

/* ═══════════════════════════════════════════
   ERROR / INFO / SUCCESS ALERTS
═══════════════════════════════════════════ */
[data-testid="stAlert"] {
    background: rgba(255,80,80,0.08) !important;
    border: 1px solid rgba(255,80,80,0.3) !important;
    border-radius: var(--radius-sm) !important;
    color: #ff9a9a !important;
    font-size: 0.84rem !important;
}

/* ═══════════════════════════════════════════
   DIVIDER
═══════════════════════════════════════════ */
hr {
    border: none !important;
    border-top: 1px solid var(--border-subtle) !important;
    margin: 1.5rem 0 !important;
}

/* ═══════════════════════════════════════════
   SUBHEADER / LABELS
═══════════════════════════════════════════ */
h3 {
    font-family: var(--font-mono) !important;
    font-size: 0.78rem !important;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--text-secondary) !important;
    margin-bottom: 0.8rem !important;
}

label, .stLabel {
    font-size: 0.78rem !important;
    color: var(--text-secondary) !important;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}

/* ═══════════════════════════════════════════
   EXPORT SECTION
═══════════════════════════════════════════ */
.export-section {
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: var(--radius);
    padding: 1.2rem 1.4rem;
    margin-top: 1rem;
}

.export-title {
    font-family: var(--font-mono);
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: var(--text-secondary);
    margin-bottom: 0.9rem;
}

/* ═══════════════════════════════════════════
   SCROLLBAR
═══════════════════════════════════════════ */
::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: var(--bg-base); }
::-webkit-scrollbar-thumb { background: var(--bg-hover); border-radius: 10px; }
::-webkit-scrollbar-thumb:hover { background: var(--accent); }

/* ═══════════════════════════════════════════
   HIDE STREAMLIT CHROME
═══════════════════════════════════════════ */
#MainMenu, footer, header { visibility: hidden; }
[data-testid="stDecoration"] { display: none; }
</style>
""", unsafe_allow_html=True)

# ── HERO HEADER ────────────────────────────────────────────────────────────────
st.markdown("""
<div class="chat-hero">
    <h1>⚡ Groq AI Chat</h1>
    <p><span class="status-dot"></span>Powered by Langchain · Groq Cloud · Streamlit</p>
</div>
""", unsafe_allow_html=True)

# ── SIDEBAR ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Controls")

    api_key_input = st.text_input("GROQ API KEY", type="password", placeholder="gsk_...")
    GROQ_API_KEY = api_key_input.strip() if api_key_input.strip() else ENV_GROQ_API_KEY

    model_name = st.selectbox(
        "Model",
        [
            "openai/gpt-oss-120b",
            "llama-3.3-70b-versatile",
            "qwen/qwen3-32b",
            "meta-llama/llama-4-scout-17b-16e-instruct",
            "openai/gpt-oss-safeguard-20b",
        ],
        index=0,
    )

    tone_preset = st.selectbox("Tone Preset", ["Friendly", "Strict", "Teacher"])

    temperature = st.slider("Temperature (Creativity)", 0.0, 1.0, 0.4, 0.1)
    max_tokens = st.slider("Max Tokens (Reply Length)", 64, 1024, 256, 64)

    # ── Prompt Templates ──
    st.markdown("### 🗂 Prompt Templates")

    def set_teacher_prompt():
        st.session_state.system_prompt_box = (
            "You are an experienced teacher. Explain concepts step by step with clear examples."
        )

    def set_coding_prompt():
        st.session_state.system_prompt_box = (
            "You are an expert programming assistant. Provide clean code examples and clear explanations."
        )

    def set_data_prompt():
        st.session_state.system_prompt_box = (
            "You are a professional data analyst. Provide structured insights and data-driven explanations."
        )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.button("🧑‍🏫 Teacher", on_click=set_teacher_prompt, use_container_width=True)
    with col2:
        st.button("💻 Code", on_click=set_coding_prompt, use_container_width=True)
    with col3:
        st.button("📊 Data", on_click=set_data_prompt, use_container_width=True)

    default_prompt = "You are a helpful AI assistant. Be clear, correct, and concise."

    if "system_prompt_box" not in st.session_state:
        st.session_state.system_prompt_box = default_prompt

    def reset_prompt():
        st.session_state.system_prompt_box = default_prompt

    system_prompt = st.text_area(
        "System Prompt",
        height=130,
        key="system_prompt_box",
        placeholder="Define the bot's role and rules…",
    )

    col_r, col_c = st.columns(2)
    with col_r:
        st.button("↺ Reset", on_click=reset_prompt, use_container_width=True)
    with col_c:
        st.button("🗑 Clear Chat", on_click=lambda: (
            st.session_state.pop("history_store", None),
            st.session_state.pop("download_cache", None),
        ), use_container_width=True)

    typing_effect = st.checkbox("Enable typing effect", value=True)

# ── Tone map ───────────────────────────────────────────────────────────────────
tone_map = {
    "Friendly": "Respond in a warm, friendly, and supportive tone.",
    "Strict":   "Respond in a strict, professional, and direct tone.",
    "Teacher":  "Explain concepts clearly like a teacher with structured explanations.",
}
tone_instruction = tone_map[tone_preset]

# ── API key guard ──────────────────────────────────────────────────────────────
if not GROQ_API_KEY:
    st.error("⚠️  Groq API Key is missing — add it in the sidebar to start chatting.")
    st.stop()

# ── Chat history store ─────────────────────────────────────────────────────────
if "history_store" not in st.session_state:
    st.session_state.history_store = {}

SESSION_ID = "default_session"


def get_history(session_id: str) -> InMemoryChatMessageHistory:
    if session_id not in st.session_state.history_store:
        st.session_state.history_store[session_id] = InMemoryChatMessageHistory()
    return st.session_state.history_store[session_id]


# ── Build LLM + chain ─────────────────────────────────────────────────────────
llm = ChatGroq(
    groq_api_key=GROQ_API_KEY,
    model=model_name,
    temperature=temperature,
    max_tokens=max_tokens,
)

prompt_template = ChatPromptTemplate.from_messages([
    ("system", "{system_prompt} {tone_instruction}"),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}"),
])

chain = prompt_template | llm | StrOutputParser()

chat_with_history = RunnableWithMessageHistory(
    chain,
    get_history,
    input_messages_key="input",
    history_messages_key="history",
)

# ── Render existing messages ───────────────────────────────────────────────────
history_obj = get_history(SESSION_ID)

for msg in history_obj.messages:
    role = getattr(msg, "type", "")
    if role == "human":
        st.chat_message("user").write(msg.content)
    else:
        st.chat_message("assistant").write(msg.content)

# ── User input & response ──────────────────────────────────────────────────────
user_input = st.chat_input("Ask me anything…")

if user_input:
    st.chat_message("user").write(user_input)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        try:
            response_text = chat_with_history.invoke(
                {
                    "input": user_input,
                    "system_prompt": system_prompt,
                    "tone_instruction": tone_instruction,
                },
                config={"configurable": {"session_id": SESSION_ID}},
            )
        except Exception as e:
            st.error(f"Model Error: {e}")
            response_text = ""

        if typing_effect and response_text:
            typed = ""
            for ch in response_text:
                typed += ch
                placeholder.markdown(typed)
                time.sleep(0.005)
        else:
            placeholder.write(response_text)

# ── Export section ─────────────────────────────────────────────────────────────
st.divider()
st.markdown('<div class="export-section"><p class="export-title">💾 Export Chat History</p>', unsafe_allow_html=True)

export_data = []
txt_chat = ""

for m in get_history(SESSION_ID).messages:
    role = getattr(m, "type", "")
    label = "user" if role == "human" else "assistant"
    export_data.append({"role": label, "text": m.content})
    txt_chat += f"{'User' if role == 'human' else 'Assistant'}: {m.content}\n\n"

col_j, col_t = st.columns(2)

with col_j:
    st.download_button(
        label="⬇ Download as JSON",
        data=json.dumps(export_data, ensure_ascii=False, indent=2),
        file_name="chat_history.json",
        mime="application/json",
        use_container_width=True,
    )

with col_t:
    st.download_button(
        label="⬇ Export as TXT",
        data=txt_chat,
        file_name="chat_history.txt",
        mime="text/plain",
        use_container_width=True,
    )

st.markdown("</div>", unsafe_allow_html=True)