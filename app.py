# app.py
import streamlit as st
from agent import AgentSession

st.set_page_config(page_title="Bitcoin AI Agent", page_icon="🪙", layout="centered")

st.title("🪙 Bitcoin AI Assistant")
st.caption("Multi-tool AI Agent (CoinGecko API + Supabase pgvector RAG + Tavily Search)")

FALLBACK_NOTICE = "⚠️ Silnik zapasowy: Gemini był chwilowo niedostępny, odpowiedź wygenerował Llama 3.3 (Groq)."


def render_meta(msg: dict) -> None:
    """Render execution metadata (model identifier, tools used, fallback notice) under assistant response."""
    tools = ", ".join(msg.get("tools", [])) or "bez narzędzi"
    st.caption(f"🤖 {msg.get('model', '')} · 🛠️ {tools}")
    if msg.get("engine") == "groq":
        st.caption(FALLBACK_NOTICE)


# Sidebar controls: allow manual conversation reset
with st.sidebar:
    st.header("Chat Controls")
    if st.button("🗑️ Reset Conversation", use_container_width=True):
        st.session_state.clear()
        st.rerun()

# Initialize unique agent session and UI message history per browser session
if "agent_session" not in st.session_state:
    st.session_state.agent_session = AgentSession()

if "messages" not in st.session_state:
    st.session_state.messages = []

# Render previous conversation history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            render_meta(msg)

# Handle incoming user query
if prompt := st.chat_input("Ask a question about Bitcoin (price, whitepaper, latest news)..."):
    # 1. Store and display user message in UI
    user_msg = {"role": "user", "content": prompt}
    st.session_state.messages.append(user_msg)
    with st.chat_message("user"):
        st.markdown(prompt)

    # 2. Invoke stateful agent session and render response with execution metadata
    with st.chat_message("assistant"):
        with st.spinner("Agent analizuje zapytanie i dobiera narzędzie..."):
            result = st.session_state.agent_session.run(prompt)

        assistant_msg = {
            "role": "assistant",
            "content": result.text,
            "engine": result.engine,
            "model": result.model,
            "tools": [c["name"] for c in result.tool_calls],
        }

        st.markdown(result.text)
        render_meta(assistant_msg)

    # 3. Store structured assistant response in session history
    st.session_state.messages.append(assistant_msg)