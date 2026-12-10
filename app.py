# app.py
import streamlit as st
from agent import AgentSession

st.set_page_config(page_title="Bitcoin AI Agent", page_icon="🪙", layout="centered")

st.title("🪙 Bitcoin AI Assistant")
st.caption("Multi-tool AI Agent (CoinGecko API + Supabase pgvector RAG + Tavily Search)")

# Sidebar control: allow manual conversation reset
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

# Render previous chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Handle incoming user query
if prompt := st.chat_input("Ask a question about Bitcoin (price, whitepaper, latest news)..."):
    # 1. Store and display user message in UI
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 2. Invoke stateful agent session with automatic failover
    with st.chat_message("assistant"):
        with st.spinner("Analyzing query and routing to tools..."):
            response_text = st.session_state.agent_session.ask(prompt)
            st.markdown(response_text)

    # 3. Store assistant response in UI message history
    st.session_state.messages.append({"role": "assistant", "content": response_text})