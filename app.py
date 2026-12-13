import streamlit as st

from agent import AgentResult, AgentSession

FALLBACK_NOTICE = "⚠️ Fallback engine: Gemini was temporarily unavailable, so {model} (Groq) answered."


def render_meta(result: AgentResult) -> None:
    """Show the model, the tools used and the fallback notice under an answer."""
    tools = ", ".join(result.tool_names) or "no tools"
    st.caption(f"🤖 {result.model} · 🛠️ {tools}")
    if result.engine == "groq":
        st.caption(FALLBACK_NOTICE.format(model=result.model))


st.set_page_config(page_title="Bitcoin AI Agent", page_icon="🪙", layout="centered")
st.title("🪙 Bitcoin AI Assistant")
st.caption("Multi-tool AI Agent (CoinGecko API + Supabase pgvector RAG + Tavily Search)")

with st.sidebar:
    st.header("Chat Controls")
    if st.button("🗑️ Reset Conversation", width="stretch"):
        st.session_state.clear()
        st.rerun()

if "agent_session" not in st.session_state:
    st.session_state.agent_session = AgentSession()
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "result" in msg:
            render_meta(msg["result"])

if prompt := st.chat_input("Ask a question about Bitcoin (price, whitepaper, latest news)..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("The agent is analyzing your question and picking a tool..."):
            result = st.session_state.agent_session.run(prompt)
        st.markdown(result.text)
        render_meta(result)

    st.session_state.messages.append({"role": "assistant", "content": result.text, "result": result})