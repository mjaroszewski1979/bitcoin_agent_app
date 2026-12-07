# app.py
import streamlit as st
from agent import create_agent_chat

st.set_page_config(page_title="Bitcoin AI Agent", page_icon="🪙", layout="centered")

st.title("🪙 Bitcoin AI Assistant")
st.caption("Agent wielonarzędziowy (CoinGecko API + Supabase pgvector RAG + Tavily Search)")

# Inicjalizacja historii wiadomości w UI
if "messages" not in st.session_state:
    st.session_state.messages = []

# Wyświetlenie dotychczasowej historii rozmowy
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Obsługa nowego pytania użytkownika
if prompt := st.chat_input("Zadaj pytanie o Bitcoin (cena, whitepaper, newsy)..."):
    # 1. Zapisz i wyświetl pytanie użytkownika w UI
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 2. Wywołaj agenta (automatycznie obsłuży Gemini lub Fallback Groq)
    with st.chat_message("assistant"):
        with st.spinner("Agent analizuje zapytanie i dobiera narzędzie..."):
            response_text = create_agent_chat(prompt)
            st.markdown(response_text)

    # 3. Zapisz odpowiedź asystenta w historii UI
    st.session_state.messages.append({"role": "assistant", "content": response_text})