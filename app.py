# app.py
import streamlit as st
from agent import create_agent_chat

st.set_page_config(page_title="Bitcoin AI Agent", page_icon="🪙", layout="centered")

st.title("🪙 Bitcoin AI Assistant")
st.caption("Agent wielonarzędziowy (CoinGecko API + Supabase pgvector RAG + Tavily Search)")

# Inicjalizacja sesji czatu w pamięci podręcznej przeglądarki użytkownika
if "chat_session" not in st.session_state:
    st.session_state.chat_session = create_agent_chat()

if "messages" not in st.session_state:
    st.session_state.messages = []

# Wyświetlenie dotychczasowej historii rozmowy
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Obsługa nowego pytania użytkownika
if prompt := st.chat_input("Zadaj pytanie o Bitcoin (cena, whitepaper, newsy)..."):
    # 1. Zapisz i wyświetl pytanie użytkownika
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 2. Wywołaj agenta i wyświetl odpowiedź
    with st.chat_message("assistant"):
        with st.spinner("Agent analizuje zapytanie i dobiera narzędzie..."):
            try:
                response = st.session_state.chat_session.send_message(prompt)
                response_text = response.text
            except Exception as e:
                response_text = f"Przepraszam, wystąpił problem podczas przetwarzania zapytania: {e}"
            
            st.markdown(response_text)

    # 3. Zapisz odpowiedź asystenta w historii
    st.session_state.messages.append({"role": "assistant", "content": response_text})