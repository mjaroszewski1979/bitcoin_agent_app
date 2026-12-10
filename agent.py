# agent.py
import os
import json
import requests
from dotenv import load_dotenv
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

# Główne API: Gemini
from google import genai
from google.genai import types
from google.genai.errors import APIError

# API Fallback: Groq (Llama 3.3)
from groq import Groq

from supabase import create_client
from tavily import TavilyClient

load_dotenv()

# Konfiguracja kluczy
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

GEMINI_MODEL = "gemini-3.5-flash-lite"
GROQ_MODEL = "llama-3.3-70b-versatile"
FALLBACK_PREFIX = "[Fallback Engine: Llama-3.3 via Groq]\n\n"
MAX_TURNS = 10

gemini_client = genai.Client(api_key=GEMINI_API_KEY)
supabase = create_client(SUPABASE_URL, SUPABASE_KEY)
tavily_client = TavilyClient(api_key=TAVILY_API_KEY)
groq_client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None

SYSTEM_INSTRUCTION = (
    "Jesteś profesjonalnym, rygorystycznym analitykiem sieci Bitcoin. "
    "Zasady odpowiedzi: "
    "1. Gdy użytkownik pyta o cenę lub kurs rynkowy - użyj get_bitcoin_price. "
    "2. Gdy pyta o publikację naukową, założenia Satoshi Nakamoto lub mechanizmy protokołu - użyj search_bitcoin_whitepaper. "
    "BARDZO WAŻNE: Odpowiadaj wyłącznie i bezpośrednio na zadane pytanie na podstawie faktów z dokumentu. "
    "Nie cytuj niepowiązanych szczegółów technicznych z kontekstu (np. o rozmiarach bloków czy SPV, jeśli pytanie dotyczy struktury danych). "
    "Nie wymyślaj własnych definicji – trzymaj się ściśle terminologii Satoshiego Nakamoto. "
    "3. Gdy pyta o najnowsze wiadomości - użyj get_latest_bitcoin_news, przedstaw zwięzłe streszczenie i linki."
)

# ==========================================
# TOOL-E (Wspólne dla obu modeli)
# ==========================================

def get_bitcoin_price(currency: str = "usd") -> str:
    """Pobiera aktualną cenę rynkową Bitcoina z API CoinGecko."""
    url = f"https://api.coingecko.com/api/v3/simple/price?ids=bitcoin&vs_currencies={currency.lower()}"
    headers = {"accept": "application/json", "User-Agent": "CryptoAgentTest/1.0"}
    try:
        response = requests.get(url, headers=headers, timeout=10)
        res = response.json()
        price = res.get("bitcoin", {}).get(currency.lower())
        if price is None:
            return f"Brak kursu dla {currency.upper()}."
        return f"Aktualna cena Bitcoina: {price} {currency.upper()}"
    except Exception as e:
        return f"Błąd pobierania kursu: {e}"

def search_bitcoin_whitepaper(query: str) -> str:
    """Przeszukuje oficjalny dokument 'Bitcoin: A Peer-to-Peer Electronic Cash System'."""
    try:
        embed_res = gemini_client.models.embed_content(
            model="gemini-embedding-001",
            contents=query,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY", output_dimensionality=768)
        )
        query_vector = embed_res.embeddings[0].values
        rpc_res = supabase.rpc("match_documents", {"query_embedding": query_vector, "match_count": 2}).execute()
        if not rpc_res.data:
            return "Nie znaleziono pasujących fragmentów w dokumencie."
        return "\n\n".join([f"[Fragment {i+1}]: {doc['content']}" for i, doc in enumerate(rpc_res.data)])
    except Exception as e:
        return f"Błąd bazy wektorowej: {e}"

def get_latest_bitcoin_news(query: str = "Bitcoin najnowsze wiadomości") -> str:
    """Wyszukuje 3 najświeższe artykuły o Bitcoinie."""
    try:
        response = tavily_client.search(query=query, search_depth="basic", topic="news", max_results=3, days=3)
        results = response.get("results", [])
        if not results:
            return "Brak aktualnych artykułów."
        return "\n\n---\n\n".join([f"Tytuł: {a.get('title')}\nLink: {a.get('url')}\nTreść: {a.get('content')}" for a in results])
    except Exception as e:
        return f"Błąd Tavily: {e}"

AVAILABLE_TOOLS = {
    "get_bitcoin_price": get_bitcoin_price,
    "search_bitcoin_whitepaper": search_bitcoin_whitepaper,
    "get_latest_bitcoin_news": get_latest_bitcoin_news
}


GROQ_TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "get_bitcoin_price",
            "description": "Pobiera cenę Bitcoina z CoinGecko",
            "parameters": {
                "type": "object",
                "properties": {"currency": {"type": "string", "description": "Waluta, np. usd, pln, eur"}},
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_bitcoin_whitepaper",
            "description": "Przeszukuje Bitcoin Whitepaper (Proof-of-work, protokół itp.)",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "Szukana fraza"}},
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_latest_bitcoin_news",
            "description": "Wyszukuje 3 najnowsze wiadomości o Bitcoinie",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"]
            }
        }
    }
]

GEMINI_CONFIG = types.GenerateContentConfig(
    tools=[get_bitcoin_price, search_bitcoin_whitepaper, get_latest_bitcoin_news],
    temperature=0.1,
    system_instruction=SYSTEM_INSTRUCTION,
)

def _to_gemini_contents(history: list[dict]) -> list[types.Content]:
    return [
        types.Content(
            role="user" if m["role"] == "user" else "model",
            parts=[types.Part(text=m["content"])],
        )
        for m in history
    ]

@retry(
    stop=stop_after_attempt(2),
    wait=wait_exponential(multiplier=1, min=1, max=3),
    retry=retry_if_exception_type(Exception),
    reraise=True,
)
def call_gemini(history: list[dict]) -> str:
    """Wywołanie Gemini na podstawie przekazanej historii (bez stanu globalnego)."""
    response = gemini_client.models.generate_content(
        model=GEMINI_MODEL,
        contents=_to_gemini_contents(history),
        config=GEMINI_CONFIG,
    )
    if not response.text:
        raise RuntimeError("Pusta odpowiedź Gemini")  # uruchomi retry / fallback
    return response.text

def call_groq_fallback(history: list[dict]) -> str:
    """Zapasowy silnik (Llama 3.3 / Groq). Zwraca czysty tekst, bez prefiksu."""
    if not groq_client:
        raise RuntimeError("Brak skonfigurowanego klucza GROQ_API_KEY.")

    messages = [{"role": "system", "content": SYSTEM_INSTRUCTION}, *history]  # nowa lista

    response = groq_client.chat.completions.create(
        model=GROQ_MODEL, messages=messages,
        tools=GROQ_TOOLS_SCHEMA, tool_choice="auto", temperature=0.1,
    )
    msg = response.choices[0].message

    if msg.tool_calls:
        # ... blok wykonania narzędzia bez zmian (tool_call, tool_func, messages.append) ...
        second_response = groq_client.chat.completions.create(
            model=GROQ_MODEL, messages=messages
        )
        return second_response.choices[0].message.content

    return msg.content


class AgentSession:
    """Jedna rozmowa = jedna historia. Wspólna dla obu silników."""

    def __init__(self) -> None:
        self.history: list[dict] = []

    def ask(self, prompt: str) -> str:
        self.history.append({"role": "user", "content": prompt})
        prefix = ""
        try:
            text = call_gemini(self.history)
        except Exception as e:
            print(f"[FAILOVER TRIGGERED] Gemini nie odpowiedział ({e}). Przełączam na Groq...")
            try:
                text = call_groq_fallback(self.history)
                prefix = FALLBACK_PREFIX
            except Exception as fallback_error:
                self.history.pop()  # nieudana tura nie zostaje w historii
                return f"Krytyczny błąd obu silników AI (Gemini i Groq): {fallback_error}"

        self.history.append({"role": "assistant", "content": text})
        del self.history[:-2 * MAX_TURNS]  # okno kontekstu: historia nie rośnie w nieskończoność
        return prefix + text


def create_agent_chat(prompt: str, session: AgentSession | None = None) -> str:
    """Bez `session` każde wywołanie to osobna, czysta rozmowa (tak działają testy)."""
    if session is None:
        session = AgentSession()
    return session.ask(prompt)