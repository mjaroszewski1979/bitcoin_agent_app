# agent.py
import os
import requests
from dotenv import load_dotenv
from google import genai
from google.genai import types
from supabase import create_client
from tavily import TavilyClient

# Wczytanie zmiennych środowiskowych z pliku .env
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

# Inicjalizacja klientów
client = genai.Client(api_key=GEMINI_API_KEY)
supabase = create_client(SUPABASE_URL, SUPABASE_KEY)
tavily_client = TavilyClient(api_key=TAVILY_API_KEY)


# --- NARZĘDZIA (TOOLS) ---

def get_bitcoin_price(currency: str = "usd") -> str:
    """Pobiera aktualną cenę rynkową Bitcoina z API CoinGecko."""
    url = f"https://api.coingecko.com/api/v3/simple/price?ids=bitcoin&vs_currencies={currency.lower()}"
    headers = {"accept": "application/json", "User-Agent": "CryptoAgentTest/1.0"}
    try:
        response = requests.get(url, headers=headers, timeout=10)
        if response.status_code != 200:
            return f"Błąd API CoinGecko: status {response.status_code}"
        res = response.json()
        price = res.get("bitcoin", {}).get(currency.lower())
        if price is None:
            return f"Nie znaleziono kursu dla waluty {currency.upper()}."
        return f"Aktualna cena Bitcoina: {price} {currency.upper()}"
    except Exception as e:
        return f"Błąd pobierania kursu: {e}"


def search_bitcoin_whitepaper(query: str) -> str:
    """Przeszukuje dokument 'Bitcoin: A Peer-to-Peer Electronic Cash System'."""
    try:
        embed_res = client.models.embed_content(
            model="gemini-embedding-001",
            contents=query,
            config=types.EmbedContentConfig(
                task_type="RETRIEVAL_QUERY",
                output_dimensionality=768
            )
        )
        query_vector = embed_res.embeddings[0].values

        rpc_res = supabase.rpc("match_documents", {
            "query_embedding": query_vector,
            "match_count": 3
        }).execute()

        if not rpc_res.data:
            return "Nie znaleziono pasujących fragmentów w dokumencie."

        matched_texts = [f"[Fragment {i+1}]: {doc['content']}" for i, doc in enumerate(rpc_res.data)]
        return "\n\n".join(matched_texts)
    except Exception as e:
        return f"Błąd podczas przeszukiwania bazy wektorowej: {e}"


def get_latest_bitcoin_news(query: str = "Bitcoin najnowsze wiadomości") -> str:
    """Wyszukuje 3 najświeższe artykuły i wiadomości o Bitcoinie."""
    try:
        response = tavily_client.search(
            query=query,
            search_depth="basic",
            topic="news",
            max_results=3,
            days=3
        )
        results = response.get("results", [])
        if not results:
            return "Nie znaleziono aktualnych artykułów informacyjnych na ten temat."

        formatted_news = []
        for i, article in enumerate(results, 1):
            title = article.get("title", "Brak tytułu")
            url = article.get("url", "")
            content = article.get("content", "Brak treści")
            formatted_news.append(f"Artykuł {i}:\nTytuł: {title}\nŹródło: {url}\nTreść: {content}")

        return "\n\n---\n\n".join(formatted_news)
    except Exception as e:
        return f"Błąd podczas wyszukiwania wiadomości w Tavily: {e}"


# --- INICJALIZACJA SESJI AGENTA ---

def create_agent_chat():
    """Fabryka tworząca nową sesję czatu z podpiętymi narzędziami."""
    return client.chats.create(
        model="gemini-3.5-flash-lite",  # Zalecana aktualna wersja
        config=types.GenerateContentConfig(
            tools=[get_bitcoin_price, search_bitcoin_whitepaper, get_latest_bitcoin_news],
            temperature=0.1,
            system_instruction=(
                "Jesteś profesjonalnym analitykiem i ekspertem sieci Bitcoin. "
                "1. Gdy użytkownik pyta o cenę lub kurs rynkowy - użyj get_bitcoin_price. "
                "2. Gdy pyta o publikację naukową, założenia Satoshi Nakamoto, Proof-of-Work lub działanie sieci - użyj search_bitcoin_whitepaper. "
                "3. Gdy pyta o najnowsze doniesienia, wiadomości, wydarzenia lub artykuły z sieci - użyj get_latest_bitcoin_news, "
                "przedstaw zwięzłe podsumowanie każdego z 3 artykułów i podaj linki źródłowe. "
                "Zawsze pamiętaj kontekst poprzednich wypowiedzi."
            )
        )
    )