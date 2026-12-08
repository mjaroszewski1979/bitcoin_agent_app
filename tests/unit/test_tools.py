# tests/unit/test_tools.py
from unittest.mock import patch, MagicMock
import requests
from agent import get_bitcoin_price, search_bitcoin_whitepaper, get_latest_bitcoin_news

# =========================================================
# TESTY TOOL 1: Kurs Bitcoina (CoinGecko)
# =========================================================

def test_get_bitcoin_price_success():
    """Testuje poprawną odpowiedź z API CoinGecko."""
    mock_api_response = {
        "bitcoin": {
            "usd": 95000
        }
    }
    
    # Podmieniamy requests.get na naszego mocka
    with patch("agent.requests.get") as mock_get:
        mock_get.return_value.status_code = 200
        mock_get.return_value.json.return_value = mock_api_response
        
        result = get_bitcoin_price("usd")
        
        assert "95000 USD" in result
        assert "Aktualna cena Bitcoina" in result

def test_get_bitcoin_price_network_timeout():
    """Testuje odporność na błąd sieci (Timeout) - funkcja nie powinna rzucić unhandled exception."""
    with patch("agent.requests.get", side_effect=requests.exceptions.Timeout("Connection timed out")):
        result = get_bitcoin_price("usd")
        
        # Weryfikujemy, czy funkcja obsłużyła błąd w bloku try...except
        assert "Błąd pobierania kursu" in result

def test_get_bitcoin_price_currency_not_found():
    """Testuje przypadek, gdy API nie zwróci kursu dla nieznanej waluty."""
    mock_api_response = {"bitcoin": {}} # Brak waluty xyz
    
    with patch("agent.requests.get") as mock_get:
        mock_get.return_value.status_code = 200
        mock_get.return_value.json.return_value = mock_api_response
        
        result = get_bitcoin_price("xyz")
        assert "Brak kursu dla XYZ" in result

def test_search_whitepaper_empty_results():
    """Testuje zachowanie, gdy w bazie wektorowej nie ma pasujących chunków."""
    with patch("agent.gemini_client.models.embed_content") as mock_embed, \
         patch("agent.supabase.rpc") as mock_rpc:
        
        # Symulacja wektora z Gemini Embeddings
        mock_embed.return_value.embeddings = [MagicMock(values=[0.1] * 768)]
        
        # Symulacja pustej odpowiedzi z bazy Supabase
        mock_execute = MagicMock()
        mock_execute.execute.return_value.data = []
        mock_rpc.return_value = mock_execute
        
        result = search_bitcoin_whitepaper("zapytanie bez dopasowania")
        assert result == "Nie znaleziono pasujących fragmentów w dokumencie."

def test_get_latest_bitcoin_news_success():
    """Verify that raw Tavily search results are formatted into the expected markdown response."""
    mock_tavily_response = {
        "results": [
            {"title": "BTC Hits High", "url": "https://crypto.org/1", "content": "Sample content 1"},
            {"title": "ETF Inflows", "url": "https://crypto.org/2", "content": "Sample content 2"},
        ]
    }
    with patch("agent.tavily_client.search", return_value=mock_tavily_response):
        result = get_latest_bitcoin_news("Bitcoin news")
        
        assert "Tytuł: BTC Hits High" in result
        assert "Link: https://crypto.org/1" in result
        assert "---" in result

def test_get_latest_bitcoin_news_empty_results():
    """Verify graceful handling when Tavily returns an empty result list."""
    with patch("agent.tavily_client.search", return_value={"results": []}):
        result = get_latest_bitcoin_news("Obscure query")
        assert result == "Brak aktualnych artykułów."

def test_search_bitcoin_whitepaper_formatting():
    """Verify that Supabase matching chunks are structured into indexed fragments."""
    with patch("agent.gemini_client.models.embed_content") as mock_embed, \
         patch("agent.supabase.rpc") as mock_rpc:
        
        mock_embed.return_value.embeddings = [MagicMock(values=[0.1] * 768)]
        mock_execute = MagicMock()
        mock_execute.execute.return_value.data = [
            {"content": "A purely peer-to-peer version of electronic cash..."},
            {"content": "The network timestamps transactions by hashing them..."}
        ]
        mock_rpc.return_value = mock_execute

        result = search_bitcoin_whitepaper("peer-to-peer cash")
        
        assert "[Fragment 1]: A purely peer-to-peer" in result
        assert "[Fragment 2]: The network timestamps" in result