# tests/evaluation/gemini_judge.py
import os
from deepeval.models.base_model import DeepEvalBaseLLM
from google import genai

class GeminiJudgeModel(DeepEvalBaseLLM):
    """Custom LLM-as-a-Judge wrapper utilizing Google Gemini for DeepEval."""

    def __init__(self, model_name: str = "gemini-3.5-flash-lite"):
        self.model_name = model_name
        self.client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        super().__init__(model_name)

    def load_model(self):
        return self.client

    def generate(self, prompt: str) -> str:
        chat = self.load_model().chats.create(model=self.model_name)
        response = chat.send_message(prompt)
        return response.text

    async def a_generate(self, prompt: str) -> str:
        return self.generate(prompt)

    def get_model_name(self) -> str:
        return self.model_name