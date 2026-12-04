import httpx

from backend.config import Settings


class ProviderError(RuntimeError):
    def __init__(self, message: str, status: int = 502):
        super().__init__(message)
        self.status = status


class LLM:
    def __init__(self, settings: Settings):
        self.settings = settings

    def complete(self, instructions: str, payload: str) -> str:
        settings = self.settings
        messages = [{"role": "system", "content": instructions}, {"role": "user", "content": payload}]
        try:
            with httpx.Client(timeout=settings.llm_timeout) as client:
                if settings.llm_provider == "ollama":
                    response = client.post(settings.ollama_url.rstrip("/") + "/api/chat", json={
                        "model": settings.llm_model or "qwen2.5:1.5b", "messages": messages,
                        "stream": False, "options": {"temperature": 0, "num_predict": 650, "num_ctx": 8192},
                    })
                elif settings.llm_provider == "groq":
                    if not settings.groq_api_key:
                        raise ProviderError("Set GROQ_API_KEY or select retrieval mode.", 503)
                    response = client.post("https://api.groq.com/openai/v1/chat/completions",
                        headers={"Authorization": f"Bearer {settings.groq_api_key.get_secret_value()}"},
                        json={"model": settings.llm_model or "llama-3.1-8b-instant",
                              "messages": messages, "temperature": 0, "max_completion_tokens": 650})
                elif settings.llm_provider == "gemini":
                    if not settings.gemini_api_key:
                        raise ProviderError("Set GEMINI_API_KEY or select retrieval mode.", 503)
                    model = settings.llm_model or "gemini-2.5-flash"
                    response = client.post(
                        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                        headers={"x-goog-api-key": settings.gemini_api_key.get_secret_value()},
                        json={"systemInstruction": {"parts": [{"text": instructions}]},
                              "contents": [{"parts": [{"text": payload}]}],
                              "generationConfig": {"temperature": 0, "maxOutputTokens": 800,
                                                   "thinkingConfig": {"thinkingBudget": 0}}})
                else:
                    raise ProviderError("Configure an LLM provider to generate answers.", 503)
            if response.status_code == 429:
                raise ProviderError("The model provider rate limited the request. Try again later.", 429)
            response.raise_for_status()
            body = response.json()
            if settings.llm_provider == "ollama":
                answer = body["message"]["content"]
            elif settings.llm_provider == "groq":
                answer = body["choices"][0]["message"]["content"]
            else:
                parts = body["candidates"][0]["content"]["parts"]
                answer = "".join(part.get("text", "") for part in parts if not part.get("thought"))
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError("Empty completion")
            return answer.strip()
        except httpx.TimeoutException as exc:
            raise ProviderError("The model provider timed out.", 504) from exc
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
            raise ProviderError("The model provider request failed. Check credentials, connectivity and model name.") from exc
