from fastapi import Request
from google import genai
from google.genai import types

from app.config import Settings
from app.llm_client import GeminiTriageClient
from app.services.triage_service import TicketTriageService


def create_gemini_client(settings: Settings) -> GeminiTriageClient:
    sdk_client = genai.Client(
        api_key=settings.gemini_api_key.get_secret_value(),
        http_options=types.HttpOptions(
            timeout=settings.gemini_timeout_ms,
            retry_options=types.HttpRetryOptions(
                attempts=1,
            ),
        ),
    )

    return GeminiTriageClient(
        client=sdk_client,
        settings=settings,
    )


def get_triage_service(request: Request) -> TicketTriageService:
    return request.app.state.triage_service
