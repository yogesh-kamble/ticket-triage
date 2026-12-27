from app.llm_client import GeminiTriageClient, LLMResult
from app.schemas import TicketTriageRequest


class TicketTriageService:
    def __init__(self, llm_client: GeminiTriageClient) -> None:
        self._llm_client = llm_client

    async def triage(self, ticket: TicketTriageRequest) -> LLMResult:
        return await self._llm_client.triage(ticket)
