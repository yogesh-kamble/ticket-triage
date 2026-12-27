from types import SimpleNamespace

import pytest

from app.config import Settings
from app.llm_client import (
    GeminiTriageClient,
    LLMResponseError,
    LLMUnavailableError,
)
from app.schemas import TicketTriageRequest

VALID_RESPONSE = """
{
    "category": "BILLING",
    "priority": "HIGH",
    "sentiment": "NEGATIVE",
    "summary": "The customer reports an incorrect charge on their account.",
    "recommended_action": "Review the invoice and verify the disputed charge.",
    "confidence": 0.95,
    "requires_human_review": true
}
"""


def make_response(text: str):
    return SimpleNamespace(
        text=text,
        usage_metadata=SimpleNamespace(
            prompt_token_count=100,
            candidates_token_count=50,
            total_token_count=150,
        ),
    )


def make_settings(**overrides) -> Settings:
    values = {
        "gemini_api_key": "test-api-key",
        "gemini_model": "test-model",
        "gemini_max_attempts": 3,
        "gemini_initial_backoff_seconds": 0.5,
        "gemini_max_backoff_seconds": 4.0,
    }
    values.update(overrides)
    return Settings(**values)


def make_ticket() -> TicketTriageRequest:
    return TicketTriageRequest(
        ticket_id="TICKET-101",
        customer_id="CUSTOMER-101",
        description=(
            "I was charged twice for my monthly subscription. "
            "Please investigate and refund the duplicate charge."
        ),
    )


class FakeModels:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    async def generate_content(self, **kwargs):
        self.calls += 1
        item = self.responses.pop(0)

        if isinstance(item, Exception):
            raise item

        return item


class FakeClient:
    def __init__(self, responses):
        self.models = FakeModels(responses)
        self.aio = SimpleNamespace(models=self.models)


class FakeAPIError(Exception):
    def __init__(self, code: int):
        super().__init__(f"Fake API error: {code}")
        self.code = code


@pytest.fixture
def patch_api_error(monkeypatch):
    from app import llm_client

    monkeypatch.setattr(
        llm_client.errors,
        "APIError",
        FakeAPIError,
    )


@pytest.mark.asyncio
async def test_successful_triage():
    fake_client = FakeClient([make_response(VALID_RESPONSE)])

    service = GeminiTriageClient(
        client=fake_client,
        settings=make_settings(),
    )

    result = await service.triage(make_ticket())

    assert result.result.category == "BILLING"
    assert result.result.priority == "HIGH"
    assert result.attempts == 1
    assert result.repair_count == 0
    assert result.input_tokens == 100
    assert result.output_tokens == 50
    assert result.total_tokens == 150


@pytest.mark.asyncio
async def test_retries_on_503(patch_api_error):
    fake_client = FakeClient(
        [
            FakeAPIError(503),
            make_response(VALID_RESPONSE),
        ]
    )

    sleep_calls = []

    async def fake_sleep(delay: float):
        sleep_calls.append(delay)

    service = GeminiTriageClient(
        client=fake_client,
        settings=make_settings(),
        sleep=fake_sleep,
    )

    result = await service.triage(make_ticket())

    assert result.attempts == 2
    assert fake_client.models.calls == 2
    assert len(sleep_calls) == 1


@pytest.mark.asyncio
async def test_does_not_retry_non_retryable_400(patch_api_error):
    fake_client = FakeClient([FakeAPIError(400)])

    service = GeminiTriageClient(
        client=fake_client,
        settings=make_settings(),
    )

    with pytest.raises(LLMUnavailableError):
        await service.triage(make_ticket())

    assert fake_client.models.calls == 1


@pytest.mark.asyncio
async def test_stops_after_maximum_attempts(patch_api_error):
    fake_client = FakeClient(
        [
            FakeAPIError(503),
            FakeAPIError(503),
            FakeAPIError(503),
        ]
    )

    async def fake_sleep(delay: float):
        pass

    service = GeminiTriageClient(
        client=fake_client,
        settings=make_settings(gemini_max_attempts=3),
        sleep=fake_sleep,
    )

    with pytest.raises(LLMUnavailableError):
        await service.triage(make_ticket())

    assert fake_client.models.calls == 3


@pytest.mark.asyncio
async def test_repairs_invalid_response_once():
    invalid_response = """
    {
        "category": "INVALID_CATEGORY",
        "priority": "HIGH",
        "sentiment": "NEGATIVE",
        "summary": "The customer reports an incorrect charge on the account.",
        "recommended_action": "Review the invoice and verify the charge.",
        "confidence": 0.95,
        "requires_human_review": true
    }
    """

    fake_client = FakeClient(
        [
            make_response(invalid_response),
            make_response(VALID_RESPONSE),
        ]
    )

    service = GeminiTriageClient(
        client=fake_client,
        settings=make_settings(),
    )

    result = await service.triage(make_ticket())

    assert result.result.category == "BILLING"
    assert result.repair_count == 1
    assert result.attempts == 2
    assert fake_client.models.calls == 2


@pytest.mark.asyncio
async def test_does_not_attempt_second_repair():
    invalid_response = '{"category": "INVALID_CATEGORY"}'

    fake_client = FakeClient(
        [
            make_response(invalid_response),
            make_response(invalid_response),
        ]
    )

    service = GeminiTriageClient(
        client=fake_client,
        settings=make_settings(),
    )

    with pytest.raises(LLMResponseError):
        await service.triage(make_ticket())

    assert fake_client.models.calls == 2
