from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.llm_client import LLMResponseError, LLMUnavailableError
from app.main import create_app
from app.schemas import (
    Sentiment,
    TicketCategory,
    TicketPriority,
    TicketTriageResponse,
)

VALID_TICKET = {
    "ticket_id": "TICKET-101",
    "customer_id": "CUSTOMER-101",
    "description": (
        "I was charged twice for my monthly subscription. "
        "Please investigate and refund the duplicate charge."
    ),
}

VALID_TRIAGE_RESULT = {
    "category": TicketCategory.BILLING,
    "priority": TicketPriority.HIGH,
    "sentiment": Sentiment.NEGATIVE,
    "summary": "The customer reports an incorrect charge on their account.",
    "recommended_action": "Review the invoice and verify the disputed charge.",
    "confidence": 0.95,
    "requires_human_review": True,
}


class FakeTriageService:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.calls = 0

    async def triage(self, ticket):
        self.calls += 1

        if self.error:
            raise self.error

        return SimpleNamespace(
            result=self.result,
            latency_ms=120.5,
            attempts=1,
            repair_count=0,
            input_tokens=100,
            output_tokens=50,
        )


def create_test_client(service):
    app = create_app()
    app.state.triage_service = service
    return TestClient(app)


def test_health_endpoint():
    service = FakeTriageService()

    with create_test_client(service) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_successful_triage():

    service = FakeTriageService(result=TicketTriageResponse.model_validate(VALID_TRIAGE_RESULT))

    with create_test_client(service) as client:
        response = client.post("/triage", json=VALID_TICKET)

    assert response.status_code == 200
    assert response.json() == VALID_TRIAGE_RESULT
    assert service.calls == 1
    assert "X-Request-ID" in response.headers


def test_preserves_valid_request_id():
    service = FakeTriageService()

    with create_test_client(service) as client:
        response = client.get(
            "/health",
            headers={"X-Request-ID": "test-request-123"},
        )

    assert response.headers["X-Request-ID"] == "test-request-123"


def test_generates_request_id_for_invalid_request_id():
    service = FakeTriageService()

    with create_test_client(service) as client:
        response = client.get(
            "/health",
            headers={"X-Request-ID": "invalid request id"},
        )

    assert response.status_code == 200
    assert response.headers["X-Request-ID"] != "invalid request id"


def test_invalid_ticket_returns_422():
    service = FakeTriageService()

    invalid_ticket = {
        **VALID_TICKET,
        "unexpected_field": "unexpected value",
    }

    with create_test_client(service) as client:
        response = client.post("/triage", json=invalid_ticket)

    assert response.status_code == 422
    assert service.calls == 0


def test_llm_unavailable_returns_503():
    service = FakeTriageService(error=LLMUnavailableError("Internal error"))

    with create_test_client(service) as client:
        response = client.post("/triage", json=VALID_TICKET)

    assert response.status_code == 503
    assert response.json()["error"] == "LLM_SERVICE_UNAVAILABLE"
    assert "request_id" in response.json()


def test_invalid_llm_response_returns_502():
    service = FakeTriageService(error=LLMResponseError("Invalid model response"))

    with create_test_client(service) as client:
        response = client.post("/triage", json=VALID_TICKET)

    assert response.status_code == 502
    assert response.json()["error"] == "INVALID_LLM_RESPONSE"


def test_streaming_triage_success():

    service = FakeTriageService(
        result=TicketTriageResponse.model_validate(
            {
                **VALID_TRIAGE_RESULT,
                "category": TicketCategory.BILLING,
                "priority": TicketPriority.HIGH,
                "sentiment": Sentiment.NEGATIVE,
            }
        )
    )

    with create_test_client(service) as client:
        response = client.post(
            "/triage/stream",
            json=VALID_TICKET,
            headers={"X-Request-ID": "stream-test-001"},
        )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert "event: started" in response.text
    assert "event: processing" in response.text
    assert "event: completed" in response.text
    assert '"category":"BILLING"' in response.text
    assert service.calls == 1


def test_streaming_triage_handles_llm_failure():
    service = FakeTriageService(error=LLMUnavailableError("Internal error"))

    with create_test_client(service) as client:
        response = client.post(
            "/triage/stream",
            json=VALID_TICKET,
        )

    assert response.status_code == 200
    assert "event: started" in response.text
    assert "event: error" in response.text
    assert "LLM_SERVICE_UNAVAILABLE" in response.text
    assert "Internal error" not in response.text
