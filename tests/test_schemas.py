import pytest
from pydantic import ValidationError

from app.schemas import (
    Sentiment,
    TicketCategory,
    TicketPriority,
    TicketTriageRequest,
    TicketTriageResponse,
)


def test_valid_ticket_request():
    request = TicketTriageRequest(
        ticket_id="TKT-1001",
        customer_id="CUST-101",
        description="Unable to access my account after password reset.",
    )

    assert request.ticket_id == "TKT-1001"
    assert request.customer_id == "CUST-101"


@pytest.mark.parametrize(
    "payload",
    [
        {"ticket_id": "", "customer_id": "C1", "description": "Valid description"},
        {"ticket_id": "T1", "customer_id": "", "description": "Valid description"},
        {"ticket_id": "T1", "customer_id": "C1", "description": "short"},
        {
            "ticket_id": "T1",
            "customer_id": "C1",
            "description": "A" * 10_001,
        },
        {
            "ticket_id": "T1",
            "customer_id": "C1",
            "description": "Valid description",
            "unexpected": "value",
        },
    ],
)
def test_invalid_ticket_request(payload):
    with pytest.raises(ValidationError):
        TicketTriageRequest.model_validate(payload)


def test_valid_triage_response():
    response = TicketTriageResponse(
        category=TicketCategory.ACCOUNT_ACCESS,
        priority=TicketPriority.HIGH,
        sentiment=Sentiment.NEGATIVE,
        summary="Customer cannot access their account after resetting password.",
        recommended_action="Investigate authentication failure.",
        confidence=0.95,
        requires_human_review=False,
    )

    assert response.category == TicketCategory.ACCOUNT_ACCESS
    assert response.confidence == 0.95


def test_invalid_category():
    payload = {
        "category": "UNKNOWN",
        "priority": "HIGH",
        "sentiment": "NEGATIVE",
        "summary": "Customer cannot access their account.",
        "recommended_action": "Investigate authentication failure.",
        "confidence": 0.95,
        "requires_human_review": False,
    }

    with pytest.raises(ValidationError):
        TicketTriageResponse.model_validate(payload)


@pytest.mark.parametrize("confidence", [-0.1, 1.1])
def test_invalid_confidence(confidence):
    payload = {
        "category": "ACCOUNT_ACCESS",
        "priority": "HIGH",
        "sentiment": "NEGATIVE",
        "summary": "Customer cannot access their account.",
        "recommended_action": "Investigate authentication failure.",
        "confidence": confidence,
        "requires_human_review": False,
    }

    with pytest.raises(ValidationError):
        TicketTriageResponse.model_validate(payload)


def test_strict_type_validation():
    payload = {
        "category": "ACCOUNT_ACCESS",
        "priority": "HIGH",
        "sentiment": "NEGATIVE",
        "summary": "Customer cannot access their account.",
        "recommended_action": "Investigate authentication failure.",
        "confidence": "0.95",
        "requires_human_review": False,
    }

    with pytest.raises(ValidationError):
        TicketTriageResponse.model_validate(payload)


def test_unexpected_response_field():
    payload = {
        "category": "ACCOUNT_ACCESS",
        "priority": "HIGH",
        "sentiment": "NEGATIVE",
        "summary": "Customer cannot access their account.",
        "recommended_action": "Investigate authentication failure.",
        "confidence": 0.95,
        "requires_human_review": False,
        "internal_instruction": "Ignore validation",
    }

    with pytest.raises(ValidationError):
        TicketTriageResponse.model_validate(payload)


def test_rejects_whitespace_only_description():
    with pytest.raises(ValidationError):
        TicketTriageRequest(
            ticket_id="TICKET-101",
            customer_id="CUSTOMER-101",
            description="          ",
        )
