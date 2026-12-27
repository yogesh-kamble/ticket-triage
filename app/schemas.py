from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class TicketCategory(StrEnum):
    ACCOUNT_ACCESS = "ACCOUNT_ACCESS"
    BILLING = "BILLING"
    TECHNICAL = "TECHNICAL"
    GENERAL = "GENERAL"


class TicketPriority(StrEnum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class Sentiment(StrEnum):
    POSITIVE = "POSITIVE"
    NEUTRAL = "NEUTRAL"
    NEGATIVE = "NEGATIVE"


class TicketTriageRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    ticket_id: str = Field(min_length=1, max_length=64)
    customer_id: str = Field(min_length=1, max_length=64)
    description: str = Field(min_length=10, max_length=10_000)


class TicketTriageResponse(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    category: TicketCategory
    priority: TicketPriority
    sentiment: Sentiment

    summary: str = Field(min_length=20, max_length=500)
    recommended_action: str = Field(min_length=10, max_length=1_000)

    confidence: float = Field(ge=0.0, le=1.0)

    requires_human_review: bool
