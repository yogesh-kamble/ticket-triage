import asyncio
import json
import logging
import re
import uuid
from contextlib import asynccontextmanager, suppress

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from app.client_factory import create_gemini_client
from app.config import Settings
from app.dependencies import get_triage_service
from app.llm_client import LLMResponseError, LLMUnavailableError
from app.schemas import TicketTriageRequest, TicketTriageResponse
from app.services.triage_service import TicketTriageService

logger = logging.getLogger(__name__)

REQUEST_ID_PATTERN = re.compile(r"^[a-zA-Z0-9._-]{1,128}$")


def create_app(settings: Settings | None = None) -> FastAPI:

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        client = None

        # Tests can inject a service before the application starts.
        if app.state.triage_service is None:
            app_settings = settings or Settings()
            client = create_gemini_client(app_settings)
            app.state.triage_service = TicketTriageService(client)

        try:
            yield
        finally:
            if client is not None:
                await client.aclose()

    application = FastAPI(
        title="Ticket Triage API",
        description="LLM-powered customer support ticket triage",
        version="0.1.0",
        lifespan=lifespan,
    )

    application.state.triage_service = None

    @application.middleware("http")
    async def request_id_middleware(request: Request, call_next):
        incoming_id = request.headers.get("X-Request-ID", "")

        if REQUEST_ID_PATTERN.fullmatch(incoming_id):
            request_id = incoming_id
        else:
            request_id = str(uuid.uuid4())

        request.state.request_id = request_id

        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id

        return response

    @application.exception_handler(LLMUnavailableError)
    async def llm_unavailable_handler(
        request: Request,
        exc: LLMUnavailableError,
    ):
        logger.error(
            "LLM service unavailable request_id=%s",
            request.state.request_id,
        )

        return JSONResponse(
            status_code=503,
            content={
                "error": "LLM_SERVICE_UNAVAILABLE",
                "message": "The triage service is temporarily unavailable.",
                "request_id": request.state.request_id,
            },
        )

    @application.exception_handler(LLMResponseError)
    async def llm_response_error_handler(
        request: Request,
        exc: LLMResponseError,
    ):
        logger.error(
            "Invalid LLM response request_id=%s",
            request.state.request_id,
        )

        return JSONResponse(
            status_code=502,
            content={
                "error": "INVALID_LLM_RESPONSE",
                "message": "The triage service returned an invalid response.",
                "request_id": request.state.request_id,
            },
        )

    @application.post(
        "/triage",
        response_model=TicketTriageResponse,
    )
    async def triage_ticket(
        ticket: TicketTriageRequest,
        request: Request,
        service: TicketTriageService = Depends(get_triage_service),
    ) -> TicketTriageResponse:

        request_id = request.state.request_id

        logger.info(
            "Ticket triage started request_id=%s ticket_id=%s",
            request_id,
            ticket.ticket_id,
        )

        result = await service.triage(ticket)

        logger.info(
            "Ticket triage completed request_id=%s "
            "latency_ms=%.2f attempts=%d repair_count=%d "
            "input_tokens=%s output_tokens=%s",
            request_id,
            result.latency_ms,
            result.attempts,
            result.repair_count,
            result.input_tokens,
            result.output_tokens,
        )

        return result.result

    @application.get("/health")
    async def health():
        return {"status": "healthy"}

    def sse_event(event: str, data: dict) -> str:
        payload = json.dumps(data, separators=(",", ":"))
        return f"event: {event}\ndata: {payload}\n\n"

    async def stream_triage_events(
        request: Request,
        ticket: TicketTriageRequest,
        service: TicketTriageService,
        request_id: str,
    ):
        yield sse_event("started", {"request_id": request_id})

        if await request.is_disconnected():
            return

        yield sse_event(
            "processing",
            {"message": "Analyzing ticket"},
        )

        task = asyncio.create_task(service.triage(ticket))

        try:
            while not task.done():
                if await request.is_disconnected():
                    task.cancel()
                    with suppress(asyncio.CancelledError):
                        await task
                    logger.info(
                        "Triage cancelled after client disconnect request_id=%s",
                        request_id,
                    )
                    return

                try:
                    result = await asyncio.wait_for(
                        asyncio.shield(task),
                        timeout=15.0,
                    )
                    break
                except TimeoutError:
                    yield ": keep-alive\n\n"

            result = await task

            if await request.is_disconnected():
                return

            yield sse_event(
                "completed",
                result.result.model_dump(mode="json"),
            )

        except LLMUnavailableError:
            logger.error(
                "LLM unavailable during streaming request_id=%s",
                request_id,
            )
            yield sse_event(
                "error",
                {
                    "error": "LLM_SERVICE_UNAVAILABLE",
                    "message": "The triage service is temporarily unavailable.",
                    "request_id": request_id,
                },
            )

        except LLMResponseError:
            logger.error(
                "Invalid LLM response during streaming request_id=%s",
                request_id,
            )
            yield sse_event(
                "error",
                {
                    "error": "INVALID_LLM_RESPONSE",
                    "message": "The triage service returned an invalid response.",
                    "request_id": request_id,
                },
            )

        except Exception:
            logger.exception(
                "Unexpected streaming error request_id=%s",
                request_id,
            )
            yield sse_event(
                "error",
                {
                    "error": "INTERNAL_ERROR",
                    "message": "An unexpected error occurred.",
                    "request_id": request_id,
                },
            )

        finally:
            if not task.done():
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task

    @application.post("/triage/stream")
    async def triage_ticket_stream(
        ticket: TicketTriageRequest,
        request: Request,
        service: TicketTriageService = Depends(get_triage_service),
    ):
        request_id = request.state.request_id

        return StreamingResponse(
            stream_triage_events(
                request=request,
                ticket=ticket,
                service=service,
                request_id=request_id,
            ),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "Connection": "keep-alive",
            },
        )

    return application


app = create_app()
