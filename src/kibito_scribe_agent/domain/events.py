from typing import Literal
from uuid import UUID

from pydantic import BaseModel


class StreamEvent(BaseModel, frozen=True):
    event: str


class ContentEvent(StreamEvent, frozen=True):
    """Event produced by an engine during a run."""


class RunStarted(StreamEvent, frozen=True):
    """Run started."""

    event: Literal["run.started"] = "run.started"
    run_id: UUID


class Status(ContentEvent, frozen=True):
    """Step in progress, such as a tool call."""

    event: Literal["status"] = "status"
    label: str
    tool: str | None = None


class Token(ContentEvent, frozen=True):
    """Chunk of the answer text."""

    event: Literal["token"] = "token"
    value: str


class Citation(ContentEvent, frozen=True):
    """Video excerpt used as a source for the answer."""

    event: Literal["citation"] = "citation"
    value: str


class Done(StreamEvent, frozen=True):
    """Run finished successfully."""

    event: Literal["done"] = "done"
    run_id: UUID


class Error(StreamEvent, frozen=True):
    """Run finished with an error."""

    event: Literal["error"] = "error"
    code: str
    message: str
