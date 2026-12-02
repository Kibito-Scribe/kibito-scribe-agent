import logging
from collections.abc import AsyncIterator, Callable
from typing import Any
from uuid import UUID, uuid4

from kibito_scribe_agent.domain.events import Done, Error, RunStarted, StreamEvent
from kibito_scribe_agent.domain.ports import AgentEngine

logger = logging.getLogger(__name__)


class RunTurn:
    """Runs one conversation turn and guarantees the run lifecycle events.

    Every run starts with RunStarted and ends with exactly one Done or Error.

    Methods:
        execute: runs the turn.
    """

    def __init__(self, engine: AgentEngine, *, id_factory: Callable[[], UUID] = uuid4) -> None:
        self._engine = engine
        self._id_factory = id_factory

    async def execute(
        self, *, thread_id: str, message: str, context: Any = None
    ) -> AsyncIterator[StreamEvent]:
        """Runs the turn.

        Args:
            thread_id: conversation identifier.
            message: user message.
            context: run context passed to tools.

        Return:
            Async iterator of events; always ends with Done or Error.
        """
        run_id = self._id_factory()
        yield RunStarted(run_id=run_id)
        try:
            async for event in self._engine.stream(
                thread_id=thread_id, message=message, context=context
            ):
                yield event
        except Exception:
            logger.exception("run %s failed (thread %s)", run_id, thread_id)
            yield Error(code="internal_error", message="Could not generate a response.")
            return
        yield Done(run_id=run_id)