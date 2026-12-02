from collections.abc import AsyncIterator
from typing import Any, Protocol

from kibito_scribe_agent.domain.events import ContentEvent


class AgentEngine(Protocol):
    """Runs a conversation turn on a concrete agent framework.

    Methods:
        stream: runs the turn and yields content events.
    """

    def stream(
        self, *, thread_id: str, message: str, context: Any = None
    ) -> AsyncIterator[ContentEvent]:
        """Runs the turn and yields content events.

        Args:
            thread_id: conversation identifier.
            message: user message.
            context: run context passed to tools.

        Return:
            Async iterator of content events (Status, Token, Citation).
        """
        ...