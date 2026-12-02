from collections.abc import AsyncIterator, Sequence
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver

from kibito_scribe_agent.application.run_turn import RunTurn
from kibito_scribe_agent.domain.events import StreamEvent
from kibito_scribe_agent.domain.ports import AgentEngine
from kibito_scribe_agent.infrastructure.langgraph.engine import LangGraphEngine

DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant. Always answer in the user's language."


class KibitoAgent:
    """Runs conversation turns as streams of contract events.

    Attributes:
        engine: engine that runs the turns.

    Methods:
        stream: runs one conversation turn.
    """

    def __init__(self, engine: AgentEngine) -> None:
        self.engine = engine
        self._run_turn = RunTurn(engine)

    def stream(
        self, *, thread_id: str, message: str, context: Any = None
    ) -> AsyncIterator[StreamEvent]:
        """Runs one conversation turn.

        Args:
            thread_id: conversation identifier.
            message: user message.
            context: run context passed to tools.

        Return:
            Async iterator of events; always ends with Done or Error.
        """
        return self._run_turn.execute(thread_id=thread_id, message=message, context=context)


def create_kibito_agent(
    model: BaseChatModel | str,
    *,
    tools: Sequence[BaseTool] = (),
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    checkpointer: BaseCheckpointSaver | None = None,
    context_schema: type[Any] | None = None,
) -> KibitoAgent:
    """Builds a KibitoAgent backed by LangGraph.

    Args:
        model: chat model or "provider:model" identifier.
        tools: tools available to the agent (e.g. loaded from an MCP server).
        system_prompt: system instructions.
        checkpointer: per-thread_id conversation storage; no memory without it.
        context_schema: run context type passed to tools.

    Return:
        Agent ready to stream conversation turns.
    """
    engine = LangGraphEngine.build(
        model,
        tools=tools,
        system_prompt=system_prompt,
        checkpointer=checkpointer,
        context_schema=context_schema,
    )
    return KibitoAgent(engine)