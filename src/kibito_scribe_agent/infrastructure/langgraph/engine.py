from collections.abc import AsyncIterator, Sequence
from typing import Any, Self, cast

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessageChunk, BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph

from kibito_scribe_agent.domain.events import Citation, ContentEvent, Status, Token


class LangGraphEngine:
    """AgentEngine that runs turns on a LangGraph agent graph.

    Attributes:
        graph: compiled agent graph.

    Methods:
        build: builds the engine with create_agent.
        stream: runs a turn and yields content events.
    """

    def __init__(self, graph: CompiledStateGraph, *, model_node: str = "model") -> None:
        self._model_node = model_node
        self.graph = graph

    @classmethod
    def build(
        cls,
        model: BaseChatModel | str,
        *,
        tools: Sequence[BaseTool],
        system_prompt: str,
        checkpointer: BaseCheckpointSaver | None,
        context_schema: type[Any] | None,
    ) -> Self:
        """Builds the engine with create_agent.

        Args:
            model: chat model or "provider:model" identifier.
            tools: tools available to the agent.
            system_prompt: system instructions.
            checkpointer: per-thread_id conversation storage.
            context_schema: run context type passed to tools.

        Return:
            Engine wrapping the compiled graph.
        """
        graph = create_agent(
            model,
            tools=list(tools),
            system_prompt=system_prompt,
            checkpointer=checkpointer,
            context_schema=context_schema,
        )
        return cls(graph)

    async def stream(
        self, *, thread_id: str, message: str, context: Any = None
    ) -> AsyncIterator[ContentEvent]:
        """Runs a turn and yields content events.

        Args:
            thread_id: conversation identifier.
            message: user message.
            context: run context passed to tools.

        Return:
            Async iterator of Status, Token and Citation events.
        """
        config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
        async for mode, chunk in self.graph.astream(
            {"messages": [HumanMessage(message)]},
            config,
            context=context,
            stream_mode=["messages", "custom"],
        ):
            if mode == "messages":
                msg, metadata = cast(tuple[BaseMessage, dict[str, Any]], chunk)
                for event in self._from_message(msg, metadata):
                    yield event
            elif mode == "custom" and isinstance(chunk, Status | Citation):
                yield chunk

    def _from_message(
        self, message: BaseMessage, metadata: dict[str, Any]
    ) -> list[ContentEvent]:
        if metadata.get("langgraph_node") != self._model_node or not isinstance(
            message, AIMessageChunk
        ):
            return []
        events: list[ContentEvent] = [
            Status(label=f"Running {name}", tool=name)
            for call in message.tool_call_chunks
            if (name := call.get("name"))
        ]
        if text := message.text:
            events.append(Token(value=text))
        return events