"""A fake LangChain chat model: streams fixed parts, records its inputs, can fail."""

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from pydantic import Field


class FakeChat(BaseChatModel):
    parts: list[str] = Field(default_factory=lambda: ["Hello", " there"])
    stop_reason: str = "end_turn"
    boom: bool = False
    calls: list = Field(default_factory=list)  # one list of messages per call

    @property
    def _llm_type(self) -> str:
        return "fake-chat"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls.append(messages)
        if self.boom:
            raise RuntimeError("api down")
        text = "".join(self.parts)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        return self._generate(messages, stop, run_manager, **kwargs)

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls.append(messages)
        if self.boom:
            raise RuntimeError("api down")
        for part in self.parts:
            yield ChatGenerationChunk(message=AIMessageChunk(content=part))
        yield ChatGenerationChunk(
            message=AIMessageChunk(content="", response_metadata={"stop_reason": self.stop_reason})
        )

    # helpers for assertions
    def human(self, call: int = 0) -> str:
        return self.calls[call][-1].content

    def system(self, call: int = 0) -> str:
        return self.calls[call][0].content
