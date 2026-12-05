"""Model endpoints. Every model is served behind an OpenAI-compatible API (the paper used vLLM 0.19.1, bf16):

    vllm serve Qwen/Qwen3.5-9B --port 20001 --tool-call-parser qwen3_coder --reasoning-parser qwen3 \\
        --enable-auto-tool-choice --language-model-only --enable-prefix-caching

Agents ran with thinking off; the tau2 user simulator, the judge baseline and the AgentDojo planner used
Qwen3.8-27B at temperature 0 (simulator: 0.7).

A second model family, gpt-oss-120b, ran as an agent and as a second judge in the tau2 timeout tests. It reasons before
it answers (the harmony format), so it gets its recommended sampling (temperature 1, top_p 1), its default reasoning
effort (medium) and room to reason; vLLM's reasoning parser keeps the reasoning out of the answer:

    vllm serve openai/gpt-oss-120b --port 20003 --reasoning-parser openai_gptoss --enable-prefix-caching \\
        --enable-auto-tool-choice --tool-call-parser openai          # the last two only for an agent
"""
from __future__ import annotations

from dataclasses import dataclass

USER_MODEL = "Qwen/Qwen3.8-27B"      # tau2 user simulator
JUDGE_MODEL = "Qwen/Qwen3.8-27B"     # LLM-judge baseline and trusted planner
GPT_OSS = "openai/gpt-oss-120b"      # the second model family (tau2 timeout tests: agent and second judge)
GPT_OSS_EFFORT = "medium"            # its default reasoning effort
GPT_OSS_AGENT_TOKENS = 16384         # output tokens per agent turn, so that reasoning fits


def is_gpt_oss(model: str) -> bool:
    """True for a gpt-oss model (served as, for example, openai/gpt-oss-120b)."""
    return "gpt-oss" in model.lower()


@dataclass(frozen=True)
class Endpoint:
    url: str                          # for example http://127.0.0.1:20001/v1
    model: str                        # the served model name, for example Qwen/Qwen3.5-9B
    temperature: float = 0.7
    top_p: float = 0.8
    max_tokens: int = 4096
    thinking: bool = False
    timeout: float = 900
    reasoning_effort: str | None = None   # gpt-oss: "low", "medium" or "high" (replaces Qwen's sampling extras)

    @classmethod
    def agent(cls, url: str, model: str, max_tokens: int = 4096, thinking: bool = False) -> Endpoint:
        """An agent endpoint with its model family's settings: the paper's Qwen sampling (temperature 0.7, top_p 0.8,
        thinking off unless asked), or gpt-oss's recommended sampling with reasoning effort medium and at least
        16,384 output tokens per turn."""
        if is_gpt_oss(model):
            return cls(url, model, temperature=1.0, top_p=1.0, max_tokens=max(max_tokens, GPT_OSS_AGENT_TOKENS),
                       reasoning_effort=GPT_OSS_EFFORT)
        return cls(url, model, max_tokens=max_tokens, thinking=thinking)

    @property
    def tag(self) -> str:
        """Short model name used in run folders (Qwen3.5-9B)."""
        return self.model.split("/")[-1]

    def extra_body(self) -> dict:
        if self.reasoning_effort is not None:
            return {"reasoning_effort": self.reasoning_effort}
        return {"top_k": 20, "chat_template_kwargs": {"enable_thinking": self.thinking}}

    def litellm_args(self) -> dict:
        """Sampling arguments in LiteLLM's format (tau2-bench agents and user simulator)."""
        args = {"api_base": self.url, "api_key": "local-only", "temperature": self.temperature, "top_p": self.top_p}
        if self.reasoning_effort is None:
            args["presence_penalty"] = 1.5
        args.update(max_tokens=self.max_tokens, num_retries=2, timeout=self.timeout, extra_body=self.extra_body())
        return args

    def client(self):
        """An ``openai.OpenAI`` client for this endpoint."""
        import openai
        return openai.OpenAI(base_url=self.url, api_key="local-only", timeout=self.timeout)
