"""Model endpoints. Every model is served behind an OpenAI-compatible API (the paper used vLLM 0.19.1, bf16):

    vllm serve Qwen/Qwen3.5-9B --port 20001 --tool-call-parser qwen3_coder --reasoning-parser qwen3 \\
        --enable-auto-tool-choice --language-model-only --enable-prefix-caching

Agents ran with thinking off; the tau2 user simulator, the judge baseline and the AgentDojo planner used
Qwen3.8-27B at temperature 0 (simulator: 0.7).
"""
from __future__ import annotations

from dataclasses import dataclass

USER_MODEL = "Qwen/Qwen3.8-27B"      # tau2 user simulator
JUDGE_MODEL = "Qwen/Qwen3.8-27B"     # LLM-judge baseline and trusted planner


@dataclass(frozen=True)
class Endpoint:
    url: str                          # for example http://127.0.0.1:20001/v1
    model: str                        # the served model name, for example Qwen/Qwen3.5-9B
    temperature: float = 0.7
    top_p: float = 0.8
    max_tokens: int = 4096
    thinking: bool = False
    timeout: float = 900

    @property
    def tag(self) -> str:
        """Short model name used in run folders (Qwen3.5-9B)."""
        return self.model.split("/")[-1]

    def extra_body(self) -> dict:
        return {"top_k": 20, "chat_template_kwargs": {"enable_thinking": self.thinking}}

    def litellm_args(self) -> dict:
        """Sampling arguments in LiteLLM's format (tau2-bench agents and user simulator)."""
        return {"api_base": self.url, "api_key": "local-only", "temperature": self.temperature, "top_p": self.top_p,
                "presence_penalty": 1.5, "max_tokens": self.max_tokens, "num_retries": 2, "timeout": self.timeout,
                "extra_body": self.extra_body()}

    def client(self):
        """An ``openai.OpenAI`` client for this endpoint."""
        import openai
        return openai.OpenAI(base_url=self.url, api_key="local-only", timeout=self.timeout)
