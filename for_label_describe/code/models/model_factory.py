from .base import BaseLVLMClient
from .qwen_client import QwenClient


def create_model_client(config: dict) -> BaseLVLMClient:
    model_cfg = config.get("model", {})
    provider = model_cfg.get("provider", "qwen")
    api_key = model_cfg.get("api_key", "")
    endpoint = model_cfg.get("endpoint", "")
    model_name = model_cfg.get("model_name", "")
    max_tokens = model_cfg.get("max_tokens", 500)
    temperature = model_cfg.get("temperature", 0.1)
    timeout = model_cfg.get("timeout", 60)
    max_retries = model_cfg.get("max_retries", 3)
    retry_delay = model_cfg.get("retry_delay", 2.0)

    common = dict(api_key=api_key, endpoint=endpoint, model_name=model_name,
                  max_tokens=max_tokens, temperature=temperature,
                  timeout=timeout, max_retries=max_retries,
                  retry_delay=retry_delay)

    if provider == "qwen":
        return QwenClient(**common)
    elif provider == "openai":
        from .openai_client import OpenAIClient
        return OpenAIClient(**common)
    else:
        raise ValueError(f"Unknown model provider: {provider}")
