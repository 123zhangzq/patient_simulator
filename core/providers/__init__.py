"""Select a text model without importing unused SDKs or local inference libraries."""

import os


def load_provider(model_config: dict):
    provider = model_config["provider"]
    if provider == "openrouter":
        from .openrouter import OpenRouter

        return OpenRouter(model_config)
    if provider == "openai":
        from .openai_api import OpenAIAPI

        return OpenAIAPI(model_config)
    if provider == "anthropic":
        from .anthropic_api import AnthropicAPI

        return AnthropicAPI(model_config)
    if provider == "gemini":
        from .gemini_api import GeminiAPI

        return GeminiAPI(model_config)
    if provider == "local_qwen":
        from .local_qwen import LocalQwen

        return LocalQwen(model_config)
    raise ValueError(f"Unsupported provider: {provider}")


# Helpers shared by the providers that call a vendor's own API (openai_api.py, anthropic_api.py, gemini_api.py).

def read_api_key(config: dict, default_env: str) -> str:
    """The key from the environment variable that the model's settings name (core/config.py fills in the default)."""
    name = config.get("api_key_env", default_env)
    key = os.environ.get(name, "").strip()
    if not key:
        raise ValueError(f"Set {name} in .env or your environment to use {config['model_id']}.")
    return key


def refuse_settings(generation: dict, names: tuple, vendor: str) -> None:
    """A sampling setting that the vendor's API does not take stops the run instead of being dropped, so that the run's
    record of its generation settings stays true."""
    given = [name for name in names if name in generation]
    if given:
        raise ValueError(f"The {vendor} API does not take {', '.join(given)}. Remove it from the generation settings in config.json "
                         "or use another model for this role.")


def describe_failure(exc) -> str:
    """What an SDK error says that is safe to record: the HTTP status and the error's code and type. The error message is left out,
    because it can quote the request or part of the key."""
    status = getattr(exc, "status_code", None)
    if status is None:
        return type(exc).__name__  # no response: a timeout or a connection error
    body = getattr(exc, "body", None)
    error = body.get("error", body) if isinstance(body, dict) else None
    error = error if isinstance(error, dict) else {}
    labels = [f"HTTP {status}"]
    for key in ("code", "type", "param"):
        value = getattr(exc, key, None) or error.get(key)
        if isinstance(value, str) and value:
            labels.append(f"{key}={value}")
    return ", ".join(labels)
