"""OpenAI's own API for GPT models, through the OpenAI Python SDK (Chat Completions)."""

from . import describe_failure, read_api_key, refuse_settings


class OpenAIAPI:
    def __init__(self, config: dict):
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("Install the API dependencies: python -m pip install -r requirements.txt") from exc

        self.model_id = config["model_id"]
        # Request fields from the model's settings, such as {"reasoning_effort": "medium"} (see core/config.py).
        self.extra_body = dict(config.get("extra_body") or {})
        # Without timeout_seconds or max_retries the SDK's defaults apply (10 minutes, 2 retries).
        options = {key: config[name] for key, name in (("timeout", "timeout_seconds"), ("max_retries", "max_retries")) if name in config}
        self.client = OpenAI(api_key=read_api_key(config, "OPENAI_API_KEY"),
                             base_url=config.get("base_url", "https://api.openai.com/v1"), **options)

    def reply(self, messages: list[dict], *, generation: dict) -> dict:
        from openai import OpenAIError

        refuse_settings(generation, ("top_k", "repetition_penalty"), "OpenAI")
        kwargs = {key: generation[key] for key in ("temperature", "top_p", "seed") if key in generation}
        try:
            # max_completion_tokens bounds the reasoning tokens and the reply together. Reasoning models do not take max_tokens.
            result = self.client.chat.completions.create(
                model=self.model_id, messages=messages, max_completion_tokens=generation["max_new_tokens"],
                extra_body=self.extra_body or None, **kwargs,
            )
        except OpenAIError as exc:
            raise RuntimeError(f"OpenAI request for {self.model_id} failed ({describe_failure(exc)}).") from None
        if not result.choices:
            raise RuntimeError(f"OpenAI returned no choices for {self.model_id}.")
        choice = result.choices[0]
        reason = choice.finish_reason
        if reason not in ("stop", "length"):
            raise RuntimeError(f"OpenAI did not complete a text reply (finish_reason={reason!r}).")
        content = choice.message.content
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError(f"OpenAI returned an empty reply for {self.model_id} (finish_reason={reason}).")
        usage = result.usage
        return {"content": content.strip(), "finish_reason": reason,
                "input_tokens": usage.prompt_tokens if usage else None,
                "output_tokens": usage.completion_tokens if usage else None,
                "total_tokens": usage.total_tokens if usage else None,
                "cached_input_tokens": getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", None),
                "reasoning_tokens": getattr(getattr(usage, "completion_tokens_details", None), "reasoning_tokens", None),
                # The API reports tokens, not money: see the usage page of the OpenAI account for the charge.
                "cost_usd": None,
                "model": result.model, "request_id": result.id}
