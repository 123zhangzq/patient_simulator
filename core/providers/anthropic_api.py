"""Anthropic's own API for Claude models, through the Anthropic Python SDK (Messages)."""

from . import describe_failure, read_api_key, refuse_settings

# The finish reason the runner records for each stop reason of a complete text reply. Any other stop reason, such as a refusal,
# stops the run.
FINISHED = {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length", "model_context_window_exceeded": "length"}


class AnthropicAPI:
    def __init__(self, config: dict):
        try:
            from anthropic import Anthropic
        except ImportError as exc:
            raise RuntimeError("Install the API dependencies: python -m pip install -r requirements.txt") from exc

        self.model_id = config["model_id"]
        # Request fields from the model's settings, such as {"output_config": {"effort": "medium"}} (see core/config.py).
        self.extra_body = dict(config.get("extra_body") or {})
        # Without timeout_seconds or max_retries the SDK's defaults apply (10 minutes, 2 retries).
        options = {key: config[name] for key, name in (("timeout", "timeout_seconds"), ("max_retries", "max_retries")) if name in config}
        self.client = Anthropic(api_key=read_api_key(config, "ANTHROPIC_API_KEY"),
                                base_url=config.get("base_url", "https://api.anthropic.com"), **options)

    def reply(self, messages: list[dict], *, generation: dict) -> dict:
        from anthropic import AnthropicError

        # Current Claude models answer temperature, top_p and top_k with a 400 error. The API has no seed either: the seed the
        # runner derives for each turn is not sent, although the session record still lists it as requested_seed.
        refuse_settings(generation, ("temperature", "top_p", "top_k", "repetition_penalty"), "Claude")
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        turns = [{"role": m["role"], "content": m["content"]} for m in messages if m["role"] != "system"]
        # The system prompt is the same in every round of a session, so it is cached: the first round writes the cache and later
        # rounds read it at a small part of the input price. Caching does not change the reply.
        options = {"system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]} if system else {}
        try:
            result = self.client.messages.create(model=self.model_id, max_tokens=generation["max_new_tokens"], messages=turns,
                                                 extra_body=self.extra_body or None, **options)
        except AnthropicError as exc:
            raise RuntimeError(f"Claude request for {self.model_id} failed ({describe_failure(exc)}).") from None
        reason = FINISHED.get(result.stop_reason)
        if reason is None:
            category = getattr(result.stop_details, "category", None)
            detail = f"stop_reason={result.stop_reason!r}" + (f", category={category!r}" if category else "")
            raise RuntimeError(f"Claude did not complete a text reply ({detail}).")
        # Thinking blocks (Claude thinks adaptively by default) are not part of the reply.
        content = "".join(block.text for block in result.content if block.type == "text").strip()
        if not content:
            raise RuntimeError(f"Claude returned an empty reply for {self.model_id} (stop_reason={result.stop_reason}).")
        usage = result.usage
        read, written = usage.cache_read_input_tokens or 0, usage.cache_creation_input_tokens or 0
        # input_tokens counts only the input after the cached part, so the cached and newly cached tokens are added back.
        prompt = usage.input_tokens + read + written
        return {"content": content, "finish_reason": reason,
                "input_tokens": prompt, "output_tokens": usage.output_tokens, "total_tokens": prompt + usage.output_tokens,
                "cached_input_tokens": read,
                "reasoning_tokens": getattr(usage.output_tokens_details, "thinking_tokens", None),
                # The API reports tokens, not money: see the usage page of the Claude Console for the charge.
                "cost_usd": None,
                "model": result.model, "request_id": result.id}
