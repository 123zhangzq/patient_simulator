"""Google's Gemini API, through the Google Gen AI Python SDK (google-genai)."""

from . import read_api_key, refuse_settings

# The finish reason the runner records for each finish reason of a complete text reply. Any other reason, such as SAFETY, stops
# the run.
FINISHED = {"STOP": "stop", "MAX_TOKENS": "length"}


class GeminiAPI:
    def __init__(self, config: dict):
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise RuntimeError("Install the API dependencies: python -m pip install -r requirements.txt") from exc

        self.model_id = config["model_id"]
        # For Gemini, extra_body holds fields of the SDK's GenerateContentConfig, such as {"thinking_config": {"thinking_level":
        # "low"}} (see core/config.py).
        self.extra_config = dict(config.get("extra_body") or {})
        # Without settings, the same timeout and retries as the OpenAI and Anthropic SDKs: 10 minutes and 2 retries. The Gemini SDK
        # itself sets no timeout, takes it in milliseconds, and counts attempts (the first request included) rather than retries.
        http = {"base_url": config.get("base_url", "https://generativelanguage.googleapis.com/"),
                "timeout": round(config.get("timeout_seconds", 600) * 1000),
                "retry_options": types.HttpRetryOptions(attempts=config.get("max_retries", 2) + 1)}
        self.client = genai.Client(api_key=read_api_key(config, "GEMINI_API_KEY"), http_options=types.HttpOptions(**http))

    def reply(self, messages: list[dict], *, generation: dict) -> dict:
        from google.genai import errors, types

        refuse_settings(generation, ("repetition_penalty",), "Gemini")
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        contents = [types.Content(role="model" if m["role"] == "assistant" else "user", parts=[types.Part(text=m["content"])])
                    for m in messages if m["role"] != "system"]
        settings = {key: generation[key] for key in ("temperature", "top_p", "top_k", "seed") if key in generation}
        config = types.GenerateContentConfig(system_instruction=system or None, max_output_tokens=generation["max_new_tokens"],
                                             **settings, **self.extra_config)
        try:
            result = self.client.models.generate_content(model=self.model_id, contents=contents, config=config)
        except errors.APIError as exc:
            # The error's details can quote the request, so only its HTTP code and status are kept.
            raise RuntimeError(f"Gemini request for {self.model_id} failed (HTTP {exc.code}, status={exc.status}).") from None
        if not result.candidates:
            blocked = getattr(result.prompt_feedback, "block_reason", None)
            raise RuntimeError(f"Gemini returned no reply for {self.model_id} (block_reason={getattr(blocked, 'name', blocked)}).")
        candidate = result.candidates[0]
        finish = getattr(candidate.finish_reason, "name", candidate.finish_reason)
        reason = FINISHED.get(finish)
        if reason is None:
            raise RuntimeError(f"Gemini did not complete a text reply (finish_reason={finish!r}).")
        parts = (candidate.content.parts if candidate.content else None) or []
        # Thought summaries come only when the settings ask for them. They are not part of the reply.
        content = "".join(part.text for part in parts if part.text and not part.thought).strip()
        if not content:
            raise RuntimeError(f"Gemini returned an empty reply for {self.model_id} (finish_reason={finish}).")
        usage = result.usage_metadata
        answer = getattr(usage, "candidates_token_count", None)
        thoughts = getattr(usage, "thoughts_token_count", None)
        return {"content": content, "finish_reason": reason,
                "input_tokens": getattr(usage, "prompt_token_count", None),
                # As with the other providers, the output tokens include the thinking tokens, which are billed as output.
                "output_tokens": None if answer is None and thoughts is None else (answer or 0) + (thoughts or 0),
                "total_tokens": getattr(usage, "total_token_count", None),
                "cached_input_tokens": getattr(usage, "cached_content_token_count", None),
                "reasoning_tokens": thoughts,
                # The API reports tokens, not money: see the usage page of the Google AI Studio project for the charge.
                "cost_usd": None,
                "model": result.model_version or self.model_id, "request_id": result.response_id}
