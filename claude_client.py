"""Shared Claude (Anthropic Messages API) access for Ina; importing opens nothing.

Every model call in Ina goes through ``request_options`` so the model, effort
and refusal fallback are configured in one place. Tool definitions elsewhere in
the project keep their provider-neutral function shape (name / description /
parameters) and are converted here.
"""

from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
MODEL = "claude-opus-5-5"
FALLBACK_BETA = "server-side-fallback-2026-07-01"
_EFFORTS = ("low", "medium", "high", "xhigh", "max")


def model_id(settings, key="claude_model", default=MODEL):
    """An explicitly configured model ID; ``key`` falls back to claude_model."""
    settings = settings or {}
    value = settings.get(key, settings.get("claude_model", default))
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}", value):
        raise ValueError(key + " must be a nonempty model ID")
    return value


def create_client():
    """An Anthropic client using .env's ANTHROPIC_API_KEY (or CLAUDE_API_KEY), else the SDK's own lookup.

    Without a key in .env the SDK resolves ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN
    or an ``ant auth login`` profile from the environment.
    """
    import anthropic
    from dotenv import dotenv_values
    config = dotenv_values(ROOT / ".env", encoding="utf-8-sig")
    key = (config.get("ANTHROPIC_API_KEY") or config.get("CLAUDE_API_KEY") or config.get("CLAUDE_API") or "").strip()
    options = {"timeout": 60, "max_retries": 1}
    return anthropic.Anthropic(api_key=key, **options) if key else anthropic.Anthropic(**options)


def request_options(settings, *, model_key="claude_model", effort_key="claude_effort",
                    effort="low", max_tokens=8000):
    """Keyword arguments common to every ``client.beta.messages`` call.

    A declined request is re-run on a fallback model inside the same call unless
    ``claude_fallbacks`` is false.
    """
    settings = settings or {}
    level = settings.get(effort_key, settings.get("claude_effort", effort))
    if level not in _EFFORTS:
        raise ValueError(effort_key + " must be one of " + ", ".join(_EFFORTS))
    options = {"model": model_id(settings, model_key), "max_tokens": max_tokens,
               "output_config": {"effort": level}}
    if settings.get("claude_fallbacks", True) is not False:
        options.update(betas=[FALLBACK_BETA], fallbacks="default")
    return options


def claude_tools(specs):
    """Convert function-style tool specs to Messages API tool definitions."""
    tools = []
    for spec in specs or []:
        if spec.get("type", "function") != "function":
            tools.append(dict(spec))  # already an Anthropic-defined tool
            continue
        tools.append({"name": spec["name"], "description": spec.get("description", ""),
                      "input_schema": spec.get("parameters") or {"type": "object", "properties": {}}})
    return tools


def text_of(message):
    """Concatenated text blocks of a Message; thinking and tool blocks are skipped."""
    return "".join(block.text for block in (getattr(message, "content", None) or [])
                   if getattr(block, "type", None) == "text" and isinstance(block.text, str))


def tool_uses(message):
    return [block for block in (getattr(message, "content", None) or [])
            if getattr(block, "type", None) == "tool_use"]


_UNSUPPORTED_SCHEMA_KEYS = ("minimum", "maximum", "multipleOf", "minLength", "maxLength",
                            "minItems", "maxItems", "pattern")


def clean_schema(schema, _names=False):
    """Drop constraints structured outputs reject; callers validate those themselves.

    Keys of a ``properties`` map are field names, not constraints, and are kept.
    """
    if isinstance(schema, dict):
        return {key: clean_schema(value, key == "properties" and not _names)
                for key, value in schema.items() if _names or key not in _UNSUPPORTED_SCHEMA_KEYS}
    if isinstance(schema, list):
        return [clean_schema(item) for item in schema]
    return schema


def image_block(png):
    import base64
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                        "data": base64.b64encode(png).decode("ascii")}}


def ask(client, settings, *, system, content=None, messages=None, model_key="claude_model",
        max_tokens=2000, timeout=20, schema=None, tools=None, tool_choice=None, effort_key="claude_effort", cache=False):
    """One non-streaming request; returns the Message.

    ``client`` is an Anthropic client or a wrapper exposing the same
    ``beta.messages.create``. ``schema`` constrains the reply to that JSON shape.
    ``cache`` is for a loop that resends a growing ``messages`` list: the part
    already sent is then read from the prompt cache, which is faster and cheaper.
    The tools and ``system`` are cached on their own as well, so the next job
    with the same ones reads them too; keep anything that varies out of them.
    ``cache="system"`` caches only that, for a loop whose content is new each time.
    """
    options = request_options(settings, model_key=model_key, effort_key=effort_key, max_tokens=max_tokens)
    if schema is not None:
        options["output_config"] = dict(options["output_config"],
                                        format={"type": "json_schema", "schema": clean_schema(schema)})
    if tools:
        options["tools"] = tools
    if tool_choice:
        options["tool_choice"] = tool_choice
    if cache:
        if cache != "system":
            options["cache_control"] = {"type": "ephemeral"}
        system = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
    return client.beta.messages.create(
        system=system, messages=messages if messages is not None else [{"role": "user", "content": content}],
        timeout=timeout, **options)


def reply_text(message):
    """The reply text, or ValueError when the model declined or was cut off."""
    if getattr(message, "stop_reason", None) in ("refusal", "max_tokens"):
        raise ValueError("incomplete model reply")
    text = text_of(message)
    if not text.strip():
        raise ValueError("empty model reply")
    return text
