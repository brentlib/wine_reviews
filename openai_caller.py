"""
Thin wrapper around OpenAI's Responses API with structured output support. Supports both sync and async calls.
"""

#----------------------------------------------------------
# EXTERNAL LIBRARIES
#----------------------------------------------------------
import copy
import os
from typing import Literal, TypedDict
from dotenv import load_dotenv
from openai import AsyncOpenAI, OpenAI

#----------------------------------------------------------
# SETUP
#----------------------------------------------------------
load_dotenv()

_client: OpenAI | None = None
_async_client: AsyncOpenAI | None = None

#----------------------------------------------------------
# HELPERS
#----------------------------------------------------------
class OpenAIInputMessage(TypedDict):
    role: Literal["system", "developer", "user", "assistant"]
    content: str


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI()
    return _client


def prepare_schema(schema: dict) -> dict:
    """Make a JSON Schema compatible with OpenAI strict structured outputs.

    Strips $schema/title, adds additionalProperties: false recursively.
    """
    schema = copy.deepcopy(schema)
    schema.pop("$schema", None)
    schema.pop("title", None)

    def fix(node: dict) -> None:
        if not isinstance(node, dict):
            return
        if node.get("type") == "object" or "properties" in node:
            node["additionalProperties"] = False
            for prop in node.get("properties", {}).values():
                fix(prop)
        for key in ("anyOf", "oneOf", "allOf"):
            for item in node.get(key, []):
                fix(item)
        if "items" in node:
            fix(node["items"])

    fix(schema)
    return schema


def make_json_schema_format(name: str, schema: dict, strict: bool = True) -> dict:
    """Build the text= parameter for Responses API structured output."""
    return {
        "format": {
            "type": "json_schema",
            "name": name,
            "strict": strict,
            "schema": prepare_schema(schema),
        }
    }


#----------------------------------------------------------
# CORE FUNCTIONS
#----------------------------------------------------------
def call_openai(
    input: list[OpenAIInputMessage],
    model: str | None = None,
    text: dict | None = None,
    temperature: float | None = None,
    max_output_tokens: int = 2000,
    reasoning_effort: str | None = "low",
) -> str:
    """Call OpenAI Responses API. Returns the output text.

    temperature and reasoning_effort are mutually exclusive per OpenAI's API:
    reasoning models use reasoning_effort, non-reasoning models use temperature.
    Pass the one you need; the other should be None.
    """
    client = _get_client()

    kwargs = {
        "model": model or os.getenv("OPENAI_MODEL", "gpt-5-mini"),
        "input": input,
        "max_output_tokens": max_output_tokens,
    }
    if temperature is not None:
        kwargs["temperature"] = temperature
    if reasoning_effort is not None:
        kwargs["reasoning"] = {"effort": reasoning_effort}
    if text is not None:
        kwargs["text"] = text

    response = client.responses.create(**kwargs)
    return response.output_text


def _get_async_client() -> AsyncOpenAI:
    global _async_client
    if _async_client is None:
        _async_client = AsyncOpenAI()
    return _async_client


async def call_openai_async(
    input: list[OpenAIInputMessage],
    model: str | None = None,
    text: dict | None = None,
    temperature: float | None = None,
    max_output_tokens: int = 2000,
    reasoning_effort: str | None = "low",
) -> str:
    """Async version of call_openai."""
    client = _get_async_client()

    kwargs = {
        "model": model or os.getenv("OPENAI_MODEL", "gpt-5-mini"),
        "input": input,
        "max_output_tokens": max_output_tokens,
    }
    if temperature is not None:
        kwargs["temperature"] = temperature
    if reasoning_effort is not None:
        kwargs["reasoning"] = {"effort": reasoning_effort}
    if text is not None:
        kwargs["text"] = text

    response = await client.responses.create(**kwargs)
    return response.output_text
