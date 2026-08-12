"""
Unit tests for Snowflake chat transformation
Tests tool calling request/response transformations and chat completions
"""

import asyncio
import os
import copy
import json
from typing import Any, Dict, List

from unittest.mock import AsyncMock, patch, Mock, MagicMock

import httpx
import pytest

import litellm
from litellm import completion, acompletion
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.llms.snowflake.chat.transformation import SnowflakeConfig
from litellm.types.utils import ModelResponse


class TestSnowflakeToolTransformation:
    """Test suite for Snowflake tool calling transformations"""

    def test_transform_request_with_tools(self):
        """
        Test that OpenAI tool format is passed through as-is to the native endpoint.

        The native /chat/completions endpoint accepts standard OpenAI tool format
        directly — no Snowflake-specific tool_spec transformation needed.
        """
        config = SnowflakeConfig()

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the current weather in a given location",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "location": {
                                "type": "string",
                                "description": "The city and state, e.g. San Francisco, CA",
                            },
                            "unit": {
                                "type": "string",
                                "enum": ["celsius", "fahrenheit"],
                            },
                        },
                        "required": ["location"],
                    },
                },
            }
        ]

        optional_params = {"tools": tools}

        transformed_request = config.transform_request(
            model="llama3.1-70b",
            messages=[{"role": "user", "content": "What's the weather?"}],
            optional_params=optional_params,
            litellm_params={},
            headers={},
        )

        assert "tools" in transformed_request
        assert len(transformed_request["tools"]) == 1
        assert transformed_request["tools"] == tools
        assert "tool_spec" not in json.dumps(transformed_request)

    def test_transform_request_with_tool_choice(self):
        """
        Test that OpenAI tool_choice format is passed through as-is to the native endpoint.
        """
        config = SnowflakeConfig()

        tool_choice = {"type": "function", "function": {"name": "get_weather"}}

        optional_params = {"tool_choice": tool_choice}

        transformed_request = config.transform_request(
            model="llama3.1-70b",
            messages=[{"role": "user", "content": "What's the weather?"}],
            optional_params=optional_params,
            litellm_params={},
            headers={},
        )

        assert "tool_choice" in transformed_request
        assert transformed_request["tool_choice"] == tool_choice

    def test_transform_request_with_string_tool_choice(self):
        """
        Test that string tool_choice values are passed through as-is to the native endpoint.

        The native /chat/completions endpoint accepts OpenAI-style string
        tool_choice values directly ("auto", "required", "none").
        """
        config = SnowflakeConfig()

        for value in ["auto", "required", "none"]:
            optional_params = {"tool_choice": value}

            transformed_request = config.transform_request(
                model="llama3.1-70b",
                messages=[{"role": "user", "content": "Test"}],
                optional_params=optional_params,
                litellm_params={},
                headers={},
            )

            assert transformed_request["tool_choice"] == value, (
                f"tool_choice='{value}' should pass through unchanged, "
                f"got {transformed_request['tool_choice']}"
            )

    def test_transform_response_with_tool_calls(self):
        """
        Test that standard OpenAI tool_calls response format is parsed correctly.

        The native /chat/completions endpoint returns standard OpenAI format.
        """
        config = SnowflakeConfig()

        mock_response = {
            "id": "chatcmpl-123",
            "object": "chat.completion",
            "model": "llama3.1-70b",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_abc123",
                                "type": "function",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": json.dumps({"location": "Paris, France", "unit": "celsius"}),
                                },
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
        }

        response = httpx.Response(
            status_code=200,
            json=mock_response,
            headers={"Content-Type": "application/json"},
        )

        model_response = ModelResponse(
            choices=[litellm.Choices(index=0, message=litellm.Message())]
        )

        logging_obj = MagicMock()

        result = config.transform_response(
            model="llama3.1-70b",
            raw_response=response,
            model_response=model_response,
            logging_obj=logging_obj,
            request_data={},
            messages=[],
            optional_params={},
            litellm_params={},
            encoding={},
        )

        assert isinstance(result, ModelResponse)
        assert len(result.choices) == 1

        message = result.choices[0].message
        assert message.tool_calls is not None
        assert len(message.tool_calls) == 1

        tool_call = message.tool_calls[0]
        assert tool_call.id == "call_abc123"
        assert tool_call.type == "function"
        assert tool_call.function.name == "get_weather"

        arguments = json.loads(tool_call.function.arguments)
        assert arguments["location"] == "Paris, France"
        assert arguments["unit"] == "celsius"

    def test_transform_response_with_mixed_content(self):
        """
        Test that responses with both text content and tool calls are parsed correctly.
        """
        config = SnowflakeConfig()

        mock_response = {
            "id": "chatcmpl-456",
            "object": "chat.completion",
            "model": "llama3.1-70b",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "Let me check the weather for you.",
                        "tool_calls": [
                            {
                                "id": "call_xyz789",
                                "type": "function",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": json.dumps({"location": "Tokyo, Japan"}),
                                },
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 15, "completion_tokens": 25, "total_tokens": 40},
        }

        response = httpx.Response(
            status_code=200,
            json=mock_response,
            headers={"Content-Type": "application/json"},
        )

        model_response = ModelResponse(
            choices=[litellm.Choices(index=0, message=litellm.Message())]
        )

        logging_obj = MagicMock()

        result = config.transform_response(
            model="llama3.1-70b",
            raw_response=response,
            model_response=model_response,
            logging_obj=logging_obj,
            request_data={},
            messages=[],
            optional_params={},
            litellm_params={},
            encoding={},
        )

        message = result.choices[0].message
        assert message.content == "Let me check the weather for you."
        assert len(message.tool_calls) == 1
        assert message.tool_calls[0].function.name == "get_weather"

    def test_transform_response_without_tool_calls(self):
        """
        Test that regular text responses (without tools) work correctly.
        """
        config = SnowflakeConfig()

        # Mock Snowflake response without tool calls (standard response)
        mock_snowflake_response = {
            "choices": [
                {
                    "message": {
                        "content": "Hello! I'm doing well, thank you for asking.",
                        "role": "assistant",
                    }
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 15, "total_tokens": 25},
        }

        response = httpx.Response(
            status_code=200,
            json=mock_snowflake_response,
            headers={"Content-Type": "application/json"},
        )

        model_response = ModelResponse(
            choices=[litellm.Choices(index=0, message=litellm.Message())]
        )

        logging_obj = MagicMock()

        result = config.transform_response(
            model="mistral-7b",
            raw_response=response,
            model_response=model_response,
            logging_obj=logging_obj,
            request_data={},
            messages=[],
            optional_params={},
            litellm_params={},
            encoding={},
        )

        # Verify standard response works
        assert isinstance(result, ModelResponse)
        assert (
            result.choices[0].message.content
            == "Hello! I'm doing well, thank you for asking."
        )

    def test_get_supported_openai_params_includes_tools(self):
        """
        Test that tools and tool_choice are in supported params.
        """
        config = SnowflakeConfig()
        supported_params = config.get_supported_openai_params("llama3.1-70b")

        assert "tools" in supported_params
        assert "tool_choice" in supported_params
        assert "temperature" in supported_params
        assert "max_tokens" in supported_params


class TestSnowflakeCacheControlNormalization:
    """
    Cortex's Messages API only supports cache_control: {"type": "ephemeral"}
    with a fixed 5-minute TTL — no `ttl` override field. Clients built against
    Anthropic's native API (e.g. Claude Code) send an extra `ttl` key, which
    must be stripped before forwarding to Cortex or the cache_control block is
    silently ignored.
    """

    def test_system_cache_control_ttl_is_stripped(self):
        config = SnowflakeConfig()

        messages = [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a helpful assistant.",
                        "cache_control": {"type": "ephemeral", "ttl": "1h"},
                    }
                ],
            },
            {"role": "user", "content": "hi"},
        ]

        body = config.transform_request(
            model="snowflake/claude-sonnet-5",
            messages=messages,
            optional_params={"max_tokens": 100},
            litellm_params={},
            headers={},
        )

        assert body["system"] == [
            {
                "type": "text",
                "text": "You are a helpful assistant.",
                "cache_control": {"type": "ephemeral"},
            }
        ]

    def test_passthrough_system_cache_control_ttl_is_stripped(self):
        """system passed as a top-level optional_param (native Anthropic passthrough path)."""
        config = SnowflakeConfig()

        body = config.transform_request(
            model="snowflake/claude-sonnet-5",
            messages=[{"role": "user", "content": "hi"}],
            optional_params={
                "max_tokens": 100,
                "system": [
                    {
                        "type": "text",
                        "text": "Big system prompt",
                        "cache_control": {"type": "ephemeral", "ttl": "1h"},
                    }
                ],
            },
            litellm_params={},
            headers={},
        )

        assert body["system"][0]["cache_control"] == {"type": "ephemeral"}
        assert "ttl" not in body["system"][0]["cache_control"]

    def test_message_content_block_cache_control_ttl_is_stripped(self):
        config = SnowflakeConfig()

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "hi",
                        "cache_control": {"type": "ephemeral", "ttl": "1h"},
                    }
                ],
            }
        ]

        body = config.transform_request(
            model="snowflake/claude-sonnet-5",
            messages=messages,
            optional_params={"max_tokens": 100},
            litellm_params={},
            headers={},
        )

        cache_control = body["messages"][0]["content"][0]["cache_control"]
        assert cache_control == {"type": "ephemeral"}

    def test_no_cache_control_is_a_noop(self):
        """Requests without cache_control transform exactly as before."""
        config = SnowflakeConfig()

        messages = [
            {"role": "system", "content": "hi"},
            {"role": "user", "content": "the capital of France"},
        ]

        body = config.transform_request(
            model="snowflake/claude-sonnet-5",
            messages=messages,
            optional_params={"max_tokens": 100},
            litellm_params={},
            headers={},
        )

        assert body["system"] == [{"type": "text", "text": "hi"}]
        assert body["messages"] == [{"role": "user", "content": "the capital of France"}]

    def test_tool_schema_field_named_cache_control_is_untouched(self):
        """
        Normalization must not recurse into tool input_schema — a tool
        parameter that happens to be named `cache_control` (e.g. exposing a
        cache_control knob as part of its own JSON Schema) must keep its
        description/enum/nested properties intact.
        """
        config = SnowflakeConfig()

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "configure_cache",
                    "description": "Configure caching behavior",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "cache_control": {
                                "type": "object",
                                "description": "Arbitrary caller-supplied cache settings",
                                "properties": {
                                    "type": {"type": "string", "enum": ["ephemeral", "none"]},
                                    "ttl": {"type": "string"},
                                },
                            }
                        },
                        "required": ["cache_control"],
                    },
                },
            }
        ]

        body = config.transform_request(
            model="snowflake/claude-sonnet-5",
            messages=[{"role": "user", "content": "hi"}],
            optional_params={"max_tokens": 100, "tools": tools},
            litellm_params={},
            headers={},
        )

        schema_param = body["tools"][0]["input_schema"]["properties"]["cache_control"]
        assert schema_param["description"] == "Arbitrary caller-supplied cache settings"
        assert schema_param["properties"]["type"]["enum"] == ["ephemeral", "none"]
        assert "ttl" in schema_param["properties"]

    def test_extra_body_messages_override_is_still_normalized(self):
        """
        extra_body is merged into `body` after `messages` is set from the
        transformed conversation — an extra_body override of `messages` must
        not bypass cache_control sanitization.
        """
        config = SnowflakeConfig()

        override_messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "overridden",
                        "cache_control": {"type": "ephemeral", "ttl": "1h"},
                    }
                ],
            }
        ]

        body = config.transform_request(
            model="snowflake/claude-sonnet-5",
            messages=[{"role": "user", "content": "original"}],
            optional_params={"max_tokens": 100, "extra_body": {"messages": override_messages}},
            litellm_params={},
            headers={},
        )

        assert body["messages"][0]["content"][0]["text"] == "overridden"
        assert body["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}


class TestSnowflakeImageTransformation:
    """
    Cortex's Messages API only accepts images as a `source` block
    ({"type": "image", "source": {"type": "base64", "media_type": ..., "data": ...}}) —
    not the OpenAI-style `image_url` data-URI block that LiteLLM's Anthropic
    pass-through adapter normalizes native Anthropic image blocks (e.g. from
    Claude Code) into internally. Forwarding image_url blocks causes Cortex to
    reject the request with "invalid request parameters".

    Ref: https://docs.snowflake.com/en/user-guide/snowflake-cortex/cortex-rest-api#image-input
    """

    def test_image_url_block_is_converted_to_anthropic_source(self):
        config = SnowflakeConfig()

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is in this image?"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,ZmFrZS1wbmctYnl0ZXM="},
                    },
                ],
            }
        ]

        body = config.transform_request(
            model="snowflake/claude-sonnet-5",
            messages=messages,
            optional_params={"max_tokens": 100},
            litellm_params={},
            headers={},
        )

        image_block = body["messages"][0]["content"][1]
        assert image_block == {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/png",
                "data": "ZmFrZS1wbmctYnl0ZXM=",
            },
        }

    def test_image_url_block_preserves_cache_control(self):
        config = SnowflakeConfig()

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/jpeg;base64,ZmFrZS1qcGVnLWJ5dGVz"},
                        "cache_control": {"type": "ephemeral", "ttl": "1h"},
                    },
                ],
            }
        ]

        body = config.transform_request(
            model="snowflake/claude-sonnet-5",
            messages=messages,
            optional_params={"max_tokens": 100},
            litellm_params={},
            headers={},
        )

        image_block = body["messages"][0]["content"][0]
        assert image_block["type"] == "image"
        assert image_block["source"] == {
            "type": "base64",
            "media_type": "image/jpeg",
            "data": "ZmFrZS1qcGVnLWJ5dGVz",
        }
        # Normalized alongside every other content block's cache_control (ttl stripped).
        assert image_block["cache_control"] == {"type": "ephemeral"}

    def test_text_only_content_is_a_noop(self):
        """Requests without image content transform exactly as before."""
        config = SnowflakeConfig()

        body = config.transform_request(
            model="snowflake/claude-sonnet-5",
            messages=[{"role": "user", "content": "hello there"}],
            optional_params={"max_tokens": 100},
            litellm_params={},
            headers={},
        )

        assert body["messages"] == [{"role": "user", "content": "hello there"}]

    def test_multiple_image_url_blocks_are_all_converted(self):
        """
        A single message can carry several images (e.g. comparing two screenshots).
        Each image_url block must be converted independently, in place, preserving
        order and each block's own media_type / cache_control.
        """
        config = SnowflakeConfig()

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "compare these"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,aW1hZ2Utb25l"}},
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,aW1hZ2UtdHdv"}},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/webp;base64,aW1hZ2UtdGhyZWU="},
                        "cache_control": {"type": "ephemeral"},
                    },
                    {"type": "text", "text": "which is newer?"},
                ],
            }
        ]

        body = config.transform_request(
            model="snowflake/claude-sonnet-5",
            messages=messages,
            optional_params={"max_tokens": 100},
            litellm_params={},
            headers={},
        )

        content = body["messages"][0]["content"]
        assert [b["type"] for b in content] == ["text", "image", "image", "image", "text"]
        assert content[1]["source"] == {"type": "base64", "media_type": "image/png", "data": "aW1hZ2Utb25l"}
        assert content[2]["source"] == {"type": "base64", "media_type": "image/jpeg", "data": "aW1hZ2UtdHdv"}
        assert content[3]["source"] == {
            "type": "base64",
            "media_type": "image/webp",
            "data": "aW1hZ2UtdGhyZWU=",
        }
        assert content[3]["cache_control"] == {"type": "ephemeral"}
        assert "cache_control" not in content[1]
        assert "cache_control" not in content[2]


class TestSnowflakeToolResultImageTransformation:
    """
    When a tool (e.g. Claude Code's Read) returns an image, Claude Code sends a native
    Anthropic tool_result whose content is [{"type": "image", "source": {...}}]. LiteLLM's
    Anthropic pass-through adapter flattens that into an OpenAI `tool` message: a single
    image becomes a bare `data:<media_type>;base64,<data>` string, and a multi-part result
    becomes a list of OpenAI content blocks.

    Cortex's Messages API follows the Anthropic spec, where an image tool result must be an
    image/source content block. Forwarding the data-URI string verbatim (or json.dumps'ing
    the block list) makes Cortex read the image as literal text, so the model can't see it.

    Ref: https://docs.snowflake.com/en/user-guide/snowflake-cortex/cortex-rest-api#image-input
    """

    def _tool_conversation(self, tool_content):
        return [
            {"role": "user", "content": "read the image"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "toolu_repro_01",
                        "type": "function",
                        "function": {"name": "Read", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "toolu_repro_01", "content": tool_content},
        ]

    def _tool_result_block(self, body):
        for msg in body["messages"]:
            content = msg.get("content")
            if isinstance(content, list) and content and content[0].get("type") == "tool_result":
                return content[0]
        raise AssertionError("no tool_result block found in transformed messages")

    def test_single_image_tool_result_string_becomes_image_source(self):
        """
        A single-image tool_result is flattened by the adapter into a bare data-URI string.
        It must be turned back into an image/source content block, not forwarded as text.
        """
        config = SnowflakeConfig()

        body = config.transform_request(
            model="snowflake/claude-sonnet-5",
            messages=self._tool_conversation("data:image/png;base64,ZmFrZS1wbmctYnl0ZXM="),
            optional_params={"max_tokens": 100},
            litellm_params={},
            headers={},
        )

        tool_result = self._tool_result_block(body)
        assert tool_result["tool_use_id"] == "toolu_repro_01"
        assert tool_result["content"] == [
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": "ZmFrZS1wbmctYnl0ZXM=",
                },
            }
        ]

    def test_multi_part_tool_result_list_converts_each_block(self):
        """
        A tool_result with text + image arrives from the adapter as a list of OpenAI blocks.
        Each block must be converted independently: text passthrough, image_url -> image/source.
        The whole list must never be json.dumps'd into a single text blob.
        """
        config = SnowflakeConfig()

        tool_content = [
            {"type": "text", "text": "here is the file"},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,aW1hZ2UtYnl0ZXM="}},
        ]
        body = config.transform_request(
            model="snowflake/claude-sonnet-5",
            messages=self._tool_conversation(tool_content),
            optional_params={"max_tokens": 100},
            litellm_params={},
            headers={},
        )

        tool_result = self._tool_result_block(body)
        assert tool_result["content"] == [
            {"type": "text", "text": "here is the file"},
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/jpeg",
                    "data": "aW1hZ2UtYnl0ZXM=",
                },
            },
        ]

    def test_plain_text_tool_result_stays_a_string(self):
        """
        A normal (non-image) text tool_result is the idiomatic bare-string Anthropic shape
        and must pass through unchanged — not get wrapped in a content-block list, and not
        get mistaken for a data URI.
        """
        config = SnowflakeConfig()

        body = config.transform_request(
            model="snowflake/claude-sonnet-5",
            messages=self._tool_conversation("15 degrees Celsius, sunny"),
            optional_params={"max_tokens": 100},
            litellm_params={},
            headers={},
        )

        tool_result = self._tool_result_block(body)
        assert tool_result["content"] == "15 degrees Celsius, sunny"


class TestSnowFlakeCompletion:
    model_name = "mistral"

    messages = [
        {"role": "system", "content": "hi"},
        {"role": "user", "content": "the capital of France"},
    ]

    response = {
        "choices": [
            {
                "message": {
                    "content": "Paris",
                    "content_list": [{"type": "text", "text": "Paris"}],
                }
            }
        ],
        "usage": {"prompt_tokens": 16, "completion_tokens": 18, "total_tokens": 34},
    }

    @patch("litellm.llms.custom_httpx.http_handler.HTTPHandler.post")
    def test_snowflake_jwt_account_id(self, mock_post):
        mock_post().json.return_value = copy.deepcopy(self.response)

        response = litellm.completion(
            f"snowflake/{self.model_name}",
            messages=self.messages,
            api_key="00000",
            account_id="AAAA-BBBB",
        )
        assert len(response.choices) == 1
        assert response.choices[0]["message"].content == "Paris"

        # check request
        post_kwargs = mock_post.call_args_list[-1][1]
        body = json.loads(post_kwargs["data"])
        assert body["model"] == self.model_name
        assert "the capital of France" in str(body["messages"])

        # JWT key was used
        assert "00000" in post_kwargs["headers"]["Authorization"]
        # account id was used
        assert "AAAA-BBBB" in post_kwargs["url"]
        # uses native endpoint
        assert post_kwargs["url"].endswith("cortex/v1/chat/completions")

    @patch("litellm.llms.custom_httpx.http_handler.HTTPHandler.post")
    def test_snowflake_pat_key_account_id(self, mock_post):
        mock_post().json.return_value = copy.deepcopy(self.response)

        response = litellm.completion(
            f"snowflake/{self.model_name}",
            messages=self.messages,
            api_key="pat/xxxxx",
            account_id="AAAA-BBBB",
        )
        assert len(response.choices) == 1
        assert response.choices[0]["message"].content == "Paris"

        # PAT key was used
        post_kwargs = mock_post.call_args_list[-1][1]
        assert "xxxxx" in post_kwargs["headers"]["Authorization"]
        assert (
            post_kwargs["headers"]["X-Snowflake-Authorization-Token-Type"]
            == "PROGRAMMATIC_ACCESS_TOKEN"
        )

        # account id was used
        assert "AAAA-BBBB" in post_kwargs["url"]

    @patch("litellm.llms.custom_httpx.http_handler.HTTPHandler.post")
    def test_snowflake_env(self, mock_post):
        mock_post().json.return_value = copy.deepcopy(self.response)

        os.environ["SNOWFLAKE_ACCOUNT_ID"] = "AAAA-BBBB"
        os.environ["SNOWFLAKE_JWT"] = "00000"

        response = litellm.completion(
            f"snowflake/{self.model_name}",
            messages=self.messages,
        )

        assert len(response.choices) == 1
        assert response.choices[0]["message"].content == "Paris"

        # JWT key was used
        post_kwargs = mock_post.call_args_list[-1][1]
        assert "00000" in post_kwargs["headers"]["Authorization"]
        # account id was used
        assert "AAAA-BBBB" in post_kwargs["url"]

        os.environ.pop("SNOWFLAKE_ACCOUNT_ID", None)
        os.environ.pop("SNOWFLAKE_JWT", None)


FAKE_API_BASE = "https://fake-snowflake.example.com/api/v2/cortex/inference:chat"


def _make_mock_response(json_data: Dict[str, Any]) -> MagicMock:
    mock = MagicMock(spec=httpx.Response)
    mock.status_code = 200
    mock.headers = {"content-type": "application/json"}
    mock.json.return_value = json_data
    mock.text = json.dumps(json_data)
    return mock


def _chat_response() -> Dict[str, Any]:
    return {
        "id": "chatcmpl-snowflake-123",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "mistral-7b",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "The sky above is painted blue,\nWith clouds of white and morning dew.",
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 30,
            "total_tokens": 40,
        },
    }


def _streaming_chunks() -> List[str]:
    base = {
        "id": "chatcmpl-snowflake-stream-123",
        "object": "chat.completion.chunk",
        "created": 1700000000,
        "model": "mistral-7b",
    }
    deltas = [
        {"role": "assistant", "content": "The"},
        {"content": " sky"},
        {"content": " is blue"},
    ]
    chunks = []
    for i, delta in enumerate(deltas):
        finish = "stop" if i == len(deltas) - 1 else None
        chunks.append(
            json.dumps(
                {
                    **base,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                }
            )
        )
    return chunks


class TestSnowflakeChatCompletion:
    """End-to-end chat completion tests (mocked HTTP)."""

    messages = [{"role": "user", "content": "Write me a poem about the blue sky"}]

    @pytest.mark.parametrize("sync_mode", [True, False])
    def test_chat_completion_snowflake(self, sync_mode):
        mock_resp = _make_mock_response(_chat_response())

        if sync_mode:
            with patch.object(HTTPHandler, "post", return_value=mock_resp) as mock_post:
                response = completion(
                    model="snowflake/mistral-7b",
                    messages=self.messages,
                    api_key="fake-jwt",
                    account_id="FAKE-ACCOUNT",
                    api_base=FAKE_API_BASE,
                )
                mock_post.assert_called_once()
        else:
            with patch.object(
                AsyncHTTPHandler, "post", new_callable=AsyncMock, return_value=mock_resp
            ) as mock_post:
                response = asyncio.run(
                    acompletion(
                        model="snowflake/mistral-7b",
                        messages=self.messages,
                        api_key="fake-jwt",
                        account_id="FAKE-ACCOUNT",
                        api_base=FAKE_API_BASE,
                    )
                )
                mock_post.assert_called_once()

        assert response is not None
        assert response.choices[0].message.content is not None
        assert "sky" in response.choices[0].message.content.lower()
        assert response.usage.prompt_tokens == 10
        assert response.usage.completion_tokens == 30

    @pytest.mark.parametrize("sync_mode", [True, False])
    def test_chat_completion_snowflake_stream(self, sync_mode):
        raw_chunks = _streaming_chunks()

        if sync_mode:

            def _iter_lines():
                for chunk in raw_chunks:
                    yield f"data: {chunk}"
                yield "data: [DONE]"

            mock_resp = MagicMock()
            mock_resp.iter_lines.return_value = _iter_lines()
            mock_resp.status_code = 200
            mock_resp.headers = {"content-type": "text/event-stream"}

            with patch.object(HTTPHandler, "post", return_value=mock_resp) as mock_post:
                response = completion(
                    model="snowflake/mistral-7b",
                    messages=self.messages,
                    max_tokens=100,
                    stream=True,
                    api_key="fake-jwt",
                    account_id="FAKE-ACCOUNT",
                    api_base=FAKE_API_BASE,
                )
                chunks_received = list(response)
                mock_post.assert_called_once()
        else:

            async def _aiter_lines():
                for chunk in raw_chunks:
                    yield f"data: {chunk}"
                yield "data: [DONE]"

            mock_resp = MagicMock()
            mock_resp.aiter_lines.return_value = _aiter_lines()
            mock_resp.status_code = 200
            mock_resp.headers = {"content-type": "text/event-stream"}

            async def _run():
                with patch.object(
                    AsyncHTTPHandler,
                    "post",
                    new_callable=AsyncMock,
                    return_value=mock_resp,
                ) as mock_post:
                    resp = await acompletion(
                        model="snowflake/mistral-7b",
                        messages=self.messages,
                        max_tokens=100,
                        stream=True,
                        api_key="fake-jwt",
                        account_id="FAKE-ACCOUNT",
                        api_base=FAKE_API_BASE,
                    )
                    received = []
                    async for chunk in resp:
                        received.append(chunk)
                    mock_post.assert_called_once()
                    return received

            chunks_received = asyncio.run(_run())

        assert len(chunks_received) > 0
        content = "".join(
            c.choices[0].delta.content
            for c in chunks_received
            if c.choices[0].delta.content
        )
