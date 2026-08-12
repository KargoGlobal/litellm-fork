"""
Snowflake Cortex REST API — Chat Transformation

Routes to native Cortex REST API endpoints based on model:
  - Claude models → POST /api/v2/cortex/v1/messages (Anthropic format)
  - All other models → POST /api/v2/cortex/v1/chat/completions (OpenAI format)

Ref: https://docs.snowflake.com/en/user-guide/snowflake-cortex/cortex-rest-api
"""

import json
import logging
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union

import httpx

logger = logging.getLogger(__name__)

from litellm.litellm_core_utils.prompt_templates.factory import (
    convert_to_anthropic_image_obj,
)
from litellm.types.llms.openai import AllMessageValues, ChatCompletionToolCallChunk
from litellm.types.utils import (
    ChatCompletionMessageToolCall,
    ChatCompletionUsageBlock,
    Choices,
    Function,
    GenericStreamingChunk,
    Message,
    ModelResponse,
    Usage,
)

from ...base_llm.base_model_iterator import BaseModelResponseIterator
from ...openai_like.chat.transformation import OpenAIGPTConfig
from ..utils import SnowflakeBaseConfig

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as _LiteLLMLoggingObj

    LiteLLMLoggingObj = _LiteLLMLoggingObj
else:
    LiteLLMLoggingObj = Any

ANTHROPIC_VERSION = "2023-06-01"

_CLAUDE_MODEL_PREFIXES = (
    "claude-",
    "claude_",
)


def _is_claude_model(model: str) -> bool:
    """Return True if model name (after stripping snowflake/ prefix) is a Claude model."""
    name = model.lower().removeprefix("snowflake/")
    return any(name.startswith(p) for p in _CLAUDE_MODEL_PREFIXES)


def _supports_thinking(model: str) -> bool:
    """Return True if the model supports adaptive/extended thinking (Claude 4-6+)."""
    name = model.lower().removeprefix("snowflake/")
    return "-4-6" in name or "-4.6" in name


def _strip_ttl_from_cache_control(block: Dict) -> Dict:
    """
    Cortex's Messages API only supports cache_control: {"type": "ephemeral"}
    with a fixed 5-minute TTL — there is no `ttl` override field like
    Anthropic's native API. Clients built against the native API (e.g. Claude
    Code) send cache_control: {"type": "ephemeral", "ttl": "1h"}; forwarding
    that extra field to Cortex causes the block to be silently ignored,
    defeating caching on every request.

    Only rewrites a block's own top-level `cache_control` field — does not
    recurse into the rest of the block, so unrelated nested data (e.g. a tool
    parameter literally named `cache_control` inside `input_schema`) is left
    untouched.

    Ref: https://docs.snowflake.com/en/user-guide/snowflake-cortex/cortex-llm-rest-api#prompt-caching
    """
    cache_control = block.get("cache_control")
    if not isinstance(cache_control, dict):
        return block
    return {**block, "cache_control": {"type": cache_control.get("type", "ephemeral")}}


def _normalize_content_blocks(blocks: Any) -> Any:
    """Apply _strip_ttl_from_cache_control to each block in a content-block list."""
    if not isinstance(blocks, list):
        return blocks
    return [_strip_ttl_from_cache_control(b) if isinstance(b, dict) else b for b in blocks]


def _normalize_messages_cache_control(messages: List[Dict]) -> List[Dict]:
    """Normalize cache_control on each message's content blocks, leaving tool_use/tool_result inputs untouched."""
    normalized = []
    for msg in messages:
        content = msg.get("content") if isinstance(msg, dict) else None
        if isinstance(content, list):
            msg = {**msg, "content": _normalize_content_blocks(content)}
        normalized.append(msg)
    return normalized


def _convert_image_url_block_to_anthropic(block: Dict) -> Dict:
    """Convert a single OpenAI-style image_url content block to Anthropic's image/source format."""
    image_url = block.get("image_url")
    url = image_url.get("url") if isinstance(image_url, dict) else image_url
    if not isinstance(url, str) or not url:
        return block

    image_chunk = convert_to_anthropic_image_obj(openai_image_url=url, format=None)
    converted: Dict[str, Any] = {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": image_chunk["media_type"],
            "data": image_chunk["data"],
        },
    }
    if "cache_control" in block:
        converted["cache_control"] = block["cache_control"]
    return converted


def _convert_image_url_blocks_to_anthropic(content: Any) -> Any:
    """
    Convert OpenAI-style image_url content blocks back to Anthropic's image/source format.

    LiteLLM's Anthropic pass-through adapter normalizes inbound Anthropic image/source
    blocks (e.g. from Claude Code) into OpenAI-style image_url blocks with a data URI so
    the request can flow through the generic litellm.acompletion() path. Cortex's Messages
    API only accepts the native image/source format — forwarding image_url blocks causes
    Cortex to reject the request with "invalid request parameters".

    Ref: https://docs.snowflake.com/en/user-guide/snowflake-cortex/cortex-rest-api#image-input
    """
    if not isinstance(content, list):
        return content
    return [
        _convert_image_url_block_to_anthropic(b) if isinstance(b, dict) and b.get("type") == "image_url" else b
        for b in content
    ]


def _convert_tool_result_content_to_anthropic(content: Any) -> Any:
    """
    Build Anthropic tool_result `content` from the OpenAI-format value the pass-through
    adapter produced.

    A `tool_result` carrying a single image is flattened by the adapter into a bare
    `data:<media_type>;base64,<data>` string (see AnthropicAdapter's single-item image
    branch), and a multi-part result becomes a list of OpenAI content blocks. Cortex's
    Messages API follows the Anthropic spec, where an image result must be an image/source
    content block — a data-URI string is read as literal text and the image is lost.

    - a `data:image/...;base64,...` string -> `[{"type": "image", "source": {...}}]`
    - a list of OpenAI content blocks -> each block converted (text passthrough,
      image_url -> image/source)
    - any other plain string (a normal text result) -> returned unchanged, which is the
      idiomatic Anthropic shape for text tool results
    - any other value (e.g. a dict of structured tool output) -> JSON-serialized to a string

    Ref: https://docs.snowflake.com/en/user-guide/snowflake-cortex/cortex-rest-api#image-input
    """
    if isinstance(content, str):
        if content.startswith("data:image/"):
            return [_convert_image_url_block_to_anthropic({"type": "image_url", "image_url": {"url": content}})]
        return content
    if isinstance(content, list):
        return _convert_image_url_blocks_to_anthropic(content)
    return json.dumps(content)


def _normalize_tools_cache_control(tools: Any) -> Any:
    """Normalize a tool's own top-level cache_control breakpoint without descending into input_schema."""
    if not isinstance(tools, list):
        return tools
    return [_strip_ttl_from_cache_control(t) if isinstance(t, dict) else t for t in tools]


class SnowflakeConfig(SnowflakeBaseConfig, OpenAIGPTConfig):
    """
    Snowflake Cortex REST API — unified provider.

    Auto-routes based on model name:
      - Claude models → /api/v2/cortex/v1/messages (Anthropic Messages format)
      - All others   → /api/v2/cortex/v1/chat/completions (OpenAI format)

    Auth:
        PAT:  api_key="pat/<token>"  →  X-Snowflake-Authorization-Token-Type: PROGRAMMATIC_ACCESS_TOKEN
        JWT:  api_key="<jwt>"        →  X-Snowflake-Authorization-Token-Type: KEYPAIR_JWT
    """

    @classmethod
    def get_config(cls):
        return super().get_config()

    def get_supported_openai_params(self, model: str) -> List[str]:
        params = [
            "temperature",
            "max_tokens",
            "max_completion_tokens",
            "top_p",
            "stream",
            "tools",
            "tool_choice",
        ]
        if _is_claude_model(model):
            params.append("thinking")
        return params

    def get_complete_url(
        self,
        api_base: Optional[str],
        api_key: Optional[str],
        model: str,
        optional_params: dict,
        litellm_params: dict,
        stream: Optional[bool] = None,
    ) -> str:
        api_base = self._get_api_base(api_base, optional_params)
        if _is_claude_model(model):
            return f"{api_base}/cortex/v1/messages"
        return f"{api_base}/cortex/v1/chat/completions"

    def validate_environment(
        self,
        headers: dict,
        model: str,
        messages: List[AllMessageValues],
        optional_params: dict,
        litellm_params: dict,
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
    ) -> dict:
        headers = super().validate_environment(
            headers=headers,
            model=model,
            messages=messages,
            optional_params=optional_params,
            litellm_params=litellm_params,
            api_key=api_key,
            api_base=api_base,
        )
        if _is_claude_model(model):
            headers["anthropic-version"] = ANTHROPIC_VERSION
        return headers

    def _clean_input_schema(self, schema: Dict) -> Dict:
        """Strip $schema — Cortex passes it to the model which then tries to emit it as a field."""
        return {k: v for k, v in schema.items() if k != "$schema"}

    def _transform_tools_to_anthropic(self, tools: List[Dict]) -> List[Dict]:
        """
        Convert tools from OpenAI format to Anthropic format.

        OpenAI: {"type": "function", "function": {"name": ..., "parameters": {...}}}
        Anthropic: {"name": ..., "description": ..., "input_schema": {...}}
        """
        anthropic_tools = []
        for tool in tools:
            if tool.get("type") == "function" and "function" in tool:
                func = tool["function"]
                anthropic_tool: Dict[str, Any] = {
                    "name": func.get("name", ""),
                }
                if "description" in func:
                    anthropic_tool["description"] = func["description"]
                if "parameters" in func:
                    anthropic_tool["input_schema"] = self._clean_input_schema(func["parameters"])
                else:
                    anthropic_tool["input_schema"] = {
                        "type": "object",
                        "properties": {},
                    }
                anthropic_tools.append(anthropic_tool)
            else:
                # Already Anthropic-format tool — still clean input_schema if present
                if "input_schema" in tool:
                    tool = {**tool, "input_schema": self._clean_input_schema(tool["input_schema"])}
                anthropic_tools.append(tool)
        return anthropic_tools

    def _extract_system_and_messages(
        self, messages: List[AllMessageValues]
    ) -> tuple[Optional[Union[str, List[Dict]]], List[Dict]]:
        """
        Split messages into system prompt and conversation turns for Anthropic format.

        - system messages → collected as content blocks (preserves guardrail prompts
          and cache_control breakpoints, normalized for Cortex — see
          _normalize_cache_control)
        - assistant messages with tool_calls → tool_use content blocks
        - tool role messages → user role with tool_result content blocks
        """
        system_blocks: List[Dict] = []
        conversation: List[Dict] = []

        for msg in messages:
            if isinstance(msg, dict):
                role = msg.get("role", "")
                content: Any = msg.get("content", "")
            else:
                role = getattr(msg, "role", "")
                content = getattr(msg, "content", "")

            if role == "system":
                if isinstance(content, str) and content:
                    system_blocks.append({"type": "text", "text": content})
                elif isinstance(content, list):
                    for block in content:
                        if not isinstance(block, dict) or block.get("type") != "text":
                            continue
                        system_block = {"type": "text", "text": block.get("text", "")}
                        if "cache_control" in block:
                            system_block["cache_control"] = block["cache_control"]
                        system_blocks.append(system_block)
            elif role == "assistant":
                tool_calls = msg.get("tool_calls") if isinstance(msg, dict) else getattr(msg, "tool_calls", None)
                if tool_calls:  # type: ignore[truthy-bool]
                    content_blocks: List[Dict[str, Any]] = []
                    if content:
                        content_blocks.append({"type": "text", "text": content})
                    for tc in tool_calls:  # type: ignore[attr-defined]
                        func = tc.get("function", {}) if isinstance(tc, dict) else getattr(tc, "function", {})
                        tc_id = tc.get("id", "") if isinstance(tc, dict) else getattr(tc, "id", "")
                        func_name = func.get("name", "") if isinstance(func, dict) else getattr(func, "name", "")
                        func_args = (
                            func.get("arguments", "{}") if isinstance(func, dict) else getattr(func, "arguments", "{}")
                        )
                        try:
                            input_data = json.loads(func_args) if isinstance(func_args, str) else func_args
                        except (json.JSONDecodeError, TypeError):
                            input_data = {}
                        content_blocks.append(
                            {
                                "type": "tool_use",
                                "id": tc_id,
                                "name": func_name,
                                "input": input_data,
                            }
                        )
                    conversation.append({"role": "assistant", "content": content_blocks})
                else:
                    conversation.append({"role": "assistant", "content": content})
            elif role == "tool":
                tool_call_id = (
                    msg.get("tool_call_id", "") if isinstance(msg, dict) else getattr(msg, "tool_call_id", "")
                )
                tool_content = _convert_tool_result_content_to_anthropic(content)
                tool_result_block = {
                    "type": "tool_result",
                    "tool_use_id": tool_call_id,
                    "content": tool_content,
                }
                if (
                    conversation
                    and conversation[-1]["role"] == "user"
                    and isinstance(conversation[-1]["content"], list)
                    and conversation[-1]["content"]
                    and conversation[-1]["content"][0].get("type") == "tool_result"
                ):
                    conversation[-1]["content"].append(tool_result_block)
                else:
                    conversation.append({"role": "user", "content": [tool_result_block]})
            else:
                conversation.append({"role": role, "content": _convert_image_url_blocks_to_anthropic(content)})

        system: Optional[List[Dict]] = system_blocks if system_blocks else None
        return system, conversation

    def transform_request(
        self,
        model: str,
        messages: List[AllMessageValues],
        optional_params: dict,
        litellm_params: dict,
        headers: dict,
    ) -> dict:
        stream: bool = optional_params.pop("stream", False) or False
        extra_body = optional_params.pop("extra_body", {})

        if _is_claude_model(model):
            return self._transform_request_anthropic(model, messages, optional_params, stream, extra_body)
        return self._transform_request_openai(model, messages, optional_params, stream, extra_body)

    def _transform_request_openai(
        self,
        model: str,
        messages: List[AllMessageValues],
        optional_params: dict,
        stream: bool,
        extra_body: dict,
    ) -> dict:
        """OpenAI format for /chat/completions endpoint."""
        max_tokens = optional_params.pop("max_tokens", None)
        max_completion_tokens = optional_params.pop("max_completion_tokens", None)
        resolved_max = max_completion_tokens or max_tokens

        body: dict = {
            "model": model.removeprefix("snowflake/"),
            "messages": messages,
            "stream": stream,
            **optional_params,
            **extra_body,
        }

        if resolved_max is not None:
            body["max_completion_tokens"] = resolved_max

        return body

    def _transform_tool_choice_to_anthropic(self, tool_choice: Any) -> Dict[str, Any]:
        """
        Convert tool_choice from OpenAI format to Anthropic format.

        OpenAI string values: "auto", "required", "none"
        OpenAI dict: {"type": "function", "function": {"name": "..."}}
        Anthropic: {"type": "auto"}, {"type": "any"}, {"type": "tool", "name": "..."}
        """
        if isinstance(tool_choice, str):
            mapping = {
                "auto": {"type": "auto"},
                "required": {"type": "any"},
                "none": {"type": "none"},
            }
            return mapping.get(tool_choice, {"type": "auto"})
        elif isinstance(tool_choice, dict):
            if tool_choice.get("type") == "function":
                func = tool_choice.get("function", {})
                return {"type": "tool", "name": func.get("name", "")}
            return tool_choice
        return {"type": "auto"}

    def _transform_request_anthropic(
        self,
        model: str,
        messages: List[AllMessageValues],
        optional_params: dict,
        stream: bool,
        extra_body: dict,
    ) -> dict:
        """Anthropic Messages format for /messages endpoint."""
        # system may arrive as a top-level param (Anthropic pass-through path) as either
        # a plain string or a list of content blocks.  Extract it before falling through
        # to _extract_system_and_messages which only handles role=system messages.
        passthrough_system = optional_params.pop("system", None)
        extracted_system, conversation = self._extract_system_and_messages(messages)

        if passthrough_system is not None:
            system: Any = passthrough_system
        else:
            system = extracted_system

        if "tools" in optional_params:
            optional_params["tools"] = self._transform_tools_to_anthropic(optional_params["tools"])

        if "tool_choice" in optional_params:
            optional_params["tool_choice"] = self._transform_tool_choice_to_anthropic(optional_params["tool_choice"])

        if not _supports_thinking(model):
            optional_params.pop("thinking", None)

        if not _supports_thinking(model):
            optional_params.pop("thinking", None)

        max_completion_tokens = optional_params.pop("max_completion_tokens", None)
        if max_completion_tokens and "max_tokens" not in optional_params:
            optional_params["max_tokens"] = max_completion_tokens

        model_name = model.removeprefix("snowflake/")

        body: Dict[str, Any] = {
            "model": model_name,
            "messages": conversation,
            "stream": stream,
            **optional_params,
            **extra_body,
        }

        # Normalize after optional_params/extra_body are merged in, so an
        # extra_body override of "messages" can't bypass sanitization and
        # reintroduce an unsupported cache_control.ttl.
        body["messages"] = _normalize_messages_cache_control(body["messages"])

        if system is not None:
            body["system"] = _normalize_content_blocks(system) if isinstance(system, list) else system

        if "tools" in body:
            body["tools"] = _normalize_tools_cache_control(body["tools"])

        if "max_tokens" not in body:
            body["max_tokens"] = 4096  # reasonable default; Anthropic API max varies by model

        return body

    def transform_response(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: ModelResponse,
        logging_obj: LiteLLMLoggingObj,
        request_data: dict,
        messages: List[AllMessageValues],
        optional_params: dict,
        litellm_params: dict,
        encoding: Any,
        api_key: Optional[str] = None,
        json_mode: Optional[bool] = None,
    ) -> ModelResponse:
        if _is_claude_model(model):
            return self._transform_response_anthropic(
                model, raw_response, model_response, logging_obj, request_data, messages
            )
        return self._transform_response_openai(model, raw_response, model_response, logging_obj, request_data, messages)

    def _transform_response_openai(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: ModelResponse,
        logging_obj: LiteLLMLoggingObj,
        request_data: dict,
        messages: List[AllMessageValues],
    ) -> ModelResponse:
        """Parse standard OpenAI chat completions response."""
        response_json = raw_response.json()

        logging_obj.post_call(
            input=messages,
            api_key="",
            original_response=response_json,
            additional_args={"complete_input_dict": request_data},
        )

        returned_response = ModelResponse(**response_json)
        returned_response.model = "snowflake/" + (returned_response.model or "")

        if model is not None:
            returned_response._hidden_params["model"] = model

        return returned_response

    def _transform_response_anthropic(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: ModelResponse,
        logging_obj: LiteLLMLoggingObj,
        request_data: dict,
        messages: List[AllMessageValues],
    ) -> ModelResponse:
        """Parse Anthropic Messages response into OpenAI format."""
        response_json = raw_response.json()

        logging_obj.post_call(
            input=messages,
            api_key="",
            original_response=response_json,
            additional_args={"complete_input_dict": request_data},
        )

        text_content = ""
        tool_calls = []

        for block in response_json.get("content", []):
            if block.get("type") == "text":
                text_content += block.get("text", "")
            elif block.get("type") == "tool_use":
                tool_calls.append(
                    ChatCompletionMessageToolCall(
                        id=block.get("id", ""),
                        type="function",
                        function=Function(
                            name=block.get("name", ""),
                            arguments=json.dumps(block.get("input", {})),
                        ),
                    )
                )

        _stop_reason_map = {
            "end_turn": "stop",
            "max_tokens": "length",
            "tool_use": "tool_calls",
            "stop_sequence": "stop",
        }
        finish_reason = _stop_reason_map.get(response_json.get("stop_reason", "end_turn"), "stop")

        message = Message(content=text_content or None, role="assistant")
        if tool_calls:
            message.tool_calls = tool_calls

        choice = Choices(
            finish_reason=finish_reason,
            index=0,
            message=message,
        )

        usage_data = response_json.get("usage", {})
        usage = Usage(
            prompt_tokens=usage_data.get("input_tokens", 0),
            completion_tokens=usage_data.get("output_tokens", 0),
            total_tokens=usage_data.get("input_tokens", 0) + usage_data.get("output_tokens", 0),
        )

        model_response.choices = [choice]
        model_response.usage = usage  # type: ignore[attr-defined]
        model_response.model = "snowflake/" + response_json.get("model", model)
        model_response.id = response_json.get("id", "")

        if model is not None:
            model_response._hidden_params["model"] = model

        return model_response

    def get_model_response_iterator(
        self,
        streaming_response: Any,
        sync_stream: bool,
        json_mode: Optional[bool] = False,
    ) -> Any:
        return SnowflakeStreamingHandler(
            streaming_response=streaming_response,
            sync_stream=sync_stream,
            json_mode=json_mode,
        )


class SnowflakeStreamingHandler(BaseModelResponseIterator):
    """
    Parse streaming events from both Snowflake endpoints.

    - /chat/completions: OpenAI SSE format (has "choices" key)
    - /messages: Anthropic SSE format (has "type" key like content_block_delta)
    """

    def __init__(
        self,
        streaming_response: Any,
        sync_stream: bool,
        json_mode: Optional[bool] = False,
    ):
        super().__init__(streaming_response=streaming_response, sync_stream=sync_stream)
        self._tool_index = 0
        self._tool_id = ""
        self._tool_name = ""
        self._input_tokens = 0

    def chunk_parser(self, chunk: dict) -> GenericStreamingChunk:
        if "choices" in chunk:
            return self._parse_openai_chunk(chunk)
        return self._parse_anthropic_chunk(chunk)

    def _parse_openai_chunk(self, chunk: dict) -> GenericStreamingChunk:
        choices = chunk.get("choices", [])
        if not choices:
            return GenericStreamingChunk(
                text="",
                is_finished=False,
                finish_reason="",
                usage=None,
                index=0,
                tool_use=None,
            )

        choice = choices[0]
        delta = choice.get("delta", {})
        finish_reason = choice.get("finish_reason") or ""
        text = delta.get("content") or ""

        tool_use = None
        tool_calls = delta.get("tool_calls")
        if tool_calls:
            tc = tool_calls[0]
            func = tc.get("function", {})
            tool_use = ChatCompletionToolCallChunk(
                id=tc.get("id", ""),
                type="function",
                function={
                    "name": func.get("name", ""),
                    "arguments": func.get("arguments", ""),
                },
                index=tc.get("index", 0),
            )

        return GenericStreamingChunk(
            text=text,
            is_finished=finish_reason != "",
            finish_reason=finish_reason,
            usage=None,
            index=choice.get("index", 0),
            tool_use=tool_use,
        )

    def _parse_anthropic_chunk(self, chunk: dict) -> GenericStreamingChunk:
        event_type = chunk.get("type", "")

        if event_type == "message_start":
            message = chunk.get("message", {})
            usage_data = message.get("usage", {})
            self._input_tokens = usage_data.get("input_tokens", 0)
            return GenericStreamingChunk(
                text="",
                is_finished=False,
                finish_reason="",
                usage=None,
                index=0,
                tool_use=None,
            )

        elif event_type == "content_block_delta":
            delta = chunk.get("delta", {})
            delta_type = delta.get("type", "")

            if delta_type == "text_delta":
                return GenericStreamingChunk(
                    text=delta.get("text", ""),
                    is_finished=False,
                    finish_reason="",
                    usage=None,
                    index=chunk.get("index", 0),
                    tool_use=None,
                )
            elif delta_type == "input_json_delta":
                return GenericStreamingChunk(
                    text="",
                    is_finished=False,
                    finish_reason="",
                    usage=None,
                    index=chunk.get("index", 0),
                    tool_use=ChatCompletionToolCallChunk(
                        id=self._tool_id,
                        type="function",
                        function={
                            "name": "",
                            "arguments": delta.get("partial_json", ""),
                        },
                        index=self._tool_index,
                    ),
                )

        elif event_type == "content_block_start":
            content_block = chunk.get("content_block", {})
            if content_block.get("type") == "tool_use":
                self._tool_id = content_block.get("id", "")
                self._tool_name = content_block.get("name", "")
                self._tool_index = chunk.get("index", 0)
                return GenericStreamingChunk(
                    text="",
                    is_finished=False,
                    finish_reason="",
                    usage=None,
                    index=chunk.get("index", 0),
                    tool_use=ChatCompletionToolCallChunk(
                        id=self._tool_id,
                        type="function",
                        function={"name": self._tool_name, "arguments": ""},
                        index=self._tool_index,
                    ),
                )

        elif event_type == "message_delta":
            delta = chunk.get("delta", {})
            stop_reason = delta.get("stop_reason", "")
            usage_data = chunk.get("usage", {})
            _stop_map = {
                "end_turn": "stop",
                "max_tokens": "length",
                "tool_use": "tool_calls",
                "stop_sequence": "stop",
            }
            usage = None
            if usage_data or self._input_tokens:
                output_t = usage_data.get("output_tokens", 0)
                input_t = self._input_tokens or usage_data.get("input_tokens", 0)
                usage = ChatCompletionUsageBlock(
                    prompt_tokens=input_t,
                    completion_tokens=output_t,
                    total_tokens=input_t + output_t,
                )
            return GenericStreamingChunk(
                text="",
                is_finished=True,
                finish_reason=_stop_map.get(stop_reason, "stop"),
                usage=usage,
                index=0,
                tool_use=None,
            )

        elif event_type == "message_stop":
            return GenericStreamingChunk(
                text="",
                is_finished=True,
                finish_reason="stop",
                usage=None,
                index=0,
                tool_use=None,
            )

        return GenericStreamingChunk(
            text="",
            is_finished=False,
            finish_reason="",
            usage=None,
            index=0,
            tool_use=None,
        )
