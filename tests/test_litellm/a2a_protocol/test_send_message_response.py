"""Tests for LiteLLMSendMessageResponse JSON-RPC normalization."""

from litellm.types.agents import LiteLLMSendMessageResponse


def test_from_dict_backfills_id_on_agent_error_response():
    agent_error = {
        "jsonrpc": "2.0",
        "error": {"code": -32054, "message": "Session not found"},
    }

    response = LiteLLMSendMessageResponse.from_dict(
        agent_error, request_id="r1"
    )

    assert response.id == "r1"
    assert response.error == {"code": -32054, "message": "Session not found"}
    assert response.result is None


def test_from_dict_preserves_existing_id():
    payload = {
        "id": "upstream-id",
        "jsonrpc": "2.0",
        "error": {"code": -32001, "message": "Task not found"},
    }

    response = LiteLLMSendMessageResponse.from_dict(
        payload, request_id="r1"
    )

    assert response.id == "upstream-id"


def test_from_dict_preserves_integer_id_echoed_by_upstream():
    """JSON-RPC 2.0 types ``id`` as string|integer|null, and pydantic v2 does not
    coerce int to str, so a str-only annotation rejects an upstream agent that
    echoes an integer id. The value AND the type must survive."""
    payload = {
        "id": 42,
        "jsonrpc": "2.0",
        "result": {"kind": "task"},
    }

    response = LiteLLMSendMessageResponse.from_dict(payload, request_id="r1")

    assert response.id == 42
    assert isinstance(response.id, int)


def test_from_dict_preserves_falsy_integer_id():
    """``0`` is a legal JSON-RPC id and is falsy, so it must not be mistaken for an
    absent id and backfilled from the request id."""
    payload = {"id": 0, "jsonrpc": "2.0", "result": {}}

    response = LiteLLMSendMessageResponse.from_dict(payload, request_id="r1")

    assert response.id == 0


def test_backfilled_id_keeps_the_request_id_type():
    """The proxy's A2A endpoint reads the caller's ``id`` straight off the request
    body, so it can be an integer. JSON-RPC requires the response id to equal the
    request id, so backfilling an omitted id must not stringify it: a caller that
    sent ``7`` cannot correlate a response carrying ``"7"``. One test, both
    directions, so neither can regress unnoticed."""
    agent_error = {
        "jsonrpc": "2.0",
        "error": {"code": -32054, "message": "Session not found"},
    }

    from_int = LiteLLMSendMessageResponse.from_dict(agent_error, request_id=7)
    from_str = LiteLLMSendMessageResponse.from_dict(agent_error, request_id="7")

    assert from_int.id == 7
    assert isinstance(from_int.id, int)
    assert from_str.id == "7"
    assert isinstance(from_str.id, str)


def test_from_dict_without_request_id_still_requires_id():
    try:
        LiteLLMSendMessageResponse.from_dict(
            {"jsonrpc": "2.0", "error": {"code": -32054, "message": "x"}}
        )
    except Exception as exc:
        assert "id" in str(exc).lower()
    else:
        raise AssertionError("expected validation error when id and request_id missing")
