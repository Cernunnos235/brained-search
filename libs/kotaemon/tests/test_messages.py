from kotaemon.base.schema import AIMessage, HumanMessage, ToolMessage


def test_tool_message_serialises_to_the_openai_tool_role():
    message = ToolMessage(
        content='{"answer": "ok"}', tool_call_id="call_1", name="fast_search"
    )

    assert message.to_openai_format() == {
        "role": "tool",
        "content": '{"answer": "ok"}',
        "tool_call_id": "call_1",
    }


def test_assistant_message_keeps_tool_calls():
    tool_calls = [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "fast_search", "arguments": '{"brief": "b"}'},
        }
    ]
    message = AIMessage(content="", additional_kwargs={"tool_calls": tool_calls})

    assert message.to_openai_format() == {
        "role": "assistant",
        "content": "",
        "tool_calls": tool_calls,
    }


def test_plain_messages_are_unchanged():
    assert HumanMessage(content="q").to_openai_format() == {
        "role": "user",
        "content": "q",
    }
    assert AIMessage(content="a").to_openai_format() == {
        "role": "assistant",
        "content": "a",
    }
