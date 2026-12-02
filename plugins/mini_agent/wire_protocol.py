"""Protocol encoders for already committed, non-stream model replies."""

from __future__ import annotations

import json

from .protocol import Failure, JsonObject, ProtocolName


def encode_sse(protocol: ProtocolName, reply: JsonObject) -> bytes:
    # Generation has already settled upstream. Encoding never starts or replays
    # a generation, including when the downstream CLI disconnects.
    frames = []

    def emit(payload, event=None):
        prefix = "event: " + event + "\n" if event else ""
        if protocol == "responses":
            payload["sequence_number"] = len(frames)
        frames.append(prefix + "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n")

    if protocol == "chat":
        common = {
            "id": reply["id"],
            "object": "chat.completion.chunk",
            "model": reply.get("model", ""),
            "created": reply.get("created", 0),
        }
        for index, choice in enumerate(reply["choices"]):
            message = dict(choice["message"])
            if message.get("tool_calls"):
                message["tool_calls"] = [{**tool, "index": i} for i, tool in enumerate(message["tool_calls"])]
            emit({**common, "choices": [{"index": index, "delta": message, "finish_reason": None}]})
            emit(
                {
                    **common,
                    "choices": [{"index": index, "delta": {}, "finish_reason": choice["finish_reason"]}],
                    **({"usage": reply["usage"]} if reply.get("usage") else {}),
                }
            )
        frames.append("data: [DONE]\n\n")
    elif protocol == "anthropic":
        message = {
            **reply,
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {**reply.get("usage", {}), "output_tokens": 0},
        }
        emit({"type": "message_start", "message": message}, "message_start")
        for index, block in enumerate(reply["content"]):
            kind = block["type"]
            if kind == "text":
                start, delta = {"type": "text", "text": ""}, {"type": "text_delta", "text": block["text"]}
            elif kind == "tool_use":
                start = {**block, "input": {}}
                delta = {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}
            elif kind == "thinking":
                start, delta = (
                    {"type": "thinking", "thinking": ""},
                    {"type": "thinking_delta", "thinking": block["thinking"]},
                )
            else:
                raise ValueError(f"Unsupported Anthropic content block: {kind}")
            emit({"type": "content_block_start", "index": index, "content_block": start}, "content_block_start")
            emit({"type": "content_block_delta", "index": index, "delta": delta}, "content_block_delta")
            if kind == "thinking" and block.get("signature"):
                emit(
                    {
                        "type": "content_block_delta",
                        "index": index,
                        "delta": {"type": "signature_delta", "signature": block["signature"]},
                    },
                    "content_block_delta",
                )
            emit({"type": "content_block_stop", "index": index}, "content_block_stop")
        emit(
            {
                "type": "message_delta",
                "delta": {"stop_reason": reply["stop_reason"], "stop_sequence": reply.get("stop_sequence")},
                "usage": {"output_tokens": reply.get("usage", {}).get("output_tokens", 0)},
            },
            "message_delta",
        )
        emit({"type": "message_stop"}, "message_stop")
    elif protocol == "responses":
        progress = {**reply, "status": "in_progress", "output": [], "usage": None}
        emit({"type": "response.created", "response": progress}, "response.created")
        emit({"type": "response.in_progress", "response": progress}, "response.in_progress")
        for index, item in enumerate(reply["output"]):
            start = {**item, "status": "in_progress"}
            if item["type"] == "function_call":
                start["arguments"] = ""
            elif item["type"] == "message":
                start["content"] = []
            emit(
                {"type": "response.output_item.added", "output_index": index, "item": start},
                "response.output_item.added",
            )
            common = {"item_id": item["id"], "output_index": index}
            if item["type"] == "function_call":
                emit(
                    {"type": "response.function_call_arguments.delta", **common, "delta": item["arguments"]},
                    "response.function_call_arguments.delta",
                )
                emit(
                    {
                        "type": "response.function_call_arguments.done",
                        **common,
                        "arguments": item["arguments"],
                        "name": item["name"],
                    },
                    "response.function_call_arguments.done",
                )
            elif item["type"] == "message":
                for content_index, part in enumerate(item["content"]):
                    location = {**common, "content_index": content_index}
                    emit(
                        {"type": "response.content_part.added", **location, "part": {**part, "text": ""}},
                        "response.content_part.added",
                    )
                    emit(
                        {"type": "response.output_text.delta", **location, "delta": part["text"], "logprobs": []},
                        "response.output_text.delta",
                    )
                    emit(
                        {"type": "response.output_text.done", **location, "text": part["text"], "logprobs": []},
                        "response.output_text.done",
                    )
                    emit(
                        {"type": "response.content_part.done", **location, "part": part}, "response.content_part.done"
                    )
            emit(
                {"type": "response.output_item.done", "output_index": index, "item": item}, "response.output_item.done"
            )
        terminal = "response.incomplete" if reply["status"] == "incomplete" else "response.completed"
        emit({"type": terminal, "response": reply}, terminal)
    else:
        raise ValueError(f"Unsupported streaming protocol: {protocol}")
    return "".join(frames).encode()


def responses_to_chat(native: JsonObject, history: dict[str, list[JsonObject]]) -> JsonObject | Failure:
    previous = native.get("previous_response_id")
    if previous and previous not in history:
        return Failure("PROTOCOL_UNSUPPORTED", "bridge", "unknown previous_response_id")
    messages = list(history[previous]) if previous else []
    if native.get("instructions"):
        messages.insert(0, {"role": "system", "content": native["instructions"]})
    inputs = native.get("input", [])
    if isinstance(inputs, str):
        inputs = [{"role": "user", "content": inputs}]
    if not isinstance(inputs, list):
        return Failure("PROTOCOL_UNSUPPORTED", "bridge", "Responses input must be text or items")
    for item in inputs:
        kind = item.get("type", "message")
        if kind == "message":
            content = item.get("content", "")
            if isinstance(content, list):
                if any(block.get("type") not in {"input_text", "output_text", "text"} for block in content):
                    return Failure("PROTOCOL_UNSUPPORTED", "bridge", "unsupported Responses message content")
                content = "".join(block["text"] for block in content)
            role = item["role"]
            messages.append({"role": "system" if role == "developer" else role, "content": content})
        elif kind == "function_call":
            tool = {
                "id": item["call_id"],
                "type": "function",
                "function": {"name": item["name"], "arguments": item["arguments"]},
            }
            if messages and messages[-1]["role"] == "assistant":
                messages[-1] = {**messages[-1], "tool_calls": [*messages[-1].get("tool_calls", []), tool]}
            else:
                messages.append({"role": "assistant", "content": None, "tool_calls": [tool]})
        elif kind == "function_call_output":
            content = item["output"]
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": item["call_id"],
                    "content": content if isinstance(content, str) else json.dumps(content),
                }
            )
        elif kind == "reasoning":
            # Reasoning items are provider bookkeeping, never another user/tool
            # turn. Real reasoning tokens remain in the committed upstream trace.
            continue
        else:
            return Failure("PROTOCOL_UNSUPPORTED", "bridge", f"unsupported Responses input item: {kind}")
    tools = []
    for tool in native.get("tools", []):
        if tool.get("type") != "function":
            return Failure("PROTOCOL_UNSUPPORTED", "bridge", f"unsupported Responses tool: {tool.get('type')}")
        tools.append({"type": "function", "function": {key: value for key, value in tool.items() if key != "type"}})
    body = {"messages": messages}
    if tools:
        body["tools"] = tools
    if "tool_choice" in native:
        choice = native["tool_choice"]
        body["tool_choice"] = (
            {"type": "function", "function": {"name": choice["name"]}} if isinstance(choice, dict) else choice
        )
    if "parallel_tool_calls" in native:
        body["parallel_tool_calls"] = native["parallel_tool_calls"]
    return body


def chat_to_responses(reply: JsonObject, messages: list[JsonObject]) -> tuple[JsonObject, list[JsonObject]]:
    choice = reply["choices"][0]
    message = choice["message"]
    rid, output = reply["id"], []
    if message.get("reasoning_content"):
        output.append(
            {
                "id": "rs_" + rid,
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": message["reasoning_content"]}],
            }
        )
    if message.get("content"):
        output.append(
            {
                "id": "msg_" + rid,
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": message["content"], "annotations": []}],
            }
        )
    for tool in message.get("tool_calls") or []:
        output.append(
            {
                "id": "fc_" + tool["id"],
                "type": "function_call",
                "call_id": tool["id"],
                "name": tool["function"]["name"],
                "arguments": tool["function"]["arguments"],
                "status": "completed",
            }
        )
    usage = reply.get("usage", {})
    truncated = choice["finish_reason"] == "length"
    response = {
        "id": rid,
        "object": "response",
        "created_at": reply.get("created", 0),
        "model": reply.get("model", ""),
        "status": "incomplete" if truncated else "completed",
        "error": None,
        "incomplete_details": {"reason": "max_output_tokens"} if truncated else None,
        "output": output,
        "usage": {
            "input_tokens": usage.get("prompt_tokens", 0),
            "output_tokens": usage.get("completion_tokens", 0),
            "total_tokens": usage.get("total_tokens", 0),
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0},
        },
    }
    return response, [*messages, message]
