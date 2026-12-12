import json
from errno import EEXIST, ENOTEMPTY
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any


_RAW_ARGUMENTS_KEY = "__xtuner_raw_arguments__"


def prepare_hf_model_with_chat_template(model_dir: str | Path, output_dir: str | Path, chat_template: str) -> Path:
    """Use one explicit HF template for rollout, training tokenization and HF
    export.

    The caller supplies the template and a run-owned directory. Both the tokenizer and the engine can open the returned
    directory without copying or modifying the model weights.
    """
    source = Path(model_dir).resolve(strict=True)
    local_template = source / "chat_template.jinja"
    tokenizer_config = json.loads((source / "tokenizer_config.json").read_text(encoding="utf-8"))
    if not chat_template.strip():
        raise ValueError("chat template is empty")
    if (
        local_template.is_file()
        and local_template.read_text(encoding="utf-8") == chat_template
        and tokenizer_config.get("chat_template", chat_template) == chat_template
        and not (source / "chat_templates").is_dir()
    ):
        return source

    target = Path(output_dir).absolute()
    if target.is_symlink() or target.resolve().is_relative_to(source):
        raise ValueError("chat template output must be separate from the source model")
    tokenizer_config["chat_template"] = chat_template
    excluded = {"chat_template.jinja", "chat_templates", "tokenizer_config.json"}
    linked = [entry for entry in source.iterdir() if entry.name not in excluded]
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".chat-template-", dir=target.parent) as staging:
            overlay = Path(staging) / "model"
            overlay.mkdir()
            for entry in linked:
                (overlay / entry.name).symlink_to(entry, target_is_directory=entry.is_dir())
            (overlay / "chat_template.jinja").write_text(chat_template, encoding="utf-8")
            (overlay / "tokenizer_config.json").write_text(
                json.dumps(tokenizer_config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            try:
                overlay.rename(target)
            except OSError as error:
                # 同一作业的两个进程可以同时准备模板，以先完成的目录为准。
                if error.errno not in {EEXIST, ENOTEMPTY}:
                    raise

    if (
        not target.is_dir()
        or sorted(entry.name for entry in target.iterdir())
        != sorted([entry.name for entry in linked] + ["chat_template.jinja", "tokenizer_config.json"])
        or any(not (target / entry.name).is_symlink() or (target / entry.name).readlink() != entry for entry in linked)
        or (target / "chat_template.jinja").read_text(encoding="utf-8") != chat_template
        or json.loads((target / "tokenizer_config.json").read_text(encoding="utf-8")) != tokenizer_config
    ):
        raise ValueError(f"chat template directory already belongs to a different configuration: {target}")
    return target


def _is_whitespace_only_text_block(block: Any) -> bool:
    """Whether a content block is blank text and renders nothing."""
    if isinstance(block, str):
        return not block.strip()
    return (
        isinstance(block, dict)
        and block.get("type") == "text"
        and isinstance(block.get("text"), str)
        and not block["text"].strip()
    )


def canonicalize_messages_for_chat_template(messages: list[dict]) -> list[dict]:
    """Render a copied, trace-store-only view of agent messages.

    Some LLM tool-call messages are not directly accepted by Qwen-style Jinja chat templates, but trace-store writes
    and reads both need a stable prompt string key. This helper hardcodes the copied messages into a template-
    renderable shape before ``apply_chat_template``. It must not mutate model responses returned to the agent/client,
    nor the generated token ids, labels, or raw rollout artifacts used for training.

    ``tool_calls[].function.arguments`` strings are parsed to dicts so the template's ``tojson`` filter sees a real
    object. Whitespace-only assistant text is normalized to ``""`` because templates disagree on trimming it, and a
    Claude Code replay may omit such a block entirely; both must render the same token prefix.
    """
    # Copy-on-write equivalent of ``copy.deepcopy(messages)``: messages that already render as-is stay reference-shared
    # and only a rewritten message is shallow-cloned, so long histories cost no per-turn allocation.
    result: list[dict] | None = None
    for idx, message in enumerate(messages):
        if not isinstance(message, dict):
            if result is not None:
                result.append(message)
            continue
        updates: dict[str, Any] = {}
        content = message.get("content")
        if message.get("role") == "assistant":
            if isinstance(content, str):
                if content and not content.strip():
                    updates["content"] = ""
            elif isinstance(content, list) and all(_is_whitespace_only_text_block(block) for block in content):
                # Only pure-text whitespace lists collapse; image/audio blocks keep their native shape.
                updates["content"] = ""
        tool_calls = message.get("tool_calls")
        new_tool_calls: list | None = None
        if isinstance(tool_calls, list):
            for tc_idx, tc in enumerate(tool_calls):
                function = tc.get("function") if isinstance(tc, dict) else None
                if (
                    not isinstance(function, dict)
                    or "arguments" not in function
                    or isinstance(function["arguments"], dict)
                ):
                    if new_tool_calls is not None:
                        new_tool_calls.append(tc)
                    continue
                if new_tool_calls is None:
                    new_tool_calls = list(tool_calls[:tc_idx])
                new_tool_calls.append(
                    {**tc, "function": {**function, "arguments": canonicalize_tool_arguments(function["arguments"])}}
                )
        if new_tool_calls is not None:
            updates["tool_calls"] = new_tool_calls
        if updates:
            if result is None:
                result = list(messages[:idx])
            result.append({**message, **updates})
        elif result is not None:
            result.append(message)
    return messages if result is None else result


def canonicalize_tool_arguments(arguments: Any) -> dict[str, Any]:
    if isinstance(arguments, dict):
        return arguments
    if not isinstance(arguments, str):
        return {_RAW_ARGUMENTS_KEY: str(arguments)}

    try:
        parsed = json.loads(arguments)
    except json.JSONDecodeError:
        parsed = _loads_partial_json_object(arguments)
        if isinstance(parsed, dict):
            parsed[_RAW_ARGUMENTS_KEY] = arguments
            return parsed
        return {_RAW_ARGUMENTS_KEY: arguments}

    if isinstance(parsed, dict):
        return parsed
    return {_RAW_ARGUMENTS_KEY: arguments}


def _loads_partial_json_object(raw: str) -> dict[str, Any] | None:
    stripped = raw.strip()
    if not stripped.startswith("{"):
        return None

    repaired = _loads_repaired_json_object(stripped)
    if isinstance(repaired, dict):
        return repaired

    return _loads_json_object_prefix(stripped)


def _loads_repaired_json_object(raw: str) -> dict[str, Any] | None:
    repaired = _repair_json_suffix(raw)
    if repaired is None:
        return None
    try:
        parsed = json.loads(repaired)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _repair_json_suffix(raw: str) -> str | None:
    stack: list[str] = []
    in_string = False
    escaped = False

    for char in raw:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
        elif char == "{":
            stack.append("}")
        elif char == "[":
            stack.append("]")
        elif char in ("}", "]"):
            if not stack or stack[-1] != char:
                return None
            stack.pop()

    repaired = raw
    if escaped:
        repaired = repaired[:-1]
    if in_string:
        repaired += '"'
    repaired += "".join(reversed(stack))
    return repaired


def _loads_json_object_prefix(raw: str) -> dict[str, Any] | None:
    decoder = json.JSONDecoder()
    values: dict[str, Any] = {}
    index = 1
    length = len(raw)

    while index < length:
        index = _skip_ws(raw, index)
        if index >= length or raw[index] == "}":
            break
        if raw[index] != '"':
            break

        try:
            key, index = decoder.raw_decode(raw, index)
        except json.JSONDecodeError:
            break
        if not isinstance(key, str):
            break

        index = _skip_ws(raw, index)
        if index >= length or raw[index] != ":":
            break
        index = _skip_ws(raw, index + 1)
        if index >= length:
            break

        try:
            value, next_index = decoder.raw_decode(raw, index)
        except json.JSONDecodeError:
            value, next_index = _parse_partial_value(raw, index)
            if next_index == index:
                break

        values[key] = value
        index = _skip_ws(raw, next_index)
        if index < length and raw[index] == ",":
            index += 1
            continue
        break

    return values or None


def _parse_partial_value(raw: str, index: int) -> tuple[Any, int]:
    if raw[index] == '"':
        repaired = _repair_json_suffix(raw[index:])
        if repaired is not None:
            try:
                return json.loads(repaired), len(raw)
            except json.JSONDecodeError:
                pass
        return raw[index + 1 :], len(raw)

    end = _find_value_boundary(raw, index)
    raw_value = raw[index:end].strip()
    if not raw_value:
        return None, index

    repaired = _repair_json_suffix(raw_value)
    if repaired is not None:
        try:
            return json.loads(repaired), end
        except json.JSONDecodeError:
            pass
    return raw_value, end


def _find_value_boundary(raw: str, index: int) -> int:
    stack: list[str] = []
    in_string = False
    escaped = False

    for pos in range(index, len(raw)):
        char = raw[pos]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
        elif char == "{":
            stack.append("}")
        elif char == "[":
            stack.append("]")
        elif char in ("}", "]"):
            if stack and stack[-1] == char:
                stack.pop()
            elif not stack:
                return pos
        elif char == "," and not stack:
            return pos

    return len(raw)


def _skip_ws(raw: str, index: int) -> int:
    while index < len(raw) and raw[index].isspace():
        index += 1
    return index
