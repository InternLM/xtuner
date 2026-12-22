"""Golden check of the V4.1 chat template on the 1105a agent corpus (CPU only).

Walks the manifest, renders text-only rows with our implementation (thinking mode, the
source's reasoning effort, its tools) against the official encoder, and on rows whose text
carries V4.1 special-token spellings verifies the literal escape: escaped ids decode back
to the official string and matching-mode ids equal the tokenizer's own encoding of it.

The official encoder hangs the schemas on the first message and drops them when it is not a
system message. On such rows the option ``synthesize_system_for_tools`` is checked as well:
our rendering has to equal the official encoding of the row with an empty system message in
front, which carries the schemas.

Usage:
    PYTHONPATH=<snapshot> python dsv41_golden_1105a.py <manifest.json> <release encoding dir> <tokenizer dir> [rows per source]

``rows per source`` 0 walks every text-only row of every source. ``ONLY_DROPPED=1`` keeps the rows
whose schemas the official encoder drops, the population of the option, and walks all of them
whatever ``rows per source`` says.
"""

import json
import os
import sys


sys.path.insert(0, sys.argv[2])
from encoding import encode_messages  # noqa: E402

from transformers import AutoTokenizer  # noqa: E402
from xtuner.v1.data_proto.messages import DeepseekV41ChatMessages  # noqa: E402


manifest = json.load(open(sys.argv[1]))
base = os.path.dirname(os.path.abspath(sys.argv[1]))
tokenizer = AutoTokenizer.from_pretrained(sys.argv[3])
dsml_id = tokenizer.convert_tokens_to_ids("｜DSML｜")
per_source = int(sys.argv[4]) if len(sys.argv) > 4 else 25
only_dropped = os.environ.get("ONLY_DROPPED") == "1"

V41_LITERALS = ("<think>", "</think>", "｜DSML｜", "<｜", "<tool_result>")
checked = string_equal = token_equal = literal_rows = literal_escape_ok = 0
dropped_rows = synth_string_equal = synth_token_equal = 0
failures = []


def has_v41_literal(messages):
    for message in messages:
        content = message.get("content")
        if not isinstance(content, str):
            continue
        if any(literal in content for literal in V41_LITERALS):
            return True
    return False


def is_text_only(messages):
    return not any(
        isinstance(m.get("content"), list)
        and any(isinstance(b, dict) and b.get("type") in ("image", "image_url") for b in m["content"])
        for m in messages
    )


def official_case(messages, tools, effort):
    """The official encoding of a case, its schemas on the first message as ``load_cases`` puts them."""
    case = [dict(m) for m in messages]
    if tools:
        case[0]["tools"] = tools
    return encode_messages(case, thinking_mode="thinking", drop_thinking=False, reasoning_effort=effort)


def fail(row, kind, *detail):
    if len(failures) < 8:
        failures.append((row.get("id"), kind, *detail))


for name, spec in manifest.items():
    effort = spec.get("reasoning_effort")
    annotation = spec["annotation"]
    if not os.path.isabs(annotation):
        annotation = os.path.join(base, annotation)
    rows = []
    if os.path.isdir(annotation):
        for file in sorted(os.listdir(annotation)):
            if file.endswith(".jsonl"):
                with open(os.path.join(annotation, file)) as handle:
                    rows.extend(json.loads(line) for line in handle if line.strip())
    elif annotation.endswith(".jsonl"):
        with open(annotation) as handle:
            rows.extend(json.loads(line) for line in handle if line.strip())
    elif os.path.exists(annotation):
        data = json.load(open(annotation))
        rows.extend(data if isinstance(data, list) else [])
    text_rows = [row for row in rows if is_text_only(row.get("messages") or [])]
    if per_source and not only_dropped:
        text_rows = text_rows[:per_source]
    for row in text_rows:
        tools = row.get("tools")
        messages = [dict(m) for m in row["messages"]]
        # The official encoder drops the schemas when the first message is not a system message.
        schemas_dropped = bool(tools) and not (messages and messages[0].get("role") == "system")
        if only_dropped and not schemas_dropped:
            continue
        try:
            official = official_case(messages, tools, effort)
            chat = DeepseekV41ChatMessages(messages=messages, tools=tools)
            ours = chat.get_prompt(enable_thinking=True, reasoning_effort=effort, drop_thinking=False)
        except Exception as error:  # noqa: BLE001 - a dirty row is a finding, not a crash
            fail(row, f"raise: {type(error).__name__}: {error}")
            continue
        checked += 1
        if ours != official:
            index = next((i for i, (a, b) in enumerate(zip(ours, official)) if a != b), min(len(ours), len(official)))
            fail(row, "string", ours[max(0, index - 40) : index + 40], official[max(0, index - 40) : index + 40])
            continue
        string_equal += 1
        ids = chat.tokenize(tokenizer, enable_thinking=True, reasoning_effort=effort, literal_special_tokens=False)[
            "input_ids"
        ]
        if ids == tokenizer.encode(official, add_special_tokens=False):
            token_equal += 1
        else:
            fail(row, "token-diff", len(ids), len(tokenizer.encode(official)))
        if has_v41_literal(messages) or tools or any(m.get("tool_calls") for m in messages):
            escaped = chat.tokenize(tokenizer, enable_thinking=True, reasoning_effort=effort)["input_ids"]
            if not escaped.count(dsml_id):
                # The ｜DSML｜ markup of the tools section and of the tool-call block is the
                # template's own; the escape must not split it into plain words.
                fail(row, "escape-split-template-markup")
            if has_v41_literal(messages):
                literal_rows += 1
                if tokenizer.decode(escaped) == official:
                    literal_escape_ok += 1
                else:
                    fail(row, "escape-decode-diff")
        if not schemas_dropped:
            continue
        dropped_rows += 1
        synthesized = DeepseekV41ChatMessages(messages=messages, tools=tools, synthesize_system_for_tools=True)
        expected = official_case([{"role": "system", "content": ""}, *messages], tools, effort)
        try:
            ours_synth = synthesized.get_prompt(enable_thinking=True, reasoning_effort=effort, drop_thinking=False)
        except Exception as error:  # noqa: BLE001
            fail(row, f"synthesize raise: {type(error).__name__}: {error}")
            continue
        if ours_synth == expected:
            synth_string_equal += 1
        else:
            index = next(
                (i for i, (a, b) in enumerate(zip(ours_synth, expected)) if a != b),
                min(len(ours_synth), len(expected)),
            )
            fail(
                row,
                "synthesize-string",
                ours_synth[max(0, index - 40) : index + 40],
                expected[max(0, index - 40) : index + 40],
            )
            continue
        ids_synth = synthesized.tokenize(
            tokenizer, enable_thinking=True, reasoning_effort=effort, literal_special_tokens=False
        )["input_ids"]
        if ids_synth == tokenizer.encode(expected, add_special_tokens=False):
            synth_token_equal += 1
        else:
            fail(row, "synthesize-token-diff", len(ids_synth), len(tokenizer.encode(expected)))

print(
    f"checked: {checked}  string-equal: {string_equal}  token-equal: {token_equal}  "
    f"literal-rows: {literal_rows}  escape-ok: {literal_escape_ok}"
)
print(
    f"rows whose schemas the official encoder drops: {dropped_rows}  "
    f"synthesized string-equal: {synth_string_equal}  token-equal: {synth_token_equal}"
)
for failure in failures:
    print("FAIL", failure)
