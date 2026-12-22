"""Golden check of the DeepSeek-V4.1 chat template against the release encoder.

Runs over text-only rows of the sage2.5 SFT corpus: the rendered prompt of
DeepseekV41ChatMessages (thinking mode, the row's reasoning effort, its tools) has to equal
the official ``encoding.encode_messages`` character for character, and the piecewise
tokenization has to equal the tokenization of the whole official prompt (matching mode).

Usage (pod, CPU only):
    PYTHONPATH=<snapshot> python dsv41_golden_check.py <corpus.jsonl> <release encoding dir> <tokenizer dir> [N]
"""

import json
import sys

sys.path.insert(0, f"{sys.argv[2]}")
from encoding import encode_messages  # noqa: E402

from transformers import AutoTokenizer  # noqa: E402

from xtuner.v1.data_proto.messages import DeepseekV41ChatMessages  # noqa: E402

rows = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
limit = int(sys.argv[4]) if len(sys.argv) > 4 else 500
tokenizer = AutoTokenizer.from_pretrained(sys.argv[3])

text_only = [
    row
    for row in rows
    if not any(
        isinstance(m.get("content"), list) and any(b.get("type") in ("image", "image_url") for b in m["content"])
        for m in row["messages"]
    )
][:limit]

string_equal = 0
token_equal = 0
failures = []
for row in text_only:
    effort = (row.get("metadata") or {}).get("reasoning_effort")
    tools = row.get("tools")
    messages = [dict(m) for m in row["messages"]]
    if tools:
        # The official encoder reads tools off the system message.
        messages[0] = {**messages[0], "tools": tools}
    official = encode_messages(
        messages, thinking_mode="thinking", drop_thinking=False, reasoning_effort=effort
    )
    chat = DeepseekV41ChatMessages(messages=row["messages"], tools=tools)
    ours = chat.get_prompt(enable_thinking=True, reasoning_effort=effort, drop_thinking=False)
    if ours == official:
        string_equal += 1
    elif len(failures) < 3:
        index = next((i for i, (a, b) in enumerate(zip(ours, official)) if a != b), min(len(ours), len(official)))
        failures.append((row.get("id"), index, ours[max(0, index - 60) : index + 60], official[max(0, index - 60) : index + 60]))
        continue
    else:
        continue
    ids = chat.tokenize(
        tokenizer, enable_thinking=True, reasoning_effort=effort, literal_special_tokens=False
    )["input_ids"]
    if ids == tokenizer.encode(official, add_special_tokens=False):
        token_equal += 1
    elif len(failures) < 3:
        failures.append((row.get("id"), "token-diff", len(ids), len(tokenizer.encode(official))))

print(f"rows checked: {len(text_only)}  string-equal: {string_equal}  token-equal(of those): {token_equal}")
for failure in failures:
    print("FAIL", failure[0], failure[1])
    if isinstance(failure[1], int):
        print("  ours   :", repr(failure[2]))
        print("  official:", repr(failure[3]))
