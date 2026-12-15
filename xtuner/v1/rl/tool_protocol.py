"""GLM tool evidence in unshifted, half-open trace coordinates."""

from dataclasses import dataclass, field
from typing import Any


_TAGS = ("<tool_call>", "</tool_call>", "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>")


@dataclass(frozen=True)
class ToolTurn:
    start: int
    end: int
    request_id: str
    required: dict[str, frozenset[str]]
    truncated: bool

    @classmethod
    def from_tools(cls, start: int, end: int, request_id: str, tools: list, truncated: bool) -> "ToolTurn":
        """Retain only unambiguous, unconditional top-level requirements."""
        required: dict[str, frozenset[str]] = {}
        seen = set()
        for tool in tools:
            if not isinstance(tool, dict):
                continue
            spec = tool.get("function", tool)
            if not isinstance(spec, dict) or not isinstance(name := spec.get("name"), str) or not name:
                continue
            if name in seen:
                required.pop(name, None)
                continue
            seen.add(name)
            schema = spec.get("parameters", spec.get("input_schema"))
            if not isinstance(schema, dict) or schema.get("type", "object") != "object":
                continue
            if any(key in schema for key in ("$ref", "oneOf", "anyOf", "allOf", "if", "dependentRequired")):
                continue
            keys = schema.get("required", [])
            properties = schema.get("properties", {})
            if not isinstance(properties, dict) or not isinstance(keys, list):
                continue
            if not all(isinstance(key, str) and isinstance(properties.get(key, {}), dict) for key in keys):
                continue
            required[name] = frozenset(key for key in keys if "default" not in properties.get(key, {}))
        return cls(start, end, request_id, required, truncated)


@dataclass
class ToolAudit:
    close_id: int
    length: int
    turns: list[tuple[int, int]] = field(default_factory=list)
    errors: list[tuple[int, int, str, str]] = field(default_factory=list)
    forbidden: list[tuple[int, int]] = field(default_factory=list)

    def forbid_close(self, position: int) -> None:
        if self.forbidden and self.forbidden[-1][1] == position:
            self.forbidden[-1] = (self.forbidden[-1][0], position + 1)
        else:
            self.forbidden.append((position, position + 1))


class GLMToolDetector:
    """Read raw control IDs, without re-tokenizing the assistant's text."""

    def __init__(self, tokenizer: Any):
        self.tokenizer = tokenizer
        tags = tokenizer.convert_tokens_to_ids(list(_TAGS))
        if len(set(tags)) != len(_TAGS) or any(tag in (None, tokenizer.unk_token_id) for tag in tags):
            raise ValueError("GLM tool auditing requires six distinct tool control IDs")
        self.open, self.close, self.key, self.end_key, self.value, self.end_value = tags
        self.tags = set(tags)
        self.think, self.end_think = tokenizer.convert_tokens_to_ids(["<think>", "</think>"])
        if len(self.tags | {self.think, self.end_think}) != 8 or any(
            tag in (None, tokenizer.unk_token_id) for tag in (self.think, self.end_think)
        ):
            raise ValueError("GLM tool auditing requires dedicated thinking control IDs")

    def inspect(self, ids: list[int], turns: list[ToolTurn]) -> ToolAudit:
        audit = ToolAudit(self.close, len(ids))
        previous = 0
        for turn in turns:
            if not previous <= turn.start < turn.end <= len(ids):
                raise ValueError("Tool turn outside the trace or overlapping another turn")
            previous = turn.end
            if turn.required:
                audit.turns.append((turn.start, turn.end))
                self._scan(ids, turn, audit)
        return audit

    def _scan(self, ids: list[int], turn: ToolTurn, audit: ToolAudit) -> None:
        thinking = turn.start > 0 and ids[turn.start - 1] == self.think
        text_start = turn.start
        state = "outside"
        start = key_start = value_start = 0
        name = key = ""
        fields: dict[str, list[tuple[int, int, int]]] = {}
        for pos in range(turn.start, turn.end):
            token = ids[pos]
            if state == "outside":
                if token == self.think:
                    thinking = True
                elif token == self.end_think:
                    thinking = False
                    text_start = pos + 1
                elif not thinking and token == self.open:
                    if (
                        pos > text_start
                        and self.tokenizer.decode(ids[text_start:pos], skip_special_tokens=False).strip()
                    ):
                        return
                    start, state, name, fields = pos, "name", "", {}
                continue

            if state == "name" and pos - start <= 65:
                name = self.tokenizer.decode(ids[start + 1 : pos], skip_special_tokens=False).strip()
            if state == "name" and pos - start > 65:
                state, name = "unknown", ""
            known = name in turn.required
            missing = known and not turn.required[name].issubset(fields)
            if known and state != "malformed" and (missing or state in ("key", "before_value", "value")):
                audit.forbid_close(pos)

            if token == self.open:
                if known:
                    audit.errors.append((start, pos, "malformed_tool_call", turn.request_id))
                start, state, name, fields = pos, "name", "", {}
            elif token == self.close:
                if known or (state == "name" and not name):
                    if not name or state not in ("name", "between"):
                        audit.errors.append((start, pos + 1, "malformed_tool_call", turn.request_id))
                    elif missing:
                        audit.errors.append((start, pos + 1, "missing_required", turn.request_id))
                    else:
                        self._check_fields(ids, start, pos + 1, name, fields, turn.request_id, audit)
                state = "outside"
                text_start = pos + 1
            elif token == self.key and state in ("name", "between"):
                key_start, state = pos, "key"
            elif token == self.end_key and state == "key":
                key = self.tokenizer.decode(ids[key_start + 1 : pos], skip_special_tokens=False).strip()
                state = "before_value" if key else "malformed"
            elif token == self.value and state == "before_value":
                value_start, state = pos + 1, "value"
            elif token == self.end_value and state == "value":
                fields.setdefault(key, []).append((key_start, value_start, pos))
                state = "between"
            elif token in self.tags:
                state = "malformed"

        if state != "outside" and name in turn.required:
            if not turn.truncated:
                audit.errors.append((start, turn.end, "malformed_tool_call", turn.request_id))
            elif state == "value" and value_start < turn.end:
                audit.errors.append((value_start, turn.end, "truncated_argument", turn.request_id))

    def _check_fields(
        self,
        ids: list[int],
        start: int,
        end: int,
        name: str,
        fields: dict[str, list[tuple[int, int, int]]],
        request_id: str,
        audit: ToolAudit,
    ) -> None:
        if name == "Edit" and len(fields.get("old_string", [])) == len(fields.get("new_string", [])) == 1:
            old, new = fields["old_string"][0], fields["new_string"][0]
            if ids[old[1] : old[2]] == ids[new[1] : new[2]]:
                audit.errors.append((start, end, "noop_edit", request_id))
                return
        for key, pairs in fields.items():
            if len(pairs) < 2:
                continue
            first = ids[pairs[0][1] : pairs[0][2]]
            if all(ids[left:right] == first for _, left, right in pairs[1:]):
                for begin, _, right in pairs[1:]:
                    audit.errors.append((begin, right + 1, "duplicate_identical_value", request_id))
            elif (
                len(pairs) == 2
                and (name, key) in (("Write", "content"), ("Edit", "old_string"))
                and pairs[1][1] == pairs[1][2]
                and self.tokenizer.decode(first, skip_special_tokens=False).strip()
            ):
                audit.errors.append((pairs[1][0], pairs[1][2] + 1, "duplicate_empty_value", request_id))
