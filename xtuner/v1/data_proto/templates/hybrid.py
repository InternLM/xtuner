# Copyright (c) OpenMMLab. All rights reserved.
from typing import Dict, List, Optional

from pydantic import BaseModel, ConfigDict, field_validator


class HybridChatTemplate(BaseModel):
    """Define a Pydantic data model for a hybrid chat with attributes for
    system, user and assistant chat as well as function and interpreter calls
    and results."""

    model_config = ConfigDict(extra="forbid")

    # Normal Chat
    system: str | None = None  # System message format, role
    developer: str | None = None  # Developer message format, role
    user: str | None = None  # User message format, role
    assistant: str | None = None  # Assistant message format, role
    stop_words: List[str] | None = None  # List of stop words
    sep: str = "\n"
    thinking: str | None = None  # Thinking message format, not role
    default_system: Optional[str] = None
    tool_prompt: str | None = None  # Tool prompt format
    tool_extractor: str | None = None  # Tool extractor format

    # only compute loss on the last assistant response ignoring the multiple rounds of assistant
    only_last_assistant_loss: bool = False  # gpt_oss is True
    loss_assistant_format_mapping: Dict[str, str] = {}  # gpt_oss is {'<|end|>': '<|return|>'}

    # Multimodal Chat
    # Predefined token and index for images
    image_context_token: str | None = None
    video_context_token: str | None = None
    image_start_token: str = ""
    image_end_token: str = ""
    image_token_index: int = -100

    # Agent Chat

    # Interpreter and function related strings
    files: Optional[str] = None

    functions: Optional[str] = None  # Function description format
    function_call: Optional[str] = None  # Function call format
    function_result: Optional[str] = None  # Function result format

    code_interpreter: Optional[str] = None
    code_interpreter_call: Optional[str] = None  # Interpreter call format
    code_interpreter_result: Optional[str] = None  # Interpreter result format

    function_token: Optional[str] = None
    code_interpreter_token: Optional[str] = None
    action_start_token: Optional[str] = None
    action_end_token: Optional[str] = None

    @property
    def mm_token_maps(self) -> Dict[str, int]:
        """Return a dictionary that maps multimodal tokens to corresponding
        token indexes."""
        return {self.image_token: self.image_token_index}  # type: ignore[attr-defined]

    def decorate_system(self, text: str) -> str:
        """Decorate text with the `system` template."""
        assert self.system is not None, "system template is not defined."
        return self.system.format(system=text)

    def decorate_developer(self, text: str) -> str:
        """Decorate text with the `developer` template."""
        if self.developer is None:
            raise ValueError("developer template is not defined.")
        return self.developer.format(developer=text)

    def decorate_assistant(self, text: str) -> str:
        """Decorate text with the `assistant` template."""
        assert self.assistant is not None, "assistant template is not defined."
        return self.assistant.format(assistant=text)

    def decorate_thinking(self, text: str) -> str:
        """Decorate text with the `thinking` template."""
        if self.thinking is None:
            raise ValueError("thinking template is not defined.")
        return self.thinking.format(thinking=text)

    def decorate_user(self, text: str) -> str:
        """Decorate text with the `user` template."""
        assert self.user is not None, "user template is not defined."
        return self.user.format(user=text)

    def decorate_files(self, text: str) -> str:
        """Decorate text with the `functions` template."""
        if self.files is None:
            raise ValueError("files template is not defined.")
        return self.files.format(files=text)

    def decorate_tool_extractor(self, text: str) -> str:
        """Decorate text with the `tool_extractor` template."""
        if self.tool_extractor is None:
            raise ValueError("tool_extractor template is not defined.")
        return self.tool_extractor.format(tool_extractor=text)

    def decorate_functions(self, text: str) -> str:
        """Decorate text with the `functions` template."""
        if self.functions is None:
            raise ValueError("functions template is not defined.")
        return self.functions.format(functions=text)

    def decorate_function_call(self, text: str, func: str) -> str:
        """Decorate text with the `function_call` template."""
        if self.function_call is None:
            raise ValueError("function_call template is not defined.")
        return self.function_call.format(assistant=text, function_call=func)

    def decorate_function_result(self, text: str) -> str:
        """Decorate text with the `function_result` template."""
        if self.function_result is None:
            raise ValueError("function_result template is not defined.")
        return self.function_result.format(function_result=text)

    def decorate_code_interpreter(self, text: str) -> str:
        """Decorate text with the `code_interpreter` template."""
        if self.code_interpreter is None:
            raise ValueError("code_interpreter template is not defined.")
        return self.code_interpreter.format(code_interpreter=text)

    def decorate_code_interpreter_call(self, text: str, func: str) -> str:
        """Decorate text with the `code_interpreter_call` template."""
        if self.code_interpreter_call is None:
            raise ValueError("code_interpreter_call template is not defined.")
        return self.code_interpreter_call.format(assistant=text, code_interpreter_call=func)

    def decorate_code_interpreter_result(self, text: str) -> str:
        """Decorate text with the `code_interpreter_result` template."""
        if self.code_interpreter_result is None:
            raise ValueError("code_interpreter_result template is not defined.")
        return self.code_interpreter_result.format(code_interpreter_result=text)

    @field_validator("system")
    def check_system(cls, v: str) -> str:
        """Validate that `system` contains '{system}'.

        If not, raises a ValueError.
        """
        if v is not None and "{system}" not in v:
            raise ValueError("system must contain the keyword '{system}'")
        return v

    @field_validator("user")
    def check_user(cls, v: str) -> str:
        """Validate that `user` contains '{user}'.

        If not, raises a ValueError.
        """
        if v is not None and "{user}" not in v:
            raise ValueError("user must contain the keyword '{user}'")
        return v

    @field_validator("assistant")
    def check_assistant(cls, v: str) -> str:
        """Validate that `assistant` contains '{assistant}'.

        If not, raises a ValueError.
        """
        if v is not None and "{assistant}" not in v:
            raise ValueError("assistant must contain the keyword '{assistant}'")
        return v

    @field_validator("function_call")
    def check_function_call(cls, v: str) -> str:
        """Validate that `function_call` contains '{function_call}'.

        If not, raises a ValueError.
        """
        if v is not None and "{function_call}" not in v and "{assistant}" not in v:
            raise ValueError("function_call must contain the keywords '{function_call}'")
        if v is not None and "{assistant}" not in v:
            raise ValueError("function_call must contain the keyword '{assistant}' and '{function_call}'")
        return v

    @field_validator("function_result")
    def check_function_result(cls, v: str) -> str:
        """Validate that `function_result` contains '{function_result}'.

        If not, raises a ValueError.
        """
        if v is not None and "{function_result}" not in v:
            raise ValueError("function_result must contain the keyword '{function_result}'")
        return v

    @field_validator("functions")
    def check_functions(cls, v: str) -> str:
        """Validate that `functions` contains '{functions}'.

        If not, raises a ValueError.
        """
        if v is not None and "{functions}" not in v:
            raise ValueError("functions must contain the keyword '{functions}'")
        return v

    @field_validator("code_interpreter")
    def check_code_interpreter(cls, v: str) -> str:
        """Validate that `code_interpreter` contains '{code_interpreter}'.

        If not, raises a ValueError.
        """
        if v is not None and "{code_interpreter}" not in v:
            raise ValueError("code_interpreter must contain the keyword '{code_interpreter}'")
        return v

    @field_validator("code_interpreter_call")
    def check_code_interpreter_call(cls, v: str) -> str:
        """Validate that `code_interpreter_call` contains
        '{code_interpreter_call}'.

        If not, raises a ValueError.
        """
        if v is not None and "{code_interpreter_call}" not in v and "{assistant}" not in v:
            raise ValueError(
                "code_interpreter_call must contain the keywords '{assistant}' and '{code_interpreter_call}'"
            )
        if v is not None and "{assistant}" not in v:
            raise ValueError(
                "code_interpreter_call must contain the keywords '{assistant}' and '{code_interpreter_call}'"
            )
        return v

    @field_validator("code_interpreter_result")
    def check_code_interpreter_result(cls, v: str) -> str:
        """Validate that `code_interpreter_result` contains
        '{code_interpreter_result}'.

        If not, raises a ValueError.
        """
        if v is not None and "{code_interpreter_result}" not in v:
            raise ValueError("code_interpreter_result must contain the keyword '{code_interpreter_result}'")
        return v
