"""Claude Code PreToolUse hook for text-only model deployments."""

import json
import sys
from pathlib import Path


_MULTIMODAL_SUFFIXES = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".bmp",
        ".tif",
        ".tiff",
        ".ico",
        ".avif",
        ".heic",
        ".heif",
        ".pdf",
        ".ipynb",
    }
)
_MAGIC_PREFIXES = (
    b"\x89PNG\r\n\x1a\n",
    b"\xff\xd8\xff",
    b"GIF87a",
    b"GIF89a",
    b"%PDF-",
    b"BM",
    b"II\x2a\x00",
    b"MM\x00\x2a",
    b"\x00\x00\x01\x00",
)
_ISOBMFF_BRANDS = (b"avif", b"avis", b"heic", b"heix", b"mif1")

TEXT_ONLY_MESSAGE = (
    "This model accepts text only. Read cannot return images, PDFs, or notebook "
    "outputs in this run. Use Bash with a byte/metadata inspector (for example "
    "xxd or Python), or extract text with pdftotext or a notebook JSON parser. "
    "Do not send image or document content blocks."
)


def blocks_read(event: object) -> bool:
    if not isinstance(event, dict) or event.get("tool_name") != "Read":
        return False
    tool_input = event.get("tool_input")
    filename = tool_input.get("file_path") if isinstance(tool_input, dict) else None
    if not isinstance(filename, str) or not filename:
        return False
    path = Path(filename).expanduser()
    if not path.is_absolute():
        cwd = event.get("cwd")
        path = Path(cwd if isinstance(cwd, str) and cwd else ".") / path
    try:
        resolved_suffix = path.resolve().suffix.lower()
    except (OSError, RuntimeError):
        # 符号链接成环时 resolve 会抛错；保留未解析后缀判定，让 Read 原样报错。
        resolved_suffix = ""
    if path.suffix.lower() in _MULTIMODAL_SUFFIXES or resolved_suffix in _MULTIMODAL_SUFFIXES:
        return True
    # 拦截无后缀/改名多模态文件；严禁打开 FIFO/设备节点以防读阻塞。
    # is_file() 本身也会在受限目录抛 PermissionError，必须与 open 同处 OSError 保护内。
    try:
        if not path.is_file():
            return False
        with path.open("rb") as stream:
            header = stream.read(16)
    except OSError:
        return False  # 交由 Read 报告正常的权限或访问错误。
    return (
        header.startswith(_MAGIC_PREFIXES)
        or (header.startswith(b"RIFF") and header[8:12] == b"WEBP")
        or (header[4:8] == b"ftyp" and header[8:12] in _ISOBMFF_BRANDS)
    )


def main() -> None:
    if blocks_read(json.load(sys.stdin)):
        print(
            json.dumps(
                {
                    "hookSpecificOutput": {
                        "hookEventName": "PreToolUse",
                        "permissionDecision": "deny",
                        "permissionDecisionReason": TEXT_ONLY_MESSAGE,
                    }
                }
            )
        )


if __name__ == "__main__":
    main()
