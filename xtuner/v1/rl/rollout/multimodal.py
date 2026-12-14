"""Embedded image trace protocol helpers shared by SessionServer and
TraceStore."""

import functools
import hashlib
import json


@functools.lru_cache(maxsize=128)
def _hash_image_url_block(url: str, detail: str | None, extra_json: str) -> str:
    if not extra_json:
        image = {"url": url} if detail is None else {"url": url, "detail": detail}
        block = {"type": "image_url", "image_url": image}
    else:
        block = json.loads(extra_json)
        block["image_url"]["url"] = url
    return hashlib.sha256(json.dumps(block, sort_keys=True).encode()).hexdigest()


def _image_block_key(block: dict, image: dict) -> str:
    url = image.get("url")
    if isinstance(url, str):
        if len(block) == 2 and len(image) == 1:
            return _hash_image_url_block(url, None, "")
        if len(block) == 2 and len(image) == 2 and isinstance(image.get("detail"), str):
            return _hash_image_url_block(url, image["detail"], "")
        meta = {**block, "image_url": {k: v for k, v in image.items() if k != "url"}}
        return _hash_image_url_block(url, None, json.dumps(meta, sort_keys=True))
    return hashlib.sha256(json.dumps(block, sort_keys=True).encode()).hexdigest()


def collect_image_data(messages: list[dict]) -> list[str]:
    images = []
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("Training trace messages must be objects")
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, str):
                continue
            if not isinstance(block, dict):
                raise ValueError("Training trace content blocks must be objects or strings")
            if block.get("type") == "image_url":
                image = block.get("image_url")
                url = image.get("url") if isinstance(image, dict) else None
                # shortcut: traced sandbox images must be embedded; snapshot external URLs before adding URL support.
                if not isinstance(url, str) or not url.startswith("data:image/"):
                    raise ValueError("Training traces require embedded image data URIs")
                images.append(url)
            elif block.get("type") in {"image", "video", "video_url"}:
                raise ValueError("Training traces require OpenAI image_url blocks (images only)")
    return images


def image_trace_metadata(messages: list[dict]) -> tuple[list[dict], list[str]]:
    """Preserve transcript comparisons and include per-image options in the
    media identity."""
    transcript, image_keys = [], []
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("Training trace messages must be objects")
        content = message.get("content")
        if isinstance(content, list):
            blocks: list[dict | str] = []
            for block in content:
                if isinstance(block, str):
                    blocks.append(block)
                    continue
                if not isinstance(block, dict):
                    raise ValueError("Training trace content blocks must be objects or strings")
                if block.get("type") == "image_url":
                    image = block.get("image_url")
                    if not isinstance(image, dict):
                        raise ValueError("Training trace image_url blocks must contain an image_url object")
                    key = _image_block_key(block, image)
                    image_keys.append(key)
                    block = {**block, "image_url": {**image, "url": f"sha256:{key}"}}
                blocks.append(block)
            message = {**message, "content": blocks}
        transcript.append(message)
    return transcript, image_keys


def image_token_spans(prompt_ids: list[int], image_token_id: int, image_count: int) -> list[tuple[int, int]]:
    spans = []
    start = None
    for index, token_id in enumerate(prompt_ids):
        if token_id == image_token_id:
            if start is None:
                start = index
        elif start is not None:
            spans.append((start, index))
            start = None
    if start is not None:
        spans.append((start, len(prompt_ids)))
    # shortcut: one contiguous placeholder run per image, until the backend returns explicit image spans.
    if len(spans) != image_count:
        raise ValueError(
            f"Cannot align native multimodal image token spans: found {len(spans)} spans for {image_count} images"
        )
    return spans


def collapse_image_token_spans(token_ids: list[int], image_token_id: int, image_count: int) -> list[int]:
    """Collapse each expanded image placeholder run back to one image_token_id
    for TITO replay."""
    if image_count == 0:
        if image_token_id in token_ids:
            raise ValueError("Unexpected image placeholder in zero-image prefix")
        return list(token_ids)
    spans = image_token_spans(token_ids, image_token_id, image_count)
    collapsed: list[int] = []
    cursor = 0
    for start, end in spans:
        collapsed.extend(token_ids[cursor:start])
        collapsed.append(image_token_id)
        cursor = end
    collapsed.extend(token_ids[cursor:])
    return collapsed
