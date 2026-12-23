import hashlib
import json
import os
from functools import partial

from xtuner.v1.utils import get_logger

from .jsonl import JsonlDataset


logger = get_logger()


class VLMJsonlDataset(JsonlDataset):
    def __init__(
        self,
        *args,
        media_root: str | None = "",
        **kwargs,
    ):
        self.media_root = os.fspath(media_root or "")

        super().__init__(*args, **kwargs)

        self.fake_data = {
            "id": -1,
            "messages": [
                {"role": "user", "content": "你好"},
                {"role": "assistant", "content": "你好呀！很高兴为你服务～有什么问题或需要帮忙的地方，随时告诉我哦！"},
            ],
        }

    def cache_row_callable(self):
        return partial(self.tokenize_fn, media_root=self.media_root)

    def _cache_hash(self, tokenize_fn) -> str:
        root = self.media_root
        # Petrel 的集群前缀（如 cluster:）和远端 URI 都不能按本地路径展开。
        if "://" not in root and not root.endswith(":"):
            root = os.path.abspath(root)
        return hashlib.sha256(json.dumps([tokenize_fn.hash(), root]).encode()).hexdigest()

    def __getitem__(self, item):
        try:
            with open(self.path) as f:
                f.seek(self.offsets[item])
                line = f.readline()

            raw_data = json.loads(line)

            if self.tokenize_fn:
                tokenized_data = self.tokenize_fn(raw_data, media_root=self.media_root)
                data = tokenized_data
            else:
                data = raw_data
        except Exception as e:
            # RL 不接受 SFT 假样本；保留原始异常及 traceback，避免被兜底过程的二次异常遮住。
            if not getattr(self.tokenize_fn, "supports_fake_data_fallback", True):
                raise
            logger.warning(f"[{os.path.basename(self.path)}]: {e}. Dumping a fake data.")
            data = self.tokenize_fn(self.fake_data)
            assert isinstance(data, dict), f"Expected dict, got {type(data)}"
            if "labels" in data:
                data["labels"] = len(data["input_ids"]) * [-100]
        return data
