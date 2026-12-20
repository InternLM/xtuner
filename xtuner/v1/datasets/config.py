import copy
import os
import pydoc
from functools import partial
from pathlib import Path
from typing import Annotated, ClassVar, Iterable, Literal, Optional, Protocol, Union, overload, runtime_checkable

import torch
from cyclopts import Parameter
from mmengine.dist import get_rank
from mmengine.fileio import list_dir_or_file
from pydantic import BaseModel, ConfigDict, TypeAdapter, model_validator
from torch.distributed.device_mesh import DeviceMesh
from torch.utils.data import ConcatDataset, RandomSampler, SequentialSampler
from torch.utils.data import DataLoader as TorchDataLoader
from typing_extensions import TypedDict

from transformers import PreTrainedTokenizer, PreTrainedTokenizerFast
from xtuner.v1.utils import get_logger, log_rank0, profile_time

from ..datasets.collator import ColateItem
from .attention_balanced_sampler import AttentionBalancedSampler
from .collator import (
    conceptlm_pretrain_collator,
    exact_length_sft_llm_collator,
    fake_collator,
    glm53_vl_sft_collator,
    intern_s1_vl_sft_collator,
    qwen3_vl_sft_collator,
    sft_llm_collator,
    single_sequence_sft_llm_collator,
)
from .dataloader import BaseDataloader, Dataloader
from .jsonl import JsonlDataset
from .megatron_indexed import MegatronIndexedDataset, resolve_megatron_prefixes
from .ncp_packed import NCPPackedDataset, ncp_packed_collator
from .packing import ExpandSoftPackDataset, HardPackDataset, MLLMPretrainHybridPackDataset, _LegacySoftPackDataset
from .preset_pack import PresetPackDataset
from .preset_sampler import PresetSampler
from .sampler import LengthGroupedSampler, ParallelSampler
from .utils import CachableTokenizeFunction, tokenizer_xxhash
from .vlm_jsonl import VLMJsonlDataset


logger = get_logger()


# TODO: Enhance the configurable fields of dataset config
class DatasetConfig(BaseModel):
    model_config = ConfigDict(title="Base dataset config for xtuner", extra="forbid")
    anno_path: Annotated[str | Path, Parameter(group="dataset")]
    cache_dir: str | Path | None = None
    cache_tag: str | None = None
    name: Annotated[str, Parameter(group="dataset")] = "default"
    class_name: Annotated[str, Parameter(group="dataset")] = "JsonlDataset"
    sample_ratio: Annotated[float, Parameter(group="dataset")] = 1.0
    enable_sequential_sampler: Annotated[bool, Parameter(group="dataset")] = False
    enable_mmap_shared: Annotated[bool, Parameter(group="dataset")] = False
    media_root: Annotated[str | None, Parameter(group="dataset")] = ""
    disable_filter: Annotated[bool, Parameter(group="dataset")] = False
    sequence_length: Annotated[
        int | None,
        Parameter(
            group="dataset",
            help="Source tokens per sample; causal SFT collators produce one fewer model token, so use target length + 1",
        ),
    ] = None

    def build(
        self,
        tokenize_fn: Optional["CachableTokenizeFunction"] = None,
    ) -> "JsonlDataset | MegatronIndexedDataset | NCPPackedDataset":
        if self.class_name == "JsonlDataset":
            return JsonlDataset(
                tokenize_fn=tokenize_fn,
                anno_path=self.anno_path,
                sample_ratio=self.sample_ratio,
                enable_sequential_sampler=self.enable_sequential_sampler,
                enable_mmap_shared=self.enable_mmap_shared,
                name=self.name,
                cache_dir=self.cache_dir,
                cache_tag=self.cache_tag,
                disable_filter=self.disable_filter,
            )
        elif self.class_name == "VLMJsonlDataset":
            return VLMJsonlDataset(
                tokenize_fn=tokenize_fn,
                anno_path=self.anno_path,
                sample_ratio=self.sample_ratio,
                enable_sequential_sampler=self.enable_sequential_sampler,
                name=self.name,
                media_root=self.media_root,
                cache_dir=self.cache_dir,
                cache_tag=self.cache_tag,
            )
        elif self.class_name == "MegatronIndexedDataset":
            return MegatronIndexedDataset(
                anno_path=self.anno_path,
                sample_ratio=self.sample_ratio,
                name=self.name,
                sequence_length=self.sequence_length,
            )
        elif self.class_name == "NCPPackedDataset":
            return NCPPackedDataset(
                anno_path=self.anno_path,
                sequence_length=self.sequence_length,
            )
        else:
            raise ValueError(f"Unsupported class_name: {self.class_name}")


@runtime_checkable
class BaseTokenizeFnConfig(Protocol):
    def build(
        self, tokenizer, tokenizer_hash: str | None = None, anno_name: str | None = None, **kwargs
    ) -> "CachableTokenizeFunction":
        """Build the tokenize function."""
        raise NotImplementedError


class DatasetCombine(TypedDict):
    dataset: DatasetConfig
    tokenize_fn: BaseTokenizeFnConfig


DatasetConfigList = list[DatasetCombine]
DatasetConfigListAdatper = TypeAdapter(DatasetConfigList, config=ConfigDict(arbitrary_types_allowed=True))


# TODO: (huanghaian) Fix the return type hint static check
# TODO: (huanghaian) Moving arguments to dataset config
def build_datasets(
    dataset_config: DatasetConfigList, tokenizer: PreTrainedTokenizer, tokenizer_hash: str | None = None
) -> list[JsonlDataset | MegatronIndexedDataset | NCPPackedDataset]:
    datasets: list[JsonlDataset | MegatronIndexedDataset | NCPPackedDataset] = []
    assert len(dataset_config) > 0

    if tokenizer_hash is None:
        tokenizer_hash = tokenizer_xxhash(tokenizer)[:16]

    for config in dataset_config:
        _dataset_config = config["dataset"]
        assert isinstance(_dataset_config, DatasetConfig)
        _tokenize_fn_name = config["tokenize_fn"]
        anno_path = _dataset_config.anno_path
        all_anno_path: list[str | Path]
        if _dataset_config.class_name == "MegatronIndexedDataset":
            all_anno_path = [*resolve_megatron_prefixes(anno_path)]
        elif _dataset_config.class_name == "NCPPackedDataset":
            all_anno_path = [Path(anno_path)]
        elif os.path.isfile(anno_path):
            all_anno_path = [anno_path]
        else:
            all_anno_path = [
                os.path.join(anno_path, f)
                for f in list_dir_or_file(anno_path, suffix=".jsonl", list_dir=False, recursive=True)
            ]
        all_anno_path.sort()
        for anno_path in all_anno_path:
            _dataset_config = copy.deepcopy(_dataset_config)
            _dataset_config.anno_path = str(anno_path)
            anno_name = os.path.basename(str(anno_path))  # for debug
            if _dataset_config.class_name in {"MegatronIndexedDataset", "NCPPackedDataset"}:
                _tokenize_fn = None
            else:
                _tokenize_fn = _tokenize_fn_name.build(tokenizer, tokenizer_hash=tokenizer_hash, anno_name=anno_name)
            _dataset = _dataset_config.build(_tokenize_fn)
            if get_rank() == 0:
                logger.debug(
                    f"[Dataset] (Original) {_dataset_config.name}/{os.path.basename(anno_path)}: {len(_dataset)} samples."
                )
            datasets.append(_dataset)

    return datasets


# TODO: Removed in version 1.1.0
def build_dataloader(
    dataloader_config: "DataloaderConfig",
    datasets: list[JsonlDataset],
    global_batch_size: int,
    micro_batch_size: int,
    seed: int,
    dp_mesh: DeviceMesh | None = None,
    shuffle: bool = True,
) -> Iterable[list[ColateItem]]:
    assert isinstance(datasets, list), "datasets must be a list of datasets."
    dp_size = dp_mesh.size() if dp_mesh is not None else 1
    assert global_batch_size % dp_size == 0, "global_batch_size must be divisible by dp_size."

    if dataloader_config.pack_level != "none" and get_rank == 0:
        num_tokens = sum(dset.num_tokens.sum() for dset in datasets if dset.num_tokens is not None)
        logger.debug(f"[Dataset] {num_tokens} tokens.")

    dataset: (
        ExpandSoftPackDataset
        | _LegacySoftPackDataset
        | ConcatDataset
        | HardPackDataset
        | MLLMPretrainHybridPackDataset
    )
    if dataloader_config.pack_level == "soft":
        log_rank0.info("[Dataset] Start packing data of ExpandSoftPackDataset.")
        dataset = ExpandSoftPackDataset(
            datasets,
            pack_max_length=dataloader_config.pack_max_length,
            pack_chunk_size=dataloader_config.pack_chunk_size,
            pack_workers=dataloader_config.pack_workers,
            global_pack=dataloader_config.global_pack,
            pack_extra_buffer_size=dataloader_config.pack_extra_buffer_size,
            seed=seed,
        )
    elif dataloader_config.pack_level == "mllm_hybrid":
        log_rank0.info("[Dataset] Start packing data of MLLMPretrainHybridPackDataset.")
        dataset = MLLMPretrainHybridPackDataset(
            datasets,
            pack_max_length=dataloader_config.pack_max_length,
            pack_chunk_size=dataloader_config.pack_chunk_size,
            pack_workers=dataloader_config.pack_workers,
            global_pack=dataloader_config.global_pack,
            pack_extra_buffer_size=dataloader_config.pack_extra_buffer_size,
            seed=seed,
        )
    elif dataloader_config.pack_level == "hard":
        log_rank0.info("[Dataset] Start packing data of HardPackDataset.")
        dataset = HardPackDataset(
            datasets,
            pack_max_length=dataloader_config.pack_max_length,
            global_pack=dataloader_config.global_pack,
            seed=seed,
        )
    elif dataloader_config.pack_level == "none":
        dataset = ConcatDataset(datasets)  # type: ignore
    elif dataloader_config.pack_level == "__legacy":
        log_rank0.info("[Dataset] Start packing data of _LegacySoftPackDataset.")
        dataset = _LegacySoftPackDataset(
            datasets,
            pack_max_length=dataloader_config.pack_max_length,
            global_pack=dataloader_config.global_pack,
            seed=seed,
        )
    else:
        raise NotImplementedError(f"Unsupported pack level: {dataloader_config.pack_level}")

    if dataloader_config.pack_level in ("mllm_hybrid", "soft", "__legacy") and get_rank() == 0:
        ori_samples = sum([len(dset) for dset in datasets])
        packed_samples = len(dataset)
        logger.debug(f"[Dataset] (Original) {ori_samples} samples.")
        logger.debug(f"[Dataset] (Packed) {packed_samples} samples.")

    sampler: LengthGroupedSampler | ParallelSampler | RandomSampler | SequentialSampler
    if dataloader_config.group_by_length:
        assert shuffle, "Currently only shuffling is supported for LengthGroupedSampler."
        assert isinstance(
            dataset, (ExpandSoftPackDataset, _LegacySoftPackDataset, HardPackDataset, MLLMPretrainHybridPackDataset)
        ), (
            "Internal Error, LengthGroupedSampler requires ExpandSoftPackDataset or _LegacySoftPackDataset, "
            f"but got {type(dataset)}"
        )
        sampler = LengthGroupedSampler(
            dataset=dataset, dp_mesh=dp_mesh, global_batch_size=global_batch_size, seed=seed
        )
    else:
        sampler = ParallelSampler(
            dataset=dataset, dp_mesh=dp_mesh, global_batch_size=global_batch_size, shuffle=shuffle, seed=seed
        )

    ctx = torch.multiprocessing.get_context("fork")
    # Using `fork` here since `torchrun` uses the spawn method by default.
    # The unpickling process of spawn method creates a new process which reimports all heavy dependencies like `torch`.
    # Additionally, `torch.compile` will also be re-executed during this process, as it's commonly
    # used as a decorator within the imported module.

    # For example, when deserializing a dataset like `SoftPackDataset`,
    # all of its dependency chain including `xtuner`, `xtuner.datasets`
    # will be imported during unpickling. This import process happens during deserialization,
    # not serialization, and is very slow and inefficient.
    # Using forkserver avoids these redundant imports and improves performance.
    collator = partial(
        dataloader_config.build_collator(),
        pack_max_length=dataloader_config.pack_max_length,
        padding_token_idx=dataloader_config.pad_token_id if dataloader_config.pad_token_id is not None else 0,
    )
    dataloader = TorchDataLoader(
        dataset,
        batch_size=micro_batch_size,
        num_workers=dataloader_config.num_workers,
        # Ensure to round up or drop last based on the `global_batch_size`,
        # if you want to replace a custom sampler.
        sampler=sampler,
        collate_fn=collator,
        multiprocessing_context=ctx if dataloader_config.num_workers > 0 else None,
        persistent_workers=dataloader_config.num_workers > 0,
    )
    return dataloader


class BaseDataloaderConfig(BaseModel):
    # Native prepacked inputs can own a padding contract independent of the HF tokenizer.
    preserve_pad_token_id: ClassVar[bool] = False

    def build(
        self,
        tokenizer: Union[PreTrainedTokenizer, PreTrainedTokenizerFast],
        dp_mesh: DeviceMesh,
        global_batch_size: int,
        micro_batch_size: int,
        seed: int,
        shuffle: bool = True,
    ) -> BaseDataloader:
        raise NotImplementedError


class DataloaderConfig(BaseDataloaderConfig):
    model_config = ConfigDict(title="Dataloader config for xtuner", extra="forbid", arbitrary_types_allowed=True)

    dataset_config_list: DatasetConfigList | None = None

    collator: Annotated[
        Literal[
            "sft_llm_collator",
            "intern_s1_vl_sft_collator",
            "qwen3_vl_sft_collator",
            "glm53_vl_sft_collator",
            "single_sequence_sft_llm_collator",
            "exact_length_sft_llm_collator",
            "conceptlm_pretrain_collator",
            "ncp_packed_collator",
            "fake_collator",
        ]
        | str,
        Parameter(help="collator func name"),
    ] = "sft_llm_collator"
    # Extra keyword arguments bound into the collator partial, for collators that need more than
    # the four arguments the dataloader supplies itself. `glm53_vl_sft_collator` needs
    # `image_token_id`/`merge_unit` to re-check its placeholder<->patch-count invariant after
    # pack-level truncation; both are processor constants the dataloader cannot derive. Its
    # `media_dtype` must track the vision tower's parameter dtype (bf16 by default; set
    # torch.float32 when the tower is trained in fp32, at the cost of 2x media memory).
    collator_kwargs: Annotated[dict, Parameter(help="extra kwargs bound into the collator")] = {}
    pack_to_max_length: Annotated[bool, Parameter(help="whether to pack to max length")] = True
    pack_level: Annotated[
        Literal["soft", "none", "__legacy", "hard", "mllm_hybrid", "preset"],
        Parameter(help="__legacy is only for debug; preset requires pack_config_path and sampler_config_path"),
    ] = "soft"
    pack_max_length: Annotated[int, Parameter(help="pack max length")] = 32768
    pack_chunk_size: Annotated[int, Parameter(help="pack chunk size")] = 10000
    pack_workers: Annotated[int, Parameter(help="pack workers")] = 8
    global_pack: Annotated[bool, Parameter(help="enable or disable global pack mode")] = True
    sampler_type: Annotated[
        Literal["none", "preset"],
        Parameter(help="none means using group_by_length, preset means use preset sampler"),
    ] = "none"
    group_by_length: Annotated[bool, Parameter(help="enable or disable group by length mode")] = True
    pack_extra_buffer_size: Annotated[
        int, Parameter(help="pack extra buffer size when pack_level is expand_soft model")
    ] = 100
    num_workers: Annotated[int, Parameter(help="dataloader num workers")] = 0
    pad_token_id: Annotated[int | None, Parameter(help="padding token id")] = None
    tokenizer_hash: Annotated[str | None, Parameter(help="tokenizer hash")] = None
    pack_config_path: Annotated[
        str | None,
        Parameter(help="path to preset pack config directory (NPY-CSR); required when pack_level='preset'"),
    ] = None
    sampler_config_path: Annotated[
        str | None,
        Parameter(help="path to sampler order .npy (mmap read); required when pack_level='preset'"),
    ] = None
    round_up: Annotated[bool, Parameter(help="enable or disable round up mode")] = True
    shuffle: Annotated[bool, Parameter(help="shuffle dataset indices in ParallelSampler")] = True
    dp_attention_balance: Annotated[
        bool, Parameter(help="balance NCP packed attention costs within each global batch across DP ranks")
    ] = False
    sp_media_dedup: Annotated[
        bool, Parameter(help="Only the SP leader builds a runtime loader; broadcast complete batches")
    ] = False

    @model_validator(mode="after")
    def _validate_dp_attention_balance(self):
        if self.dp_attention_balance and (
            self.pack_level != "none"
            or self.sampler_type != "none"
            or self.group_by_length
            or self.collator != "ncp_packed_collator"
        ):
            raise ValueError(
                "dp_attention_balance requires pack_level='none', sampler_type='none', "
                "group_by_length=False and collator='ncp_packed_collator'"
            )
        return self

    @staticmethod
    def _force_preset_pack_settings(dataset_config_list: "DatasetConfigList") -> "DatasetConfigList":
        """Return a copy of dataset_config_list with settings required by
        pack_level='preset' forced.

        Forces sample_ratio=1.0, enable_sequential_sampler=True, and disable_filter=True on every
        DatasetConfig, logging a warning for each field that is overridden from a non-default value.

        Args:
            dataset_config_list (DatasetConfigList): Original dataset config list.

        Returns:
            DatasetConfigList: New list with forced settings applied.
        """
        result: DatasetConfigList = []
        for config in dataset_config_list:
            dc = copy.deepcopy(config["dataset"])
            if dc.sample_ratio != 1.0:
                log_rank0.warning(
                    f"pack_level='preset': overriding sample_ratio {dc.sample_ratio} -> 1.0 "
                    f"for dataset '{dc.anno_path}'."
                )
                dc.sample_ratio = 1.0
            if not dc.enable_sequential_sampler:
                log_rank0.warning(
                    f"pack_level='preset': forcing enable_sequential_sampler=True for dataset '{dc.anno_path}'."
                )
                dc.enable_sequential_sampler = True
            if not dc.disable_filter:
                log_rank0.warning(f"pack_level='preset': forcing disable_filter=True for dataset '{dc.anno_path}'.")
                dc.disable_filter = True
            result.append({"dataset": dc, "tokenize_fn": config["tokenize_fn"]})
        return result

    def build_collator(self):
        builtin = {
            "sft_llm_collator": sft_llm_collator,
            "intern_s1_vl_sft_collator": intern_s1_vl_sft_collator,
            "qwen3_vl_sft_collator": qwen3_vl_sft_collator,
            "glm53_vl_sft_collator": glm53_vl_sft_collator,
            "single_sequence_sft_llm_collator": single_sequence_sft_llm_collator,
            "exact_length_sft_llm_collator": exact_length_sft_llm_collator,
            "conceptlm_pretrain_collator": conceptlm_pretrain_collator,
            "ncp_packed_collator": ncp_packed_collator,
            "fake_collator": fake_collator,
        }
        collator = builtin.get(self.collator) or pydoc.locate(self.collator)
        if collator is None:
            raise ImportError(f"Cannot locate collator: {self.collator}")
        return partial(collator, **self.collator_kwargs) if self.collator_kwargs else collator

    @model_validator(mode="before")
    @classmethod
    def _infer_group_by_length(cls, data) -> None:
        if "pack_level" in data and "group_by_length" not in data:
            if data["pack_level"] in ("none",):
                data["group_by_length"] = False
            else:
                data["group_by_length"] = True

        if "group_by_length" in data and "pack_level" in data:
            if data["pack_level"] == "none" and data["group_by_length"] is True:
                raise ValueError("group_by_length must be False when pack_level is none.")
        return data

    # Without an SP mesh, build always returns a loader. Only SP followers may
    # return None; preserve the non-optional contract for existing callers.
    @overload
    def build(
        self,
        tokenizer: Union[PreTrainedTokenizer, PreTrainedTokenizerFast],
        dp_mesh: DeviceMesh | None,
        global_batch_size: int,
        micro_batch_size: int,
        seed: int,
        shuffle: bool = True,
        total_step: int | None = None,
        sp_mesh: None = None,
    ) -> Dataloader: ...

    @overload
    def build(
        self,
        tokenizer: Union[PreTrainedTokenizer, PreTrainedTokenizerFast],
        dp_mesh: DeviceMesh | None,
        global_batch_size: int,
        micro_batch_size: int,
        seed: int,
        shuffle: bool = True,
        total_step: int | None = None,
        sp_mesh: DeviceMesh | None = None,
    ) -> Dataloader | None: ...

    def build(
        self,
        tokenizer: Union[PreTrainedTokenizer, PreTrainedTokenizerFast],
        dp_mesh: DeviceMesh | None,
        global_batch_size: int,
        micro_batch_size: int,
        seed: int,
        shuffle: bool = True,
        total_step: int | None = None,
        sp_mesh: DeviceMesh | None = None,
    ) -> Dataloader | None:
        if self.dataset_config_list is None:
            raise ValueError("dataset_config_list is required.")

        with profile_time("[Build Datasets]"):
            effective_config_list = (
                self._force_preset_pack_settings(self.dataset_config_list)
                if self.pack_level == "preset"
                else self.dataset_config_list
            )
            datasets = build_datasets(effective_config_list, tokenizer, tokenizer_hash=self.tokenizer_hash)

        assert isinstance(datasets, list), "datasets must be a list of datasets."

        jsonl_datasets: list[JsonlDataset] = []
        if self.pack_level != "none":
            for dset in datasets:
                if not isinstance(dset, JsonlDataset):
                    raise TypeError(
                        f"pack_level={self.pack_level!r} requires JsonlDataset inputs, got {type(dset).__name__}"
                    )
                jsonl_datasets.append(dset)

        if self.pack_level != "none" and get_rank == 0:
            num_tokens = sum(dset.num_tokens.sum() for dset in datasets if dset.num_tokens is not None)
            logger.debug(f"[Dataset] {num_tokens} tokens.")

        with profile_time("[Pack Datasets]"):
            dataset: (
                ExpandSoftPackDataset
                | _LegacySoftPackDataset
                | ConcatDataset
                | HardPackDataset
                | MLLMPretrainHybridPackDataset
                | PresetPackDataset
            )
            if self.pack_level == "soft":
                log_rank0.info("[Dataset] Start packing data of ExpandSoftPackDataset.")
                dataset = ExpandSoftPackDataset(
                    jsonl_datasets,
                    pack_max_length=self.pack_max_length,
                    pack_chunk_size=self.pack_chunk_size,
                    pack_workers=self.pack_workers,
                    global_pack=self.global_pack,
                    pack_extra_buffer_size=self.pack_extra_buffer_size,
                    seed=seed,
                )
            elif self.pack_level == "mllm_hybrid":
                log_rank0.info("[Dataset] Start packing data of MLLMPretrainHybridPackDataset.")
                dataset = MLLMPretrainHybridPackDataset(
                    jsonl_datasets,
                    pack_max_length=self.pack_max_length,
                    pack_chunk_size=self.pack_chunk_size,
                    pack_workers=self.pack_workers,
                    global_pack=self.global_pack,
                    pack_extra_buffer_size=self.pack_extra_buffer_size,
                    seed=seed,
                )
            elif self.pack_level == "hard":
                log_rank0.info("[Dataset] Start packing data of HardPackDataset.")
                dataset = HardPackDataset(
                    jsonl_datasets,
                    pack_max_length=self.pack_max_length,
                    pack_chunk_size=self.pack_chunk_size,
                    pack_workers=self.pack_workers,
                    global_pack=self.global_pack,
                    seed=seed,
                )
            elif self.pack_level == "none":
                dataset = ConcatDataset(datasets)  # type: ignore
            elif self.pack_level == "__legacy":
                log_rank0.info("[Dataset] Start packing data of _LegacySoftPackDataset.")
                dataset = _LegacySoftPackDataset(
                    jsonl_datasets,
                    pack_max_length=self.pack_max_length,
                    global_pack=self.global_pack,
                    seed=seed,
                )
            elif self.pack_level == "preset":
                if self.pack_config_path is None or self.sampler_config_path is None:
                    raise ValueError(
                        "pack_level='preset' requires both 'pack_config_path' and 'sampler_config_path' to be set."
                    )
                log_rank0.info("[Dataset] Start loading PresetPackDataset.")
                dataset = PresetPackDataset(
                    jsonl_datasets,
                    pack_config_path=self.pack_config_path,
                    pack_max_length=self.pack_max_length,
                )
            else:
                raise NotImplementedError(f"Unsupported pack level: {self.pack_level}")

        if self.pack_level in ("mllm_hybrid", "soft", "__legacy") and get_rank() == 0:
            ori_samples = sum([len(dset) for dset in datasets])
            packed_samples = len(dataset)
            logger.info(f"[Dataset] (Original) {ori_samples} samples.")
            logger.info(f"[Dataset] (Packed) {packed_samples} samples.")

        # 所有 rank 先完成原有数据准备及 collective，避免 follower 提前退出造成缺员。
        # 下面才是本地 sampler/collator/DataLoader 组装；follower 改从 SP 广播接收完整 batch。
        # Everything above must run on ALL ranks (JSONL loading, tokenization/packing cache
        # sync and their collectives); only the sampler/collator/DataLoader assembly below
        # is rank-local. With SP batch dedup the SP-group followers skip that assembly and
        # get complete batches from the per-step broadcast instead (no stub loader).
        if self.sp_media_dedup and sp_mesh is not None and sp_mesh.size() > 1:
            if sp_mesh.get_local_rank() != 0:
                return None

        sampler: LengthGroupedSampler | ParallelSampler | RandomSampler | SequentialSampler | PresetSampler
        effective_shuffle = self.shuffle if shuffle is True else shuffle
        if self.dp_attention_balance:
            sampler = AttentionBalancedSampler(
                dataset=dataset,
                dp_mesh=dp_mesh,
                global_batch_size=global_batch_size,
                shuffle=effective_shuffle,
                seed=seed,
                round_up=self.round_up,
            )
        elif self.sampler_type == "preset":
            assert isinstance(dataset, PresetPackDataset)
            assert self.sampler_config_path is not None
            sampler = PresetSampler(
                dataset=dataset,
                sampler_config_path=self.sampler_config_path,
                global_batch_size=global_batch_size,
                dp_mesh=dp_mesh,
                round_up=self.round_up,
            )
        elif self.group_by_length:
            assert shuffle, "Currently only shuffling is supported for LengthGroupedSampler."
            assert isinstance(
                dataset,
                (
                    ExpandSoftPackDataset,
                    _LegacySoftPackDataset,
                    HardPackDataset,
                    MLLMPretrainHybridPackDataset,
                    PresetPackDataset,
                ),
            ), (
                "Internal Error, LengthGroupedSampler requires ExpandSoftPackDataset, _LegacySoftPackDataset, "
                f"HardPackDataset, MLLMPretrainHybridPackDataset, or PresetPackDataset, but got {type(dataset)}"
            )
            sampler = LengthGroupedSampler(
                dataset=dataset,
                dp_mesh=dp_mesh,
                global_batch_size=global_batch_size,
                seed=seed,
                round_up=self.round_up,
            )
        else:
            sampler = ParallelSampler(
                dataset=dataset,  # type: ignore[arg-type]
                dp_mesh=dp_mesh,
                global_batch_size=global_batch_size,
                shuffle=effective_shuffle,
                seed=seed,
                round_up=self.round_up,
            )

        ctx = torch.multiprocessing.get_context("fork")
        # Using `fork` here since `torchrun` uses the spawn method by default.
        # The unpickling process of spawn method creates a new process which reimports all heavy dependencies like `torch`.
        # Additionally, `torch.compile` will also be re-executed during this process, as it's commonly
        # used as a decorator within the imported module.

        # For example, when deserializing a dataset like `SoftPackDataset`,
        # all of its dependency chain including `xtuner`, `xtuner.datasets`
        # will be imported during unpickling. This import process happens during deserialization,
        # not serialization, and is very slow and inefficient.
        # Using forkserver avoids these redundant imports and improves performance.
        collator = partial(
            self.build_collator(),
            pack_max_length=self.pack_max_length,
            pack_to_max_length=self.pack_to_max_length,
            padding_token_idx=self.pad_token_id if self.pad_token_id is not None else 0,
        )
        dataloader = Dataloader(
            dataset,
            batch_size=micro_batch_size,
            num_workers=self.num_workers,
            # Ensure to round up or drop last based on the `global_batch_size`,
            # if you want to replace a custom sampler.
            sampler=sampler,
            collate_fn=collator,
            multiprocessing_context=ctx if self.num_workers > 0 else None,
            persistent_workers=self.num_workers > 0,
            dp_mesh=dp_mesh,
        )
        return dataloader
