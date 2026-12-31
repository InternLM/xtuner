import os
import pickle
import shutil
import tempfile
import weakref
from concurrent.futures import Future
from pathlib import Path
from unittest.mock import Mock, patch

import parametrize
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.optim.lr_scheduler import SequentialLR
from torch.testing._internal.common_distributed import DistributedTestBase

from xtuner._testing import DeterministicDDPTestCase
from xtuner.v1.config import AdamWConfig, FSDPConfig, LRConfig
from xtuner.v1.datasets import FTDPTokenizeFnConfig
from xtuner.v1.datasets.config import DataloaderConfig, DatasetConfig
from xtuner.v1.datasets.dataloader import Dataloader
from xtuner.v1.datasets.sft_tokenize_fn import OpenaiTokenizeFunctionConfig
from xtuner.v1.loss import CELossConfig
from xtuner.v1.model.compose.intern_s1 import InternS1Config, InternS1MiniConfig
from xtuner.v1.model.compose.internvl import (
    InternVL3P5Dense8BConfig,
    InternVL3P5MoE30BA3Config,
)
from xtuner.v1.model.dense.qwen3 import Qwen3Dense4BConfig, Qwen3Dense8BConfig
from xtuner.v1.model.moe.qwen3 import Qwen3MoE30BA3Config, Qwen3MoE235BA22Config
from xtuner.v1.model.utils.misc import ModelForwardExtraLogInfo
from xtuner.v1.train.trainer import (
    HooksConfig,
    HookStage,
    LoadCheckpointConfig,
    Trainer,
    TrainerConfig,
)
from xtuner.v1.utils.device import get_device


DEVICE = get_device()


class FakeEngine:
    def __init__(self):
        self.save_hf_calls = []
        self.train_step_calls = 0
        self.grad_norm_calls = 0
        self.optimizer_step_calls = 0
        self.optimizer_device_calls = []

        self.model = model = nn.Linear(10, 10)
        self.optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        self.has_freeze_params = False

    def grad_accumulation_steps(self, *args, **kwargs):
        return 1

    def train_step(self, *args, **kwargs):
        self.train_step_calls += 1
        return {
            "total_loss": 1.8,
            "step_consumed_tokens": 100,
            "step_seqlen_tokens": 128,
            "step_consumed_img_tokens": 0.0,
            "grad_norm": torch.tensor(1.0),
            "efficient_attn_ratio": 0.5,
            "img_efficient_attn_ratio": 0.0,
            "logs_info": {"local_loss": 1.0, "reduced_llm_loss": 0.8},
            "extra_info": ModelForwardExtraLogInfo(),
        }

    def save_hf(self, hf_path):
        self.save_hf_calls.append(hf_path)
        # Actually create directories and files to simulate real saving
        os.makedirs(hf_path, exist_ok=True)
        # Create a fake model file
        with open(os.path.join(hf_path, "model.safetensors"), "w") as f:
            f.write("fake model weights")
        # Create a fake config file
        with open(os.path.join(hf_path, "config.json"), "w") as f:
            f.write('{"model_type": "fake_model"}')

    def step_optimizer(self, *args, **kwargs):
        self.optimizer_step_calls += 1
        return 1.0

    def clip_grad_norm(self, do_clip: bool = True, dtype=torch.float32):
        self.grad_norm_calls += 1
        return torch.tensor(1.0)

    def put_optimizer_to_device(self, device):
        self.optimizer_device_calls.append(str(device))
        return True

    load_dcp = Mock()

    def save_dcp(self, weights_dir: Path, save_optimizer: bool = True):
        weights_dir.mkdir(parents=True, exist_ok=True)

    def async_save_dcp(self, weights_dir: Path) -> Future:
        weights_dir.mkdir(parents=True, exist_ok=True)
        f: Future = Future()
        f.set_result(None)
        return f

    def destroy_async_checkpoint_pg(self) -> None:
        pass


def prepare(fn):
    def wrapper(self, *args, **kwargs):
        self.alpaca_path = os.environ["ALPACA_PATH"]
        self.tokenizer_path = os.environ["QWEN3_MOE_PATH"]
        self.temp_dir = tempfile.TemporaryDirectory()
        self.fake_hf_model_dir = Path(self.temp_dir.name) / "fake_hf_model"
        self.work_dir = Path(self.temp_dir.name) / "work_dir"

        self.fake_hf_model_dir.mkdir()
        (self.fake_hf_model_dir / "config.json").write_text('{"model_type": "fake_model"}')
        (self.fake_hf_model_dir / "model.safetensors").write_text("fake weights")
        ret = fn(self, *args, **kwargs)
        self.temp_dir.cleanup()
        return ret

    return wrapper


class TestTrainerSaveHF(DistributedTestBase):
    def create_pg(self, device):
        ret = super().create_pg(device)
        os.environ["LOCAL_RANK"] = str(dist.get_rank())
        return ret

    @patch("xtuner.v1.train.trainer.is_hf_model_path", Mock(return_value=True))
    @patch("xtuner.v1.train.trainer.Trainer.build_engine", Mock(side_effect=lambda *args, **kwargs: FakeEngine()))
    @patch("xtuner.v1.train.trainer.Trainer._prepare_model_input", Mock(return_value=[]))
    @prepare
    def test_save_hf_interval(self):
        """Test save_hf is called at correct intervals during training."""
        self.create_pg(DEVICE)
        work_dir_list = [self.work_dir]
        dist.broadcast_object_list(work_dir_list, src=0)
        self.work_dir = Path(work_dir_list[0])
        model_cfg = Qwen3MoE30BA3Config()
        optim_cfg = AdamWConfig(lr=1e-4, weight_decay=0.01)
        fsdp_cfg = FSDPConfig(tp_size=1)
        dataset_cfg = [
            {
                "dataset": DatasetConfig(name="alpaca", anno_path=self.alpaca_path, sample_ratio=1.0),
                "tokenize_fn": FTDPTokenizeFnConfig(),
            },
        ]
        dataloader_cfg = DataloaderConfig()
        lr_cfg = LRConfig(lr_type="constant", warmup_ratio=0.1, lr_min=1e-6)

        trainer = Trainer(
            load_from=str(self.fake_hf_model_dir),
            model_cfg=model_cfg,
            optim_cfg=optim_cfg,
            fsdp_cfg=fsdp_cfg,
            dataset_cfg=dataset_cfg,
            dataloader_cfg=dataloader_cfg,
            lr_cfg=lr_cfg,
            tokenizer_path=self.tokenizer_path,
            global_batch_size=2,
            total_step=10,
            work_dir=str(self.work_dir),
            hf_interval=3,
            hf_max_keep=2,
            seed=42,
            debug=False,
        )

        # Run training
        trainer.fit()
        dist.barrier()

        # Verify save_hf was called at expected intervals
        expected_saves = [3, 6, 9, 10]  # steps 3, 6, 9, 10
        self.assertEqual(len(trainer._engine.save_hf_calls), 4)

        for i, step in enumerate(expected_saves):
            expected_path = str(self.work_dir / trainer.exp_dir.name / f"hf-{step}")
            self.assertEqual(trainer._engine.save_hf_calls[i], expected_path)

        # Verify max_keep logic by checking filesystem - should only keep last 2
        exp_dir = self.work_dir / trainer.exp_dir.name
        hf_dirs = [d for d in exp_dir.iterdir() if d.name.startswith("hf-") and d.is_dir()]

        # Should only have 3 directories: hf-9, hf-10, hf-latest left due to max_keep=2
        self.assertEqual(len(hf_dirs), 3)

        # Should have the last 2 checkpoints: hf-9 and hf-10, and hf-latest
        expected_dirs = {"hf-9", "hf-10", "hf-latest"}
        actual_dirs = {d.name for d in hf_dirs}
        self.assertEqual(actual_dirs, expected_dirs)

        # Verify the files were actually created and contain expected content
        for hf_dir in hf_dirs:
            model_file = hf_dir / "model.safetensors"
            config_file = hf_dir / "config.json"
            self.assertTrue(model_file.exists())
            self.assertTrue(config_file.exists())
            self.assertEqual(model_file.read_text(), "fake model weights")
            self.assertEqual(config_file.read_text(), '{"model_type": "fake_model"}')

    @patch("xtuner.v1.train.trainer.is_hf_model_path", Mock(return_value=True))
    @patch("xtuner.v1.train.trainer.Trainer.build_engine", Mock(side_effect=lambda *args, **kwargs: FakeEngine()))
    @patch("xtuner.v1.train.trainer.Trainer._prepare_model_input", Mock(return_value=[]))
    @prepare
    def test_hf_interval_zero_never_exports(self):
        """``hf_interval=0`` never exports in the Huggingface format, not at the end either."""
        self.create_pg(DEVICE)
        work_dir_list = [self.work_dir]
        dist.broadcast_object_list(work_dir_list, src=0)
        self.work_dir = Path(work_dir_list[0])
        trainer = Trainer(
            load_from=str(self.fake_hf_model_dir),
            model_cfg=Qwen3MoE30BA3Config(),
            optim_cfg=AdamWConfig(lr=1e-4, weight_decay=0.01),
            fsdp_cfg=FSDPConfig(tp_size=1),
            dataset_cfg=[
                {
                    "dataset": DatasetConfig(name="alpaca", anno_path=self.alpaca_path, sample_ratio=1.0),
                    "tokenize_fn": FTDPTokenizeFnConfig(),
                },
            ],
            dataloader_cfg=DataloaderConfig(),
            lr_cfg=LRConfig(lr_type="constant", warmup_ratio=0.1, lr_min=1e-6),
            tokenizer_path=self.tokenizer_path,
            global_batch_size=2,
            total_step=10,
            work_dir=str(self.work_dir),
            hf_interval=0,
            hf_max_keep=2,
            seed=42,
            debug=False,
        )
        trainer.fit()
        dist.barrier()
        assert trainer._engine.save_hf_calls == []

    @patch("xtuner.v1.train.trainer.is_hf_model_path", Mock(return_value=True))
    @prepare
    def test_hf_interval_refuses_a_negative_interval(self):
        """A negative ``hf_interval`` has every step for a multiple: it would export at each step."""
        # The check comes before anything that needs a process group.
        with self.assertRaisesRegex(ValueError, "hf_interval must be None or not negative, got -1"):
            Trainer(
                load_from=str(self.fake_hf_model_dir),
                model_cfg=Qwen3MoE30BA3Config(),
                optim_cfg=AdamWConfig(lr=1e-4, weight_decay=0.01),
                fsdp_cfg=FSDPConfig(tp_size=1),
                dataset_cfg=[
                    {
                        "dataset": DatasetConfig(name="alpaca", anno_path=self.alpaca_path, sample_ratio=1.0),
                        "tokenize_fn": FTDPTokenizeFnConfig(),
                    },
                ],
                dataloader_cfg=DataloaderConfig(),
                lr_cfg=LRConfig(lr_type="constant", warmup_ratio=0.1, lr_min=1e-6),
                tokenizer_path=self.tokenizer_path,
                global_batch_size=2,
                total_step=10,
                work_dir=str(self.work_dir),
                hf_interval=-1,
                seed=42,
                debug=False,
            )

    @patch("xtuner.v1.train.trainer.is_hf_model_path", Mock(return_value=True))
    @patch("xtuner.v1.train.trainer.Trainer.build_engine", Mock(side_effect=lambda *args, **kwargs: FakeEngine()))
    @patch("xtuner.v1.train.trainer.Trainer._prepare_model_input", Mock(return_value=[]))
    @prepare
    def test_save_checkpoint_interval(self):
        self.create_pg(DEVICE)
        work_dir_list = [self.work_dir]
        dist.broadcast_object_list(work_dir_list, src=0)
        self.work_dir = Path(work_dir_list[0])
        model_cfg = Qwen3MoE30BA3Config()
        optim_cfg = AdamWConfig(lr=1e-4, weight_decay=0.01)
        fsdp_cfg = FSDPConfig(tp_size=1)
        dataset_cfg = [
            {
                "dataset": DatasetConfig(name="alpaca", anno_path=self.alpaca_path, sample_ratio=1.0),
                "tokenize_fn": FTDPTokenizeFnConfig(),
            },
        ]
        dataloader_cfg = DataloaderConfig()
        lr_cfg = LRConfig(lr_type="constant", warmup_ratio=0.1, lr_min=1e-6)

        # 1. Only save checkpoint at last step
        trainer = Trainer(
            load_from=str(self.fake_hf_model_dir),
            model_cfg=model_cfg,
            optim_cfg=optim_cfg,
            fsdp_cfg=fsdp_cfg,
            dataset_cfg=dataset_cfg,
            dataloader_cfg=dataloader_cfg,
            lr_cfg=lr_cfg,
            tokenizer_path=self.tokenizer_path,
            global_batch_size=2,
            total_step=10,
            work_dir=str(self.work_dir),
            hf_interval=3,
            hf_max_keep=2,
            seed=42,
            debug=False,
            checkpoint_interval=5,
        )

        trainer.fit()
        dist.barrier()
        assert len(trainer.meta.latest_exp.checkpoint_list) == 2
        for checkpoint, step in zip(trainer.meta.latest_exp.checkpoint_list, [5, 10]):
            assert f"step-{step}" in str(checkpoint)
            assert os.path.exists(checkpoint)

        # save checkpoint at step 3 6 9 10
        trainer = Trainer(
            load_from=str(self.fake_hf_model_dir),
            model_cfg=model_cfg,
            optim_cfg=optim_cfg,
            fsdp_cfg=fsdp_cfg,
            dataset_cfg=dataset_cfg,
            dataloader_cfg=dataloader_cfg,
            lr_cfg=lr_cfg,
            tokenizer_path=self.tokenizer_path,
            global_batch_size=2,
            total_step=10,
            work_dir=str(self.work_dir),
            hf_interval=3,
            hf_max_keep=2,
            seed=42,
            debug=False,
            checkpoint_interval=3,
        )

        trainer.fit()
        dist.barrier()
        assert len(trainer.meta.latest_exp.checkpoint_list) == 4
        for checkpoint, step in zip(trainer.meta.latest_exp.checkpoint_list, [3, 6, 9, 10]):
            assert f"step-{step}" in str(checkpoint)
            assert os.path.exists(checkpoint)

    @patch("xtuner.v1.train.trainer.is_hf_model_path", Mock(return_value=True))
    @patch("xtuner.v1.train.trainer.Trainer.build_engine", Mock(side_effect=lambda *args, **kwargs: FakeEngine()))
    @patch("xtuner.v1.train.trainer.Trainer._prepare_model_input", Mock(return_value=[]))
    @prepare
    def test_async_save_checkpoint_interval(self):
        self.create_pg(DEVICE)
        work_dir_list = [self.work_dir]
        dist.broadcast_object_list(work_dir_list, src=0)
        self.work_dir = Path(work_dir_list[0])
        model_cfg = Qwen3MoE30BA3Config()
        optim_cfg = AdamWConfig(lr=1e-4, weight_decay=0.01)
        fsdp_cfg = FSDPConfig(tp_size=1)
        dataset_cfg = [
            {
                "dataset": DatasetConfig(name="alpaca", anno_path=self.alpaca_path, sample_ratio=1.0),
                "tokenize_fn": FTDPTokenizeFnConfig(),
            },
        ]
        dataloader_cfg = DataloaderConfig()
        lr_cfg = LRConfig(lr_type="constant", warmup_ratio=0.1, lr_min=1e-6)

        trainer = Trainer(
            load_from=str(self.fake_hf_model_dir),
            model_cfg=model_cfg,
            optim_cfg=optim_cfg,
            fsdp_cfg=fsdp_cfg,
            dataset_cfg=dataset_cfg,
            dataloader_cfg=dataloader_cfg,
            lr_cfg=lr_cfg,
            tokenizer_path=self.tokenizer_path,
            global_batch_size=2,
            total_step=10,
            work_dir=str(self.work_dir),
            hf_interval=3,
            hf_max_keep=2,
            seed=42,
            debug=False,
            checkpoint_interval=5,
            async_checkpoint=True,
        )

        trainer.fit()
        dist.barrier()
        assert len(trainer.meta.latest_exp.checkpoint_list) == 2
        for checkpoint, step in zip(trainer.meta.latest_exp.checkpoint_list, [5, 10]):
            assert f"step-{step}" in str(checkpoint)
            assert os.path.exists(checkpoint)
            weights_dir = Path(checkpoint) / "weights"
            assert weights_dir.exists(), f"Expected weights dir at {weights_dir}"

    @patch("xtuner.v1.train.trainer.is_hf_model_path", Mock(return_value=True))
    @patch("xtuner.v1.train.trainer.Trainer.build_engine", Mock(side_effect=lambda *args, **kwargs: FakeEngine()))
    @patch("xtuner.v1.train.trainer.Trainer._prepare_model_input", Mock(return_value=[]))
    @prepare
    def test_resume(self):
        self.create_pg(DEVICE)
        work_dir_list = [self.work_dir]
        dist.broadcast_object_list(work_dir_list, src=0)
        self.work_dir = Path(work_dir_list[0])
        model_cfg = Qwen3MoE30BA3Config()
        optim_cfg = AdamWConfig(lr=1e-4, weight_decay=0.01)
        fsdp_cfg = FSDPConfig(tp_size=1)
        dataset_cfg = [
            {
                "dataset": DatasetConfig(name="alpaca", anno_path=self.alpaca_path, sample_ratio=1.0),
                "tokenize_fn": FTDPTokenizeFnConfig(),
            },
        ]
        dataloader_cfg = DataloaderConfig()
        # Keep warmup_steps > 0 at total_step 6 and 10 so both sides build SequentialLR (0 returns LambdaLR).
        lr_cfg = LRConfig(lr_type="constant", warmup_ratio=0.2, lr_min=1e-6)

        # 1. Only save checkpoint at last step
        trainer = Trainer(
            load_from=str(self.fake_hf_model_dir),
            model_cfg=model_cfg,
            optim_cfg=optim_cfg,
            fsdp_cfg=fsdp_cfg,
            dataset_cfg=dataset_cfg,
            dataloader_cfg=dataloader_cfg,
            lr_cfg=lr_cfg,
            tokenizer_path=self.tokenizer_path,
            global_batch_size=2,
            total_step=6,
            work_dir=str(self.work_dir),
            hf_interval=3,
            hf_max_keep=2,
            seed=42,
            debug=False,
            checkpoint_interval=2,
            checkpoint_maxkeep=2,
        )

        trainer.fit()
        dist.barrier()
        # 0. Test checkpoint_maxkeep is consistent with meta file
        assert len(trainer.meta.latest_exp.checkpoint_list) == 2

        # Test resume
        # TODO: It's hard to test the accuracy of resuming in unit test now, need to improve
        # 1. Test auto_resume

        # 1.0 Resuming with the same length restores the saved scheduler state. `warmup_steps`
        # rounds to 0 for 6 steps and to 1 for 10, so this is also the branch that keeps
        # `load_state_dict` on the same scheduler layout.
        same_length_resume = Trainer(
            load_from=str(self.fake_hf_model_dir),
            model_cfg=model_cfg,
            optim_cfg=optim_cfg,
            fsdp_cfg=fsdp_cfg,
            dataset_cfg=dataset_cfg,
            dataloader_cfg=dataloader_cfg,
            lr_cfg=lr_cfg,
            tokenizer_path=self.tokenizer_path,
            global_batch_size=2,
            total_step=6,
            work_dir=str(self.work_dir),
            hf_interval=3,
            hf_max_keep=2,
            seed=42,
            debug=False,
            checkpoint_interval=2,
            checkpoint_maxkeep=2,
            auto_resume=True,
        )
        # Construction itself resumes from the checkpoint, so reaching this line means the saved
        # scheduler state loaded into the freshly built one.
        assert same_length_resume.cur_step == 6

        # 1.1 Extending the run reschedules the remaining steps instead of restoring a state whose
        # layout no longer matches (`SequentialLR` vs plain `LambdaLR`).
        resume_trainer1 = Trainer(
            load_from=str(self.fake_hf_model_dir),
            model_cfg=model_cfg,
            optim_cfg=optim_cfg,
            fsdp_cfg=fsdp_cfg,
            dataset_cfg=dataset_cfg,
            dataloader_cfg=dataloader_cfg,
            lr_cfg=lr_cfg,
            tokenizer_path=self.tokenizer_path,
            global_batch_size=2,
            total_step=10,
            work_dir=str(self.work_dir),
            hf_interval=3,
            hf_max_keep=2,
            seed=42,
            debug=False,
            checkpoint_interval=2,
            checkpoint_maxkeep=2,
            auto_resume=True,
        )
        assert resume_trainer1.cur_step == 6
        assert resume_trainer1.exp_dir == trainer.exp_dir
        resume_trainer1.fit()
        dist.barrier()

        # 1.2 auto_resume twice
        resume_trainer1_2 = Trainer(
            load_from=str(self.fake_hf_model_dir),
            model_cfg=model_cfg,
            optim_cfg=optim_cfg,
            fsdp_cfg=fsdp_cfg,
            dataset_cfg=dataset_cfg,
            dataloader_cfg=dataloader_cfg,
            lr_cfg=lr_cfg,
            tokenizer_path=self.tokenizer_path,
            global_batch_size=2,
            total_step=16,
            work_dir=str(self.work_dir),
            hf_interval=3,
            hf_max_keep=2,
            seed=42,
            debug=False,
            checkpoint_interval=2,
            checkpoint_maxkeep=2,
            auto_resume=True,
        )
        assert resume_trainer1_2.cur_step == 10
        assert resume_trainer1_2.exp_dir == trainer.exp_dir
        resume_trainer1_2.fit()
        assert resume_trainer1_2.cur_step == 16
        dist.barrier()

        # 2. Test resume_from
        resume_trainer2 = Trainer(
            load_from=str(self.fake_hf_model_dir),
            model_cfg=model_cfg,
            optim_cfg=optim_cfg,
            fsdp_cfg=fsdp_cfg,
            dataset_cfg=dataset_cfg,
            dataloader_cfg=dataloader_cfg,
            lr_cfg=lr_cfg,
            tokenizer_path=self.tokenizer_path,
            global_batch_size=2,
            total_step=20,
            work_dir=str(self.work_dir),
            hf_interval=3,
            hf_max_keep=2,
            seed=42,
            debug=False,
            checkpoint_interval=5,
            checkpoint_maxkeep=2,
            load_checkpoint_cfg=LoadCheckpointConfig(
                checkpoint_path=resume_trainer1_2.meta.latest_exp.checkpoint_list[-2],
            ),
        )
        assert resume_trainer2.cur_step == 14
        resume_trainer2.fit()
        assert resume_trainer2.cur_step == 20
        assert resume_trainer2.exp_dir != resume_trainer1_2.exp_dir

    @property
    def world_size(self) -> int:
        return int(os.getenv("XTUNER_TEST_WORLD_SIZE", "2"))


class TestTrainerConfig(DeterministicDDPTestCase):
    def prepare(self):
        self.create_pg(DEVICE)
        self.dataset_config = [
            {
                "dataset": DatasetConfig(name="alpaca", anno_path=os.environ["ALPACA_PATH"], sample_ratio=1.0),
                "tokenize_fn": OpenaiTokenizeFunctionConfig(max_length=16386, chat_template="qwen3"),
                # "tokenize_fn": FTDPTokenizeFnConfig(max_length=16386),
            },
        ]
        self.dataloader_config = DataloaderConfig(pack_max_length=100)

        self.optim_cfg = AdamWConfig(lr=0.1, weight_decay=0.1)
        self.lr_cfg = LRConfig(lr_type="cosine", lr_min=0.001, warmup_ratio=0.03)
        self.fsdp_cfg = FSDPConfig()
        temp_dir = tempfile.TemporaryDirectory()
        if dist.get_rank() == 0:
            temp_dir = [temp_dir.name]
        else:
            temp_dir = [None]
        dist.broadcast_object_list(temp_dir, src=0)
        self.temp_dir = temp_dir[0]

    def cleanup_trainer(self, trainer: Trainer):
        if dist.get_rank() == 0:
            shutil.rmtree(trainer.work_dir, ignore_errors=True)
        dist.barrier()

    def build_trainer_cfg(self, model_cfg):
        return TrainerConfig(
            model_cfg=model_cfg,
            optim_cfg=self.optim_cfg,
            dataset_cfg=self.dataset_config,
            dataloader_cfg=self.dataloader_config,
            lr_cfg=self.lr_cfg,
            loss_cfg=CELossConfig(mode="chunk", chunk_size=1024),
            global_batch_size=8,
            sp_size=1,
            total_epoch=10,
            seed=42,
            checkpoint_interval=1,
            tokenizer_path=None,
            fsdp_cfg=self.fsdp_cfg,
            work_dir=self.temp_dir,
        )

    def test_dump_trainer_config(self):
        model_cfg_list = [
            Qwen3Dense4BConfig(),
            Qwen3Dense8BConfig(),
            Qwen3MoE30BA3Config(),
            Qwen3MoE235BA22Config(),
            InternS1MiniConfig(),
            InternS1Config(),
            InternVL3P5Dense8BConfig(),
            InternVL3P5MoE30BA3Config(),
        ]

        for model_cfg in model_cfg_list:
            trainer_cfg = self.build_trainer_cfg(model_cfg)
            self._dump_trainer_config(trainer_cfg)

    def _dump_trainer_config(self, trainer_cfg: TrainerConfig):
        trainer_cfg.model_dump_json()
        trainer_cfg.model_dump()
        pickle.dumps(trainer_cfg)

    @parametrize.parametrize(
        "pack_to_max_length,compile_cfg,torch_compile,success",
        [
            # compile_cfg could be Any if pack_to_max_length is True
            (True, None, True, True),
            (True, {}, True, True),
            # torch_compile could be Any if pack_to_max_length is True
            (True, None, True, True),  # TODO: removed in version 1.1.0 (FSDPConfig.torch_compile is deprecated)
            (True, None, False, True),
            # compile_cfg must be False or {} when pack_to_max_length is False
            (False, False, True, True),
            (False, {}, True, True),
            (False, None, True, False),
            # torch_compile must be False when pack_to_max_length is False
            (False, None, False, True),
            (False, None, True, False),
        ],
    )
    def test_resolve_compile(self, pack_to_max_length, compile_cfg, torch_compile, success: bool):
        model_cfg = Qwen3Dense4BConfig()
        trainer_cfg = self.build_trainer_cfg(model_cfg)

        # `model_cfg.compile_cfg` should not be True when `pack_to_max_length` is False
        trainer_cfg.model_cfg.compile_cfg = compile_cfg
        trainer_cfg.dataloader_cfg.pack_to_max_length = pack_to_max_length
        trainer_cfg.fsdp_cfg.torch_compile = torch_compile
        if not success:
            with self.assertRaises(RuntimeError):
                trainer = Trainer.from_config(trainer_cfg)
        else:
            trainer = Trainer.from_config(trainer_cfg)
            self.cleanup_trainer(trainer)

    @parametrize.parametrize(
        "model_ep_size,fsdp_ep_size,target_ep_size",
        [
            (1, 8, 8),
            (8, 1, 8),
        ],
    )
    @patch("xtuner.v1.train.trainer.Trainer.build_engine", Mock(side_effect=lambda *args, **kwargs: FakeEngine()))
    def test_resolve_ep_size(self, model_ep_size, fsdp_ep_size, target_ep_size):
        model_cfg = Qwen3MoE30BA3Config()
        trainer_cfg = self.build_trainer_cfg(model_cfg)

        # `model_cfg.compile_cfg` should not be True when `pack_to_max_length` is False
        trainer_cfg.model_cfg.ep_size = model_ep_size
        trainer_cfg.fsdp_cfg.ep_size = fsdp_ep_size
        trainer_cfg.global_batch_size = target_ep_size
        trainer = Trainer.from_config(trainer_cfg)
        assert trainer.config.model_cfg.ep_size == target_ep_size
        self.cleanup_trainer(trainer)

    def test_print_training_config(self):
        """Test that training config is printed on rank 0 only."""
        import json

        model_cfg = Qwen3Dense4BConfig()
        trainer_cfg = self.build_trainer_cfg(model_cfg)

        trainer = Trainer.from_config(trainer_cfg)

        # Wait for all processes to finish logging
        dist.barrier()

        # Read the log file for each rank
        rank = dist.get_rank()
        log_file = trainer.log_dir / f"rank{rank}.log"

        self.assertTrue(log_file.exists(), f"Log file should exist for rank {rank}")

        with open(log_file, "r") as f:
            log_content = f.read()

        if rank == 0:
            # Check that config was logged on rank 0
            self.assertIn("Training config:", log_content, "Config should be logged on rank 0")

            # Extract and verify the JSON content
            # Find the start of the JSON config in the log content
            config_marker = "Training config:"
            config_start_pos = log_content.find(config_marker)
            self.assertGreater(config_start_pos, -1, "Should find 'Training config:' in logs")

            # Extract the JSON part (everything after "Training config: ")
            json_start_pos = log_content.find("{", config_start_pos)
            self.assertGreater(json_start_pos, -1, "Should find JSON object in log")

            # Find the end of JSON by matching braces
            brace_count = 0
            json_end_pos = json_start_pos
            for i in range(json_start_pos, len(log_content)):
                if log_content[i] == "{":
                    brace_count += 1
                elif log_content[i] == "}":
                    brace_count -= 1
                    if brace_count == 0:
                        json_end_pos = i + 1
                        break

            json_str = log_content[json_start_pos:json_end_pos]
            config_dict = json.loads(json_str)

            # Verify key fields are present in the logged config
            self.assertIn("model_cfg", config_dict)
            self.assertIn("optim_cfg", config_dict)
            self.assertIn("global_batch_size", config_dict)
            self.assertEqual(config_dict["global_batch_size"], 8)
        else:
            # On non-rank-0, config should not be logged
            self.assertNotIn("Training config:", log_content, "Config should not be logged on non-rank-0")

        self.cleanup_trainer(trainer)

    @property
    def world_size(self) -> int:
        return int(os.getenv("XTUNER_TEST_WORLD_SIZE", "8"))


class CheckpointHookPickle:
    def __init__(self) -> None:
        self.count = 0

    def __call__(self, checkpoint, step, epoch, total_step, total_epoch):
        self.count += 1


class TestHooksConfig(DeterministicDDPTestCase):
    @property
    def world_size(self) -> int:
        return int(os.getenv("XTUNER_TEST_WORLD_SIZE", "4"))

    TOTAL_STEP = 10
    CHECKPOINT_INTERVAL = 5
    SNAPSHOT_INTERVAL = 2
    HF_INTERVAL = 10
    ERROR_MESG_PREFIX = "[HooksConfig Test Failed]: "

    def _build_trainer(self, hooks_config: HooksConfig):
        model_cfg = Qwen3MoE30BA3Config(num_hidden_layers=2, hidden_size=1024, moe_intermediate_size=384)
        dataset_config = [
            {
                "dataset": DatasetConfig(name="alpaca", anno_path=os.environ["ALPACA_PATH"], sample_ratio=1.0),
                "tokenize_fn": OpenaiTokenizeFunctionConfig(max_length=100, chat_template="qwen3"),
                # "tokenize_fn": FTDPTokenizeFnConfig(max_length=16386),
            },
        ]
        dataloader_config = DataloaderConfig(pack_max_length=100)

        optim_cfg = AdamWConfig(lr=0.1, weight_decay=0.1)
        lr_cfg = LRConfig(lr_type="cosine", lr_min=0.001, warmup_ratio=0.03)

        work_dir = tempfile.TemporaryDirectory().name
        if dist.get_rank() == 0:
            work_dir_list = [work_dir]
        else:
            work_dir_list = [None]
        dist.broadcast_object_list(work_dir_list, src=0)
        work_dir = work_dir_list[0]

        trainer_cfg = TrainerConfig(
            model_cfg=model_cfg,
            optim_cfg=optim_cfg,
            dataset_cfg=dataset_config,
            dataloader_cfg=dataloader_config,
            lr_cfg=lr_cfg,
            loss_cfg=CELossConfig(mode="chunk", chunk_size=1024),
            global_batch_size=self.world_size,
            sp_size=1,
            total_step=self.TOTAL_STEP,
            seed=42,
            checkpoint_interval=self.CHECKPOINT_INTERVAL,
            snapshot_interval=self.SNAPSHOT_INTERVAL,
            hf_interval=self.HF_INTERVAL,
            tokenizer_path=os.environ["QWEN3_MOE_PATH"],
            work_dir=work_dir,
            hooks_config=hooks_config,
        )
        return Trainer.from_config(trainer_cfg)

    def _cleanup_trainer(self, trainer: Trainer):
        if dist.get_rank() == 0:
            shutil.rmtree(trainer.work_dir, ignore_errors=True)
        dist.barrier()

    def test_hooks_config(self):
        self.create_pg(DEVICE)
        checkpoint_function_call_times = 0
        train_step_function_call_times = 0

        def checkpoint_hook(checkpoint, step, epoch, total_step, total_epoch):
            nonlocal checkpoint_function_call_times
            checkpoint_function_call_times += 1

        def train_step_hook(train_step_info, step, epoch, total_step, total_epoch):
            nonlocal train_step_function_call_times
            train_step_function_call_times += 1

        class CheckpointHook:
            def __init__(self) -> None:
                self.count = 0

            def __call__(self, checkpoint, step, epoch, total_step, total_epoch):
                self.count += 1

        class TrainStepHook:
            def connect_trainer(self, trainer: Trainer):
                self.trainer = weakref.ref(trainer)

            def __init__(self) -> None:
                self.count = 0

            def __call__(self, train_step_info, step, epoch, total_step, total_epoch):
                assert self.trainer().cur_step == step
                assert self.trainer().cur_epoch == epoch
                assert self.trainer().total_step == total_step
                assert self.trainer().total_epoch == total_epoch

                self.count += 1

        hooks_config = HooksConfig(
            after_save_dcp=[checkpoint_hook, CheckpointHook()],
            after_train_step=[train_step_hook, TrainStepHook()],
            after_save_hf=CheckpointHook(),
            after_save_snapshot=CheckpointHook(),
        )
        trainer = self._build_trainer(hooks_config)
        trainer.fit()

        self.assertEqual(
            checkpoint_function_call_times,
            2,
            self.ERROR_MESG_PREFIX + "Checkpoint hook not called expected times",
        )
        self.assertEqual(
            train_step_function_call_times,
            10,
            self.ERROR_MESG_PREFIX + "Train step hook not called expected times",
        )
        self.assertEqual(
            hooks_config.get_hooks(HookStage.AFTER_TRAIN_STEP)[1].count,
            10,
            self.ERROR_MESG_PREFIX + "Train step hook not called expected times",
        )
        self.assertEqual(
            hooks_config.get_hooks(HookStage.AFTER_SAVE_DCP)[1].count,
            2,
            self.ERROR_MESG_PREFIX + "Checkpoint hook not called expected times",
        )
        self.assertEqual(
            hooks_config.get_hooks(HookStage.AFTER_SAVE_HF)[0].count,
            1,
            self.ERROR_MESG_PREFIX + "HF checkpoint hook not called expected times",
        )
        # The last snapshot will not be saved fod dcp has been saved.
        self.assertEqual(
            hooks_config.get_hooks(HookStage.AFTER_SAVE_SNAPSHOT)[0].count,
            4,
            self.ERROR_MESG_PREFIX + "Snapshot hook not called expected times",
        )
        self._cleanup_trainer(trainer)

    def test_async_hf_save_hook_timing(self):
        self.create_pg(DEVICE)

        class AsyncHFHook:
            def __init__(self) -> None:
                self.calls: list[tuple[int, int, Path, bool]] = []
                self.trainer: weakref.ReferenceType[Trainer] | None = None

            def connect_trainer(self, trainer: Trainer):
                self.trainer = weakref.ref(trainer)

            def __call__(self, checkpoint, step, epoch, total_step, total_epoch):
                assert self.trainer is not None
                trainer = self.trainer()
                assert trainer is not None
                checkpoint = Path(checkpoint)
                self.calls.append((step, trainer.cur_step, checkpoint, checkpoint.exists()))

        async_hf_hook = AsyncHFHook()
        hooks_config = HooksConfig(after_save_hf=async_hf_hook)

        model_cfg = Qwen3MoE30BA3Config(num_hidden_layers=2, hidden_size=1024, moe_intermediate_size=384)
        dataset_config = [
            {
                "dataset": DatasetConfig(name="alpaca", anno_path=os.environ["ALPACA_PATH"], sample_ratio=1.0),
                "tokenize_fn": OpenaiTokenizeFunctionConfig(max_length=100, chat_template="qwen3"),
            },
        ]
        dataloader_config = DataloaderConfig(pack_max_length=100)

        optim_cfg = AdamWConfig(lr=0.1, weight_decay=0.1)
        lr_cfg = LRConfig(lr_type="cosine", lr_min=0.001, warmup_ratio=0.03)

        temp_dir = tempfile.TemporaryDirectory()
        work_dir = temp_dir.name
        if dist.get_rank() == 0:
            work_dir_list = [work_dir]
        else:
            work_dir_list = [None]
        dist.broadcast_object_list(work_dir_list, src=0)
        work_dir = work_dir_list[0]

        trainer_cfg = TrainerConfig(
            model_cfg=model_cfg,
            optim_cfg=optim_cfg,
            dataset_cfg=dataset_config,
            dataloader_cfg=dataloader_config,
            lr_cfg=lr_cfg,
            loss_cfg=CELossConfig(mode="chunk", chunk_size=1024),
            global_batch_size=self.world_size,
            sp_size=1,
            total_step=4,
            seed=42,
            checkpoint_interval=None,
            snapshot_interval=None,
            async_hf_export=True,
            hf_interval=2,
            hf_max_keep=2,
            tokenizer_path=os.environ["QWEN3_MOE_PATH"],
            work_dir=work_dir,
            hooks_config=hooks_config,
        )
        trainer = Trainer.from_config(trainer_cfg)
        try:
            trainer.fit()

            self.assertEqual(
                [step for step, _, _, _ in async_hf_hook.calls],
                [2, 4],
                self.ERROR_MESG_PREFIX + "Async HF hook not called at expected steps",
            )
            for save_step, trainer_step, checkpoint, exists in async_hf_hook.calls:
                self.assertLessEqual(
                    trainer_step,
                    min(save_step + 2, trainer.total_step),
                    self.ERROR_MESG_PREFIX + "Async HF finalize lagged behind the next save point",
                )
                self.assertIn(
                    f"hf-{save_step}",
                    checkpoint.as_posix(),
                    self.ERROR_MESG_PREFIX + "Async HF hook checkpoint path has unexpected step",
                )
                self.assertTrue(exists, self.ERROR_MESG_PREFIX + "Async HF hook ran before checkpoint was visible")

            self.assertEqual(
                [Path(path).name for path in trainer.meta.latest_exp.hf_checkpoint_list],
                ["hf-2", "hf-4"],
                self.ERROR_MESG_PREFIX + "Async HF meta checkpoint list mismatch",
            )
        finally:
            self._cleanup_trainer(trainer)
            temp_dir.cleanup()

    def test_serialize_hooks_config(self):
        self.create_pg(DEVICE)

        class CheckpointHook:
            def __init__(self) -> None:
                self.count = 0

            def __call__(self, checkpoint, step, epoch, total_step, total_epoch):
                self.count += 1

        hooks_config = HooksConfig(
            after_train_step=CheckpointHook(),
            after_save_dcp=CheckpointHookPickle(),
        )
        dumped = pickle.dumps(hooks_config)
        loaded = pickle.loads(dumped)
        assert len(loaded.get_hooks(HookStage.AFTER_TRAIN_STEP)) == 0  # <local> object cannot be serialized
        assert len(loaded.get_hooks(HookStage.AFTER_SAVE_DCP)) == 1


@patch("xtuner.v1.train.trainer.Trainer._prepare_model_input", Mock(return_value=[]))
@patch("xtuner.v1.train.trainer.Trainer.build_engine", Mock(side_effect=lambda *args, **kwargs: FakeEngine()))
def test_resume_and_load_checkpoint_cfg(tmp_path: Path, capfd):
    # 0. prepare environment
    os.environ["LOCAL_RANK"] = "0"
    os.environ["RANK"] = "0"
    os.environ["WORLD_SIZE"] = "1"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29500"

    alpaca_path = os.environ["ALPACA_PATH"]
    tokenizer_path = os.environ["QWEN3_MOE_PATH"]

    work_dir0 = tmp_path / "work_dir0"
    work_dir = tmp_path / "work_dir"
    fake_hf_model_dir = tmp_path / "fake_hf_model"
    fake_hf_model_dir.mkdir()
    (fake_hf_model_dir / "config.json").write_text('{"model_type": "fake_model"}')
    (fake_hf_model_dir / "model.safetensors").write_text("fake weights")

    model_cfg = Qwen3MoE30BA3Config()
    optim_cfg = AdamWConfig(lr=1e-4, weight_decay=0.01)

    dataset_cfg = [
        {
            "dataset": DatasetConfig(name="alpaca", anno_path=alpaca_path, sample_ratio=1.0),
            "tokenize_fn": FTDPTokenizeFnConfig(),
        },
    ]
    dataloader_cfg = DataloaderConfig(dataset_config_list=dataset_cfg)
    lr_cfg = LRConfig(lr_type="constant", warmup_ratio=0.1, lr_min=1e-6)

    trainer0 = Trainer(
        load_from=fake_hf_model_dir,
        model_cfg=model_cfg,
        optim_cfg=optim_cfg,
        dataloader_cfg=dataloader_cfg,
        lr_cfg=lr_cfg,
        tokenizer_path=tokenizer_path,
        global_batch_size=2,
        checkpoint_interval=5,
        total_step=10,
        work_dir=work_dir0,
    )
    trainer0.fit()
    # saved two checkpoints at step 5 and 10
    print(f"trainer0.meta.latest_exp.checkpoint_list: {trainer0.meta.latest_exp.checkpoint_list}")
    assert len(trainer0.meta.latest_exp.checkpoint_list) == 2

    # 1. create: first train with auto_resume and load_checkpoint_cfg from trainer0's checkpoint
    checkpoint_path = Path(trainer0.meta.latest_exp.latest_checkpoint)
    auto_resume = True
    load_checkpoint_cfg = LoadCheckpointConfig(
        checkpoint_path=checkpoint_path,
        load_optimizer_states=True,
        load_optimizer_args=True,
        load_dataset=False,
        load_scheduler=False,
        offload_optimizer_first_step=True,
    )

    load_artifacts = {}

    def load_dcp(**_):
        class TemporaryState:
            pass

        temporary_state = TemporaryState()
        temporary_state.cycle = temporary_state
        load_artifacts["temporary_state"] = weakref.ref(temporary_state)

        if DEVICE == "cuda":
            temporary_state.cuda_tensor = torch.empty(16 * 1024 * 1024, dtype=torch.uint8, device=DEVICE)
            load_artifacts["temporary_tensor"] = weakref.ref(temporary_state.cuda_tensor)

    # 2. operate
    with (
        patch.object(Dataloader, "load_state_dict") as mock_data_load_state_dict,
        patch.object(FakeEngine, "load_dcp", side_effect=load_dcp) as mock_load_dcp,
        patch.object(SequentialLR, "load_state_dict") as mock_lr_load_state_dict,
    ):
        trainer = Trainer(
            load_from=fake_hf_model_dir,
            model_cfg=model_cfg,
            optim_cfg=optim_cfg,
            dataloader_cfg=dataloader_cfg,
            lr_cfg=lr_cfg,
            tokenizer_path=tokenizer_path,
            global_batch_size=2,
            total_step=20,
            checkpoint_interval=5,
            work_dir=work_dir,
            auto_resume=auto_resume,
            load_checkpoint_cfg=load_checkpoint_cfg,
        )

        # 3. check: auto_resume does not overwrite load_checkpoint_cfg at first time
        mock_data_load_state_dict.assert_not_called()
        mock_lr_load_state_dict.assert_not_called()
        mock_load_dcp.assert_called_once_with(
            weights_dir=checkpoint_path / Trainer._SAVE_WEIGHTS_DIR,
            load_states=True,
            load_args=True,
        )
        assert load_artifacts["temporary_state"]() is None
        if DEVICE == "cuda":
            assert load_artifacts["temporary_tensor"]() is None
            assert "[Checkpoint Resume Memory]" in capfd.readouterr().err
        assert trainer._engine.optimizer_device_calls == ["cpu"]
        # assert trainer._load_checkpoint_cfg.load_dataset is False
        # assert trainer._load_checkpoint_cfg.load_scheduler is False
        trainer.fit()
        assert trainer._engine.optimizer_device_calls == ["cpu", str(DEVICE)]

    # 4. 2nd create: resume train with auto_resume and load_checkpoint_cfg
    with (
        patch.object(Dataloader, "load_state_dict") as mock_data_load_state_dict,
        patch.object(FakeEngine, "load_dcp") as mock_load_dcp,
        patch.object(SequentialLR, "load_state_dict") as mock_lr_load_state_dict,
    ):
        latest_checkpoint = Path(trainer.meta.latest_exp.latest_checkpoint)
        trainer2 = Trainer(
            load_from=fake_hf_model_dir,
            model_cfg=model_cfg,
            optim_cfg=optim_cfg,
            dataloader_cfg=dataloader_cfg,
            lr_cfg=lr_cfg,
            tokenizer_path=tokenizer_path,
            global_batch_size=2,
            total_step=30,
            checkpoint_interval=5,
            work_dir=work_dir,
            auto_resume=auto_resume,
            load_checkpoint_cfg=load_checkpoint_cfg,
        )

        # 5. check: auto_resume overrides load_checkpoint_cfg when resume train
        assert str(trainer2._load_checkpoint_cfg.checkpoint_path) == str(latest_checkpoint)
        print(f"mock_data_load_state_dict.call_count: {mock_data_load_state_dict.call_count}")
        mock_data_load_state_dict.assert_called_once()
        # The checkpoint was written for total_step=20 and this run has 30. Extending a run
        # reschedules the remaining steps, so the saved LR state is deliberately not restored.
        mock_lr_load_state_dict.assert_not_called()
        mock_load_dcp.assert_called_once_with(
            weights_dir=latest_checkpoint / Trainer._SAVE_WEIGHTS_DIR,
            load_states=True,
            load_args=True,
        )
        # assert trainer2._load_checkpoint_cfg.load_dataset is True
        # assert trainer2._load_checkpoint_cfg.load_scheduler is True
        # assert trainer2._load_checkpoint_cfg.load_optimizer_states is True
        # assert trainer2._load_checkpoint_cfg.load_optimizer_args is True

    dist.destroy_process_group()
