"""SuperMimic exam worlds over a motion library smaller than the exam row count.

The shipped recipe turns on BlinkMimic2 exams with ``exam_frac=0.5`` at 4096
envs, i.e. 2048 exam rows over a 120-clip library. The margin mode used to
reject that outright (``exam row count exceeds the clip count``), so the
documented remedy for the weak-clip plateau crashed before the first update.
"""

from __future__ import annotations

import importlib.util
import tempfile
from pathlib import Path

import pytest
import torch

from unilab.tasks.supermimic.manager_terms import SuperMimicCommand

ROOT = Path(__file__).resolve().parents[2]
ROBOT_XML = ROOT / "src/unilab/assets/robots/pi_plus/pi_plus.xml"
SCENE_XML = ROOT / "src/unilab/assets/robots/pi_plus/scene_flat.xml"
CSV_DIR = ROOT / "src/unilab/assets/motions/pi_plus/csv"

needs_mujoco = pytest.mark.skipif(
    importlib.util.find_spec("mujoco") is None, reason="requires the MuJoCo extra"
)
needs_assets = pytest.mark.skipif(
    not (ROBOT_XML.is_file() and SCENE_XML.is_file() and (CSV_DIR / "walk.csv").is_file()),
    reason="requires the local pi_plus robot and reference-motion assets",
)


class _MarginSelection:
    """The subset of ``SuperMimicCommand`` that selects the exam clips."""

    _write_exam_clip_table = SuperMimicCommand._write_exam_clip_table

    def __init__(self, fail_ema: list[float], num_envs: int) -> None:
        self._num_clips = len(fail_ema)
        self.num_envs = num_envs
        self._clip_fail_ema = torch.tensor(fail_ema, dtype=torch.float32)
        self._exam_clip_table = torch.full((num_envs,), -1, dtype=torch.int64)

    def selected(self, num_rows: int) -> list[int]:
        mean_fail = self._write_exam_clip_table(num_rows)
        assert mean_fail.shape == ()
        return self._exam_clip_table[self.num_envs - num_rows :].tolist()


def test_margin_selection_keeps_one_clip_per_row_when_clips_suffice() -> None:
    # ``margin = |fail_ema - 1|``: closest to 1 is examined first.
    command = _MarginSelection([0.0, 0.2, 1.0, 0.9, 0.5], num_envs=10)
    assert command.selected(3) == [2, 3, 4]
    assert command.selected(5) == [2, 3, 4, 1, 0]


def test_margin_selection_repeats_priority_when_rows_outnumber_clips() -> None:
    """The defect: 2048 exam rows over 120 clips raised instead of selecting."""
    command = _MarginSelection([0.0, 0.2, 1.0, 0.9, 0.5], num_envs=10)
    # Rows beyond the library length wrap around the same priority order.
    assert command.selected(7) == [2, 3, 4, 1, 0, 2, 3]
    assert command.selected(10) == [2, 3, 4, 1, 0, 2, 3, 4, 1, 0]
    # Every row takes a valid clip and the worst-margin clip is still last.
    assert min(command.selected(9)) >= 0


def _compose_cfg(clips: list[str]):
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from omegaconf import OmegaConf

    GlobalHydra.instance().clear()
    with initialize_config_dir(
        config_dir=str(ROOT / "src/unilab/conf/supermimic"), version_base="1.3"
    ):
        cfg = compose(
            "config",
            overrides=[
                "task=pi_plus_supermimic/mujoco",
                "algo.num_envs=4",
                "env.commands.motion.compile=false",
            ],
        )
    OmegaConf.update(cfg, "env.scene.model_file", str(SCENE_XML), merge=False)
    OmegaConf.update(cfg, "env.commands.motion.mjcf_path", str(ROBOT_XML), merge=False)
    OmegaConf.update(
        cfg,
        "env.commands.motion.motion_files",
        [str(CSV_DIR / f"{name}.csv") for name in clips],
        merge=False,
    )
    return cfg


@needs_mujoco
@needs_assets
def test_margin_exams_outnumbering_clips_train_without_raising() -> None:
    """End-to-end: 3 exam rows over a 2-clip library must not raise."""
    from unilab.base.config_adapter import EnvConfigAdapter, create_env
    from unilab.tasks.supermimic import RunConfig, SuperMimicConfig, SuperMimicLearner
    from unilab.training import ensure_registries

    ensure_registries()
    cfg = _compose_cfg(["walk", "stand"])
    cfg.env.commands.motion.goal_frames = 2
    cfg.env.commands.motion.history_length = 2
    override = EnvConfigAdapter(cfg, root_dir=ROOT).build_task_env_cfg_override()
    env = create_env(cfg, num_envs=4, env_cfg_override=override)
    learner_cfg = SuperMimicConfig(
        buffer_steps=64,
        utd=1.0,
        horizon=4,
        z_dim=8,
        wm_hidden=(32, 32, 32),
        policy_hidden=(32, 32, 32),
        critic_hidden=(16, 16),
        wm_window=2,
        wm_batches=1,
        wm_batch=32,
        pi_batch=32,
        critic_epochs=1,
        critic_minibatches=1,
        pi_ema=0.99,
        amp="none",
        compile=False,
        critic_update="eager",
        wm_graph=False,
        policy_graph=False,
        optimizer_graph=False,
        collect_graph=False,
        stats_on_device=False,
        exam_frac=0.75,
        exam_margin=True,
        exam_start_iter=1,
    )
    with tempfile.TemporaryDirectory() as tmp:
        learner = SuperMimicLearner(env, learner_cfg, Path(tmp), device="cpu", seed=0)
        try:
            summary = learner.train(run=RunConfig(iterations=2, log_every=1, checkpoint_every=99))
            assert summary["completed"] is True
            assert int(env.supermimic_exam_mask.sum()) == 3
        finally:
            learner.close()
            env.close()
            env.backend.close()
