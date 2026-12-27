"""Regression coverage for the PiPlus UFO A-plan optimizations."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import torch

from unilab.tasks.UFO.algorithms.fb_cpr_aux import FBcprAuxAgent
from unilab.tasks.UFO.config import (
    ActivatorArchiConfig,
    BackwardArchiConfig,
    DiscriminatorArchiConfig,
    FBCTrainConfig,
    FBModelConfig,
    ForwardArchiConfig,
)
from unilab.tasks.UFO.manager_terms import UFOCommand, _motion_source_fps_map
from unilab.tasks.UFO.motion_metadata import audit_motion_library

OBS_DIMS = {"state": 8, "privileged_state": 10, "last_action": 4, "history_actor": 6}
ACTION_DIM = 4


def _small_fb_agent() -> FBcprAuxAgent:
    forward = ForwardArchiConfig(
        hidden_dim=16, hidden_layers=1, embedding_layers=2, model="simple", num_parallel=2
    )
    model_cfg = FBModelConfig(
        z_dim=8,
        seq_length=2,
        history_length=4,
        f=forward,
        b=BackwardArchiConfig(hidden_dim=16, hidden_layers=1, norm=True),
        actor=ActivatorArchiConfig(
            hidden_dim=16, hidden_layers=1, embedding_layers=2, model="simple"
        ),
        critic=forward,
        aux_critic=forward,
        discriminator=DiscriminatorArchiConfig(hidden_dim=16, hidden_layers=1),
        shared_critic=True,
    )
    return FBcprAuxAgent(
        OBS_DIMS,
        ACTION_DIM,
        model_cfg,
        FBCTrainConfig(batch_size=8),
        device="cpu",
        seed=0,
    )


def test_ufo_reward_z_default_uses_softmax_10r_weighting() -> None:
    agent = _small_fb_agent()
    b = torch.randn(4, 8)
    agent.encode_obs = lambda obs: b  # type: ignore[method-assign]
    obs = {key: torch.zeros(4, dim) for key, dim in OBS_DIMS.items()}
    rewards = torch.tensor([[0.0], [10.0], [0.0], [0.0]])

    actual = agent.reward_z(obs, rewards)

    weights = torch.softmax(10.0 * rewards, dim=0)
    expected = agent.model.project_z((b * weights).sum(dim=0, keepdim=True))
    assert torch.allclose(actual, expected, atol=1e-6)

    # Explicit weights preserve the previous linear preference path.
    explicit = torch.tensor([[1.0], [0.0], [0.0], [0.0]])
    actual_linear = agent.reward_z(obs, rewards, weight=explicit)
    expected_linear = agent.model.project_z(
        (b * (rewards * explicit)).sum(dim=0, keepdim=True)
    )
    assert torch.allclose(actual_linear, expected_linear, atol=1e-6)


def test_ufo_command_training_samples_contiguous_10s_windows() -> None:
    cmd = UFOCommand.__new__(UFOCommand)
    cmd._device = torch.device("cpu")
    cmd.eval_mode = False
    cmd.max_episode_steps = 20
    # The production MotionLib samples a whole clip by weight and then a window
    # inside it, so the stub must carry ``clip_weight`` like the real library.
    cmd.motion = SimpleNamespace(
        names=["long", "short"],
        clip_start=torch.tensor([0, 1000], dtype=torch.long),
        clip_len=torch.tensor([1000, 15], dtype=torch.long),
        clip_weight=torch.ones(2, dtype=torch.float32),
    )

    with patch(
        "unilab.tasks.UFO.manager_terms.torch.multinomial",
        return_value=torch.tensor([0, 1, 0, 1], dtype=torch.long),
    ):
        frames, window_ends = cmd._sample_frames(4)

    long_frames, short_frames = frames[[0, 2]], frames[[1, 3]]
    long_ends, short_ends = window_ends[[0, 2]], window_ends[[1, 3]]
    assert torch.all(long_frames >= 0) and torch.all(long_frames <= 980)
    assert torch.all(long_ends - long_frames + 1 == 20)
    assert torch.all(short_frames == 1000)
    assert torch.all(short_ends == 1014)
    assert torch.all(short_ends - short_frames + 1 == 15)


def test_ufo_command_training_draws_clips_by_weight_before_windows() -> None:
    """Clip-first sampling: ``_sample_frames`` draws a whole clip by weight.

    The window is chosen inside the drawn clip, so a zero-weight clip is never
    reached even though its frames are in the library. This is the contract
    ``clip_weight_by_group`` down-weighting relies on; sampling a window start
    by weight instead would let a long clip outvote a short one.
    """
    cmd = UFOCommand.__new__(UFOCommand)
    cmd._device = torch.device("cpu")
    cmd.eval_mode = False
    cmd.max_episode_steps = 20
    cmd.motion = SimpleNamespace(
        names=["long", "short"],
        clip_start=torch.tensor([0, 1000], dtype=torch.long),
        clip_len=torch.tensor([1000, 15], dtype=torch.long),
        clip_weight=torch.tensor([0.0, 1.0], dtype=torch.float32),
    )

    torch.manual_seed(0)
    frames, window_ends = cmd._sample_frames(64)

    assert torch.all(frames == 1000)
    assert torch.all(window_ends == 1014)


def test_ufo_manifest_source_fps_map_reads_mixed_fps(tmp_path) -> None:
    import json

    csv_dir = tmp_path / "csv"
    csv_dir.mkdir()
    manifest = {
        "clips": [
            {"name": "clip_30", "source_fps": 30.0, "source_frames": 101, "duration_s": 100 / 30},
            {"name": "clip_50", "source_fps": 50.0, "source_frames": 101, "duration_s": 2.0},
            {"name": "clip_style", "source_fps": 120.0, "source_frames": 28, "duration_s": 0.9},
        ]
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    files = [
        str(csv_dir / "clip_30.csv"),
        str(csv_dir / "clip_50.csv"),
        str(csv_dir / "clip_style.csv"),
    ]
    assert _motion_source_fps_map(files) == {
        "clip_30": 30.0,
        "clip_50": 50.0,
        "clip_style": 30.0,
    }


def test_audit_motion_library_flags_fps_mismatch_and_short_clips(tmp_path) -> None:
    import json

    manifest_path = tmp_path / "manifest.json"
    manifest = {
        "clips": [
            {
                "name": "long_clip",
                "source_fps": 30.0,
                "source_frames": 1001,
                "duration_s": 1000 / 30,
                "output_frames": 1667,
                "joint_clamp_max_rad": 0.0,
                "max_root_z_correction_m": 0.0,
                "source_project": "test",
            },
            {
                "name": "short_style",
                "source_fps": 120.0,
                "source_frames": 28,
                "duration_s": 0.9,
                "output_frames": 46,
                "joint_clamp_max_rad": 0.0,
                "max_root_z_correction_m": 0.0,
                "source_project": "test",
            },
        ]
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    report = audit_motion_library(
        manifest_path,
        motion_files=[str(tmp_path / "csv" / "long_clip.csv"), str(tmp_path / "csv" / "short_style.csv")],
        max_episode_steps=50,
    )
    assert report["num_clips"] == 2
    assert report["declared_vs_effective_fps_mismatch_count"] == 1
    assert report["long_clip_count"] == 1
    assert report["short_clip_count"] == 1
    assert report["short_clip_freeze_steps"] == 4


def test_ufo_command_eval_mode_keeps_full_clip_end() -> None:
    cmd = UFOCommand.__new__(UFOCommand)
    cmd._device = torch.device("cpu")
    cmd.eval_mode = True
    cmd.max_episode_steps = 10**9
    cmd.motion = SimpleNamespace(
        names=["long"],
        clip_start=torch.tensor([0], dtype=torch.long),
        clip_len=torch.tensor([1000], dtype=torch.long),
        clip_weight=torch.ones(1, dtype=torch.float32),
    )
    with patch(
        "unilab.tasks.UFO.manager_terms.torch.multinomial",
        return_value=torch.tensor([0, 0], dtype=torch.long),
    ):
        frames, window_ends = cmd._sample_frames(2)
    assert torch.all(window_ends == 999)
    assert torch.all(frames >= 0) and torch.all(frames < 1000)
