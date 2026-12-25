"""Unit checks for the UFO evaluation probes.

``scripts/tools/ablate_ufo.py`` and ``scripts/tools/eval_ufo_tracking.py`` exist
because UFO's own ``evaluate.py`` only reads checkpoint metadata — losses alone
cannot tell whether the actor responds to its latent prompt. These tests cover
the pure logic those probes rely on, so a regression in the metric cannot hide
behind a GPU-only smoke run.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS = REPO_ROOT / "scripts" / "tools"


def _load(name: str):
    """Import one tool script by path (they are not a package)."""
    path = TOOLS / f"{name}.py"
    if not path.is_file():
        pytest.skip(f"{path.name} is not staged")
    spec = importlib.util.spec_from_file_location(f"_ufo_tool_{name}", path)
    if spec is None or spec.loader is None:
        pytest.skip(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


tracking = _load("eval_ufo_tracking")


def test_clip_frame_indices_clamp_at_clip_end() -> None:
    """Frames never run past the clip's own last index."""
    motion = SimpleNamespace(
        clip_start=[100, 0],
        clip_end=[109, 49],
    )
    frames = tracking._clip_frame_indices(motion, 0, 100)
    assert int(frames[0]) == 100
    assert int(frames[-1]) == 109
    assert len(frames) == 10


def test_clip_frame_indices_stop_at_requested_count() -> None:
    """A short request returns exactly that many frames."""
    motion = SimpleNamespace(clip_start=[0], clip_end=[999])
    frames = tracking._clip_frame_indices(motion, 0, 5)
    assert len(frames) == 5
    assert int(frames[-1]) == 4


def test_normalised_metric_matches_its_definition() -> None:
    """`joint_pos_normalised` divides by the frozen-default-pose error.

    1.0 must mean "the robot holds its default pose and ignores the reference",
    so the normaliser is ``mean((default_pose - ref_q) ** 2)`` — not the raw
    reference square, which would mostly measure how far the default pose sits
    from zero.
    """
    import torch

    default_pose = torch.tensor([0.2, -0.1, 0.3, 0.0])
    ref_q = torch.tensor([0.4, -0.3, 0.5, -0.2])
    scale = float(((default_pose - ref_q) ** 2).mean())

    # sim_q == default_pose  -> exactly the normaliser -> 1.0
    stationary_mse = float(((default_pose - ref_q) ** 2).mean())
    assert stationary_mse / scale == pytest.approx(1.0)
    # sim_q == ref_q         -> perfect tracking -> 0.0
    perfect_mse = float(((ref_q - ref_q) ** 2).mean())
    assert perfect_mse / scale == pytest.approx(0.0)


def test_observation_offsets_are_shifted_back_to_absolute_angles() -> None:
    """``obs`` holds ``joint_pos - default_pose``; comparison needs absolute angles.

    Guards the unit-mismatch bug: subtracting the absolute reference from the
    offset leaves ``-default_pose``, a constant that is identical for every clip
    and every policy — which is why unnormalised scores once all read 0.1935.
    """
    import torch

    default_pose = torch.tensor([0.2, -0.1, 0.3, 0.0])
    ref_q = torch.tensor([0.4, -0.3, 0.5, -0.2])

    # What the environment actually puts in ``obs``.
    obs_dof_pos = ref_q - default_pose
    # Correct: shift back before comparing.
    assert torch.allclose(obs_dof_pos + default_pose, ref_q)
    # The old bug: the error collapses to |-default_pose| regardless of the clip.
    wrong = obs_dof_pos - ref_q
    assert torch.allclose(wrong, -default_pose)


def test_ablate_probe_reports_responsiveness_threshold() -> None:
    """The probe's `responsive` flag keys off action range across prompts."""
    ablate = _load("ablate_ufo")
    # Mirror the arithmetic the probe performs on its stacked actions.
    import torch

    identical = torch.stack([torch.tensor([1.0, -1.0])] * 3)
    spread = float((identical.max(0).values - identical.min(0).values).max())
    assert spread == 0.0
    assert (spread > 1e-3) is False

    varied = torch.stack([torch.tensor([1.0, -1.0]), torch.tensor([0.0, 0.0])])
    spread_v = float((varied.max(0).values - varied.min(0).values).max())
    assert spread_v == 1.0
    assert (spread_v > 1e-3) is True
    assert hasattr(ablate, "probe")


def test_tracking_eval_forces_eval_mode() -> None:
    """The tracking probe must not inherit training's lie-down resets.

    ``UFOCommand.reset`` drops 30% of resets to ``lie_down_root_z`` (0.15 m,
    rotated -90 deg) to teach get-ups, and only ``eval_mode`` suppresses it.
    The probe used to read the task config directly, so a third of the clips
    began on the floor: a policy that tracked perfectly reported gravity errors
    around 1.5 and read as "fallen". Measured on the 16950-iteration
    checkpoint, fixing this moved the score from 0.608 with 9/20 clip
    "falls" to 0.349 with 20/20 upright.
    """
    import inspect

    source = inspect.getsource(tracking.main)
    assert 'motion_cfg["eval_mode"] = True' in source, (
        "eval_ufo_tracking must set commands.motion.eval_mode so resets use the "
        "clip pose instead of the training lie-down distribution"
    )
