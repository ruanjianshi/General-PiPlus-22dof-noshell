"""Reset-sampling weights for the pi_plus UFO motion library.

The library mixes sources with very different amplitude: the 181-clip style
library has a mean per-joint std of 0.063 rad while supermimic is 0.225. Reset
sampling is uniform *over clips*, so without weights the big library dominates
purely on clip count. These tests pin the group bucketing that the weights key
off, and the guarantee that an empty weight map reproduces uniform sampling.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from unilab.tasks.UFO.motion_metadata import (
    motion_clip_weight_map,
    motion_source_group,
)

LIBRARY = Path(__file__).resolve().parents[2] / "src/unilab/assets/motions/pi_plus"


def _manifest_clips() -> list[dict]:
    path = LIBRARY / "manifest.json"
    if not path.is_file():
        pytest.skip("pi_plus motion manifest is not present")
    return json.loads(path.read_text(encoding="utf-8"))["clips"]


def test_source_project_wins_over_the_shared_bm_prefix() -> None:
    """``bm_`` is claimed by both the old beyondmimic clips and blinkmimic."""
    blink = {"name": "bm_Goose_step_20260817", "source_project": "blinkmimic71_headfix_064000"}
    old = {"name": "bm_kungfu", "source_project": "beyondmimic_source_motion"}
    assert motion_source_group("bm_Goose_step_20260817", blink) == "blinkmimic"
    assert motion_source_group("bm_kungfu", old) == "beyondmimic_old"


def test_groups_cover_every_manifest_clip() -> None:
    clips = _manifest_clips()
    groups = {motion_source_group(clip["name"], clip) for clip in clips}
    assert groups <= {
        "supermimic",
        "blinkmimic",
        "style_library",
        "lafan1",
        "beyondmimic_old",
        "gmr_extra",
        "zh",
        "other",
    }
    # The two imports this library was extended with must be recognised, or the
    # weights would silently land on the wrong clips.
    assert "supermimic" in groups
    assert "blinkmimic" in groups


def test_empty_weight_map_is_uniform() -> None:
    """No weights means the historical uniform-over-clips behaviour."""
    clips = _manifest_clips()
    files = [str(LIBRARY / "csv" / f"{clip['name']}.csv") for clip in clips]
    assert motion_clip_weight_map(files, {}) == {}


def test_weight_map_keys_cover_every_clip() -> None:
    clips = _manifest_clips()
    files = [str(LIBRARY / "csv" / f"{clip['name']}.csv") for clip in clips]
    weights = motion_clip_weight_map(files, {"style_library": 0.26})
    assert len(weights) == len(clips)
    for clip in clips:
        expected = 0.26 if motion_source_group(clip["name"], clip) == "style_library" else 1.0
        assert weights[clip["name"]] == pytest.approx(expected)


def test_downweighting_a_group_reduces_its_sampling_share() -> None:
    clips = _manifest_clips()
    files = [str(LIBRARY / "csv" / f"{clip['name']}.csv") for clip in clips]
    weights = motion_clip_weight_map(files, {"style_library": 0.26})
    tensor = torch.tensor([weights[clip["name"]] for clip in clips], dtype=torch.float32)

    generator = torch.Generator().manual_seed(0)
    draws = torch.multinomial(tensor, 200_000, replacement=True, generator=generator)
    style_index = {
        index
        for index, clip in enumerate(clips)
        if motion_source_group(clip["name"], clip) == "style_library"
    }
    observed = sum(1 for draw in draws.tolist() if draw in style_index) / len(draws)
    # Uniform would be 181/447 = 40.5%; weight 0.26 lands it at 15%.
    assert observed == pytest.approx(0.15, abs=0.01)


def test_zero_weight_group_is_never_sampled() -> None:
    clips = _manifest_clips()
    files = [str(LIBRARY / "csv" / f"{clip['name']}.csv") for clip in clips]
    weights = motion_clip_weight_map(files, {"style_library": 0.0})
    tensor = torch.tensor([weights[clip["name"]] for clip in clips], dtype=torch.float32)

    generator = torch.Generator().manual_seed(0)
    draws = torch.multinomial(tensor, 50_000, replacement=True, generator=generator)
    style_index = {
        index
        for index, clip in enumerate(clips)
        if motion_source_group(clip["name"], clip) == "style_library"
    }
    assert not style_index.intersection(draws.tolist())
