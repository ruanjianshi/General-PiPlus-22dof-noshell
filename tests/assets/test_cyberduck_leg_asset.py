"""Asset contract for the legged CyberDuck variant (``cyberduck-leg``).

``cyberduck-leg`` is the footed sibling of ``cyberduck-wheel``: same torso, head
and 5-DoF leg topology, but each ankle is a position servo driving a wedge foot
pad instead of a velocity servo driving two belt-coupled rollers. The
``CyberDuckLegStandFlat`` / ``CyberDuckLegWalkFlat`` tasks are registered on it,
so these asset tests pin the facts those tasks build on: the compiled model, the
stance geometry, the actuator contract, and the fact that the wheeled contract
is *not* reused.

The mesh directory is gitignored, so every MuJoCo test skips when the local
assets are absent.
"""

from __future__ import annotations

import importlib.util
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
ROBOT_DIR = ROOT / "src/unilab/assets/robots/cyberduck-leg"
ROBOT_XML = ROBOT_DIR / "cyberduck-leg.xml"
SCENE_XML = ROBOT_DIR / "scene_flat.xml"
WHEEL_SCENE_XML = ROOT / "src/unilab/assets/robots/cyberduck-wheel/scene_flat.xml"

needs_mujoco = pytest.mark.skipif(
    importlib.util.find_spec("mujoco") is None, reason="requires the MuJoCo extra"
)
needs_assets = pytest.mark.skipif(
    not (ROBOT_XML.is_file() and SCENE_XML.is_file() and (ROBOT_DIR / "assets").is_dir()),
    reason="requires the local cyberduck-leg meshes (gitignored)",
)

# 5 position servos per leg + 4 head servos + mouth.
LEG_JOINT_NAMES = (
    "l_hip_yaw_joint",
    "l_hip_roll_joint",
    "l_hip_pitch_joint",
    "l_calf_joint",
    "l_ankle_joint",
    "r_hip_yaw_joint",
    "r_hip_roll_joint",
    "r_hip_pitch_joint",
    "r_calf_joint",
    "r_ankle_joint",
)
HEAD_JOINT_NAMES = (
    "neck_pitch_joint",
    "head_pitch_joint",
    "head_yaw_joint",
    "head_roll_joint",
)
TOTAL_MASS = 3.10407797


def test_asset_directory_keeps_the_repo_layout() -> None:
    """Robot XML, scene fragment and the SolidWorks source live side by side."""
    assert ROBOT_XML.is_file()
    assert SCENE_XML.is_file()
    assert (ROBOT_DIR / "source.urdf").is_file()
    assert (ROBOT_DIR / "source.csv").is_file()


def test_scene_includes_the_robot_xml_and_owns_the_keyframe() -> None:
    """Keyframes and contact sensors belong in the scene fragment, never the robot."""
    scene = ET.parse(SCENE_XML).getroot()
    include = scene.find("include")
    assert include is not None
    assert include.get("file") == "cyberduck-leg.xml"

    keys = [key.get("name") for key in scene.iter("key")]
    # "stand" is the straight-leg reference; "home" is the crouched stance the
    # locomotion tasks reset to.
    assert keys == ["stand", "home"]

    robot = ET.parse(ROBOT_XML).getroot()
    assert robot.find("keyframe") is None


def test_leg_has_no_rollers_and_no_timing_belt() -> None:
    """The footed variant must not inherit the wheeled belt drive."""
    robot = ET.parse(ROBOT_XML).getroot()
    body_names = [body.get("name") for body in robot.iter("body")]
    # ``<default><joint .../></default>`` also matches ``iter("joint")`` but is a
    # class template, not a model joint, so unnamed entries are skipped.
    joint_names = [name for joint in robot.iter("joint") if (name := joint.get("name"))]

    assert not [name for name in body_names if "roller" in name]
    assert not [name for name in joint_names if "roller" in name]
    assert robot.find("equality") is None, "no timing-belt constraint on the legged variant"


def test_every_leg_joint_is_a_position_servo() -> None:
    """14 policy positions + mouth; the ankle is position-driven, not velocity."""
    robot = ET.parse(ROBOT_XML).getroot()
    actuators = list(robot.iter("actuator"))[0]

    position_joints = [
        actuator.get("joint") for actuator in actuators if actuator.tag == "position"
    ]
    assert [actuator.tag for actuator in actuators] == ["position"] * 15
    assert position_joints[:5] == list(LEG_JOINT_NAMES[:5])
    assert position_joints[5:10] == list(LEG_JOINT_NAMES[5:])
    assert position_joints[10:14] == list(HEAD_JOINT_NAMES)
    assert position_joints[14] == "mouth_joint"


def test_mouth_carries_no_collision_geometry() -> None:
    """The mouth sits inside the head-yaw sphere; a collider self-contacts at rest."""
    robot = ET.parse(ROBOT_XML).getroot()
    mouth = next(body for body in robot.iter("body") if body.get("name") == "mouth_link")
    colliders = [
        geom
        for geom in mouth.findall("geom")
        if geom.get("class") != "visual" and geom.get("contype") != "0"
    ]
    assert colliders == []


@needs_mujoco
@needs_assets
def test_model_compiles_with_the_wheeled_interface_absent() -> None:
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(SCENE_XML))

    assert model.nbody == 17
    assert model.nu == 15
    assert model.body_mass.sum() == pytest.approx(TOTAL_MASS, abs=1e-6)
    # 7 free-joint coords + 10 leg joints + 4 head joints.
    assert model.nq == 22
    assert model.opt.timestep == pytest.approx(0.002)


@needs_mujoco
@needs_assets
def test_stand_keyframe_rests_on_both_foot_pads() -> None:
    """Static stance: four sole-pad corners touch, nothing else, no sinking."""
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("stand").id)
    for _ in range(1500):  # 3 s
        mujoco.mj_step(model, data)

    assert data.qpos[2] == pytest.approx(0.2114, abs=5e-4)

    floor = model.geom("floor").id
    touched = set()
    for contact in data.contact[: data.ncon]:
        assert floor in (contact.geom1, contact.geom2), "only ground contacts expected"
        other = contact.geom2 if contact.geom1 == floor else contact.geom1
        touched.add(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, other))
    assert touched == {"l_foot_geom", "r_foot_geom"}


@needs_mujoco
@needs_assets
def test_foot_pads_are_flat_boxes_not_meshes() -> None:
    """The CAD sole is a 2.6 deg dome; the flat pad is the intended approximation."""
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    for name in ("l_foot_geom", "r_foot_geom"):
        geom_id = model.geom(name).id
        assert model.geom_type[geom_id] == mujoco.mjtGeom.mjGEOM_BOX
        assert model.geom_priority[geom_id] == 1

    assert not [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid)
        for gid in range(model.ngeom)
        if model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH and model.geom_contype[gid] != 0
    ], "collision must stay primitive; meshes are visual only"


def test_wheeled_scene_still_resolves_after_the_rename() -> None:
    """The rename to cyberduck-wheel must keep the shared scene fragment valid."""
    scene = ET.parse(WHEEL_SCENE_XML).getroot()
    include = scene.find("include")
    assert include is not None
    assert include.get("file") == "cyberduck-wheel.xml"
    assert (WHEEL_SCENE_XML.parent / include.get("file")).is_file()
