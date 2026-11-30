"""grasp_moving_object follows a constant-velocity object through approach, close and lift."""

from types import SimpleNamespace

import numpy as np

from tools.grasp_moving_object import grasp_moving_object
from tools.util.v2_macros import hand_pose_over
from tools.util.x5_kinematics import solve_calibrated_x5_ik, transform_to_pose, x5_forward_kinematics

BASE = np.eye(4)
BASE[:3, 3] = [0.30, -0.45, 0.80]
START_Q = np.array([0.0, 1.2, 1.0, -0.6, 0.0, 0.0])


class MovingWorld:
    """Joints follow commands exactly; the object rides +x at `speed` m per action."""

    def __init__(self, object_start, speed):
        self.q = START_Q.copy()
        self.sequence = 100
        self.object_start = np.asarray(object_start, dtype=float)
        self.speed = speed
        self.gripper = 1.0
        self.latch = None
        self.closing_error = None
        self._official_adapter = SimpleNamespace(status=lambda: {"sequence": self.sequence})

    def object_at(self, sequence):
        return self.object_start + np.array([self.speed, 0.0, 0.0]) * (sequence - 100)

    def episode_id(self):
        return "episode"

    def eef_pose_list(self, arm):
        return transform_to_pose(BASE @ x5_forward_kinematics(self.q)).tolist()

    def arm_qpos_list(self, arm):
        return self.q.tolist()

    def gripper_qpos_list(self, arm):
        return [self.gripper]

    def latch_gripper_command(self, arm, value):
        self.latch = float(value)
        return self.latch

    def make_joint_action(self, **command):
        return command

    def hold_action(self):
        return "hold"

    def apply(self, action):
        if action == "hold":
            return
        self.q = np.asarray(action["right_arm"], dtype=float)
        self.sequence += 1
        if "right_gripper" in action and action["right_gripper"] < 0.5:
            hand = np.asarray(self.eef_pose_list("right"))[:3]
            grasp_center = hand - [0.0, 0.0, 0.12]
            self.closing_error = float(np.linalg.norm(grasp_center - self.object_at(self.sequence)))
            self.gripper = max(0.0, self.gripper - 0.25) if self.closing_error > 0.02 else max(0.4, self.gripper - 0.25)


def run(world, **arguments):
    ctx = SimpleNamespace(world=world, result=None, raise_if_cancelled=lambda label: None)
    ctx.set_result = lambda value: setattr(ctx, "result", value)
    for action in grasp_moving_object(ctx, **arguments):
        world.apply(action)
    return ctx.result


def plan_ctx(world, grasp_center):
    pose = hand_pose_over(grasp_center, 0.0)
    plan = {"episode_id": "episode", "active_arm": "right", "source_observation_sequence": world.sequence,
            "waypoints": [{"pose": (pose + [0, 0, 0.08, 0, 0, 0, 0]).tolist()}, {"pose": pose.tolist()}]}
    return SimpleNamespace(load_any=lambda plan_id, session_id=None: plan)


def test_follows_belt_object_and_holds_it(monkeypatch):
    start = np.array([0.15, -0.05, 0.80])
    world = MovingWorld(start, speed=0.004)
    # Place the start hand reachable and solvable for this synthetic base.
    target = hand_pose_over(start + [0.0, 0.0, 0.12], 0.0)
    solution = solve_calibrated_x5_ik(world.q, world.eef_pose_list("right"), target, max_iterations=300)
    world.q = solution.joint_target
    ctx_plans = plan_ctx(world, start)
    ctx = SimpleNamespace(world=world, result=None, raise_if_cancelled=lambda label: None, plans=ctx_plans)
    ctx.set_result = lambda value: setattr(ctx, "result", value)
    for action in grasp_moving_object(ctx, velocity_m_per_step=[0.004, 0.0, 0.0], plan_id="plan_000001"):
        world.apply(action)
    result = ctx.result
    assert result["holding"], result
    assert world.closing_error is not None and world.closing_error <= 0.02
    stages = [s["stage"] for s in result["stages"]]
    assert stages == ["pursue_hover", "descend", "close_following", "lift"]
    # The predicted object position matches the belt motion at the close.
    assert abs(result["predicted_object_world_m"][0] - world.object_at(world.sequence)[0]) < 0.08


def test_static_grasp_would_miss_but_velocity_is_required():
    world = MovingWorld([0.15, -0.05, 0.80], speed=0.004)
    world_plans = plan_ctx(world, world.object_start)
    ctx = SimpleNamespace(world=world, result=None, raise_if_cancelled=lambda label: None, plans=world_plans)
    ctx.set_result = lambda value: setattr(ctx, "result", value)
    actions = list(grasp_moving_object(ctx, plan_id="plan_000001"))
    assert actions == ["hold"]
    assert ctx.result["ok"] is False and "velocity_m_per_step" in ctx.result["error"]


def test_rejects_implausible_speed():
    world = MovingWorld([0.15, -0.05, 0.80], speed=0.004)
    ctx = SimpleNamespace(world=world, result=None, plans=plan_ctx(world, world.object_start))
    ctx.set_result = lambda value: setattr(ctx, "result", value)
    list(grasp_moving_object(ctx, plan_id="plan_000001", velocity_m_per_step=[0.1, 0.0, 0.0]))
    assert ctx.result["ok"] is False and "faster than the arm" in ctx.result["error"]


def solved_world(start, speed, hand_over):
    world = MovingWorld(start, speed=speed)
    target = hand_pose_over(np.asarray(hand_over, dtype=float) + [0.0, 0.0, 0.12], 0.0)
    world.q = solve_calibrated_x5_ik(world.q, world.eef_pose_list("right"), target, max_iterations=300).joint_target
    return world


def test_click_mode_uses_the_clicked_top(monkeypatch):
    import tools.grasp_moving_object as tool

    start = np.array([0.15, -0.05, 0.80])
    world = solved_world(start, 0.004, start)
    snapshot = SimpleNamespace(role="head", sequence=world.sequence)
    monkeypatch.setattr(tool, "_point", lambda snap, u, v: (start + [0.0, 0.0, 0.02], {"uv": [u, v]}))
    monkeypatch.setattr(tool, "world_cloud", lambda snap: box_cloud(start[:2], 0.05, 0.05, start[2] + 0.02))
    ctx = SimpleNamespace(world=world, result=None, raise_if_cancelled=lambda label: None,
                          snapshots=SimpleNamespace(load=lambda session, image: snapshot))
    ctx.set_result = lambda value: setattr(ctx, "result", value)
    for action in grasp_moving_object(ctx, image_id="img_000001", u=500, v=500, arm="right",
                                      velocity_m_per_step=[0.004, 0.0, 0.0]):
        world.apply(action)
    assert ctx.result["holding"], ctx.result
    assert world.closing_error <= 0.02


def test_waits_at_intercept_when_object_is_not_yet_reachable():
    start = np.array([-0.45, -0.05, 0.80])   # left of the right arm's reach, riding toward it
    world = solved_world(start, 0.004, [0.15, -0.05, 0.80])
    ctx = SimpleNamespace(world=world, result=None, raise_if_cancelled=lambda label: None,
                          plans=plan_ctx(world, start))
    ctx.set_result = lambda value: setattr(ctx, "result", value)
    for action in grasp_moving_object(ctx, plan_id="plan_000001", velocity_m_per_step=[0.004, 0.0, 0.0],
                                      max_wait_steps=300):
        world.apply(action)
    result = ctx.result
    assert result["holding"], result
    pursue = result["stages"][0]
    assert pursue["intercept_after_steps"] > 1
    assert world.closing_error <= 0.02


def box_cloud(centre_xy, size_x, size_y, top_z, belt_z=0.765, step=0.004):
    """Belt plane with one box standing on it, as head depth points."""
    xs = np.arange(centre_xy[0] - 0.12, centre_xy[0] + 0.12, step)
    ys = np.arange(centre_xy[1] - 0.12, centre_xy[1] + 0.12, step)
    gx, gy = np.meshgrid(xs, ys)
    inside = (np.abs(gx - centre_xy[0]) <= size_x / 2) & (np.abs(gy - centre_xy[1]) <= size_y / 2)
    z = np.where(inside, top_z, belt_z)
    return np.stack([gx.ravel(), gy.ravel(), z.ravel()], axis=1)


def test_auto_grasp_centres_on_a_rim_and_goes_deep():
    from tools.util.moving_grasp import grasp_from_cloud

    # A 1 cm wall along x at y = -0.12, rim top 0.89, basket floor 0.78 behind it.
    cloud = box_cloud([0.0, -0.12], 0.30, 0.01, 0.89)
    floor = box_cloud([0.0, 0.0], 0.30, 0.20, 0.78)
    cloud = np.vstack([cloud[cloud[:, 2] > 0.8], floor])
    click = np.array([0.0, -0.105, 0.89])            # on the inner lip, 1.5 cm off the wall's middle
    result = grasp_from_cloud(cloud, click)
    assert abs(result["yaw_deg"]) < 10                # jaws along y, across the wall
    assert abs(result["centre"][1] - (-0.12)) < 0.006 # snapped onto the wall
    assert abs(result["depth_m"] - 0.035) < 1e-6


def test_auto_grasp_keeps_fingertips_above_the_belt_for_low_objects():
    from tools.util.moving_grasp import FINGERTIP_BELOW_M, grasp_from_cloud

    cloud = box_cloud([0.0, 0.0], 0.06, 0.06, 0.795)  # 3 cm tall
    result = grasp_from_cloud(cloud, np.array([0.0, 0.0, 0.795]))
    assert result["centre"][2] - FINGERTIP_BELOW_M >= 0.765 + 0.005
    assert result["depth_m"] < 0.035


def test_velocity_from_two_clicks(monkeypatch):
    import tools.grasp_moving_object as tool

    start = np.array([0.15, -0.05, 0.80])
    world = solved_world(start, 0.004, start)
    earlier = SimpleNamespace(role="head", sequence=world.sequence - 10)
    now = SimpleNamespace(role="head", sequence=world.sequence)
    points = {"img_000001": start - [0.04, 0.0, 0.0], "img_000002": start}
    monkeypatch.setattr(tool, "_point", lambda snap, u, v: (points[snap.image] + [0.0, 0.0, 0.02], {}))
    monkeypatch.setattr(tool, "world_cloud", lambda snap: box_cloud(start[:2], 0.05, 0.05, start[2] + 0.02))
    earlier.image, now.image = "img_000001", "img_000002"
    snaps = {"img_000001": earlier, "img_000002": now}
    ctx = SimpleNamespace(world=world, result=None, raise_if_cancelled=lambda label: None,
                          snapshots=SimpleNamespace(load=lambda session, image: snaps[image]))
    ctx.set_result = lambda value: setattr(ctx, "result", value)
    for action in grasp_moving_object(ctx, image_id="img_000002", u=500, v=500, arm="right",
                                      velocity_from={"image_id": "img_000001", "u": 400, "v": 500}):
        world.apply(action)
    assert ctx.result["velocity_m_per_step"][0] == 0.004
    assert ctx.result["holding"], ctx.result
