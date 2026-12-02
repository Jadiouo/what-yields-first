"""Export demonstrations to data/*.npz (Phase A7) for projects 4 (MAPPO) and 5 (diffusion).

One .npz per episode (the data format meant for reuse in later projects):

    states   [T, N, state_dim]  true state of each robot at its control instant t_k = k*T_c
    actions  [T, N, action_dim] the u each robot APPLIED from t_k on, i.e. the output of the
                                CBF-filtered controller (not the nominal one)
    obs      [T, N, obs_dim]    what robot i could see locally at t_k (see OBS_FIELDS)
    meta     0-d string array holding JSON (task, N, comm_radius, seed, obs layout, ...);
             load with ``json.loads(str(d["meta"]))``, no pickle needed.

Why obs is built from the controller's own inputs: the Recorder wraps the controller and
sees exactly what ``compute`` sees (own state + the NeighborMsgs that arrived), so obs
cannot leak anything a real robot would not have. The obs builder is a pure function of
those inputs plus static mission config (own goal / slot, obstacle list), which is what
makes the "drop a neighbour's message -> its obs slot becomes mask 0" test possible.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from mrdc.controllers.base import Controller
from mrdc.controllers.cbf import SafetyFilter
from mrdc.controllers.formation import FormationController, circle_offsets, line_offsets, v_offsets
from mrdc.controllers.goto import GoToGoal
from mrdc.graph import disk_graph
from mrdc.messages import NeighborMsg
from mrdc.sim import Simulation

K_NEIGHBORS = 4
N_FIXED = 8  # pos(2) + goal(2) + obstacle(4)
N_PER_NEIGHBOR = 5  # dx, dy, d_slot_x, d_slot_y, mask


def obs_fields(k: int = K_NEIGHBORS) -> list[str]:
    f = ["pos_x", "pos_y", "goal_x", "goal_y", "obs_dx", "obs_dy", "obs_radius", "obs_mask"]
    for m in range(k):
        f += [f"nb{m}_dx", f"nb{m}_dy", f"nb{m}_dslot_x", f"nb{m}_dslot_y", f"nb{m}_mask"]
    return f


@dataclass
class Mission:
    """Static per-robot configuration (what a mission file would hold).

    task:      "formation" or "navigation".
    offsets:   (N, 2) formation slots (formation only).
    goals:     (N, 2) goal points (navigation only).
    obstacles: (K, 3) circles (cx, cy, r), may be None.
    """

    task: str
    offsets: np.ndarray | None = None
    goals: np.ndarray | None = None
    obstacles: np.ndarray | None = None


def build_obs(self_id: int, self_state, msgs: Sequence[NeighborMsg], mission: Mission,
              sense_radius: float, k: int = K_NEIGHBORS) -> np.ndarray:
    """Local observation of robot ``self_id`` (shape (N_FIXED + N_PER_NEIGHBOR*k,)).

    Uses ONLY: own state, received messages, own mission entries, and the obstacle list
    (a map the robot is given; reported only within ``sense_radius`` of its surface,
    mask 0 otherwise). Neighbours = the k nearest by RECEIVED position, ties by id;
    missing slots are all zero with mask 0, so "no neighbour" is never confused with
    "neighbour at relative position (0, 0)".
    Layout: own position | goal info | nearest obstacle | k neighbour blocks.
      goal info: navigation -> goal - position;  formation -> own slot offset p_i.
      neighbour block: relative position, relative slot (p_j - p_i, formation only), mask.
    """
    p = np.asarray(self_state, float)[:2]
    o = np.zeros(N_FIXED + N_PER_NEIGHBOR * k)
    o[0:2] = p
    if mission.task == "navigation":
        o[2:4] = mission.goals[self_id] - p
    else:
        o[2:4] = mission.offsets[self_id]
    if mission.obstacles is not None and len(mission.obstacles):
        d = mission.obstacles[:, :2] - p
        gap = np.linalg.norm(d, axis=1) - mission.obstacles[:, 2]
        j = int(np.argmin(gap))
        if gap[j] <= sense_radius:
            o[4:6], o[6], o[7] = d[j], mission.obstacles[j, 2], 1.0
    order = sorted(msgs, key=lambda m: (float(np.linalg.norm(np.asarray(m.state, float)[:2] - p)), m.id))
    for s, m in enumerate(order[:k]):
        b = N_FIXED + N_PER_NEIGHBOR * s
        o[b : b + 2] = np.asarray(m.state, float)[:2] - p
        if mission.task == "formation":
            o[b + 2 : b + 4] = mission.offsets[m.id] - mission.offsets[self_id]
        o[b + 4] = 1.0
    return o


class Recorder(Controller):
    """Transparent wrapper: forwards ``compute`` and logs (state, action, obs) per call.

    Wrap the OUTERMOST controller (the safety filter) so ``actions`` are what was applied.
    """

    def __init__(self, inner: Controller, mission: Mission, sense_radius: float, k: int = K_NEIGHBORS):
        self.inner, self.mission, self.sense_radius, self.k = inner, mission, sense_radius, k
        self.reset()

    def reset(self) -> None:
        self.inner.reset()
        self.log: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    def compute(self, self_id, self_state, neighbor_msgs, t):
        u = np.asarray(self.inner.compute(self_id, self_state, neighbor_msgs, t), float)
        obs = build_obs(self_id, self_state, neighbor_msgs, self.mission, self.sense_radius, self.k)
        self.log.append((np.asarray(self_state, float).copy(), u.copy(), obs))
        return u


# ------------------------------------------------------------------ episode generation
D_SAFE, V_MAX, T_C, GAMMA, COMM_RADIUS, DT_SIM = 0.5, 1.0, 0.05, 1.0, 8.0, 0.005
SHAPES = {"line": line_offsets, "circle": circle_offsets, "V": v_offsets}
OBSTACLE = np.array([[5.0, 0.0, 1.0]])  # navigation: one disc between start and goals


def separated_start(n: int, lo, hi, seed: int, min_sep: float) -> np.ndarray:
    """N points uniform in the box [lo, hi], pairwise >= min_sep (the CBF cannot repair a
    start that is already unsafe), from an explicit seed."""
    rng = np.random.default_rng(seed)
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    pts: list[np.ndarray] = []
    while len(pts) < n:
        c = rng.uniform(lo, hi)
        if all(np.linalg.norm(c - q) >= min_sep for q in pts):
            pts.append(c)
    return np.array(pts)


def run_episode(task: str, n: int, seed: int, steps: int = 300, shape: str = "line") -> dict:
    """Simulate one demonstration and return the npz payload (plus the raw trajectory).

    task "formation": FormationController (gain 1) toward ``shape`` slots, start cloud in
    [0,5]^2. task "navigation": GoToGoal (gain 1) from the left strip x in [0,1.5] to a
    random permutation of goal slots on the right (x ~ 9..10.5), around the disc OBSTACLE.
    Both run under SafetyFilter (robot-robot rows, plus the obstacle rows for navigation),
    ideal channel, disk graph of COMM_RADIUS rebuilt every event.
    """
    if task == "formation":
        offsets = SHAPES[shape](n)
        x0 = separated_start(n, [0, 0], [5, 5], seed, 1.5 * D_SAFE)
        mission = Mission("formation", offsets=offsets)
        nominal = lambda i: FormationController(offsets, gain=1.0)
        obstacles = None
    elif task == "navigation":
        x0 = separated_start(n, [0, -3], [1.5, 3], seed, 1.5 * D_SAFE)
        goals = separated_start(n, [9, -3], [10.5, 3], seed + 10_000, 1.5 * D_SAFE)
        mission = Mission("navigation", goals=goals, obstacles=OBSTACLE)
        nominal = lambda i: GoToGoal(goals, gain=1.0)
        obstacles = OBSTACLE
    else:
        raise ValueError(f"unknown task {task!r}")

    def make(i):
        f = SafetyFilter(nominal(i), D_SAFE, V_MAX, gamma=GAMMA, obstacles=obstacles)
        return Recorder(f, mission, COMM_RADIUS)

    sim = Simulation(x0, make, lambda p: disk_graph(p, COMM_RADIUS), dt_sim=DT_SIM,
                     control_period=T_C, v_max=V_MAX, seed=seed)
    traj = sim.run(steps)
    # each robot computes exactly once per control period (phase 0), in order
    logs = [c.log for c in sim.controllers]
    assert all(len(l) == steps for l in logs)
    states = np.stack([[r[0] for r in l] for l in logs], axis=1)
    actions = np.stack([[r[1] for r in l] for l in logs], axis=1)
    obs = np.stack([[r[2] for r in l] for l in logs], axis=1)
    meta = dict(
        task=task, shape=shape if task == "formation" else None, N=n, seed=seed,
        comm_radius=COMM_RADIUS, d_safe=D_SAFE, v_max=V_MAX, control_period=T_C,
        gamma=GAMMA, k_neighbors=K_NEIGHBORS, state_dim=2, action_dim=2,
        obs_dim=obs.shape[-1], obs_fields=obs_fields(),
        offsets=None if mission.offsets is None else mission.offsets.tolist(),
        goals=None if mission.goals is None else mission.goals.tolist(),
        obstacles=None if obstacles is None else obstacles.tolist(),
        obstacle_clearance=D_SAFE / 2 if obstacles is not None else None,
        note="states[t]/obs[t] at t_k=k*control_period; actions[t]=CBF-filtered u applied from t_k",
    )
    return dict(states=states, actions=actions, obs=obs.astype(np.float32), meta=meta, traj=traj)


def save_episode(path, ep: dict) -> None:
    """Write states/actions/obs/meta (meta as a JSON string, loadable with allow_pickle=False)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, states=ep["states"], actions=ep["actions"], obs=ep["obs"],
                        meta=np.array(json.dumps(ep["meta"])))


def load_episode(path) -> dict:
    d = np.load(path, allow_pickle=False)
    return dict(states=d["states"], actions=d["actions"], obs=d["obs"], meta=json.loads(str(d["meta"])))
