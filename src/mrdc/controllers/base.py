"""The Controller interface shared by every layer (L0 sim, L1 sim+channel, L2/L3 ROS 2)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np

from mrdc.messages import NeighborMsg


class Controller(ABC):
    """A *distributed* controller: each robot computes its own action locally.

    The signature is deliberately narrow. A controller may use only
      - its own id and state,
      - the (possibly stale / missing) messages from neighbours,
      - the current time ``t``.
    It gets no global positions, no adjacency matrix, no other robots' true state.
    If it needs something else (e.g. formation offsets, a target), that goes into the
    constructor as static configuration, like a mission file loaded onto each robot.

    Why this matters: in the ROS 2 layer a ``robot_node`` can only provide exactly
    these inputs, so anything a controller cheats with in simulation would silently
    break when deployed. The interface makes cheating impossible.

    State handling: every robot owns its own Controller instance (the simulator takes a
    factory ``i -> Controller``), exactly like each ROS 2 node does. So a controller may
    keep per-robot memory (an integrator, a filter) in ``self`` without keying it by
    ``self_id``; ``self_id`` is only needed to pick this robot's entry out of static
    configuration (e.g. its formation offset).

    Speed limits are NOT enforced here; the simulator saturates the output (actuators
    have limits, controllers should not pretend otherwise). A safety filter that needs
    ``v_max`` for its own reasoning takes it as a constructor argument.
    """

    @abstractmethod
    def compute(
        self,
        self_id: int,
        self_state: np.ndarray,
        neighbor_msgs: Sequence[NeighborMsg],
        t: float,
    ) -> np.ndarray:
        """Return this robot's action ``u`` (shape ``(action_dim,)``)."""

    def reset(self) -> None:
        """Clear per-run memory. Default: stateless, nothing to do."""

    # -- optional age report (mitigation M5 only; default: this controller reports nothing) --
    @property
    def reports_ages(self) -> bool:
        """True if this controller wants the age of the data it used delivered to its neighbours
        (NeighborMsg.a_ji_rep / t_rep). The simulator only wires the report path up when some
        controller says yes, so every other run is untouched."""
        return False

    def report(self) -> tuple[float, dict[int, float]] | None:
        """``(t_rep, {neighbour id: age of that neighbour's data used at t_rep})`` from the last
        ``compute`` call, or None. A controller can only report about robots it heard from."""
        return None
