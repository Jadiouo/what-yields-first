"""Navigation nominal controller: proportional control towards a static goal."""

from __future__ import annotations

import numpy as np

from mrdc.controllers.base import Controller


class GoToGoal(Controller):
    """u_i = k * (goal_i - x_i). Goals are static mission configuration (like formation
    offsets); the controller ignores neighbours. Obstacles and other robots are the
    safety filter's job, which is why this stays a one-liner."""

    def __init__(self, goals: np.ndarray, gain: float = 1.0):
        self.goals = np.asarray(goals, dtype=float)
        self.gain = gain

    def compute(self, self_id, self_state, neighbor_msgs, t):
        return self.gain * (self.goals[self_id] - np.asarray(self_state, float)[:2])
