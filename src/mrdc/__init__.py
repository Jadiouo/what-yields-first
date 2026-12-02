"""mrdc: multi-robot distributed control.

This core package is pure Python (numpy/scipy/matplotlib). It must never import ROS:
the ROS 2 layer (ros2_ws/src/mrdc_ros) is only a thin wrapper that calls the *same*
Controller objects defined here. That is what makes the L0 / L1 / L2 / L3 comparison
fair: one controller implementation, four ways of delivering neighbour messages.
"""

from mrdc.messages import NeighborMsg

__all__ = ["NeighborMsg"]
