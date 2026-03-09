"""Tests for ball-on-flat (circle-on-line) contact."""

import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from Contact2D.contact_analysis import ContactAnalysis


def make_circle_polygon(R: float, n: int) -> np.ndarray:
    """Regular n-gon approximating a circle of radius R, centered at origin."""
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return R * np.stack([np.cos(angles), np.sin(angles)], axis=1)


def run(nodes, force, R_ball):
    return ContactAnalysis(
        nodes=np.array(nodes, dtype=float),
        contact_type="ball_on_flat",
        external_force=force,
        contact_params={"R_ball": R_ball},
    ).run()


class TestBallOnFlatContact:

    def test_perfect_ball_downward_force(self):
        """
        Regular 8-gon approximating a circle of radius R.
        Downward force -> contact at bottom node.
        """
        R_ball = 5.0
        nodes = make_circle_polygon(R_ball, 8)
        bottom_idx = np.argmin(nodes[:, 1])

        result = run(nodes, (0, -1, 0), R_ball)

        assert bottom_idx in result.contact_node_indices

    def test_ball_displacement_is_downward(self):
        """
        The ball drops vertically. After displacement, the bottom node
        should be at y_global ~ 0.
        """
        R_ball = 5.0
        nodes = make_circle_polygon(R_ball, 8)
        result = run(nodes, (0, -1, 0), R_ball)

        v, theta = result.d_opt
        for idx in result.contact_node_indices:
            # Global y = R_ball + v + node_y + node_x * theta ~ 0
            # (v=0 at nominal contact for perfect circle; v<0 = ball dropped)
            y_global = R_ball + v + nodes[idx, 1] + nodes[idx, 0] * theta
            assert np.isclose(y_global, 0.0, atol=0.1)

    def test_flattened_ball_two_point_contact(self):
        """
        Ball with a flat bottom (two bottom nodes at same height).
        Downward force -> both bottom nodes contact simultaneously.
        """
        R_ball = 5.0
        # Create 8-gon and flatten the bottom two nodes to the same y
        nodes = make_circle_polygon(R_ball, 8).copy()
        bottom_two = np.argsort(nodes[:, 1])[:2]
        min_y = nodes[bottom_two, 1].min()
        nodes[bottom_two, 1] = min_y  # flatten bottom

        result = run(nodes, (0, -1, 0), R_ball)

        # Both bottom nodes should be in contact
        assert set(bottom_two.tolist()).issubset(set(result.contact_node_indices))

    def test_moment_tips_ball(self):
        """
        Negative moment tips the ball to contact on the right side.
        """
        R_ball = 5.0
        nodes = make_circle_polygon(R_ball, 16)
        result = run(nodes, (0, -1, -2.0), R_ball)

        # Contact node should be on the right half (x > 0)
        contact_xs = [nodes[i, 0] for i in result.contact_node_indices]
        assert any(x > 0 for x in contact_xs)
