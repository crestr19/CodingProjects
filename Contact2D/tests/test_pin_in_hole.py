"""Tests for pin-in-hole (circle-in-circle) contact."""

import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from Contact2D.contact_analysis import ContactAnalysis


def make_polygon(r: float, n: int, offset=(0.0, 0.0)) -> np.ndarray:
    """Regular n-gon of radius r centered at origin, optionally offset."""
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    nodes = r * np.stack([np.cos(angles), np.sin(angles)], axis=1)
    nodes += np.array(offset)
    return nodes


def run(nodes, force, R_hole):
    return ContactAnalysis(
        nodes=np.array(nodes, dtype=float),
        contact_type="pin_in_hole",
        external_force=force,
        contact_params={"R_hole": R_hole},
    ).run()


class TestPinInHoleContact:

    def test_perfect_pin_downward_force(self):
        """
        Square pin (r=9, 4 nodes) in hole (R=10).
        Bottom node is exactly at (0, -9). Downward force -> contact at bottom.
        """
        R_hole = 10.0
        r_pin = 9.0
        nodes = make_polygon(r_pin, 4)   # nodes at 0°, 90°, 180°, 270°
        # Bottom node: angle 270° -> (0, -r_pin)
        bottom_idx = np.argmin(nodes[:, 1])

        result = run(nodes, (0, -1, 0), R_hole)

        assert bottom_idx in result.contact_node_indices
        # Pin drops by clearance amount. The v (downward) component = -(R_hole - r_pin)
        u_opt, v_opt = result.d_opt
        assert np.isclose(v_opt, -(R_hole - r_pin), atol=1e-4)
        # u* is degenerate (any u in [-clearance, clearance] is optimal for pure vertical force)
        assert abs(u_opt) <= (R_hole - r_pin) + 1e-5

    def test_perfect_pin_horizontal_force(self):
        """Horizontal force -> contact at leftmost node."""
        R_hole = 10.0
        r_pin = 9.0
        nodes = make_polygon(r_pin, 8)
        left_idx = np.argmin(nodes[:, 0])

        result = run(nodes, (-1, 0, 0), R_hole)

        assert left_idx in result.contact_node_indices

    def test_offset_pin(self):
        """
        Pin polygon shifted (+0.5, 0) from hole center.
        Downward force -> contact shifts slightly right.
        """
        R_hole = 10.0
        r_pin = 9.0
        nodes = make_polygon(r_pin, 8, offset=(0.5, 0.0))
        result = run(nodes, (0, -1, 0), R_hole)

        # Contact should occur; check all contact nodes are within hole
        # (linearization error ~0.01 acceptable for offset pin)
        u_opt, v_opt = result.d_opt
        for idx in result.contact_node_indices:
            pos = nodes[idx] + np.array([u_opt, v_opt])
            assert np.linalg.norm(pos) <= R_hole + 0.05

    def test_contact_nodes_on_hole_boundary(self):
        """Contact nodes after displacement should lie on the hole boundary."""
        R_hole = 10.0
        nodes = make_polygon(9.5, 8)
        result = run(nodes, (0, -1, 0), R_hole)

        u_opt, v_opt = result.d_opt
        for idx in result.contact_node_indices:
            pos = nodes[idx] + np.array([u_opt, v_opt])
            dist = np.linalg.norm(pos)
            assert np.isclose(dist, R_hole, atol=0.1)

    def test_pin_larger_than_hole_raises(self):
        """Pin nodes outside the hole -> infeasible LP."""
        from Contact2D.lp_solver import ContactInfeasibleError

        nodes = make_polygon(11.0, 6)  # r > R_hole
        with pytest.raises(ContactInfeasibleError):
            run(nodes, (0, -1, 0), R_hole=10.0)
