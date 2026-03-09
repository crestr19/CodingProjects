"""Tests for planar (line-on-line) contact."""

import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from Contact2D.contact_analysis import ContactAnalysis


def run(nodes, force):
    return ContactAnalysis(
        nodes=np.array(nodes, dtype=float),
        contact_type="planar",
        external_force=force,
    ).run()


class TestPlanarContact:

    def test_perfect_flat_surface_downward_force(self):
        """Perfectly flat surface under pure downward force."""
        nodes = [(0, 0), (1, 0), (2, 0), (3, 0)]
        result = run(nodes, (0, -1, 0))
        # All nodes at y=0: at least 1 contact point
        assert len(result.contact_node_indices) >= 1
        # Perpendicular displacement v* = 0 (surface already at ideal surface)
        assert np.isclose(result.d_opt[0], 0.0, atol=1e-5)

    def test_tilted_surface_right_end_down(self):
        """
        Surface sloping downward to the right (y decreases).
        Pure downward force -> contact at the rightmost (lowest) node.
        """
        nodes = [(0, 0.002), (1, 0.001), (2, 0.0)]
        result = run(nodes, (0, -1, 0))
        # Node 2 is the lowest (y=0): it contacts first
        assert 2 in result.contact_node_indices

    def test_bump_in_middle_two_point_contact(self):
        """
        Defect surface with a bump in the middle (node 1 protrudes upward).
        Ends (nodes 0 and 2) are lower -> contact at both ends.
        """
        nodes = [(0, 0.0), (1, 0.005), (2, 0.0)]
        result = run(nodes, (0, -1, 0))
        # Contact at nodes 0 and 2 (the ends straddle the bump)
        assert 0 in result.contact_node_indices
        assert 2 in result.contact_node_indices
        # Node 1 should NOT be a contact point
        assert 1 not in result.contact_node_indices
        # v* = 0 (ends are already at y=0)
        assert np.isclose(result.d_opt[0], 0.0, atol=1e-5)

    def test_moment_tips_body_symmetric_surface(self):
        """
        Surface concave at center, nodes spanning negative and positive x.
        Downward force + counterclockwise moment tips surface so that the
        left end (x=-1) is the first to contact.

        Note: pure moment (Fy=0) is physically ill-posed for contact finding
        because v (perpendicular) becomes unbounded. A dominant Fy is required.
        """
        nodes = [(-1, 0.005), (0, 0.0), (1, 0.005)]
        # Fy=-2 (dominant downward) + M=1 (counterclockwise): LP is bounded
        result = run(nodes, (0, -2, 1.0))
        # Under CCW moment, left end (x=-1, index 0) is pushed down -> contacts
        assert 0 in result.contact_node_indices

    def test_displacement_lifts_toward_contact(self):
        """
        All nodes are above y=0 (surface not yet in contact nominally).
        Downward force should drive v* negative to bring surface to y=0.
        """
        nodes = [(0, 0.01), (1, 0.02), (2, 0.01)]
        result = run(nodes, (0, -1, 0))
        # The lowest node (0 or 2, y=0.01) must reach y=0 after displacement
        v, theta = result.d_opt
        displaced_y = np.array([n[1] + v + n[0] * theta for n in nodes])
        contact_ys = displaced_y[result.contact_node_indices]
        assert np.allclose(contact_ys, 0.0, atol=1e-5)

    def test_asymmetric_force_tilts_body(self):
        """
        Symmetric surface but force has a negative moment component.
        Negative moment (clockwise) tips the surface so right end goes down.
        """
        nodes = [(-0.5, 0.0), (0.0, 0.0), (0.5, 0.0)]
        # Negative moment: clockwise tilt -> right side (x=0.5) goes down
        result = run(nodes, (0, -1, -0.5))
        # Contact on the right side (higher x)
        max_contact_x = max(nodes[i][0] for i in result.contact_node_indices)
        assert max_contact_x >= 0.0

    def test_from_deviation_profile(self):
        """Test the convenience constructor from deviation profile."""
        from Contact2D.contact_surface import DefectSurface

        x = np.linspace(0, 2, 5)
        dev = np.array([0, 0.002, 0.005, 0.002, 0])  # arch shape
        surface = DefectSurface.from_deviation_profile(x, dev, "planar")
        analysis = ContactAnalysis(
            nodes=surface.nodes,
            contact_type="planar",
            external_force=(0, -1, 0),
        )
        result = analysis.run()
        # Ends should be in contact (arch: ends are lowest)
        assert 0 in result.contact_node_indices
        assert 4 in result.contact_node_indices
