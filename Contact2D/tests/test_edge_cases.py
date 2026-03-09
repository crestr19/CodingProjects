"""Tests for edge cases and error handling."""

import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from Contact2D.contact_analysis import ContactAnalysis
from Contact2D.contact_surface import DefectSurface
from Contact2D.lp_solver import ContactForceError, ContactInfeasibleError


class TestEdgeCases:

    def test_zero_force_raises(self):
        """Zero external force should raise ContactForceError."""
        nodes = [(0, 0), (1, 0), (2, 0)]
        with pytest.raises(ContactForceError):
            ContactAnalysis(
                nodes=np.array(nodes, dtype=float),
                contact_type="planar",
                external_force=(0, 0, 0),
            ).run()

    def test_single_node_raises(self):
        """Single node should raise ValueError in DefectSurface."""
        with pytest.raises(ValueError, match="at least 2 nodes"):
            DefectSurface(np.array([[0, 0]]), "planar")

    def test_duplicate_nodes_raises(self):
        """Duplicate nodes should raise ValueError."""
        with pytest.raises(ValueError, match="Duplicate"):
            DefectSurface(np.array([[0, 0], [0, 0], [1, 0]]), "planar")

    def test_invalid_contact_type_raises(self):
        """Unknown contact type should raise ValueError."""
        with pytest.raises(ValueError):
            DefectSurface(np.array([[0, 0], [1, 0]]), "unknown_type")

    def test_pin_in_hole_missing_r_hole_raises(self):
        """pin_in_hole without R_hole in contact_params should raise ValueError."""
        nodes = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]], dtype=float)
        with pytest.raises(ValueError, match="R_hole"):
            ContactAnalysis(
                nodes=nodes,
                contact_type="pin_in_hole",
                external_force=(0, -1, 0),
                contact_params={},
            ).run()

    def test_ball_on_flat_missing_r_ball_raises(self):
        """ball_on_flat without R_ball should raise ValueError."""
        nodes = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]], dtype=float)
        with pytest.raises(ValueError, match="R_ball"):
            ContactAnalysis(
                nodes=nodes,
                contact_type="ball_on_flat",
                external_force=(0, -1, 0),
                contact_params={},
            ).run()

    def test_pin_larger_than_hole_raises(self):
        """Pin larger than hole -> ContactInfeasibleError."""
        nodes = np.array([[12, 0], [0, 12], [-12, 0], [0, -12]], dtype=float)
        with pytest.raises(ContactInfeasibleError):
            ContactAnalysis(
                nodes=nodes,
                contact_type="pin_in_hole",
                external_force=(0, -1, 0),
                contact_params={"R_hole": 10.0},
            ).run()

    def test_near_flat_surface_numerical(self):
        """Very small deviations should not crash and return valid contact."""
        nodes = np.array([(0, 1e-8), (1, 0), (2, 1e-8)], dtype=float)
        result = ContactAnalysis(
            nodes=nodes,
            contact_type="planar",
            external_force=(0, -1, 0),
        ).run()
        assert len(result.contact_node_indices) >= 1

    def test_contact_result_serialization(self):
        """ContactResult.to_dict() and save() should work without error."""
        import tempfile
        import json

        nodes = np.array([(0, 0), (1, 0.003), (2, 0)], dtype=float)
        result = ContactAnalysis(
            nodes=nodes,
            contact_type="planar",
            external_force=(0, -1, 0),
        ).run()

        d = result.to_dict()
        assert "contact_node_indices" in d
        assert "contact_coordinates" in d
        assert "d_opt" in d

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w") as f:
            tmp_path = f.name
        result.save(tmp_path)
        with open(tmp_path) as f:
            loaded = json.load(f)
        assert loaded["contact_type"] == "planar"

    def test_deviation_profile_constructor(self):
        """from_deviation_profile creates valid surface and runs successfully."""
        x = np.linspace(0, 3, 7)
        dev = np.sin(np.pi * x / 3) * 0.01
        surface = DefectSurface.from_deviation_profile(x, dev, "planar")
        result = ContactAnalysis(
            nodes=surface.nodes,
            contact_type="planar",
            external_force=(0, -1, 0),
        ).run()
        assert len(result.contact_node_indices) >= 1
