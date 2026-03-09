"""Contact point extraction from LP solution."""

from dataclasses import dataclass, field
import json
import numpy as np

from .contact_surface import DefectSurface
from .half_space_generator import HalfSpaceGenerator
from .lp_solver import LPResult


@dataclass
class ContactResult:
    """
    Output of a 2D contact analysis.

    Attributes
    ----------
    contact_node_indices : list[int]
        Indices into the original DefectSurface node array.
    contact_coordinates : np.ndarray, shape (K, 2)
        (x, y) coordinates of the contact nodes in the surface local frame.
    d_opt : np.ndarray
        Optimal displacement vector at contact:
          - planar / ball_on_flat: [v*, theta*]
          - pin_in_hole:           [u*, v*]
    contact_type : str
    objective_value : float
        Value of F·d* (work done by external force at contact position).
    """

    contact_node_indices: list
    contact_coordinates: np.ndarray
    d_opt: np.ndarray
    contact_type: str
    objective_value: float

    def __repr__(self) -> str:
        coords_str = ", ".join(
            f"({x:.4g}, {y:.4g})" for x, y in self.contact_coordinates
        )
        return (
            f"ContactResult(\n"
            f"  type='{self.contact_type}',\n"
            f"  n_contact={len(self.contact_node_indices)},\n"
            f"  node_indices={self.contact_node_indices},\n"
            f"  coordinates=[{coords_str}],\n"
            f"  d_opt={self.d_opt},\n"
            f"  objective={self.objective_value:.6g}\n"
            f")"
        )

    def to_dict(self) -> dict:
        return {
            "contact_type": self.contact_type,
            "n_contact_points": len(self.contact_node_indices),
            "contact_node_indices": self.contact_node_indices,
            "contact_coordinates": self.contact_coordinates.tolist(),
            "d_opt": self.d_opt.tolist(),
            "objective_value": self.objective_value,
        }

    def save(self, filepath: str) -> None:
        """Save result as JSON (mirrors C++ ContactResults.txt convention)."""
        with open(filepath, "w") as f:
            json.dump(self.to_dict(), f, indent=2)


class ContactExtractor:
    """
    Identifies contact nodes from an LP solution.

    Logic (mirrors MinimalDistanceToHyperplane.cpp):
      1. Compute slack = b_ub - A_ub @ d*
      2. Active rows = {i : slack[i] < slack_tol}
      3. Remove force_row_index from active set
      4. Map remaining active rows to node indices via node_to_row map
      5. Retrieve node coordinates from surface

    If no active contact constraints are found, widens slack_tol × 10 and retries
    (handles near-degenerate surfaces with very small deviations).
    """

    MAX_TOL_RETRIES = 4

    def __init__(
        self,
        lp_result: LPResult,
        generator: HalfSpaceGenerator,
        surface: DefectSurface,
        force_row_index: int,
        slack_tol: float = 1e-6,
    ):
        """
        Parameters
        ----------
        lp_result : LPResult     result from LPSolver.solve()
        generator : HalfSpaceGenerator  (after build_constraints() was called)
        surface : DefectSurface
        force_row_index : int    row to exclude from contact identification
        slack_tol : float        tolerance for active constraint detection
        """
        self._result = lp_result
        self._generator = generator
        self._surface = surface
        self._force_row = force_row_index
        self._slack_tol = slack_tol

    def extract_contact_nodes(self) -> ContactResult:
        """
        Identify contact nodes from the LP solution and return a ContactResult.

        Returns
        -------
        ContactResult
        """
        node_to_row = self._generator.get_node_to_constraint_map()
        row_to_node = {v: k for k, v in node_to_row.items()}

        slack = self._result.slack
        nodes = self._surface.nodes

        tol = self._slack_tol
        contact_row_indices = []

        for attempt in range(self.MAX_TOL_RETRIES):
            # Find all active rows, excluding the force bounding row
            active_all = [i for i, s in enumerate(slack) if s < tol]
            active_contact = [i for i in active_all if i != self._force_row]
            contact_row_indices = active_contact

            if len(contact_row_indices) > 0:
                break

            # Widen tolerance and retry
            tol *= 10.0

        contact_node_indices = [
            row_to_node[r] for r in contact_row_indices if r in row_to_node
        ]

        if len(contact_node_indices) == 0:
            # Fall back: report the node with minimum slack among contact rows
            contact_slack = [
                (i, slack[row]) for i, row in node_to_row.items()
            ]
            best_node, _ = min(contact_slack, key=lambda x: x[1])
            contact_node_indices = [best_node]

        contact_coordinates = nodes[contact_node_indices]

        return ContactResult(
            contact_node_indices=sorted(contact_node_indices),
            contact_coordinates=contact_coordinates,
            d_opt=self._result.d_opt.copy(),
            contact_type=self._surface.contact_type,
            objective_value=self._result.objective_value,
        )
