"""Defect surface representation for 2D contact analysis."""

import numpy as np

CONTACT_TYPES = ("planar", "pin_in_hole", "ball_on_flat")


class DefectSurface:
    """
    2D piecewise-linear surface with form defects.

    Nodes are given in the surface local frame:
      - x-axis: along the nominal contact surface
      - y-axis: perpendicular (positive = pointing away from the ideal surface)

    For pin_in_hole, nodes represent the pin polygon in the pin's local frame,
    with the pin center at the origin.

    For ball_on_flat, nodes represent the ball polygon in the ball's local frame,
    with the ball center at the origin.
    """

    def __init__(self, nodes: np.ndarray, contact_type: str):
        """
        Parameters
        ----------
        nodes : np.ndarray, shape (N, 2)
            Node coordinates [x_i, y_i].
        contact_type : str
            One of: 'planar', 'pin_in_hole', 'ball_on_flat'.
        """
        if contact_type not in CONTACT_TYPES:
            raise ValueError(f"contact_type must be one of {CONTACT_TYPES}, got '{contact_type}'")

        nodes = np.asarray(nodes, dtype=float)
        if nodes.ndim != 2 or nodes.shape[1] != 2:
            raise ValueError(f"nodes must have shape (N, 2), got {nodes.shape}")

        self._nodes = nodes
        self._contact_type = contact_type
        self.validate()

    def validate(self) -> bool:
        """Check geometric consistency of the node set."""
        if len(self._nodes) < 2:
            raise ValueError("DefectSurface requires at least 2 nodes.")

        # Check for duplicate nodes
        for i in range(len(self._nodes)):
            for j in range(i + 1, len(self._nodes)):
                if np.allclose(self._nodes[i], self._nodes[j], atol=1e-14):
                    raise ValueError(f"Duplicate nodes at indices {i} and {j}: {self._nodes[i]}")

        # For pin_in_hole: all nodes must be at nonzero radius
        if self._contact_type == "pin_in_hole":
            radii = np.linalg.norm(self._nodes, axis=1)
            if np.any(radii < 1e-14):
                raise ValueError(
                    "For pin_in_hole, all nodes must be at nonzero radius from the pin center."
                )

        return True

    @property
    def nodes(self) -> np.ndarray:
        """Node array, shape (N, 2)."""
        return self._nodes.copy()

    @property
    def contact_type(self) -> str:
        return self._contact_type

    @property
    def n_nodes(self) -> int:
        return len(self._nodes)

    @classmethod
    def from_deviation_profile(
        cls,
        x_coords: np.ndarray,
        deviations: np.ndarray,
        contact_type: str = "planar",
    ) -> "DefectSurface":
        """
        Build a planar defect surface from x-positions and scalar normal deviations.

        Nodes are placed at (x_i, deviation_i), where positive deviation means
        the surface protrudes above the nominal position (away from ideal surface).
        Negative deviation means the surface is below nominal (toward ideal surface).

        This mirrors the output format of SMSGeneration.py reduced to 2D.

        Parameters
        ----------
        x_coords : np.ndarray, shape (N,)
        deviations : np.ndarray, shape (N,)
        contact_type : str

        Returns
        -------
        DefectSurface
        """
        x_coords = np.asarray(x_coords, dtype=float).ravel()
        deviations = np.asarray(deviations, dtype=float).ravel()
        if x_coords.shape != deviations.shape:
            raise ValueError("x_coords and deviations must have the same length.")
        nodes = np.column_stack([x_coords, deviations])
        return cls(nodes, contact_type)

    def __repr__(self) -> str:
        return (
            f"DefectSurface(contact_type='{self._contact_type}', "
            f"n_nodes={self.n_nodes}, "
            f"x_range=[{self._nodes[:, 0].min():.4g}, {self._nodes[:, 0].max():.4g}], "
            f"y_range=[{self._nodes[:, 1].min():.4g}, {self._nodes[:, 1].max():.4g}])"
        )
