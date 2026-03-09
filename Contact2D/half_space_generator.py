"""Half-space system generation from defect surface nodes."""

import numpy as np
from .contact_surface import DefectSurface
from .utils import (
    nodes_to_halfspaces_planar,
    nodes_to_halfspaces_pin_in_hole,
    nodes_to_halfspaces_ball_on_flat,
    compute_force_row,
)


class HalfSpaceGenerator:
    """
    Converts defect surface nodes into the LP constraint system (A_ub, b_ub).

    The LP constraint system has N + 1 rows:
      - Rows 0..N-1: one non-penetration constraint per node
      - Row N (last): the force bounding half-space c·d <= C_initial

    The force bounding row bounds the feasible region in the force direction,
    preventing an unbounded LP. C_initial is automatically set large enough
    that d=0 is strictly feasible. The row index of this constraint is returned
    so it can be excluded from contact-node identification.

    DOF vector d per contact type:
      - planar:       d = [v, theta]   (2 DOF; u is free along surface, eliminated)
      - pin_in_hole:  d = [u, v]       (2 DOF; rotation negligible for circular contact)
      - ball_on_flat: d = [v, theta]   (2 DOF; same structure as planar)
    """

    def __init__(
        self,
        surface: DefectSurface,
        contact_params: dict = None,
        reference_point: tuple = (0.0, 0.0),
    ):
        """
        Parameters
        ----------
        surface : DefectSurface
        contact_params : dict or None
            Contact-type specific geometry parameters:
              - 'pin_in_hole': {'R_hole': float}   hole radius
              - 'ball_on_flat': {'R_ball': float}  ball nominal radius (center height above flat)
              - 'planar': {}  (no extra params needed)
        reference_point : tuple (x_M, y_M)
            The point about which rotation theta is defined, in surface local frame.
            Affects planar and ball_on_flat constraints; ignored for pin_in_hole
            (which has no rotation DOF). Default (0.0, 0.0) = coordinate origin.
            A common choice is the surface centroid or the center of the contact zone.
        """
        self._surface = surface
        self._params = contact_params or {}
        self._ref = (float(reference_point[0]), float(reference_point[1]))
        self._node_to_row: dict = {}   # populated in build_constraints
        self._A_contact: np.ndarray | None = None
        self._b_contact: np.ndarray | None = None

    def build_constraints(
        self,
        force_objective: np.ndarray,
        c_initial: float = None,
        margin_factor: float = 10.0,
    ) -> tuple:
        """
        Build the full LP constraint matrix including the force bounding row.

        Parameters
        ----------
        force_objective : np.ndarray, shape (n_dof,)
            The LP objective vector c (work-conjugate with d).
            For planar: c = [Fy, M]; for pin_in_hole: c = [Fx, Fy].
        c_initial : float or None
            Constant for the force bounding half-space c·d <= C_initial.
            If None, computed automatically from node constraints.
        margin_factor : float
            Multiplier for automatic C_initial computation.

        Returns
        -------
        A_ub : np.ndarray, shape (N+1, n_dof)
        b_ub : np.ndarray, shape (N+1,)
        force_row_index : int
            Index of the force bounding row in A_ub / b_ub (always = N).
        """
        ctype = self._surface.contact_type
        nodes = self._surface.nodes
        x_M, y_M = self._ref

        if ctype == "planar":
            A_c, b_c = nodes_to_halfspaces_planar(nodes, x_M=x_M)
        elif ctype == "pin_in_hole":
            R_hole = self._params.get("R_hole")
            if R_hole is None:
                raise ValueError("contact_params must contain 'R_hole' for pin_in_hole contact.")
            A_c, b_c = nodes_to_halfspaces_pin_in_hole(nodes, R_hole)  # no rotation DOF
        elif ctype == "ball_on_flat":
            R_ball = self._params.get("R_ball")
            if R_ball is None:
                raise ValueError("contact_params must contain 'R_ball' for ball_on_flat contact.")
            A_c, b_c = nodes_to_halfspaces_ball_on_flat(nodes, R_ball, x_M=x_M)
        else:
            raise ValueError(f"Unknown contact type: {ctype}")

        self._A_contact = A_c
        self._b_contact = b_c

        # Build node-to-row map
        self._node_to_row = {i: i for i in range(len(nodes))}

        # Force bounding row: uses -force_objective (= F_reduced direction)
        # so the constraint is F_reduced · d <= C_initial, which lower-bounds
        # the displacement in the force direction (prevents LP from going to -inf
        # in the objective minimization direction).
        force_obj = np.asarray(force_objective, dtype=float)
        a_force, C_auto = compute_force_row(-force_obj, b_c, margin_factor)
        C = c_initial if c_initial is not None else C_auto

        # Stack: contact rows first, force row last
        A_ub = np.vstack([A_c, a_force.reshape(1, -1)])
        b_ub = np.append(b_c, C)
        force_row_index = len(nodes)  # = N

        return A_ub, b_ub, force_row_index

    def get_node_to_constraint_map(self) -> dict:
        """
        Return mapping node_index -> constraint_row_index in A_ub.
        Does NOT include the force bounding row.
        Must be called after build_constraints().
        """
        if not self._node_to_row:
            raise RuntimeError("Call build_constraints() before get_node_to_constraint_map().")
        return dict(self._node_to_row)

    def get_contact_constraints(self) -> tuple:
        """
        Return (A_contact, b_contact) — the node-only rows, without the force row.
        Must be called after build_constraints().
        """
        if self._A_contact is None:
            raise RuntimeError("Call build_constraints() first.")
        return self._A_contact.copy(), self._b_contact.copy()

    def update_force_row_constant(
        self, A_ub: np.ndarray, b_ub: np.ndarray,
        force_row_index: int, new_c: float
    ) -> np.ndarray:
        """
        Return a copy of b_ub with the force row constant replaced by new_c.
        Used when the solver needs to increase C_initial.
        """
        b_new = b_ub.copy()
        b_new[force_row_index] = new_c
        return b_new
