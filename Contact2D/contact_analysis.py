"""Top-level orchestrator for 2D polyhedral contact analysis."""

import numpy as np

from .contact_surface import DefectSurface
from .half_space_generator import HalfSpaceGenerator
from .lp_solver import LPSolver, ContactForceError, ContactInfeasibleError, ContactUnboundedError
from .contact_extractor import ContactExtractor, ContactResult


class ContactAnalysis:
    """
    2D polyhedral-based contact analysis between a surface with form defects
    and an ideal surface.

    The polyhedral approach:
      - Each node of the defect surface generates a half-space constraint in
        the displacement parameter space (DOF space).
      - The external force defines both the LP objective and a bounding half-space
        that prevents the LP from being unbounded.
      - The LP optimum is the contact configuration; active constraints identify
        the contact nodes.

    Usage
    -----
    >>> import numpy as np
    >>> from Contact2D import ContactAnalysis
    >>>
    >>> # Planar surface with a bump in the middle
    >>> nodes = np.array([[0.0, 0.0], [1.0, 0.005], [2.0, 0.0]])
    >>> analysis = ContactAnalysis(
    ...     nodes=nodes,
    ...     contact_type='planar',
    ...     external_force=(0.0, -1.0, 0.0),
    ... )
    >>> result = analysis.run()
    >>> print(result)
    """

    def __init__(
        self,
        nodes: np.ndarray,
        contact_type: str,
        external_force: tuple,
        contact_params: dict = None,
        slack_tol: float = 1e-6,
        reference_point: tuple = None,
    ):
        """
        Parameters
        ----------
        nodes : np.ndarray, shape (N, 2)
            Coordinates of defect surface nodes in the surface local frame.
            For planar/ball_on_flat: x along surface, y perpendicular (+ away from ideal).
            For pin_in_hole: x, y in pin local frame with pin center at origin.
        contact_type : str
            'planar', 'pin_in_hole', or 'ball_on_flat'.
        external_force : tuple (Fx, Fy, M)
            External force components and moment applied to the defect surface.
            The relevant components are extracted per contact type:
              - planar / ball_on_flat: uses (Fy, M)  [work-conjugate with (v, theta)]
              - pin_in_hole:           uses (Fx, Fy) [work-conjugate with (u, v)]
        contact_params : dict or None
            Contact geometry parameters:
              - 'pin_in_hole': {'R_hole': float}
              - 'ball_on_flat': {'R_ball': float}
              - 'planar': {} (none needed)
        slack_tol : float
            Tolerance for identifying active LP constraints as contact points.
        reference_point : tuple (x_M, y_M) or None
            Point about which the rotation DOF theta is defined, in the surface
            local frame. Applies to planar and ball_on_flat contact types.
            If None, defaults to the centroid of the surface nodes:
              (mean(nodes[:,0]), mean(nodes[:,1])) for planar and ball_on_flat.
              (0.0, 0.0) for pin_in_hole (rotation DOF absent, value unused).
            Only x_M affects the LP constraints; y_M is used for display only.
            Can be overridden by passing an explicit (x_M, y_M) tuple.
        """
        self._nodes = np.asarray(nodes, dtype=float)
        self._contact_type = contact_type
        self._external_force = tuple(external_force)
        self._contact_params = contact_params or {}
        self._slack_tol = slack_tol

        if reference_point is None:
            if contact_type in ("planar", "ball_on_flat"):
                x_M = float(self._nodes[:, 0].mean())
                y_M = float(self._nodes[:, 1].mean())
                self._reference_point = (x_M, y_M)
            else:  # pin_in_hole — rotation DOF absent, value unused
                self._reference_point = (0.0, 0.0)
        else:
            self._reference_point = (float(reference_point[0]), float(reference_point[1]))

    @property
    def reference_point(self) -> tuple:
        """Reference point M = (x_M, y_M) used in this analysis."""
        return self._reference_point

    def _build_objective(self) -> np.ndarray:
        """
        Extract the LP objective vector c from the external force (Fx, Fy, M).

        The LP finds the equilibrium position by minimizing displacement in the
        direction OPPOSITE to the force (i.e., the surface moves toward contact
        until constrained). So c = -F_reduced.

        DOF mapping:
          - planar:       d = [v, theta]  ->  c = [-Fy, -M]
          - pin_in_hole:  d = [u, v]      ->  c = [-Fx, -Fy]
          - ball_on_flat: d = [v, theta]  ->  c = [-Fy, -M]
        """
        Fx, Fy, M = self._external_force
        if self._contact_type == "planar":
            return np.array([-Fy, -M], dtype=float)
        elif self._contact_type == "pin_in_hole":
            return np.array([-Fx, -Fy], dtype=float)
        elif self._contact_type == "ball_on_flat":
            return np.array([-Fy, -M], dtype=float)
        else:
            raise ValueError(f"Unknown contact type: {self._contact_type}")

    def run(self) -> ContactResult:
        """
        Execute the full contact analysis pipeline:
          1. Build DefectSurface
          2. Build HalfSpaceGenerator -> (A_ub, b_ub, force_row_index)
          3. Solve LP via LPSolver
          4. Extract contact nodes via ContactExtractor
          5. Return ContactResult

        Returns
        -------
        ContactResult

        Raises
        ------
        ContactForceError       if external force is zero
        ContactInfeasibleError  if surfaces interpenetrate (no valid config)
        ContactUnboundedError   if LP is unbounded after retries
        ValueError              if input geometry is invalid
        """
        # Step 1: build surface
        surface = DefectSurface(self._nodes, self._contact_type)

        # Step 2: build objective and half-space system
        c = self._build_objective()
        generator = HalfSpaceGenerator(
            surface, self._contact_params, reference_point=self._reference_point
        )
        A_ub, b_ub, force_row_index = generator.build_constraints(c)

        # Step 3: solve LP
        solver = LPSolver(A_ub, b_ub, c, force_row_index)
        lp_result = solver.solve()

        # Step 4: extract contact nodes
        extractor = ContactExtractor(
            lp_result, generator, surface, force_row_index, self._slack_tol
        )
        result = extractor.extract_contact_nodes()

        return result

    def run_with_details(self) -> tuple:
        """
        Execute the full contact analysis and return extended output.

        Returns
        -------
        result : ContactResult
        A_ub : np.ndarray, shape (N+1, n_dof)
        b_ub : np.ndarray, shape (N+1,)
        force_row_index : int
        """
        surface = DefectSurface(self._nodes, self._contact_type)
        c = self._build_objective()
        generator = HalfSpaceGenerator(
            surface, self._contact_params, reference_point=self._reference_point
        )
        A_ub, b_ub, force_row_index = generator.build_constraints(c)
        solver = LPSolver(A_ub, b_ub, c, force_row_index)
        lp_result = solver.solve()
        extractor = ContactExtractor(
            lp_result, generator, surface, force_row_index, self._slack_tol
        )
        result = extractor.extract_contact_nodes()
        return result, A_ub, b_ub, force_row_index
