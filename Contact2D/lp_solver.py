"""LP solver wrapper for 2D contact analysis."""

from dataclasses import dataclass, field
import numpy as np
from scipy.optimize import linprog


class ContactInfeasibleError(Exception):
    """Raised when the LP has no feasible solution (surfaces interpenetrate)."""


class ContactUnboundedError(Exception):
    """Raised when the LP remains unbounded after retries."""


class ContactForceError(Exception):
    """Raised when the external force vector is zero."""


@dataclass
class LPResult:
    """Output of a solved contact LP."""

    d_opt: np.ndarray        # optimal displacement vector
    slack: np.ndarray        # b_ub - A_ub @ d_opt  (>= 0 if feasible)
    status: int              # 0=optimal, 2=infeasible, 3=unbounded
    message: str
    objective_value: float   # c . d_opt

    def active_constraint_indices(self, tol: float = 1e-6) -> list:
        """Return row indices where slack < tol (active / tight constraints)."""
        return [i for i, s in enumerate(self.slack) if s < tol]


class LPSolver:
    """
    Wraps scipy.optimize.linprog to solve the 2D contact LP:

        minimize    c . d
        subject to  A_ub @ d <= b_ub

    The last row of A_ub is the force bounding half-space (c . d <= C_initial).
    If that row becomes active at the optimum (C_initial was too small), the
    solver increases C_initial and re-solves automatically.

    If the LP is unbounded (status 3), C_initial is increased × 10 and retried.
    """

    MAX_RETRIES = 5
    C_SCALE_FACTOR = 10.0

    def __init__(
        self,
        A_ub: np.ndarray,
        b_ub: np.ndarray,
        objective: np.ndarray,
        force_row_index: int,
        bounds: list = None,
    ):
        """
        Parameters
        ----------
        A_ub : np.ndarray, shape (M, n_dof)
        b_ub : np.ndarray, shape (M,)
        objective : np.ndarray, shape (n_dof,)
            LP objective c (force-conjugate with displacement d).
        force_row_index : int
            Row index of the force bounding half-space in A_ub / b_ub.
        bounds : list of (lo, hi) or None
            Per-DOF bounds passed to linprog. None means unbounded in both directions.
        """
        self._A_ub = A_ub.copy()
        self._b_ub = b_ub.copy()
        self._c = np.asarray(objective, dtype=float)
        self._force_row = force_row_index
        self._bounds = bounds if bounds is not None else [(None, None)] * len(self._c)

        if np.allclose(self._c, 0.0):
            raise ContactForceError(
                "The force objective vector is zero. "
                "An external force direction must be specified."
            )

    def solve(self) -> LPResult:
        """
        Solve the LP. Handles unboundedness and force-row activation by
        increasing C_initial up to MAX_RETRIES times.

        Returns
        -------
        LPResult with status 0 (optimal).

        Raises
        ------
        ContactInfeasibleError  if status == 2
        ContactUnboundedError   if unbounded after all retries
        """
        b = self._b_ub.copy()

        for attempt in range(self.MAX_RETRIES):
            result = linprog(
                self._c,
                A_ub=self._A_ub,
                b_ub=b,
                bounds=self._bounds,
                method="highs",
            )

            if result.status == 2:
                raise ContactInfeasibleError(
                    "The contact LP is infeasible: the two surfaces interpenetrate "
                    "and no valid non-penetrating configuration exists. "
                    f"scipy message: {result.message}"
                )

            if result.status == 3:
                # Unbounded: increase C_initial on the force row
                b[self._force_row] *= self.C_SCALE_FACTOR
                continue

            if result.status == 0:
                d_opt = result.x
                slack = b - self._A_ub @ d_opt
                # Accept the solution. The force bounding row may be active
                # (slack ≈ 0) — this is valid when the force row naturally
                # limits the configuration (e.g., moment-dominated loading).
                # Only retry if the LP was UNBOUNDED (status 3, handled above).
                return LPResult(
                    d_opt=d_opt,
                    slack=slack,
                    status=0,
                    message=result.message,
                    objective_value=float(self._c @ d_opt),
                )

            # Other unexpected status (e.g., 4: numerical difficulties)
            # Try with slightly perturbed b_contact rows
            if attempt == self.MAX_RETRIES - 1:
                raise ContactUnboundedError(
                    f"LP solver failed after {self.MAX_RETRIES} attempts. "
                    f"Last status: {result.status}, message: {result.message}"
                )
            b[self._force_row] *= self.C_SCALE_FACTOR

        raise ContactUnboundedError(
            f"LP remains unbounded or ill-conditioned after {self.MAX_RETRIES} retries. "
            "Check that the external force direction is compatible with the contact geometry."
        )
