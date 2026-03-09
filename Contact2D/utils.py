"""Utility functions for 2D contact analysis."""

import numpy as np


def rotation_matrix_2d(theta: float) -> np.ndarray:
    """Return 2x2 rotation matrix for small angle theta (radians)."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def apply_rigid_displacement_planar(
    nodes: np.ndarray,
    v: float,
    theta: float,
    x_M: float = 0.0,
    y_M: float = 0.0,
) -> np.ndarray:
    """
    Apply rigid body displacement (v perpendicular, theta rotation about M) to planar nodes.
    The u (along-surface) component is not applied since it is a free DOF.

    Parameters
    ----------
    nodes : np.ndarray, shape (N, 2)
        Node coordinates [x, y] in surface local frame.
    v : float
        Perpendicular translation (y-direction) of the reference point M.
    theta : float
        Small rotation (radians) about reference point M.
    x_M, y_M : float
        Coordinates of the rotation reference point M. Default (0, 0).

    Returns
    -------
    np.ndarray, shape (N, 2)
        Displaced node coordinates.
    """
    displaced = nodes.copy().astype(float)
    displaced[:, 0] = nodes[:, 0] - (nodes[:, 1] - y_M) * theta   # x' = x - (y - y_M)*theta
    displaced[:, 1] = nodes[:, 1] + v + (nodes[:, 0] - x_M) * theta  # y' = y + v + (x - x_M)*theta
    return displaced


def apply_rigid_displacement_translation(nodes: np.ndarray, u: float, v: float) -> np.ndarray:
    """
    Apply pure translation (u, v) to nodes.

    Parameters
    ----------
    nodes : np.ndarray, shape (N, 2)
    u, v : float  translations

    Returns
    -------
    np.ndarray, shape (N, 2)
    """
    return nodes + np.array([u, v])


def normalize_vector(v: np.ndarray) -> np.ndarray:
    """Return unit vector. Raises ValueError if near-zero length."""
    norm = np.linalg.norm(v)
    if norm < 1e-14:
        raise ValueError(f"Cannot normalize near-zero vector: {v}")
    return v / norm


def compute_outward_normals(nodes: np.ndarray) -> np.ndarray:
    """
    Compute unit outward normals for polygon nodes (assumed convex, centered near origin).
    Each normal points radially outward from the centroid.

    Parameters
    ----------
    nodes : np.ndarray, shape (N, 2)

    Returns
    -------
    np.ndarray, shape (N, 2)
    """
    centroid = nodes.mean(axis=0)
    normals = nodes - centroid
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    if np.any(norms < 1e-14):
        raise ValueError("One or more nodes coincide with the polygon centroid.")
    return normals / norms


def nodes_to_halfspaces_planar(nodes: np.ndarray, x_M: float = 0.0) -> tuple:
    """
    Build half-space system for planar contact (ideal surface y=0).

    Non-penetration about reference point M = (x_M, *):
        y_i + v + (x_i - x_M) * theta >= 0
    In A_ub @ d <= b_ub form (d = [v, theta]):
        -v - (x_i - x_M) * theta <= y_i
        => A_row = [-1, -(x_i - x_M)],  b_row = y_i

    Parameters
    ----------
    nodes : np.ndarray, shape (N, 2)
    x_M : float
        x-coordinate of the rotation reference point. Default 0.0 (origin).

    Returns
    -------
    A : np.ndarray, shape (N, 2)
    b : np.ndarray, shape (N,)
    """
    N = len(nodes)
    A = np.zeros((N, 2))
    A[:, 0] = -1.0                        # coefficient of v
    A[:, 1] = -(nodes[:, 0] - x_M)       # coefficient of theta = -(x_i - x_M)
    b = nodes[:, 1]                        # y_i
    return A, b


def nodes_to_halfspaces_pin_in_hole(nodes: np.ndarray, R_hole: float) -> tuple:
    """
    Build half-space system for pin-in-hole contact.

    Linearized non-penetration: n_i . (u, v) <= R_hole - |p_i|
    where n_i = p_i / |p_i|

    Parameters
    ----------
    nodes : np.ndarray, shape (N, 2)   pin nodes in pin local frame
    R_hole : float                      hole radius

    Returns
    -------
    A : np.ndarray, shape (N, 2)
    b : np.ndarray, shape (N,)
    """
    radii = np.linalg.norm(nodes, axis=1)  # |p_i|
    if np.any(radii < 1e-14):
        raise ValueError("Pin nodes must be at nonzero radius from pin center.")
    normals = nodes / radii[:, np.newaxis]  # n_i = p_i / |p_i|
    A = normals                              # [n_ix, n_iy]
    b = R_hole - radii                       # R_hole - |p_i|
    return A, b


def nodes_to_halfspaces_ball_on_flat(
    nodes: np.ndarray, R_ball: float, x_M: float = 0.0
) -> tuple:
    """
    Build half-space system for ball-on-flat contact.

    Ball center at height R_ball above flat (y=0) nominally.
    After displacement (v, theta) of reference point M = (x_M, *) on the ball:
      Node i global y ~ R_ball + v + p_iy + (p_ix - x_M) * theta >= 0
      => v + (p_ix - x_M) * theta >= -(R_ball + p_iy)

    In A_ub @ d <= b_ub form (d = [v, theta]):
      -v - (p_ix - x_M) * theta <= R_ball + p_iy
      A_row = [-1, -(p_ix - x_M)],  b_row = R_ball + p_iy

    Note: at nominal (v=0, theta=0), bottom node (p_iy = -R_ball) gives
    y_global = 0 (touching). This is the reference contact position.

    Parameters
    ----------
    nodes : np.ndarray, shape (N, 2)   ball polygon nodes in ball local frame
    R_ball : float                      nominal ball radius (center height above flat)
    x_M : float
        x-coordinate of the rotation reference point. Default 0.0 (ball center).

    Returns
    -------
    A : np.ndarray, shape (N, 2)
    b : np.ndarray, shape (N,)
    """
    N = len(nodes)
    A = np.zeros((N, 2))
    A[:, 0] = -1.0                       # coefficient of v
    A[:, 1] = -(nodes[:, 0] - x_M)      # coefficient of theta = -(p_ix - x_M)
    b = nodes[:, 1] + R_ball
    return A, b


def compute_force_row(c: np.ndarray, b_contact: np.ndarray,
                      margin_factor: float = 10.0) -> tuple:
    """
    Compute the force bounding half-space: c . d <= C_initial.

    C_initial is chosen so that d=0 is strictly inside the force constraint
    and the bound is far enough not to affect the LP optimum for typical inputs.

    C_initial = max(abs(b_contact)) * margin_factor + ||c|| * margin_factor + 1.0

    Parameters
    ----------
    c : np.ndarray, shape (n_dof,)   force objective vector
    b_contact : np.ndarray, shape (N,)   RHS of contact constraints
    margin_factor : float

    Returns
    -------
    a_force : np.ndarray, shape (n_dof,)   force row coefficients (= c)
    C_initial : float
    """
    scale = np.max(np.abs(b_contact)) if len(b_contact) > 0 else 0.0
    C_initial = scale * margin_factor + np.linalg.norm(c) * margin_factor + 1.0
    return c.copy(), C_initial
