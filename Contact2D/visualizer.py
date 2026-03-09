"""2D contact visualizer: geometry (Contact Points) and DOF space (Deviation Space)."""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Circle, FancyArrowPatch

from .contact_surface import DefectSurface
from .contact_extractor import ContactResult
from .utils import (
    apply_rigid_displacement_planar,
    apply_rigid_displacement_translation,
)


class Visualizer:
    """
    Side-by-side visualizer for 2D contact analysis results.

    Produces a figure with two panels:
      - Left  "Contact Points":  CAD geometry view of the contact problem.
      - Right "Deviation Space": half-space diagram in DOF space.

    Usage
    -----
    >>> result, A_ub, b_ub, fri = analysis.run_with_details()
    >>> viz = Visualizer(surface, result, contact_params, reference_point)
    >>> fig = viz.plot(A_ub, b_ub, fri, external_force)
    """

    def __init__(
        self,
        surface: DefectSurface,
        result: ContactResult,
        contact_params: dict,
        reference_point: tuple = (0.0, 0.0),
        defect_scale: float = 1.0,
    ):
        self._surface = surface
        self._result = result
        self._params = contact_params or {}
        self._ref = (float(reference_point[0]), float(reference_point[1]))
        self._defect_scale = defect_scale
        self._nodes = surface.nodes
        self._ctype = result.contact_type
        self._d_opt = result.d_opt
        self._external_force = None  # set in plot()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def plot(
        self,
        A_ub: np.ndarray,
        b_ub: np.ndarray,
        force_row_index: int,
        external_force: tuple,
        show: bool = True,
        figsize: tuple = (14, 6),
        force_origin: tuple = None,
    ) -> plt.Figure:
        """
        Create and return the two-panel visualization figure.

        Parameters
        ----------
        A_ub : np.ndarray (N+1, n_dof)   LP constraint matrix
        b_ub : np.ndarray (N+1,)          LP constraint RHS
        force_row_index : int             row index of force bounding constraint
        external_force : tuple (Fx, Fy, M)
            Force and moment applied to the surface. The direction is validated
            to push the surfaces together (raises ValueError otherwise).
        show : bool                       call plt.show() if True
        figsize : tuple
        force_origin : tuple (x, y) or None
            Point at which to draw the force arrow in the Contact Points panel.
            Defaults to the displaced position of M (planar/ball_on_flat) or
            the centroid of the displaced pin (pin_in_hole).
            If provided, it is validated to lie within the surface bounds.

        Returns
        -------
        plt.Figure
        """
        self._external_force = tuple(external_force)
        self._validate_force_direction()
        self._force_origin = self._resolve_force_origin(force_origin)

        fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=figsize)
        self._plot_contact_points(ax_left)
        self._plot_deviation_space(ax_right, A_ub, b_ub, force_row_index)
        fig.tight_layout()

        if show:
            plt.show()
        return fig

    # ------------------------------------------------------------------
    # Geometry helpers
    # ------------------------------------------------------------------

    def _get_displaced_nodes(self) -> np.ndarray:
        """Return defect-surface nodes after applying d_opt."""
        nodes = self._nodes
        d = self._d_opt
        x_M, y_M = self._ref
        if self._ctype in ("planar", "ball_on_flat"):
            v, theta = d[0], d[1]
            return apply_rigid_displacement_planar(nodes, v, theta, x_M, y_M)
        else:  # pin_in_hole
            u, v = d[0], d[1]
            return apply_rigid_displacement_translation(nodes, u, v)

    def _nominal_plot_y(self, nodes: np.ndarray) -> np.ndarray:
        """Return y values for plotting nominal surface (with defect_scale and R_ball offset)."""
        y = nodes[:, 1] * self._defect_scale
        if self._ctype == "ball_on_flat":
            y = y + self._params.get("R_ball", 0.0)
        return y

    def _displaced_plot_y(self, displaced: np.ndarray) -> np.ndarray:
        """Return y values for plotting displaced surface (with defect_scale and R_ball offset)."""
        y = displaced[:, 1] * self._defect_scale
        if self._ctype == "ball_on_flat":
            y = y + self._params.get("R_ball", 0.0)
        return y

    # ------------------------------------------------------------------
    # Panel 1: Contact Points
    # ------------------------------------------------------------------

    def _plot_contact_points(self, ax: plt.Axes) -> None:
        ctype = self._ctype

        if ctype == "planar":
            self._plot_planar_contact_points(ax)
            return

        nodes = self._nodes
        displaced = self._get_displaced_nodes()
        nom_y = self._nominal_plot_y(nodes)
        disp_y = self._displaced_plot_y(displaced)
        nom_x = nodes[:, 0]
        disp_x = displaced[:, 0]

        # --- Compute display limits ---
        all_x = np.concatenate([nom_x, disp_x])
        all_y = np.concatenate([nom_y, disp_y, [0.0]])
        if ctype == "pin_in_hole":
            R_hole = self._params["R_hole"]
            all_x = np.concatenate([all_x, [-R_hole, R_hole]])
            all_y = np.concatenate([all_y, [-R_hole, R_hole]])
        x_span = max(all_x.max() - all_x.min(), 1e-6)
        y_span = max(all_y.max() - all_y.min(), 1e-6)
        margin = max(x_span, y_span) * 0.25
        x_min, x_max = all_x.min() - margin, all_x.max() + margin
        y_min, y_max = all_y.min() - margin, all_y.max() + margin

        # --- Draw X/Y axis arrows ---
        self._draw_xy_axes(ax, x_min, x_max, y_min, y_max)

        # --- Ideal surface ---
        if ctype == "pin_in_hole":
            R_hole = self._params["R_hole"]
            ax.add_patch(Circle((0, 0), R_hole, fill=False, edgecolor='k',
                                lw=1.5, ls='--', label='Ideal hole', zorder=2))
        else:  # ball_on_flat
            ax.axhline(y=0, color='k', lw=1.5, ls='--', label='Ideal flat', zorder=2)

        # --- Nominal defect surface ---
        if ctype == "pin_in_hole":
            px = np.append(nom_x, nom_x[0])
            py = np.append(nom_y, nom_y[0])
        else:
            px, py = nom_x, nom_y
        ax.plot(px, py, color='steelblue', lw=1.2, ls='--', alpha=0.5,
                label='Nominal surface', zorder=3)

        # --- Displaced defect surface ---
        if ctype == "pin_in_hole":
            dpx = np.append(disp_x, disp_x[0])
            dpy = np.append(disp_y, disp_y[0])
        else:
            dpx, dpy = disp_x, disp_y
        ax.plot(dpx, dpy, color='steelblue', lw=2.0,
                label='Displaced surface', zorder=4)

        # --- Node labels P1, P2, … on nominal positions ---
        for i in range(len(nodes)):
            xi, yi = nom_x[i], nom_y[i]
            ax.plot(xi, yi, '.', color='steelblue', ms=6, zorder=5)
            ax.annotate(f'P{i+1}', (xi, yi),
                        textcoords='offset points', xytext=(4, 4),
                        fontsize=7, color='steelblue')

        # --- Contact nodes in RED (at displaced positions) ---
        for idx in self._result.contact_node_indices:
            cx, cy = disp_x[idx], disp_y[idx]
            ax.plot(cx, cy, 'ro', ms=9, zorder=7, label='Contact point' if idx == self._result.contact_node_indices[0] else '')

        # --- Reference point M ---
        if ctype == "ball_on_flat":
            x_M, y_M = self._ref
            v = self._d_opt[0]
            m_disp_x = x_M
            m_disp_y = (y_M + v) * self._defect_scale + self._params.get("R_ball", 0.0)
            ax.plot(m_disp_x, m_disp_y, 'D', color='purple', ms=8,
                    zorder=8, label='M (ref. point)')
            ax.annotate('M', (m_disp_x, m_disp_y),
                        textcoords='offset points', xytext=(5, 5),
                        fontsize=9, color='purple', fontweight='bold')
        elif ctype == "pin_in_hole":
            x_M, y_M = self._ref   # nominal centre of pin
            ax.plot(x_M, y_M, 'D', color='purple', ms=8,
                    zorder=8, label='M (ref. point)')
            ax.annotate('M', (x_M, y_M),
                        textcoords='offset points', xytext=(5, 5),
                        fontsize=9, color='purple', fontweight='bold')

        # --- External force arrow ---
        self._draw_force_arrow(ax, x_span, y_span)

        # --- Finalize ---
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_aspect('equal', adjustable='datalim')
        ax.set_title('Contact Points', fontsize=12, fontweight='bold')
        ax.legend(loc='best', fontsize=8)
        ax.set_xlabel('x')
        ax.set_ylabel('y')

    def _plot_planar_contact_points(self, ax: plt.Axes) -> None:
        """
        Planar contact panel: defect surface FIXED at bottom, ideal surface ABOVE.

        Display convention (inverted y relative to LP frame):
          defect y_display = -y_i * defect_scale  (valleys go DOWN below y=0)
          ideal  y_display(x) = (v + (x - x_M)*θ) * defect_scale  (tilted through contact nodes)

        Display bounds are computed at node x-positions only to prevent the θ*scale
        product from blowing up the y range. The ideal surface line is clipped by matplotlib.
        """
        nodes = self._nodes
        nom_x = nodes[:, 0]
        defect_y = -nodes[:, 1] * self._defect_scale   # inverted; valleys below y=0

        x_M, y_M = self._ref
        v, theta = self._d_opt[0], self._d_opt[1]

        # Ideal surface: tilted line passing through contact points
        x_ideal = np.linspace(nom_x.min(), nom_x.max(), 200)
        y_ideal = (v + (x_ideal - x_M) * theta) * self._defect_scale

        # --- Compute display limits (use node positions only to avoid theta*scale blowup) ---
        y_ideal_at_nodes = (v + (nom_x - x_M) * theta) * self._defect_scale
        all_x = nom_x
        all_y = np.concatenate([defect_y, y_ideal_at_nodes])
        x_span = max(all_x.max() - all_x.min(), 1e-6)
        y_span = max(all_y.max() - all_y.min(), 1e-6)
        margin = max(x_span, y_span) * 0.25
        x_min, x_max = all_x.min() - margin, all_x.max() + margin
        y_min, y_max = all_y.min() - margin, all_y.max() + margin

        # --- Draw X/Y axis arrows ---
        self._draw_xy_axes(ax, x_min, x_max, y_min, y_max)

        # --- Ideal surface (displaced, ABOVE defect) ---
        ax.plot(x_ideal, y_ideal, 'k-', lw=1.5, label='Ideal surface', zorder=2)

        # --- Defect surface (FIXED at bottom) ---
        ax.plot(nom_x, defect_y, color='steelblue', lw=2.0,
                label='Defect surface (fixed)', zorder=3)

        # --- Node labels P1, P2, … on defect surface ---
        for i in range(len(nodes)):
            xi, yi = nom_x[i], defect_y[i]
            ax.plot(xi, yi, '.', color='steelblue', ms=6, zorder=5)
            ax.annotate(f'P{i+1}', (xi, yi),
                        textcoords='offset points', xytext=(4, -10),
                        fontsize=7, color='steelblue')

        # --- Contact nodes in RED (at fixed defect surface positions) ---
        for idx in self._result.contact_node_indices:
            cx, cy = nom_x[idx], defect_y[idx]
            ax.plot(cx, cy, 'ro', ms=9, zorder=7,
                    label='Contact point' if idx == self._result.contact_node_indices[0] else '')

        # --- Reference point M on nominal surface (y=0, the x-axis reference) ---
        m_x = x_M
        m_y = 0.0
        ax.plot(m_x, m_y, 'D', color='purple', ms=8, zorder=8, label='M (ref. point)')
        ax.annotate('M', (m_x, m_y),
                    textcoords='offset points', xytext=(5, -12),
                    fontsize=9, color='purple', fontweight='bold')

        # --- External force arrow ---
        self._draw_force_arrow(ax, x_span, y_span)

        # --- Finalize ---
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_aspect('equal', adjustable='datalim')
        ax.set_title('Contact Points', fontsize=12, fontweight='bold')
        ax.legend(loc='best', fontsize=8)
        ax.set_xlabel('x')
        ax.set_ylabel('y')

    def _draw_xy_axes(self, ax, x_min, x_max, y_min, y_max):
        """Draw CAD-style X and Y axis arrows through origin."""
        x_span = x_max - x_min
        y_span = y_max - y_min
        pad_x = x_span * 0.07
        pad_y = y_span * 0.07
        kw = dict(color='gray', lw=1.0, zorder=1)

        # X axis: line + right-pointing marker at tip
        x0, x1 = x_min + pad_x, x_max - pad_x
        ax.plot([x0, x1], [0, 0], **kw)
        ax.plot(x1, 0, '>', color='gray', ms=5, zorder=1)
        ax.text(x1 + x_span * 0.01, -y_span * 0.03, 'x',
                ha='left', va='top', fontsize=9, color='gray')

        # Y axis: line + up-pointing marker at tip
        y0, y1 = y_min + pad_y, y_max - pad_y
        ax.plot([0, 0], [y0, y1], **kw)
        ax.plot(0, y1, '^', color='gray', ms=5, zorder=1)
        ax.text(x_span * 0.015, y1, 'y',
                ha='left', va='center', fontsize=9, color='gray')

    def _validate_force_direction(self) -> None:
        """Raise ValueError if the force direction would push surfaces apart."""
        Fx, Fy, M_ext = self._external_force
        ctype = self._ctype

        if ctype in ("planar", "ball_on_flat"):
            if Fy > 0:
                raise ValueError(
                    f"For {ctype} contact, Fy={Fy:.4g} > 0 pushes the surface "
                    f"away from the ideal surface (y=0). Use Fy \u2264 0."
                )
            if Fy == 0 and M_ext == 0:
                raise ValueError(
                    f"For {ctype} contact, both Fy and moment M are zero. "
                    f"The force has no component that drives contact."
                )
        elif ctype == "pin_in_hole":
            if np.hypot(Fx, Fy) < 1e-12:
                raise ValueError(
                    "For pin_in_hole contact, (Fx, Fy) must be non-zero. "
                    "A pure moment cannot drive pin-hole contact."
                )

    def _resolve_force_origin(self, force_origin) -> np.ndarray:
        """Return validated force arrow origin as np.ndarray([ox, oy])."""
        ctype = self._ctype

        if force_origin is None:
            if ctype == "planar":
                # Force applied at x_F such that moment about x_M equals M_ext:
                #   M_ext = (x_F - x_M) * Fy  →  x_F = x_M + M_ext / Fy
                x_M = self._ref[0]
                Fx, Fy, M_ext = self._external_force
                v = self._d_opt[0]
                oy = v * self._defect_scale   # on the ideal surface
                if abs(Fy) > 1e-12:
                    x_F = x_M + M_ext / Fy
                else:
                    x_F = x_M               # pure moment: draw at M
                return np.array([x_F, oy])
            elif ctype == "ball_on_flat":
                x_M, y_M = self._ref
                v = self._d_opt[0]
                oy = (y_M + v) * self._defect_scale + self._params.get("R_ball", 0.0)
                return np.array([x_M, oy])
            else:  # pin_in_hole
                return np.array([self._ref[0], self._ref[1]])

        ox, oy = float(force_origin[0]), float(force_origin[1])

        if ctype in ("planar", "ball_on_flat"):
            x_min = self._nodes[:, 0].min()
            x_max = self._nodes[:, 0].max()
            if not (x_min <= ox <= x_max):
                raise ValueError(
                    f"force_origin x={ox:.4g} is outside the surface x-range "
                    f"[{x_min:.4g}, {x_max:.4g}]."
                )
        elif ctype == "pin_in_hole":
            R_hole = self._params["R_hole"]
            if np.hypot(ox, oy) > R_hole:
                raise ValueError(
                    f"force_origin ({ox:.4g}, {oy:.4g}) is outside the hole "
                    f"(R_hole={R_hole:.4g})."
                )

        return np.array([ox, oy])

    def _draw_force_arrow(self, ax, x_span, y_span):
        """Draw the external force arrow at self._force_origin."""
        Fx, Fy, M_ext = self._external_force
        arrow_len = max(x_span, y_span) * 0.18
        ox, oy = self._force_origin[0], self._force_origin[1]

        force_mag = np.hypot(Fx, Fy)
        if force_mag > 1e-12:
            dx = Fx / force_mag * arrow_len
            dy = Fy / force_mag * arrow_len
            ax.annotate('', xy=(ox + dx, oy + dy), xytext=(ox, oy),
                        arrowprops=dict(arrowstyle='->', color='red', lw=2.0), zorder=9)
            ax.text(ox + dx * 1.15, oy + dy * 1.15, 'F',
                    ha='center', va='center', fontsize=10,
                    color='red', fontweight='bold')
        elif abs(M_ext) > 1e-12:
            # Pure moment: draw curved arc arrow
            rad = arrow_len * 0.6
            angle = np.linspace(0, np.pi * 1.2, 60)
            ax.plot(ox + rad * np.cos(angle), oy + rad * np.sin(angle),
                    'r-', lw=2.0, zorder=9)
            tip_idx = -1 if M_ext > 0 else 0
            tip_x = ox + rad * np.cos(angle[tip_idx])
            tip_y = oy + rad * np.sin(angle[tip_idx])
            ax.annotate('', xy=(tip_x, tip_y + 0.01 * arrow_len),
                        xytext=(tip_x, tip_y),
                        arrowprops=dict(arrowstyle='->', color='red', lw=2.0), zorder=9)
            ax.text(ox + rad * 1.3, oy, 'M',
                    ha='center', va='center', fontsize=10,
                    color='red', fontweight='bold')

    # ------------------------------------------------------------------
    # Panel 2: Deviation Space
    # ------------------------------------------------------------------

    def _plot_deviation_space(
        self, ax: plt.Axes, A_ub: np.ndarray, b_ub: np.ndarray, force_row_index: int
    ) -> None:
        ctype = self._ctype
        d_opt = self._d_opt
        N = force_row_index  # number of node rows

        # --- Axis assignment ---
        if ctype in ("planar", "ball_on_flat"):
            # d_opt = [v, θ] → plot as (θ on x, v on y)
            d_plot = np.array([d_opt[1], d_opt[0]])
            A_plot = A_ub[:, [1, 0]]
            x_label = r'$\theta$ (rotation)'
            y_label = r'$v$ (translation)'
        else:  # pin_in_hole: d_opt = [u, v]
            d_plot = d_opt.copy()
            A_plot = A_ub.copy()
            x_label = r'$u$ (x-translation)'
            y_label = r'$v$ (y-translation)'

        # --- Plot bounds ---
        d0_min, d0_max, d1_min, d1_max = self._compute_dof_bounds(
            d_plot, A_plot, b_ub, force_row_index
        )

        # --- Shade feasible contact region ---
        self._shade_feasible(ax, A_plot, b_ub, force_row_index,
                             d0_min, d0_max, d1_min, d1_max)

        # --- Draw contact constraint lines Hi ---
        for i in range(N):
            a = A_plot[i]
            b = b_ub[i]
            seg = self._constraint_segment(a, b, d0_min, d0_max, d1_min, d1_max)
            if seg is None:
                continue
            d0s, d1s = seg
            ax.plot(d0s, d1s, color='steelblue', lw=1.3, alpha=0.8, zorder=3)
            # Label at the end farthest from d_plot
            ends = np.array([[d0s[0], d1s[0]], [d0s[-1], d1s[-1]]])
            dists = np.linalg.norm(ends - d_plot, axis=1)
            lx, ly = ends[np.argmax(dists)]
            ax.text(lx, ly, f'H{i+1}', fontsize=8, color='steelblue',
                    ha='center', va='bottom', zorder=4)

        # --- Force half-space Hf through d_opt ---
        a_f = A_plot[force_row_index]
        b_f_display = float(a_f @ d_plot)
        seg_f = self._constraint_segment(a_f, b_f_display, d0_min, d0_max, d1_min, d1_max)
        if seg_f is not None:
            d0s, d1s = seg_f
            ax.plot(d0s, d1s, color='red', lw=2.0, zorder=5, label='Hf (force)')
            ends = np.array([[d0s[0], d1s[0]], [d0s[-1], d1s[-1]]])
            dists = np.linalg.norm(ends - d_plot, axis=1)
            lx, ly = ends[np.argmax(dists)]
            ax.text(lx, ly, 'Hf', fontsize=9, color='red',
                    fontweight='bold', ha='center', va='bottom', zorder=6)

        # --- d_opt as red dot ---
        ax.plot(d_plot[0], d_plot[1], 'ro', ms=10, zorder=10, label=r'$d^*$')
        ax.annotate(r'$d^*$', d_plot,
                    textcoords='offset points', xytext=(7, 5),
                    fontsize=10, color='red', zorder=11)

        # --- Axis arrows ---
        ax.set_xlim(d0_min, d0_max)
        ax.set_ylim(d1_min, d1_max)
        self._draw_dof_axes(ax, x_label, y_label, d0_min, d0_max, d1_min, d1_max)

        # --- Finalize ---
        ax.set_title('Deviation Space', fontsize=12, fontweight='bold')
        ax.legend(loc='upper right', fontsize=8)

    def _compute_dof_bounds(
        self,
        d_plot: np.ndarray,
        A_plot: np.ndarray,
        b_ub: np.ndarray,
        force_row_index: int,
    ) -> tuple:
        """Compute sensible axis limits for the deviation space panel."""
        d_norm = np.linalg.norm(d_plot)
        # Use b_contact values to estimate scale if d_opt is tiny
        b_contact = np.delete(b_ub, force_row_index)
        scale = d_norm if d_norm > 1e-10 else (np.max(np.abs(b_contact)) if len(b_contact) else 1.0)
        pad = scale * 2.5
        pad = max(pad, 1e-8)

        d0_c, d1_c = d_plot
        d0_min = d0_c - pad
        d0_max = d0_c + pad
        d1_min = d1_c - pad
        d1_max = d1_c + pad

        # Ensure origin is in view
        d0_min = min(d0_min, -pad * 0.3)
        d0_max = max(d0_max,  pad * 0.3)
        d1_min = min(d1_min, -pad * 0.3)
        d1_max = max(d1_max,  pad * 0.3)

        return d0_min, d0_max, d1_min, d1_max

    def _constraint_segment(
        self,
        a: np.ndarray,
        b: float,
        d0_min: float, d0_max: float,
        d1_min: float, d1_max: float,
        n_pts: int = 300,
    ):
        """
        Compute the line segment of constraint a @ d = b clipped to the plot box.
        Returns (d0_vals, d1_vals) or None if not visible.
        """
        a0, a1 = a[0], a[1]
        if abs(a1) >= abs(a0):
            if abs(a1) < 1e-14:
                return None
            d0_vals = np.linspace(d0_min, d0_max, n_pts)
            d1_vals = (b - a0 * d0_vals) / a1
        else:
            if abs(a0) < 1e-14:
                return None
            d1_vals = np.linspace(d1_min, d1_max, n_pts)
            d0_vals = (b - a1 * d1_vals) / a0

        in_box = (
            (d0_vals >= d0_min) & (d0_vals <= d0_max) &
            (d1_vals >= d1_min) & (d1_vals <= d1_max)
        )
        if in_box.sum() < 2:
            return None
        return d0_vals[in_box], d1_vals[in_box]

    def _shade_feasible(
        self,
        ax: plt.Axes,
        A_plot: np.ndarray,
        b_ub: np.ndarray,
        force_row_index: int,
        d0_min: float, d0_max: float,
        d1_min: float, d1_max: float,
        grid_n: int = 120,
    ) -> None:
        """Lightly shade the feasible contact region (excluding force row)."""
        A_contact = np.delete(A_plot, force_row_index, axis=0)
        b_contact = np.delete(b_ub, force_row_index)
        if len(A_contact) == 0:
            return

        d0g, d1g = np.meshgrid(
            np.linspace(d0_min, d0_max, grid_n),
            np.linspace(d1_min, d1_max, grid_n),
        )
        D = np.stack([d0g.ravel(), d1g.ravel()], axis=1)
        feasible = np.all(A_contact @ D.T <= b_contact[:, None] + 1e-12, axis=0)
        feasible_2d = feasible.reshape(grid_n, grid_n)

        if feasible_2d.any():
            ax.contourf(d0g, d1g, feasible_2d.astype(float),
                        levels=[0.5, 1.5], colors=['lightblue'],
                        alpha=0.25, zorder=0)

    def _draw_dof_axes(
        self, ax: plt.Axes,
        x_label: str, y_label: str,
        d0_min: float, d0_max: float,
        d1_min: float, d1_max: float,
    ) -> None:
        """Draw clean DOF-space axis arrows through origin."""
        span0 = d0_max - d0_min
        span1 = d1_max - d1_min

        # Clamp origin to within limits
        ox = np.clip(0.0, d0_min, d0_max)
        oy = np.clip(0.0, d1_min, d1_max)

        # Horizontal axis
        ax.annotate('', xy=(d0_max - span0 * 0.02, oy),
                    xytext=(d0_min + span0 * 0.01, oy),
                    arrowprops=dict(arrowstyle='->', color='black', lw=1.2),
                    zorder=2)
        ax.text(d0_max - span0 * 0.02, oy - span1 * 0.05,
                x_label, ha='right', va='top', fontsize=9)

        # Vertical axis
        ax.annotate('', xy=(ox, d1_max - span1 * 0.02),
                    xytext=(ox, d1_min + span1 * 0.01),
                    arrowprops=dict(arrowstyle='->', color='black', lw=1.2),
                    zorder=2)
        ax.text(ox + span0 * 0.02, d1_max - span1 * 0.02,
                y_label, ha='left', va='top', fontsize=9)

        # Hide default spines and ticks for a cleaner look
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
