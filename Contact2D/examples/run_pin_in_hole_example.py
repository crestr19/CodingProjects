"""
Example: pin-in-hole contact (circle-in-circle) in 2D.

Scenarios:
  1. Ideal circular pin with clearance fit -> single contact at bottom
  2. Pin with radius defects (polygon with unequal radii) -> offset contact
  3. Force in different directions
"""

import sys
import os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from Contact2D import ContactAnalysis
from Contact2D.contact_surface import DefectSurface
from Contact2D.visualizer import Visualizer


def make_polygon(r: float, n: int, radial_defects: np.ndarray = None) -> np.ndarray:
    """
    Regular n-gon of radius r with optional per-node radial defects.

    Parameters
    ----------
    radial_defects : np.ndarray, shape (n,) or None
        Additional radius per node (positive = protrudes outward).
    """
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    radii = r * np.ones(n)
    if radial_defects is not None:
        radii += radial_defects
    return np.stack([radii * np.cos(angles), radii * np.sin(angles)], axis=1)


def scenario_ideal_pin():
    print("=" * 60)
    print("Scenario 1: Ideal circular pin, clearance fit")
    print("  Pin: regular 8-gon, r=9.5 | Hole: R=10.0")
    print("  Force: downward")
    print("=" * 60)

    R_hole = 10.0
    r_pin = 9.5
    N = 8
    nodes = make_polygon(r_pin, N)
    external_force = (0, -1, 0)
    contact_params = {"R_hole": R_hole}

    analysis = ContactAnalysis(
        nodes=nodes,
        contact_type="pin_in_hole",
        external_force=external_force,
        contact_params=contact_params,
    )
    result, A_ub, b_ub, fri = analysis.run_with_details()

    print(result)
    print(f"\nExpected displacement: u*~0, v*~{-(R_hole - r_pin):.4f}")
    print(f"Actual displacement:   u*={result.d_opt[0]:.6f}, v*={result.d_opt[1]:.6f}")

    surface = DefectSurface(nodes, "pin_in_hole")
    viz = Visualizer(surface, result, contact_params, reference_point=analysis.reference_point)
    viz.plot(A_ub, b_ub, fri, external_force)


def scenario_defect_pin():
    print("\n" + "=" * 60)
    print("Scenario 2: Pin with radial form defects")
    print("  Pin: 12-gon, r_nominal=9, with random ±0.3 defects")
    print("  Hole: R=10.0 | Force: at 45 degrees")
    print("=" * 60)

    np.random.seed(7)
    R_hole = 10.0
    r_pin = 9.0
    N = 12
    defects = np.random.uniform(-0.3, 0.3, N)
    nodes = make_polygon(r_pin, N, radial_defects=defects)

    force_angle = np.radians(225)  # 225 deg = down-left
    Fx = np.cos(force_angle)
    Fy = np.sin(force_angle)
    external_force = (Fx, Fy, 0)
    contact_params = {"R_hole": R_hole}

    analysis = ContactAnalysis(
        nodes=nodes,
        contact_type="pin_in_hole",
        external_force=external_force,
        contact_params=contact_params,
    )
    result, A_ub, b_ub, fri = analysis.run_with_details()

    print(result)
    radii = np.linalg.norm(nodes, axis=1)
    print(f"\nNode radii: {np.round(radii, 3).tolist()}")
    print(f"Contact node radii: {np.round(radii[result.contact_node_indices], 3).tolist()}")

    # Amplify radial defects for display only (analysis uses original nodes)
    defect_scale = 5
    angles_nodes = np.arctan2(nodes[:, 1], nodes[:, 0])
    radii_display = r_pin + (radii - r_pin) * defect_scale
    display_nodes = np.column_stack([radii_display * np.cos(angles_nodes),
                                     radii_display * np.sin(angles_nodes)])

    display_R_hole = r_pin + (R_hole - r_pin) * defect_scale  # scale clearance too
    display_contact_params = {"R_hole": display_R_hole}

    surface = DefectSurface(display_nodes, "pin_in_hole")
    viz = Visualizer(surface, result, display_contact_params, reference_point=analysis.reference_point)
    viz.plot(A_ub, b_ub, fri, external_force)


def scenario_force_directions():
    print("\n" + "=" * 60)
    print("Scenario 3: Same pin, forces in 4 cardinal directions")
    print("=" * 60)

    R_hole = 10.0
    r_pin = 9.0
    nodes = make_polygon(r_pin, 12)
    contact_params = {"R_hole": R_hole}

    directions = [
        ("Down",  (0, -1, 0)),
        ("Up",    (0,  1, 0)),
        ("Left",  (-1, 0, 0)),
        ("Right", (1,  0, 0)),
    ]

    for name, force in directions:
        analysis = ContactAnalysis(
            nodes=nodes,
            contact_type="pin_in_hole",
            external_force=force,
            contact_params=contact_params,
        )
        result, A_ub, b_ub, fri = analysis.run_with_details()
        contact_positions = nodes[result.contact_node_indices]
        print(f"  {name:6s}: contact nodes {result.contact_node_indices} "
              f"at {np.round(contact_positions, 3).tolist()}")

        surface = DefectSurface(nodes, "pin_in_hole")
        viz = Visualizer(surface, result, contact_params, reference_point=analysis.reference_point)
        viz.plot(A_ub, b_ub, fri, force, show=False)

    import matplotlib.pyplot as plt
    plt.show()


if __name__ == "__main__":
    scenario_ideal_pin()
    scenario_defect_pin()
    scenario_force_directions()
    print("\nAll pin-in-hole examples completed.")
