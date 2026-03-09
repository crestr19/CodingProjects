"""
Example: planar contact between a defect surface and an ideal flat surface.

Three scenarios:
  1. Arch-shaped defect (ends lower than middle) -> two-point contact at ends
  2. Wavy surface -> contact at multiple local minima
  3. Single low point -> one-point contact with rotation
"""

import sys
import os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from Contact2D import ContactAnalysis # type: ignore
from Contact2D.contact_surface import DefectSurface # type: ignore
from Contact2D.visualizer import Visualizer # type: ignore


def scenario_arch():
    print("=" * 60)
    print("Scenario 1: Arch-shaped defect surface")
    print("  Nodes: bump in the middle, ends touching y=0")
    print("  Force: pure downward (Fx=0, Fy=-1, M=0)")
    print("=" * 60)

    x = np.linspace(0, 4, 9)
    dev = 0.01 * np.sin(np.pi * x / 4)
    nodes = np.column_stack([x, dev])
    external_force = (0, -1, 0)

    analysis = ContactAnalysis(nodes=nodes, contact_type="planar", external_force=external_force)
    result, A_ub, b_ub, fri = analysis.run_with_details()

    print(result)
    print(f"\nDisplacement d* = (v={result.d_opt[0]:.6f}, theta={result.d_opt[1]:.6f})")
    print(f"Contact at x = {nodes[result.contact_node_indices, 0].tolist()}")

    surface = DefectSurface(nodes, "planar")
    viz = Visualizer(surface, result, {}, reference_point=analysis.reference_point, defect_scale=100)
    viz.plot(A_ub, b_ub, fri, external_force)


def scenario_wavy():
    print("\n" + "=" * 60)
    print("Scenario 2: Wavy surface centered at x=0 (symmetric)")
    print("  Force: downward + CCW moment -> contact at left nodes")
    print("=" * 60)

    x = np.linspace(-3, 3, 13)
    dev = 0.008 * (1 - np.cos(2 * np.pi * x / 6))
    nodes = np.column_stack([x, dev])
    external_force = (0, -1, 0.5)

    analysis = ContactAnalysis(nodes=nodes, contact_type="planar", external_force=external_force)
    result, A_ub, b_ub, fri = analysis.run_with_details()

    print(result)
    print(f"\nContact at x = {nodes[result.contact_node_indices, 0].tolist()}")

    surface = DefectSurface(nodes, "planar")
    viz = Visualizer(surface, result, {}, reference_point=analysis.reference_point, defect_scale=100)
    viz.plot(A_ub, b_ub, fri, external_force)


def scenario_from_deviation():
    print("\n" + "=" * 60)
    print("Scenario 3: Surface built from deviation profile")
    print("  Random-like deviation profile")
    print("  Force: downward + moment")
    print("=" * 60)

    x = np.array([-4, -2, 2, 4])
    dev = np.array([0.2, 0.0, 0.1, 0.0])
    surface = DefectSurface.from_deviation_profile(x, dev, "planar")
    print(f"Surface: {surface}")
    external_force = (0, -1, 0.1)

    analysis = ContactAnalysis(nodes=surface.nodes, contact_type="planar", external_force=external_force)
    result, A_ub, b_ub, fri = analysis.run_with_details()

    print(result)
    print(f"\nDisplacement d* = (v={result.d_opt[0]:.6f}, theta={result.d_opt[1]:.6f})")
    print(f"Contact at x = {surface.nodes[result.contact_node_indices, 0].tolist()}")

    viz = Visualizer(surface, result, {}, reference_point=analysis.reference_point, defect_scale=5)
    viz.plot(A_ub, b_ub, fri, external_force)


if __name__ == "__main__":
    scenario_arch()
    scenario_wavy()
    scenario_from_deviation()
    print("\nAll planar examples completed.")
