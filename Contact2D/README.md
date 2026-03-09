# Contact2D

2D contact analysis library using Linear Programming (LP). Finds the minimum-work rigid-body displacement that brings an ideal reference surface into contact with a measured defect surface, and visualises the result in two panels: **Contact Points** (CAD geometry) and **Deviation Space** (LP half-space diagram).

## Supported contact types

| Type | Description |
|------|-------------|
| `planar` | Flat ideal surface resting on a planar workpiece with surface deviations |
| `ball_on_flat` | Spherical gauge on a flat surface with deviations |
| `pin_in_hole` | Circular pin (2D polygon) inside a circular hole |

## Project structure

```
Contact2D/
├── contact_analysis.py     # Main API: ContactAnalysis
├── contact_extractor.py    # LP result parsing: ContactResult
├── contact_surface.py      # Surface representation: DefectSurface
├── half_space_generator.py # Builds LP half-space constraints
├── lp_solver.py            # Wraps scipy LP solver
├── utils.py                # Geometry helpers (rigid displacements, etc.)
├── visualizer.py           # Two-panel matplotlib visualizer
├── examples/
│   ├── run_planar_example.py        # Planar contact scenarios
│   └── run_pin_in_hole_example.py   # Pin-in-hole scenarios
└── tests/
    ├── test_planar.py
    ├── test_pin_in_hole.py
    ├── test_ball_on_flat.py
    └── test_edge_cases.py
```

## Installation

No installation required. Clone the repository and run directly:

```bash
git clone https://github.com/crestr19/CodingProjects.git
cd CodingProjects
```

**Dependencies** (install via pip):

```bash
pip install numpy scipy matplotlib
```

## Quick start

```python
import numpy as np
from Contact2D import ContactAnalysis
from Contact2D.contact_surface import DefectSurface
from Contact2D.visualizer import Visualizer

# Define surface nodes and run analysis
x = np.linspace(0, 4, 9)
dev = 0.01 * np.sin(np.pi * x / 4)          # arch-shaped defect
nodes = np.column_stack([x, dev])

analysis = ContactAnalysis(
    nodes=nodes,
    contact_type="planar",
    external_force=(0, -1, 0),               # downward force, no moment
)
result, A_ub, b_ub, fri = analysis.run_with_details()
print(result)

# Visualize
surface = DefectSurface(nodes, "planar")
viz = Visualizer(surface, result, {}, reference_point=analysis.reference_point,
                 defect_scale=100)
viz.plot(A_ub, b_ub, fri, external_force=(0, -1, 0))
```

## Running the examples

```bash
# From the repo root
python -m Contact2D.examples.run_planar_example
python -m Contact2D.examples.run_pin_in_hole_example
```

## Running the tests

```bash
pytest Contact2D/tests/
```

## Key concepts

- **Defect surface** — the measured workpiece surface, held fixed in the display frame.
  Deviations `y_i > 0` represent material removal (gaps); displayed as valleys below the nominal line.
- **Ideal surface** — the reference gauge (flat plate, sphere, or pin) that is displaced by LP result `d_opt = [v, θ]` (planar) or `[u, v]` (pin).
- **M** — calculation reference point, located on the nominal surface (planar: at `y = 0`; pin: at the nominal centre).
- **External force** — encoded as `(Fx, Fy, M_ext)` where `M_ext` is the moment of the applied force about M. The force arrow is drawn at the correct offset from M: `x_F = x_M + M_ext / Fy`.
- **defect_scale** — amplification factor applied to surface deviations for display (does not affect the LP solution).
