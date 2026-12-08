# Project 02 – 2D Steady-State Heat Conduction

## Overview

This project presents the numerical solution of a two-dimensional steady-state heat conduction problem using the **Finite Volume Method (FVM)**.

The numerical formulation employs a line-by-line solution strategy based on the **Tri-Diagonal Matrix Algorithm (TDMA)**, also known as the Thomas algorithm, with alternating horizontal and vertical sweeps.

The objective is to calculate the temperature distribution across a rectangular plate subjected to different thermal boundary conditions.

## Physical Problem

A rectangular plate is considered with the following geometrical and physical properties:

| Parameter | Value |
|---|---:|
| Plate width (Lx) | 1.0 m |
| Plate height (Ly) | 0.5 m |
| Plate thickness (ez) | 0.02 m |
| Thermal conductivity (k) | 1200 W/(m·K) |
| West boundary heat flux | 500,000 W/m² |
| North boundary temperature | 100 °C |
| Computational grid | 10 × 5 control volumes |

### Boundary Conditions

- **North:** Prescribed temperature (Dirichlet boundary condition), T = 100 °C.
- **West:** Prescribed heat flux (Neumann boundary condition), q" = 500,000 W/m².
- **South:** Thermally insulated boundary (zero heat flux).
- **East:** Thermally insulated boundary (zero heat flux).

## Numerical Methodology

The governing energy equation for steady-state heat conduction without internal heat generation is:

∇ · (k ∇T) = 0

The discretized equations are obtained using the Finite Volume Method, ensuring energy conservation within each control volume.

The numerical solution follows these steps:

1. Spatial discretization of the computational domain.
2. Calculation of the diffusion coefficients for each control volume.
3. Implementation of the thermal boundary conditions.
4. Assembly of the discretized energy equations.
5. Solution using the TDMA algorithm through alternating horizontal and vertical sweeps.
6. Iterative updates until the convergence criterion is satisfied.

The convergence criterion is based on the maximum absolute temperature variation between successive iterations:

max(|Tⁿ⁺¹ − Tⁿ|) < 10⁻⁸

## Implementation

The numerical solver was developed in Python.

### Libraries

- **NumPy:** Numerical operations and matrix manipulation.
- **Matplotlib:** Temperature field visualization and graphical post-processing.

### Execution

Install the required dependencies:

```bash
pip install numpy matplotlib
```

Run the numerical solver:

```bash
python solucao_atividade2.py
```

## Results and Visualization

The program generates two graphical outputs:

1. **2D Temperature Distribution:** Contour plot representing the temperature field throughout the plate.
2. **Horizontal Temperature Profiles:** Temperature distributions along the horizontal direction for different vertical positions.

The generated figures are automatically saved in the execution directory.

### Figure 1 — 2D Temperature Distribution

Contour plot representing the temperature field throughout the plate.

![2D Temperature Distribution](results/campo_temperatura_2d.png)

### Figure 2 — Horizontal Temperature Profiles

Temperature distributions along the horizontal direction for different vertical positions.

![Horizontal Temperature Profiles](results/perfis_temperatura_linhas_x.png)



### Output Files

- `campo_temperatura_2d.png`
- `perfis_temperatura_linhas_x.png`

## Technologies

- Python
- NumPy
- Matplotlib
- Finite Volume Method (FVM)
- Tri-Diagonal Matrix Algorithm (TDMA)

## Author

**Mozart Fayan Michel**

Sanitary and Environmental Engineer | MSc.


