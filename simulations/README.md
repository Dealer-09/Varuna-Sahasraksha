# Varuna Sahasraksha — Naval, Hydrodynamic & Structural Simulation Scripts

This directory archives the exact numerical scripts used to generate the plots and FreeCAD `.FCStd` post-processing models in [docs/figures](../docs/figures) and [cad/simulations](../cad/simulations).

## Solver Fidelity Statement
- **Hydrostatics & Stability (`step2b_naval_cfd_6dof.py`):** Closed-mesh 3D B-Rep waterline slicing (Archimedes displacement, `GM_T`, `GM_L`, `GZ` righting arm, static trim, duct submergence) + `solve_ivp` 6-DOF Hooghly tidal-drift dynamics.
- **Hydrodynamic Wake / CFD Visualization (`step3b_cfd_vtk_for_freecad.py`, `step5_vtu_upright.py`):** Calibrated **slender-body potential-flow + viscous wake + `2× T200` actuator-disk** solver at `1.4 m/s`, exported as `.vtu` for interactive FreeCAD `FemPostPipeline` display (`CFD_USV_Hydrodynamics_Wake.FCStd`). *This is a calibrated analytical/panel-wake model, **not** an OpenFOAM/RANS Navier-Stokes CFD solve.*
- **Structural FEA (`step3_finish_fea.py`, `step3d_summarize_fea.py`):** Quadratic `C3D10` tetrahedral volume meshes via FreeCAD's C++ Netgen mesher solved in **CalculiX `ccx.exe 2.23`**. Note: `FEA_USV_Sonar_Blade_Snag.FCStd` validates **isotropic `Al-6061-T6`** (`FOS = 36.1×`), **not** an orthotropic woven carbon-fiber laminate.

## Scripts
| Script | Purpose |
| :--- | :--- |
| `step1_mass_and_hollow_shells.py` | Rebuilds hollow-shell STEP geometries (`3.2 mm` HDPE hulls, `5.5 mm` acrylic `4-in` housing, `2.2 mm` Al rails) and mass breakdown. |
| `step2b_naval_cfd_6dof.py` | Runs Archimedes hydrostatics, intact stability, ITTC-57 drag/propulsion curves, and 60 s 6-DOF tidal-drift ODE integration. |
| `step3_finish_fea.py` | Meshes & solves the CalculiX `C3D10` structural FEA cases into `cad/simulations/FEA_*.FCStd`. |
| `step3d_summarize_fea.py` | Extracts peak von Mises stress, deflection, node count, and safety factor from each saved `.FCStd`. |
| `step3b_cfd_vtk_for_freecad.py` | Computes `1.4 m/s` flow-field slices & `docs/figures/cfd_flow_wake_field.png`. |
| `step5_vtu_upright.py` | Exports upright `.vtu` wake/pressure fields embedded inside `cad/simulations/CFD_USV_Hydrodynamics_Wake.FCStd`. |

## Running Locally
Set `VARUNA_SIM_WORK_DIR` to a working directory holding exported intermediate CAD meshes/STEPs (`usv_outer_mesh.npz`, `usv_mass_props.json`, `sim_steps/*.step`), then run Python scripts via `uv run python` (or FreeCAD scripts via `FreeCADCmd.exe`).
