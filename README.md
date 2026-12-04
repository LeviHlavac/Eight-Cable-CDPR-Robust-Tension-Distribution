# Eight Cable CDPR Robust Tension Distribution

MATLAB simulation comparing a **nominal LP** and a **robust (min–max) LP** for choosing cable tensions on an eight-cable suspended cable-driven parallel robot (CDPR). Written for a master's capstone in Robotics at the University of Minnesota (ARDC lab, Professor Ryan Caverly).

## What it does

Both LPs choose tensions between `T_min` and `T_max` that balance the payload wrench, with bias terms that keep the tensions near a reference level. The nominal LP enforces equilibrium exactly on the model. The robust LP minimizes the worst-case residual wrench over an interval box around the structure matrix.

Two studies are run on random poses and wrenches. In both, the tensions are scored on the true robot:

- **Study 1 – geometric tolerances.** The hinges, attachment points and CG lie somewhere within tolerance balls. The balls are scaled by `s = 1, 2, 3, 4, 6`, and each pose is scored by the worst residual over 100 random true geometries.

- **Study 2 – unmodeled pulleys.** The LPs assume that the cables leave from the hinge points, while the true robot has swivelling pulleys. The robust LP uses the measured range of the pulley exit points. It is compared with two controls (a ball set centered on the hinge, and a nominal LP on the box center) and with a reference LP that has the full pulley model.

## Requirements

- MATLAB R2020b or newer 
- Optimization Toolbox

## Running

Put `robust_tension_distribution.m` in a folder and run it. The full run solves several thousand LPs, so it takes a while.

## Output

- **Command window:** summary tables for both studies and the other numbers quoted in the paper.
- **`robust_lp_results.mat`:** the raw results (`s1`, `s2`, `ranges`).
- **`figures/`:** 300 dpi PNGs

## Settings

All parameters sit at the top of the script:

- **Geometry:** `robot.hinges`, `robot.attach`, pulley offset `robot.d` and radius `robot.rp`.
- **Payload and limits:** `mass`, `T_min`, `T_max`.
- **Tolerances:** `hinge_bound`, `attach_bound`, `cg_bound` and the list of `scales`.
- **LP weights:** `lp.c_T`, `lp.c_s`, `lp.c_u`, `lp.T_ref`, `lp.w_z`; residual weights `c_list`, `c_main`, `c_alt`.
- **Monte Carlo:** `mc.n_poses`, `mc.n_geom`, the pose bounds and the wrench range.

The random seeds (`rng(1)` and `rng(2)`) make the results repeatable.

