# 5001_Individual_Project
Machine Learning for discovering novel spacecraft orbits for space weather monitoring
--------------------------------------

This repository contains a PyTorch-based differentiable astrodynamics framework for modelling spacecraft motion in the Sun–Earth Circular Restricted Three-Body Problem (CR3BP) and discovering continuous low-thrust sub-L1 trajectories that extend solar-wind warning lead times.

Repository Structure:

cr3bp_utils.py — Core double-precision (torch.float64) physics engine featuring TorchScript-compiled two-body and CR3BP dynamics, fourth-order Runge–Kutta (RK4) integrators, Jacobi constant diagnostics, autograd Newton–Raphson Lagrange point solvers, and coordinate transformations.

01_Two_Body_Fundamentals.ipynb — Validates Keplerian circular and elliptical orbits alongside specific orbital energy and angular momentum conservation.

02_CR3BP_Lagrange_Points.ipynb — Computes Sun–Earth equilibrium points (L1–L5) via automatic differentiation, plots zero-velocity Hill regions, and demonstrates collinear saddle-point instability near L1.

03_Long_Term_CR3BP_Validation.ipynb — Runs 2-year simulations around L1, L2, L4, L5 in rotating and inertial frames, verifying long-horizon numerical stability (~10^-13 Jacobi drift).

04_Space_Weather_Metrics_Survey.ipynb — Evaluates solar-wind propagation lead times and performs a batched 25*25 parameter sweep across unperturbed sub-L1 ballistic initial conditions.

05_DiffOpt_Trajectory_Discovery.ipynb — Uses reverse-mode automatic differentiation (Adam) and smooth sigmoid sector gates to optimise continuous low-thrust control schedules, sustaining displaced sub-L1 orbits that approximately double warning lead times over standard L1.
