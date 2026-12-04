"""
Shared TorchScript-accelerated PyTorch utilities for the Sun-Earth Circular Restricted
Three-Body Problem (CR3BP) and space-weather trajectory evaluation.
"""

import torch

# Double precision is strongly recommended for orbital mechanics integrations
DTYPE = torch.float64

# Sun-Earth system mass parameter: mu = M_Earth / (M_Sun + M_Earth)
MU_SUN_EARTH = 3.003480593e-6


@torch.jit.script
def cr3bp_accelerations(state: torch.Tensor, mu: float = MU_SUN_EARTH) -> torch.Tensor:
    """
    Computes state derivatives [vx, vy, vz, ax, ay, az] in the dimensionless
    synodic (rotating) Sun-Earth reference frame.
    Compiled with TorchScript for low-overhead execution on CPU/GPU.
    """
    x = state[..., 0]
    y = state[..., 1]
    z = state[..., 2]
    vx = state[..., 3]
    vy = state[..., 4]
    vz = state[..., 5]

    r1 = torch.sqrt((x + mu) ** 2 + y ** 2 + z ** 2)
    r2 = torch.sqrt((x - 1.0 + mu) ** 2 + y ** 2 + z ** 2)

    ax = 2.0 * vy + x - (1.0 - mu) * (x + mu) / (r1 ** 3) - mu * (x - 1.0 + mu) / (r2 ** 3)
    ay = -2.0 * vx + y - (1.0 - mu) * y / (r1 ** 3) - mu * y / (r2 ** 3)
    az = -(1.0 - mu) * z / (r1 ** 3) - mu * z / (r2 ** 3)

    return torch.stack([vx, vy, vz, ax, ay, az], dim=-1)


@torch.jit.script
def rk4_step_cr3bp(state: torch.Tensor, dt: float, mu: float = MU_SUN_EARTH) -> torch.Tensor:
    """
    TorchScript-compiled fourth-order Runge-Kutta (RK4) step for autonomous CR3BP dynamics.
    """
    k1 = cr3bp_accelerations(state, mu)
    k2 = cr3bp_accelerations(state + 0.5 * dt * k1, mu)
    k3 = cr3bp_accelerations(state + 0.5 * dt * k2, mu)
    k4 = cr3bp_accelerations(state + dt * k3, mu)
    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


@torch.jit.script
def integrate_cr3bp(
    initial_state: torch.Tensor,
    t0: float,
    tf: float,
    n_steps: int,
    mu: float = MU_SUN_EARTH,
):
    """
    Fully compiled TorchScript RK4 trajectory integrator for the CR3BP.
    Eliminates Python loop dispatch overhead while remaining 100% differentiable.
    """
    dt = (tf - t0) / float(n_steps)
    times = torch.linspace(t0, tf, n_steps + 1, dtype=initial_state.dtype, device=initial_state.device)

    states = [initial_state]
    current = initial_state
    for _ in range(n_steps):
        current = rk4_step_cr3bp(current, dt, mu)
        states.append(current)

    return times, torch.stack(states, dim=0)


def rk4_step(func, state: torch.Tensor, dt: float, *args) -> torch.Tensor:
    """
    Generic fourth-order Runge-Kutta (RK4) step for custom ODE functions (e.g., two-body).
    """
    k1 = func(state, *args)
    k2 = func(state + 0.5 * dt * k1, *args)
    k3 = func(state + 0.5 * dt * k2, *args)
    k4 = func(state + dt * k3, *args)
    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def integrate_trajectory(func, initial_state: torch.Tensor, t_span: tuple, n_steps: int, *args):
    """
    Integrates an arbitrary ODE system over t_span using fixed-step RK4 in PyTorch.
    Automatically dispatches to the compiled TorchScript solver when using cr3bp_accelerations.
    """
    t0, tf = float(t_span[0]), float(t_span[1])
    if func is cr3bp_accelerations:
        mu = float(args[0]) if len(args) > 0 else MU_SUN_EARTH
        return integrate_cr3bp(initial_state, t0, tf, int(n_steps), mu)

    dt = (tf - t0) / n_steps
    times = torch.linspace(t0, tf, n_steps + 1, dtype=initial_state.dtype, device=initial_state.device)

    states = [initial_state]
    current = initial_state
    for _ in range(n_steps):
        current = rk4_step(func, current, dt, *args)
        states.append(current)

    return times, torch.stack(states, dim=0)


@torch.jit.script
def jacobi_constant(state: torch.Tensor, mu: float = MU_SUN_EARTH) -> torch.Tensor:
    """
    Calculates the Jacobi constant C_J in the rotating CR3BP frame.
    """
    x = state[..., 0]
    y = state[..., 1]
    z = state[..., 2]
    vx = state[..., 3]
    vy = state[..., 4]
    vz = state[..., 5]

    r1 = torch.sqrt((x + mu) ** 2 + y ** 2 + z ** 2)
    r2 = torch.sqrt((x - 1.0 + mu) ** 2 + y ** 2 + z ** 2)

    omega = 0.5 * (x ** 2 + y ** 2) + (1.0 - mu) / r1 + mu / r2
    v_sq = vx ** 2 + vy ** 2 + vz ** 2
    return 2.0 * omega - v_sq


def rotating_to_inertial(times: torch.Tensor, state_rot: torch.Tensor) -> torch.Tensor:
    """
    Transforms dimensionless rotating-frame positions [x, y, z] into the
    barycentric inertial frame [X, Y, Z] assuming unit angular velocity (n = 1).
    """
    x = state_rot[..., 0]
    y = state_rot[..., 1]
    z = state_rot[..., 2]

    while times.ndim < x.ndim:
        times = times.unsqueeze(-1)

    cos_t = torch.cos(times)
    sin_t = torch.sin(times)

    X = x * cos_t - y * sin_t
    Y = x * sin_t + y * cos_t
    Z = z
    return torch.stack([X, Y, Z], dim=-1)
