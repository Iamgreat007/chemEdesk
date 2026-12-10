"""Differentiable 1D Counter-Current Two-Phase Mass Transfer Contactor powered by NVIDIA Warp.

Supports both Gas-Liquid Absorption and Liquid-Liquid Extraction with:
- Coupled axial transport C1(z), C2(z)
- Axial dispersion D_ax1, D_ax2 with conservative Danckwerts boundary conditions
- Linear and nonlinear equilibrium isotherms
- Kremser / Colburn NTU analytics, minimum solvent pinch detection, McCabe-Thiele curves
- wp.Tape() differentiable Goal-Seek optimization for height_m or solvent_flow
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from src.warp_hx import softplus64
from src.warp_runtime import DEVICE, wp


# ---------------------------------------------------------------------------
# Warp @wp.func equilibrium isotherms (strictly wp.float64)
# ---------------------------------------------------------------------------


@wp.func
def isotherm_c1_star(
    c2: wp.float64,
    m_eq: wp.float64,
    alpha_nl: wp.float64,
    beta_lang: wp.float64,
    isotherm_type: int,
) -> wp.float64:
    """Equilibrium Phase-1 concentration C1* in equilibrium with Phase-2 C2.

    isotherm_type:
      0 -> Linear: C1* = m * C2
      1 -> Convex Quadratic (pinching at high load): C1* = m * C2 + alpha_nl * C2^2
      2 -> Saturating Langmuir: C1* = m * C2 / (1 + beta_lang * C2)
    """
    c2_pos = softplus64(c2, wp.float64(1e-9))
    if isotherm_type == 1:
        return m_eq * c2_pos + alpha_nl * c2_pos * c2_pos
    if isotherm_type == 2:
        return (m_eq * c2_pos) / (wp.float64(1.0) + beta_lang * c2_pos)
    return m_eq * c2_pos


@wp.func
def d_isotherm_dc2(
    c2: wp.float64,
    m_eq: wp.float64,
    alpha_nl: wp.float64,
    beta_lang: wp.float64,
    isotherm_type: int,
) -> wp.float64:
    """Analytical derivative d(C1*)/d(C2)."""
    c2_pos = softplus64(c2, wp.float64(1e-9))
    one = wp.float64(1.0)
    if isotherm_type == 1:
        return m_eq + wp.float64(2.0) * alpha_nl * c2_pos
    if isotherm_type == 2:
        denom = one + beta_lang * c2_pos
        return m_eq / (denom * denom)
    return m_eq


@wp.func
def mt_newton_step(
    dn: wp.float64,
    c1_mid: wp.float64,
    c2_L0: wp.float64,
    a2: wp.float64,
    c1_star_R: wp.float64,
    gm: wp.float64,
    meq: wp.float64,
    alp: wp.float64,
    bet: wp.float64,
    isotherm_type: int,
) -> wp.float64:
    """Single SSA Newton-Raphson step for nonlinear isotherm cell flux dn."""
    one = wp.float64(1.0)
    half = wp.float64(0.5)
    c2_L_cand = c2_L0 + a2 * dn
    c1_star_L = isotherm_c1_star(c2_L_cand, meq, alp, bet, isotherm_type)
    res = dn - gm * (c1_mid - half * (c1_star_L + c1_star_R))
    slope = d_isotherm_dc2(c2_L_cand, meq, alp, bet, isotherm_type)
    jac = one + half * gm * a2 * slope
    return dn - res / wp.max(jac, one)


# ---------------------------------------------------------------------------
# Warp @wp.kernel SSA Sweep Solvers (dim = B)
# ---------------------------------------------------------------------------


@wp.kernel
def mt_init_kernel(
    n_nodes: int,
    c1_in: wp.array(dtype=wp.float64),
    c2_in: wp.array(dtype=wp.float64),
    c1_0: wp.array2d(dtype=wp.float64),
    c2_0: wp.array2d(dtype=wp.float64),
):
    b = wp.tid()
    v1 = c1_in[b]
    v2 = c2_in[b]
    for j in range(n_nodes):
        c1_0[b, j] = v1
        c2_0[b, j] = v2


@wp.kernel
def mt_phase1_sweep_kernel(
    n_cells: int,
    isotherm_type: int,
    omega: wp.float64,
    f1: wp.array(dtype=wp.float64),
    f2: wp.array(dtype=wp.float64),
    c1_in: wp.array(dtype=wp.float64),
    height_m: wp.array(dtype=wp.float64),
    area_col_m2: wp.array(dtype=wp.float64),
    k1a_s: wp.array(dtype=wp.float64),
    d_ax1: wp.array(dtype=wp.float64),
    m_eq: wp.array(dtype=wp.float64),
    alpha_nl: wp.array(dtype=wp.float64),
    beta_lang: wp.array(dtype=wp.float64),
    c1_prev: wp.array2d(dtype=wp.float64),
    c2_prev: wp.array2d(dtype=wp.float64),
    c1_next: wp.array2d(dtype=wp.float64),
):
    b = wp.tid()
    one = wp.float64(1.0)
    two = wp.float64(2.0)
    half = wp.float64(0.5)
    one_minus_omega = one - omega

    flow1 = f1[b]
    dz = height_m[b] / wp.float64(n_cells)
    acol = area_col_m2[b]
    gm = k1a_s[b] * acol * dz
    gd1 = (acol * d_ax1[b]) / dz

    meq = m_eq[b]
    alp = alpha_nl[b]
    bet = beta_lang[b]

    # Danckwerts inlet BC at z = 0
    c1_0_raw = (flow1 * c1_in[b] + gd1 * c1_prev[b, 1]) / (flow1 + gd1)
    c1_next[b, 0] = omega * c1_0_raw + one_minus_omega * c1_prev[b, 0]

    for j in range(n_cells):
        c1_L = c1_next[b, j]
        c2_L = c2_prev[b, j]
        c2_R = c2_prev[b, j + 1]
        c1_star_mid = half * (
            isotherm_c1_star(c2_L, meq, alp, bet, isotherm_type)
            + isotherm_c1_star(c2_R, meq, alp, bet, isotherm_type)
        )

        if j < n_cells - 1:
            a1 = one / (flow1 + two * gd1)
            c1_R_nbr = c1_prev[b, j + 2]
            c1_R0 = ((flow1 + gd1) * c1_L + gd1 * c1_R_nbr) * a1
        else:
            a1 = one / (flow1 + gd1)
            c1_R0 = ((flow1 + gd1) * c1_L) * a1

        # Exact linear closed form in dn for Phase 1 sweep (with C2 fixed)
        dn = gm * (half * (c1_L + c1_R0) - c1_star_mid) / (one + half * gm * a1)
        c1_R_raw = c1_R0 - a1 * dn
        c1_next[b, j + 1] = omega * c1_R_raw + one_minus_omega * c1_prev[b, j + 1]


@wp.kernel
def mt_phase2_sweep_kernel(
    n_cells: int,
    isotherm_type: int,
    omega: wp.float64,
    f1: wp.array(dtype=wp.float64),
    f2: wp.array(dtype=wp.float64),
    c2_in: wp.array(dtype=wp.float64),
    height_m: wp.array(dtype=wp.float64),
    area_col_m2: wp.array(dtype=wp.float64),
    k1a_s: wp.array(dtype=wp.float64),
    d_ax2: wp.array(dtype=wp.float64),
    m_eq: wp.array(dtype=wp.float64),
    alpha_nl: wp.array(dtype=wp.float64),
    beta_lang: wp.array(dtype=wp.float64),
    c1_curr: wp.array2d(dtype=wp.float64),
    c2_prev: wp.array2d(dtype=wp.float64),
    c2_next: wp.array2d(dtype=wp.float64),
):
    b = wp.tid()
    one = wp.float64(1.0)
    two = wp.float64(2.0)
    half = wp.float64(0.5)
    one_minus_omega = one - omega

    flow2 = f2[b]
    dz = height_m[b] / wp.float64(n_cells)
    acol = area_col_m2[b]
    gm = k1a_s[b] * acol * dz
    gd2 = (acol * d_ax2[b]) / dz

    meq = m_eq[b]
    alp = alpha_nl[b]
    bet = beta_lang[b]

    # Danckwerts inlet BC at z = H (node n_cells)
    c2_N_raw = (flow2 * c2_in[b] + gd2 * c2_prev[b, n_cells - 1]) / (flow2 + gd2)
    c2_next[b, n_cells] = omega * c2_N_raw + one_minus_omega * c2_prev[b, n_cells]

    for step in range(n_cells):
        j = n_cells - 1 - step
        c2_R = c2_next[b, j + 1]
        c1_mid = half * (c1_curr[b, j] + c1_curr[b, j + 1])
        c1_star_R = isotherm_c1_star(c2_R, meq, alp, bet, isotherm_type)

        if j > 0:
            a2 = one / (flow2 + two * gd2)
            c2_L_nbr = c2_prev[b, j - 1]
            c2_L0 = ((flow2 + gd2) * c2_R + gd2 * c2_L_nbr) * a2
        else:
            a2 = one / (flow2 + gd2)
            c2_L0 = ((flow2 + gd2) * c2_R) * a2

        # Initial guess + 3 SSA Newton steps (no inner loop) for nonlinear isotherm
        slope0 = d_isotherm_dc2(c2_L0, meq, alp, bet, isotherm_type)
        c1_star_L0 = isotherm_c1_star(c2_L0, meq, alp, bet, isotherm_type)
        dn0 = gm * (c1_mid - half * (c1_star_L0 + c1_star_R)) / (one + half * gm * a2 * slope0)
        dn1 = mt_newton_step(dn0, c1_mid, c2_L0, a2, c1_star_R, gm, meq, alp, bet, isotherm_type)
        dn2 = mt_newton_step(dn1, c1_mid, c2_L0, a2, c1_star_R, gm, meq, alp, bet, isotherm_type)
        dn3 = mt_newton_step(dn2, c1_mid, c2_L0, a2, c1_star_R, gm, meq, alp, bet, isotherm_type)

        c2_L_raw = c2_L0 + a2 * dn3
        c2_next[b, j] = omega * c2_L_raw + one_minus_omega * c2_prev[b, j]


@wp.kernel
def mt_profile_eval_kernel(
    n_nodes: int,
    isotherm_type: int,
    m_eq: wp.array(dtype=wp.float64),
    alpha_nl: wp.array(dtype=wp.float64),
    beta_lang: wp.array(dtype=wp.float64),
    c2_arr: wp.array2d(dtype=wp.float64),
    c1_star_out: wp.array2d(dtype=wp.float64),
):
    b = wp.tid()
    meq = m_eq[b]
    alp = alpha_nl[b]
    bet = beta_lang[b]
    for j in range(n_nodes):
        c1_star_out[b, j] = isotherm_c1_star(c2_arr[b, j], meq, alp, bet, isotherm_type)


@wp.kernel
def mt_observable_kernel(
    n_cells: int,
    metric_id: int,
    target_val: wp.float64,
    c1_in: wp.array(dtype=wp.float64),
    c1_arr: wp.array2d(dtype=wp.float64),
    pred_out: wp.array(dtype=wp.float64),
    loss_out: wp.array(dtype=wp.float64),
):
    """Extract scalar observable for wp.Tape() backward pass.

    metric_id:
      0 -> removal_pct = 100 * (C1_in - C1_out) / C1_in
      1 -> C1_out (mol/m^3)
    """
    b = wp.tid()
    c1_out = c1_arr[b, n_cells]
    if metric_id == 0:
        pred = wp.float64(100.0) * (c1_in[b] - c1_out) / wp.max(c1_in[b], wp.float64(1e-12))
    else:
        pred = c1_out

    pred_out[b] = pred
    diff = pred - target_val
    loss_out[b] = wp.float64(0.5) * diff * diff


# ---------------------------------------------------------------------------
# Analytical Benchmark Helpers (Kremser & Colburn NTU)
# ---------------------------------------------------------------------------


def analytical_colburn_ntu_recovery(ntu_o1: float, lambda_factor: float) -> float:
    """Exact analytical fractional solute removal R = (C1_in - C1_out)/(C1_in - m*C2_in).

    Here lambda_factor = (m * F1) / F2 = 1 / A_abs.
    """
    ntu = max(float(ntu_o1), 0.0)
    lam = float(lambda_factor)
    if abs(lam - 1.0) < 1e-7:
        # Smooth L'Hopital series near lambda = 1
        return ntu / (1.0 + ntu)
    expo = math.exp(-ntu * (1.0 - lam))
    return (1.0 - expo) / (1.0 - lam * expo)


def analytical_kremser_recovery(n_stages: float, lambda_factor: float) -> float:
    """Analytical Kremser equation for N equilibrium stages with lambda = (m*F1)/F2."""
    n = max(float(n_stages), 0.0)
    lam = float(lambda_factor)
    if abs(lam - 1.0) < 1e-7:
        return n / (n + 1.0)
    a_abs = 1.0 / max(lam, 1e-12)
    a_n1 = a_abs ** (n + 1.0)
    return (a_n1 - a_abs) / (a_n1 - 1.0)


# ---------------------------------------------------------------------------
# Public Pydantic Configs & Result Containers
# ---------------------------------------------------------------------------


class MTConfig(BaseModel):
    """Configuration for a 1D Counter-Current Mass Transfer Contactor."""

    mode: Literal["absorption", "extraction"] = "absorption"
    solute: str = "CO2"
    phase1_carrier: str = "N2"
    phase2_solvent: str = "H2O"
    phase1_flow: float = Field(default=0.10, gt=0.0, description="F1 volumetric flow (m^3/s)")
    solvent_flow: float = Field(default=0.25, gt=0.0, description="F2 solvent flow S (m^3/s)")
    C1_in: float = Field(default=10.0, ge=0.0, description="Inlet solute conc in Phase 1 (mol/m^3)")
    C2_in: float = Field(default=0.0, ge=0.0, description="Inlet solute conc in Phase 2 (mol/m^3)")
    height_m: float = Field(default=6.0, gt=1e-4)
    diameter_m: float = Field(default=0.8, gt=1e-4)
    k1a_s: float = Field(default=0.08, gt=1e-6, description="Overall volumetric MTC K1a (1/s)")
    D_ax1_m2_s: float = Field(default=0.0, ge=0.0, description="Phase 1 axial dispersion (m^2/s)")
    D_ax2_m2_s: float = Field(default=0.0, ge=0.0, description="Phase 2 axial dispersion (m^2/s)")
    m_eq: float = Field(default=1.2, gt=1e-6, description="Linear equilibrium slope C1* = m*C2")
    isotherm_type: Literal["linear", "nonlinear_quadratic", "langmuir"] = "linear"
    alpha_nl: float = Field(default=0.0, ge=0.0, description="Nonlinear quadratic coefficient")
    beta_langmuir: float = Field(default=0.0, ge=0.0, description="Langmuir saturation constant")
    n_cells: int = Field(default=60, ge=10, le=400)
    n_sweeps: int | None = Field(default=None, ge=20, le=800)
    omega: float = Field(default=0.90, gt=0.1, le=1.0)

    def effective_n_sweeps(self) -> int:
        if self.n_sweeps is not None:
            return self.n_sweeps
        if self.D_ax1_m2_s > 0.0 or self.D_ax2_m2_s > 0.0:
            return 450
        return 140


@dataclass
class MTResult:
    """Complete simulation output for a 1D Mass Transfer Contactor."""

    mode: str
    z_m: list[float]
    C1_mol_m3: list[float]
    C2_mol_m3: list[float]
    C1_star_mol_m3: list[float]
    C1_out: float
    C2_out: float
    removal_pct: float
    ntu_o1: float
    htu_o1_m: float
    equivalent_stages: float
    absorption_factor_A: float
    stripping_factor_lambda: float
    s_min: float
    s_over_s_min: float
    min_driving_force: float
    pinch_z_m: float
    solute_removed_mol_s: float
    solute_gained_mol_s: float
    mass_balance_rel_error: float
    mccabe_thiele: dict[str, list[float]]
    converged: bool
    sweeps: int
    device: str
    warnings: list[dict[str, str]] = field(default_factory=list)


@dataclass
class MTGoalSeekResult:
    """Result from wp.Tape() differentiable Goal-Seek on the Mass Transfer Contactor."""

    converged: bool
    vary_param: str
    target_metric: str
    target_value: float
    achieved_value: float
    initial_param_value: float
    optimal_param_value: float
    rel_error: float
    iterations: int
    history: list[dict[str, float]]
    mt_result: MTResult
    warnings: list[dict[str, str]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Internal Kernel Execution & Result Builder
# ---------------------------------------------------------------------------


_ISOTHERM_MAP = {
    "linear": 0,
    "nonlinear_quadratic": 1,
    "langmuir": 2,
}


def _eval_isotherm_py(c2: float, cfg: MTConfig) -> float:
    c2_p = max(float(c2), 0.0)
    if cfg.isotherm_type == "nonlinear_quadratic":
        return cfg.m_eq * c2_p + cfg.alpha_nl * c2_p * c2_p
    if cfg.isotherm_type == "langmuir":
        return (cfg.m_eq * c2_p) / (1.0 + cfg.beta_langmuir * c2_p)
    return cfg.m_eq * c2_p


def _run_mt_forward_batch(
    configs: list[MTConfig],
    record_tape: bool = False,
    vary_param: str | None = None,
    metric_id: int = 0,
    target_val: float = 90.0,
) -> dict[str, Any]:
    """Execute batched 1D counter-current MT solver on Warp DEVICE."""
    batch_size = len(configs)
    n_cells = configs[0].n_cells
    n_nodes = n_cells + 1
    n_sweeps = max(c.effective_n_sweeps() for c in configs)
    omega = wp.float64(configs[0].omega)
    iso_id = _ISOTHERM_MAP[configs[0].isotherm_type]

    def arr(vals: list[float], req_grad: bool = False) -> wp.array:
        return wp.array(vals, dtype=wp.float64, device=DEVICE, requires_grad=req_grad)

    f1_wp = arr([c.phase1_flow for c in configs], req_grad=(vary_param == "phase1_flow"))
    f2_wp = arr([c.solvent_flow for c in configs], req_grad=(vary_param == "solvent_flow"))
    c1_in_wp = arr([c.C1_in for c in configs])
    c2_in_wp = arr([c.C2_in for c in configs])
    height_wp = arr([c.height_m for c in configs], req_grad=(vary_param == "height_m"))
    area_wp = arr([0.25 * math.pi * (c.diameter_m ** 2) for c in configs])
    k1a_wp = arr([c.k1a_s for c in configs])
    dax1_wp = arr([c.D_ax1_m2_s for c in configs])
    dax2_wp = arr([c.D_ax2_m2_s for c in configs])
    meq_wp = arr([c.m_eq for c in configs])
    alp_wp = arr([c.alpha_nl for c in configs])
    bet_wp = arr([c.beta_langmuir for c in configs])

    if record_tape:
        c1_bufs = [
            wp.zeros((batch_size, n_nodes), dtype=wp.float64, device=DEVICE, requires_grad=True)
            for _ in range(n_sweeps + 1)
        ]
        c2_bufs = [
            wp.zeros((batch_size, n_nodes), dtype=wp.float64, device=DEVICE, requires_grad=True)
            for _ in range(n_sweeps + 1)
        ]
    else:
        c1_bufs = [
            wp.zeros((batch_size, n_nodes), dtype=wp.float64, device=DEVICE),
            wp.zeros((batch_size, n_nodes), dtype=wp.float64, device=DEVICE),
        ]
        c2_bufs = [
            wp.zeros((batch_size, n_nodes), dtype=wp.float64, device=DEVICE),
            wp.zeros((batch_size, n_nodes), dtype=wp.float64, device=DEVICE),
        ]

    pred_wp = wp.zeros(batch_size, dtype=wp.float64, device=DEVICE, requires_grad=record_tape)
    loss_wp = wp.zeros(batch_size, dtype=wp.float64, device=DEVICE, requires_grad=record_tape)

    tape = wp.Tape() if record_tape else None

    def _run_kernels() -> tuple[wp.array, wp.array]:
        wp.launch(
            mt_init_kernel,
            dim=batch_size,
            inputs=[n_nodes, c1_in_wp, c2_in_wp, c1_bufs[0], c2_bufs[0]],
            device=DEVICE,
        )
        for s_idx in range(n_sweeps):
            if record_tape:
                c1_prev, c1_next = c1_bufs[s_idx], c1_bufs[s_idx + 1]
                c2_prev, c2_next = c2_bufs[s_idx], c2_bufs[s_idx + 1]
            else:
                c1_prev, c1_next = c1_bufs[s_idx % 2], c1_bufs[(s_idx + 1) % 2]
                c2_prev, c2_next = c2_bufs[s_idx % 2], c2_bufs[(s_idx + 1) % 2]

            wp.launch(
                mt_phase1_sweep_kernel,
                dim=batch_size,
                inputs=[
                    n_cells,
                    iso_id,
                    omega,
                    f1_wp,
                    f2_wp,
                    c1_in_wp,
                    height_wp,
                    area_wp,
                    k1a_wp,
                    dax1_wp,
                    meq_wp,
                    alp_wp,
                    bet_wp,
                    c1_prev,
                    c2_prev,
                    c1_next,
                ],
                device=DEVICE,
            )
            wp.launch(
                mt_phase2_sweep_kernel,
                dim=batch_size,
                inputs=[
                    n_cells,
                    iso_id,
                    omega,
                    f1_wp,
                    f2_wp,
                    c2_in_wp,
                    height_wp,
                    area_wp,
                    k1a_wp,
                    dax2_wp,
                    meq_wp,
                    alp_wp,
                    bet_wp,
                    c1_next,
                    c2_prev,
                    c2_next,
                ],
                device=DEVICE,
            )

        c1_final = c1_bufs[n_sweeps] if record_tape else c1_bufs[n_sweeps % 2]
        c2_final = c2_bufs[n_sweeps] if record_tape else c2_bufs[n_sweeps % 2]

        if record_tape:
            wp.launch(
                mt_observable_kernel,
                dim=batch_size,
                inputs=[
                    n_cells,
                    metric_id,
                    wp.float64(target_val),
                    c1_in_wp,
                    c1_final,
                    pred_wp,
                    loss_wp,
                ],
                device=DEVICE,
            )
        return c1_final, c2_final

    if tape is not None:
        with tape:
            c1_final, c2_final = _run_kernels()
    else:
        c1_final, c2_final = _run_kernels()

    c1_star_wp = wp.zeros((batch_size, n_nodes), dtype=wp.float64, device=DEVICE)
    wp.launch(
        mt_profile_eval_kernel,
        dim=batch_size,
        inputs=[n_nodes, iso_id, meq_wp, alp_wp, bet_wp, c2_final, c1_star_wp],
        device=DEVICE,
    )

    return {
        "tape": tape,
        "pred_wp": pred_wp,
        "loss_wp": loss_wp,
        "f2_wp": f2_wp,
        "height_wp": height_wp,
        "n_sweeps": n_sweeps,
        "c1_np": c1_final.numpy(),
        "c2_np": c2_final.numpy(),
        "c1_star_np": c1_star_wp.numpy(),
    }


def _build_mccabe_thiele(
    cfg: MTConfig,
    c1_arr: np.ndarray,
    c2_arr: np.ndarray,
    c1_out: float,
    c2_out: float,
) -> dict[str, list[float]]:
    """Build Operating line, Equilibrium curve, and theoretical stage staircase."""
    max_c2 = max(float(np.max(c2_arr)), c2_out * 1.15, 1e-6)
    eq_c2 = np.linspace(0.0, max_c2, 60)
    eq_c1 = np.array([_eval_isotherm_py(v, cfg) for v in eq_c2])

    # Operating line connects (C2_in, C1_out) at top to (C2_out, C1_in) at bottom
    op_c2 = [float(cfg.C2_in), float(c2_out)]
    op_c1 = [float(c1_out), float(cfg.C1_in)]

    # Discrete stage staircase stepping from bottom (C1_in, C2_out) toward top (C1_out, C2_in)
    stair_c2: list[float] = [float(c2_out)]
    stair_c1: list[float] = [float(cfg.C1_in)]
    c1_curr = float(cfg.C1_in)
    c2_curr = float(c2_out)
    slope_op = cfg.solvent_flow / cfg.phase1_flow
    for _ in range(30):
        # Step horizontally to equilibrium curve: solve C1*(c2_eq) = c1_curr by bisection
        lo_c2, hi_c2 = 0.0, max(max_c2 * 3.0, c1_curr / max(cfg.m_eq, 1e-6) * 2.0 + 1.0)
        for _b in range(32):
            mid = 0.5 * (lo_c2 + hi_c2)
            if _eval_isotherm_py(mid, cfg) < c1_curr:
                lo_c2 = mid
            else:
                hi_c2 = mid
        c2_eq = 0.5 * (lo_c2 + hi_c2)
        if c2_eq <= cfg.C2_in + 1e-9:
            break
        stair_c2.append(c2_eq)
        stair_c1.append(c1_curr)
        # Step vertically to operating line: c1_next = C1_out + (F2/F1)*(c2_eq - C2_in)
        c1_next = max(c1_out + slope_op * (c2_eq - cfg.C2_in), c1_out)
        stair_c2.append(c2_eq)
        stair_c1.append(c1_next)
        if abs(c1_next - c1_curr) < 1e-6 or c1_next <= c1_out + 1e-6:
            break
        c1_curr = c1_next
        c2_curr = c2_eq

    return {
        "op_C2": op_c2,
        "op_C1": op_c1,
        "eq_C2": eq_c2.tolist(),
        "eq_C1": eq_c1.tolist(),
        "staircase_C2": stair_c2,
        "staircase_C1": stair_c1,
    }


def _build_mt_result(cfg: MTConfig, batch_out: dict[str, Any], idx: int = 0) -> MTResult:
    """Assemble MTResult with dimensionless groups, pinch guardrails, and mass balance."""
    z_m = np.linspace(0.0, cfg.height_m, cfg.n_cells + 1).tolist()
    c1 = batch_out["c1_np"][idx]
    c2 = batch_out["c2_np"][idx]
    c1_star = batch_out["c1_star_np"][idx]

    c1_out = float(c1[-1])
    c2_out = float(c2[0])
    removal_pct = 100.0 * (cfg.C1_in - c1_out) / max(cfg.C1_in, 1e-12)

    acol = 0.25 * math.pi * (cfg.diameter_m ** 2)
    ntu_o1 = (cfg.k1a_s * acol * cfg.height_m) / cfg.phase1_flow
    htu_o1 = cfg.height_m / max(ntu_o1, 1e-12)

    abs_factor = cfg.solvent_flow / (cfg.m_eq * cfg.phase1_flow)
    lam = 1.0 / max(abs_factor, 1e-12)
    if abs(lam - 1.0) < 1e-6:
        eq_stages = ntu_o1
    else:
        eq_stages = ntu_o1 * (1.0 - lam) / math.log(1.0 / max(lam, 1e-12))

    # Minimum solvent flow S_min to achieve actual (or thermodynamic) removal
    # At pinch where C2_out reaches equilibrium with C1_in: C1_in = C1*(C2_max)
    lo_c2, hi_c2 = 0.0, max(cfg.C1_in / max(cfg.m_eq, 1e-6) * 4.0, 10.0)
    for _ in range(40):
        mid = 0.5 * (lo_c2 + hi_c2)
        if _eval_isotherm_py(mid, cfg) < cfg.C1_in:
            lo_c2 = mid
        else:
            hi_c2 = mid
    c2_eq_max = 0.5 * (lo_c2 + hi_c2)
    solute_removed = cfg.phase1_flow * (cfg.C1_in - c1_out)
    solute_gained = cfg.solvent_flow * (c2_out - cfg.C2_in)
    s_min = solute_removed / max(c2_eq_max - cfg.C2_in, 1e-9)
    # Also compare against complete-removal thermodynamic slope F1 * m_eq when C2_in == 0
    s_over_s_min = cfg.solvent_flow / max(s_min, 1e-12)

    driving = c1 - c1_star
    min_idx = int(np.argmin(driving))
    min_driving = float(driving[min_idx])
    pinch_z = float(z_m[min_idx])

    scale = max(abs(solute_removed), abs(solute_gained), cfg.phase1_flow * cfg.C1_in * 1e-3, 1e-12)
    mass_err = abs(solute_removed - solute_gained) / scale

    warnings: list[dict[str, str]] = []
    # Check thermodynamic pinch or insufficient solvent capacity
    if abs_factor < 1.0 or (s_over_s_min < 1.05 and removal_pct < 85.0):
        if min_driving / max(cfg.C1_in, 1e-12) < 0.05 or abs_factor < 1.0:
            warnings.append(
                {
                    "code": "MT_MIN_SOLVENT_VIOLATION",
                    "severity": "warning",
                    "message": (
                        f"Solvent-to-feed capacity ratio A = {abs_factor:.3f} < 1.0 "
                        f"(min driving force = {min_driving:.3f} mol/m^3 at z = {pinch_z:.2f} m); "
                        "equilibrium pinch limits maximum solute recovery."
                    ),
                }
            )
    elif min_driving <= 0.0:
        warnings.append(
            {
                "code": "MT_EQUILIBRIUM_PINCH",
                "severity": "error",
                "message": (
                    f"Equilibrium pinch cross detected (C1 - C1* = {min_driving:.3f} mol/m^3 "
                    f"at z = {pinch_z:.2f} m)."
                ),
            }
        )

    if mass_err >= 1e-3:
        warnings.append(
            {
                "code": "MT_MASS_IMBALANCE",
                "severity": "warning",
                "message": f"Solute mass balance closure error {mass_err:.2e} exceeds 1e-3.",
            }
        )

    mccabe = _build_mccabe_thiele(cfg, c1, c2, c1_out, c2_out)

    return MTResult(
        mode=cfg.mode,
        z_m=z_m,
        C1_mol_m3=c1.tolist(),
        C2_mol_m3=c2.tolist(),
        C1_star_mol_m3=c1_star.tolist(),
        C1_out=c1_out,
        C2_out=c2_out,
        removal_pct=removal_pct,
        ntu_o1=ntu_o1,
        htu_o1_m=htu_o1,
        equivalent_stages=eq_stages,
        absorption_factor_A=abs_factor,
        stripping_factor_lambda=lam,
        s_min=s_min,
        s_over_s_min=s_over_s_min,
        min_driving_force=min_driving,
        pinch_z_m=pinch_z,
        solute_removed_mol_s=solute_removed,
        solute_gained_mol_s=solute_gained,
        mass_balance_rel_error=mass_err,
        mccabe_thiele=mccabe,
        converged=mass_err < 1e-3,
        sweeps=batch_out["n_sweeps"],
        device=DEVICE,
        warnings=warnings,
    )


def solve_mt(config: MTConfig) -> MTResult:
    """Solve a single 1D Counter-Current Mass Transfer Contactor on Warp DEVICE."""
    batch_out = _run_mt_forward_batch([config], record_tape=False)
    return _build_mt_result(config, batch_out, idx=0)


def solve_mt_batch(configs: list[MTConfig]) -> list[MTResult]:
    """Solve a batch of B Mass Transfer Contactors in parallel on GPU/CPU."""
    if not configs:
        return []
    batch_out = _run_mt_forward_batch(configs, record_tape=False)
    return [_build_mt_result(cfg, batch_out, idx=i) for i, cfg in enumerate(configs)]


# ---------------------------------------------------------------------------
# wp.Tape() Differentiable Sensitivity & Goal-Seek Optimizer
# ---------------------------------------------------------------------------


_MT_METRIC_MAP = {
    "removal_pct": 0,
    "C1_out": 1,
}


def compute_mt_sensitivity_wp(
    config: MTConfig,
    vary_param: Literal["height_m", "solvent_flow"],
    target_metric: Literal["removal_pct", "C1_out"],
    target_value: float = 90.0,
) -> tuple[float, float, float, MTResult]:
    """Run taped MT forward + wp.Tape().backward() to compute exact d(metric)/d(param)."""
    if target_metric not in _MT_METRIC_MAP:
        raise ValueError(f"Unsupported MT target_metric: {target_metric!r}")
    metric_id = _MT_METRIC_MAP[target_metric]

    out = _run_mt_forward_batch(
        [config],
        record_tape=True,
        vary_param=vary_param,
        metric_id=metric_id,
        target_val=float(target_value),
    )
    tape: wp.Tape = out["tape"]
    pred_wp: wp.array = out["pred_wp"]

    tape.backward(loss=pred_wp)
    if vary_param == "height_m":
        grad_val = float(out["height_wp"].grad.numpy()[0])
    elif vary_param == "solvent_flow":
        grad_val = float(out["f2_wp"].grad.numpy()[0])
    else:
        raise ValueError(f"Unsupported MT vary_param: {vary_param!r}")

    tape.zero()
    mt_res = _build_mt_result(config, out, idx=0)
    pred_val = float(pred_wp.numpy()[0])
    return pred_val, pred_val - float(target_value), grad_val, mt_res


def goal_seek_mt(
    config: MTConfig,
    vary_param: Literal["height_m", "solvent_flow"],
    target_metric: Literal["removal_pct", "C1_out"],
    target_value: float,
    bounds: tuple[float, float] | None = None,
    tol_rel: float = 1e-3,
    max_iter: int = 25,
) -> MTGoalSeekResult:
    """Solve inverse Mass Transfer design using wp.Tape() adjoints + damped Gauss-Newton."""
    if bounds is None:
        if vary_param == "height_m":
            bounds = (0.2, 60.0)
        else:
            bounds = (0.005, 50.0)

    lo, hi = float(bounds[0]), float(bounds[1])
    initial_param = float(getattr(config, vary_param))
    theta = min(max(initial_param, lo), hi)

    history: list[dict[str, float]] = []
    best_theta = theta
    best_res: MTResult | None = None
    best_val = 0.0
    best_err = float("inf")
    converged = False

    for it in range(max_iter):
        cfg_i = config.model_copy(update={vary_param: theta})
        val, residual, grad, mt_res = compute_mt_sensitivity_wp(
            cfg_i, vary_param=vary_param, target_metric=target_metric, target_value=target_value
        )
        scale = max(abs(target_value), 1.0 if target_metric == "removal_pct" else config.C1_in * 0.1, 1e-6)
        rel_err = abs(residual) / scale
        history.append({"iter": float(it), "param": theta, "achieved": val, "rel_error": rel_err})

        if abs(residual) < best_err:
            best_err = abs(residual)
            best_theta = theta
            best_res = mt_res
            best_val = val

        if rel_err <= tol_rel:
            converged = True
            break

        if abs(grad) < 1e-12 or math.isnan(grad):
            break

        raw_step = -residual / grad
        max_step = 0.75 * theta
        step = max(min(raw_step, max_step), -max_step)

        accepted = False
        alpha = 1.0
        for _ls in range(8):
            cand = min(max(theta + alpha * step, lo), hi)
            if abs(cand - theta) < 1e-12:
                alpha *= 0.5
                continue
            cand_cfg = config.model_copy(update={vary_param: cand})
            _, cand_res, _, _ = compute_mt_sensitivity_wp(
                cand_cfg, vary_param=vary_param, target_metric=target_metric, target_value=target_value
            )
            if abs(cand_res) < abs(residual) or _ls == 7:
                theta = cand
                accepted = True
                break
            alpha *= 0.5

        if not accepted:
            break

    assert best_res is not None
    final_rel = abs(best_val - target_value) / max(
        abs(target_value), 1.0 if target_metric == "removal_pct" else config.C1_in * 0.1, 1e-6
    )
    extra_warnings: list[dict[str, str]] = []
    if not (converged or final_rel <= tol_rel):
        extra_warnings.append(
            {
                "code": "MT_GOALSEEK_UNCONVERGED",
                "severity": "warning",
                "message": (
                    f"Goal-Seek reached {best_val:.3f} (target {target_value:.3f}) "
                    f"within bounds [{lo}, {hi}]."
                ),
            }
        )

    return MTGoalSeekResult(
        converged=converged or (final_rel <= tol_rel),
        vary_param=vary_param,
        target_metric=target_metric,
        target_value=target_value,
        achieved_value=best_val,
        initial_param_value=initial_param,
        optimal_param_value=best_theta,
        rel_error=final_rel,
        iterations=len(history),
        history=history,
        mt_result=best_res,
        warnings=extra_warnings + best_res.warnings,
    )
