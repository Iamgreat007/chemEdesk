"""Differentiable 1D Multiphase Heat Exchanger solver powered by NVIDIA Warp.

Solves steady-state counter-current and co-current heat exchangers using a specific
enthalpy formulation h(z) with C-infinity smooth softplus phase transitions,
zone-switching single-phase / two-phase HTC U(x), wall fouling resistance R_f,
thermodynamic pinch detection, and wp.Tape() Goal-Seek optimization.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from src.thermo import (
    cp_liquid_J_kgK,
    cp_vapor_J_kgK,
    saturation_enthalpies_J_kg,
    specific_enthalpy_from_T_quality,
    resolve_species,
)
from src.warp_runtime import DEVICE, wp


# ---------------------------------------------------------------------------
# Warp @wp.func smooth multiphase thermodynamics (strictly wp.float64)
# ---------------------------------------------------------------------------


@wp.func
def softplus64(u: wp.float64, delta: wp.float64) -> wp.float64:
    """Overflow-safe smooth positive part max(u, 0) with width delta."""
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    m = wp.max(u, zero)
    return m + delta * wp.log(one + wp.exp(-wp.abs(u) / delta))


@wp.func
def sigmoid64(u: wp.float64, delta: wp.float64) -> wp.float64:
    """Analytical derivative of softplus64(u, delta) wrt u."""
    one = wp.float64(1.0)
    z = wp.clamp(u / delta, wp.float64(-60.0), wp.float64(60.0))
    return one / (one + wp.exp(-z))


@wp.func
def temp_from_h(
    h: wp.float64,
    t_sat: wp.float64,
    h_f: wp.float64,
    h_g: wp.float64,
    cp_l: wp.float64,
    cp_v: wp.float64,
    delta_h: wp.float64,
    eps_glide: wp.float64,
) -> wp.float64:
    """Smooth C-infinity T(h) in K from specific enthalpy h (kJ/kg).

    Preserves exact linear behavior deep in subcooled liquid or superheated vapor
    while smoothly bridging saturation boundaries with tiny glide eps_glide so
    dT/dh > 0 everywhere (no zero-gradient dead zones for wp.Tape()).
    """
    h_fg = wp.max(h_g - h_f, wp.float64(1e-6))
    subcool_term = softplus64(h_f - h, delta_h) / cp_l
    superheat_term = softplus64(h - h_g, delta_h) / cp_v
    xi = (h - h_f) / h_fg
    d_xi = wp.float64(0.002)
    xi_smooth = softplus64(xi, d_xi) - softplus64(xi - wp.float64(1.0), d_xi)
    return t_sat - subcool_term + superheat_term + eps_glide * (xi_smooth - wp.float64(0.5))


@wp.func
def dtemp_dh(
    h: wp.float64,
    h_f: wp.float64,
    h_g: wp.float64,
    cp_l: wp.float64,
    cp_v: wp.float64,
    delta_h: wp.float64,
    eps_glide: wp.float64,
) -> wp.float64:
    """Exact analytical dT/dh (> 0 everywhere) matching temp_from_h."""
    h_fg = wp.max(h_g - h_f, wp.float64(1e-6))
    d_sub = sigmoid64(h_f - h, delta_h) / cp_l
    d_sup = sigmoid64(h - h_g, delta_h) / cp_v
    xi = (h - h_f) / h_fg
    d_xi_param = wp.float64(0.002)
    d_xi = (sigmoid64(xi, d_xi_param) - sigmoid64(xi - wp.float64(1.0), d_xi_param)) / h_fg
    return d_sub + d_sup + eps_glide * d_xi


@wp.func
def quality_smooth_01(h: wp.float64, h_f: wp.float64, h_g: wp.float64) -> wp.float64:
    """Smooth physical vapor quality x in [0, 1] from specific enthalpy h (kJ/kg)."""
    h_fg = wp.max(h_g - h_f, wp.float64(1e-6))
    xi = (h - h_f) / h_fg
    d = wp.float64(0.002)
    q = softplus64(xi, d) - softplus64(xi - wp.float64(1.0), d)
    return wp.clamp(q, wp.float64(0.0), wp.float64(1.0))


@wp.func
def quality_diff_leaky(h: wp.float64, h_f: wp.float64, h_g: wp.float64) -> wp.float64:
    """Strictly monotonic differentiable surrogate for vapor quality across (-inf, +inf).

    Maintains non-zero slope in subcooled liquid (xi < 0) and superheated vapor (xi > 1)
    so wp.Tape() Goal-Seek on target vapor quality converges even from single-phase guesses.
    """
    h_fg = wp.max(h_g - h_f, wp.float64(1e-6))
    xi = (h - h_f) / h_fg
    leak = wp.float64(0.15)
    d = wp.float64(0.003)
    sp0 = softplus64(xi, d) - d * wp.log(wp.float64(2.0))
    sp1 = softplus64(xi - wp.float64(1.0), d)
    return leak * xi + (wp.float64(1.0) - leak) * (sp0 - sp1)


@wp.func
def u_effective_kW_m2K(
    x_h: wp.float64,
    x_c: wp.float64,
    u_1p_W: wp.float64,
    u_2p_W: wp.float64,
    r_foul: wp.float64,
) -> wp.float64:
    """Zone-switching overall HTC in kW/(m^2*K) including fouling resistance R_f."""
    four = wp.float64(4.0)
    one = wp.float64(1.0)
    zero = wp.float64(0.0)
    phi_h = four * x_h * (one - x_h)
    phi_c = four * x_c * (one - x_c)
    phi_2p = wp.clamp(phi_h + phi_c - phi_h * phi_c, zero, one)
    u_clean = u_1p_W + phi_2p * (u_2p_W - u_1p_W)
    u_eff_W = one / (one / wp.max(u_clean, wp.float64(1e-3)) + wp.max(r_foul, zero))
    return u_eff_W * wp.float64(1e-3)


@wp.func
def cell_flux_hx_step(
    dq: wp.float64,
    h_h_in_cell: wp.float64,
    h_c_in_cell: wp.float64,
    m_h: wp.float64,
    m_c: wp.float64,
    dA: wp.float64,
    t_sat_h: wp.float64,
    h_f_h: wp.float64,
    h_g_h: wp.float64,
    cp_lh: wp.float64,
    cp_vh: wp.float64,
    dh_h: wp.float64,
    glide_h: wp.float64,
    t_sat_c: wp.float64,
    h_f_c: wp.float64,
    h_g_c: wp.float64,
    cp_lc: wp.float64,
    cp_vc: wp.float64,
    dh_c: wp.float64,
    glide_c: wp.float64,
    u_1p_W: wp.float64,
    u_2p_W: wp.float64,
    r_foul: wp.float64,
    t_h_in: wp.float64,
    t_c_in: wp.float64,
) -> wp.float64:
    """Single SSA Newton-Raphson step for trapezoidal cell heat duty dq (kW)."""
    half = wp.float64(0.5)
    one = wp.float64(1.0)
    h_h_out = h_h_in_cell - dq / m_h
    h_c_out = h_c_in_cell + dq / m_c
    t_h_out = temp_from_h(h_h_out, t_sat_h, h_f_h, h_g_h, cp_lh, cp_vh, dh_h, glide_h)
    t_c_out = temp_from_h(h_c_out, t_sat_c, h_f_c, h_g_c, cp_lc, cp_vc, dh_c, glide_c)

    h_h_mid = half * (h_h_in_cell + h_h_out)
    h_c_mid = half * (h_c_in_cell + h_c_out)
    x_h_mid = quality_smooth_01(h_h_mid, h_f_h, h_g_h)
    x_c_mid = quality_smooth_01(h_c_mid, h_f_c, h_g_c)
    u_mid = u_effective_kW_m2K(x_h_mid, x_c_mid, u_1p_W, u_2p_W, r_foul)
    ua = u_mid * dA

    dt_avg = half * (t_h_in + t_h_out) - half * (t_c_in + t_c_out)
    res = dq - ua * dt_avg
    dtdh_ho = dtemp_dh(h_h_out, h_f_h, h_g_h, cp_lh, cp_vh, dh_h, glide_h)
    dtdh_co = dtemp_dh(h_c_out, h_f_c, h_g_c, cp_lc, cp_vc, dh_c, glide_c)
    jac = one + half * ua * (dtdh_ho / m_h + dtdh_co / m_c)
    return dq - res / wp.max(jac, one)


@wp.func
def cell_flux_hx(
    h_h_in_cell: wp.float64,
    h_c_in_cell: wp.float64,
    flow_mode: int,
    m_h: wp.float64,
    m_c: wp.float64,
    dA: wp.float64,
    t_sat_h: wp.float64,
    h_f_h: wp.float64,
    h_g_h: wp.float64,
    cp_lh: wp.float64,
    cp_vh: wp.float64,
    dh_h: wp.float64,
    glide_h: wp.float64,
    t_sat_c: wp.float64,
    h_f_c: wp.float64,
    h_g_c: wp.float64,
    cp_lc: wp.float64,
    cp_vc: wp.float64,
    dh_c: wp.float64,
    glide_c: wp.float64,
    u_1p_W: wp.float64,
    u_2p_W: wp.float64,
    r_foul: wp.float64,
) -> wp.float64:
    """Coupled two-stream trapezoidal finite-volume cell heat duty dq (kW).

    Uses pure SSA Newton steps (no inner loop) so wp.Tape() adjoints are exact.
    """
    half = wp.float64(0.5)
    one = wp.float64(1.0)

    t_h_in = temp_from_h(h_h_in_cell, t_sat_h, h_f_h, h_g_h, cp_lh, cp_vh, dh_h, glide_h)
    t_c_in = temp_from_h(h_c_in_cell, t_sat_c, h_f_c, h_g_c, cp_lc, cp_vc, dh_c, glide_c)
    x_h_in = quality_smooth_01(h_h_in_cell, h_f_h, h_g_h)
    x_c_in = quality_smooth_01(h_c_in_cell, h_f_c, h_g_c)
    u0 = u_effective_kW_m2K(x_h_in, x_c_in, u_1p_W, u_2p_W, r_foul)
    dtdh_h0 = dtemp_dh(h_h_in_cell, h_f_h, h_g_h, cp_lh, cp_vh, dh_h, glide_h)
    dtdh_c0 = dtemp_dh(h_c_in_cell, h_f_c, h_g_c, cp_lc, cp_vc, dh_c, glide_c)

    ua0 = u0 * dA
    denom0 = one + half * ua0 * (dtdh_h0 / m_h + dtdh_c0 / m_c)
    dq0 = ua0 * (t_h_in - t_c_in) / denom0

    dq1 = cell_flux_hx_step(
        dq0, h_h_in_cell, h_c_in_cell, m_h, m_c, dA,
        t_sat_h, h_f_h, h_g_h, cp_lh, cp_vh, dh_h, glide_h,
        t_sat_c, h_f_c, h_g_c, cp_lc, cp_vc, dh_c, glide_c,
        u_1p_W, u_2p_W, r_foul, t_h_in, t_c_in,
    )
    dq2 = cell_flux_hx_step(
        dq1, h_h_in_cell, h_c_in_cell, m_h, m_c, dA,
        t_sat_h, h_f_h, h_g_h, cp_lh, cp_vh, dh_h, glide_h,
        t_sat_c, h_f_c, h_g_c, cp_lc, cp_vc, dh_c, glide_c,
        u_1p_W, u_2p_W, r_foul, t_h_in, t_c_in,
    )
    dq3 = cell_flux_hx_step(
        dq2, h_h_in_cell, h_c_in_cell, m_h, m_c, dA,
        t_sat_h, h_f_h, h_g_h, cp_lh, cp_vh, dh_h, glide_h,
        t_sat_c, h_f_c, h_g_c, cp_lc, cp_vc, dh_c, glide_c,
        u_1p_W, u_2p_W, r_foul, t_h_in, t_c_in,
    )
    return dq3


# ---------------------------------------------------------------------------
# Warp @wp.kernel SSA Sweep Solvers (dim = B)
# ---------------------------------------------------------------------------


@wp.kernel
def hx_init_kernel(
    n_nodes: int,
    h_hot_in: wp.array(dtype=wp.float64),
    h_cold_in: wp.array(dtype=wp.float64),
    h_hot_0: wp.array2d(dtype=wp.float64),
    h_cold_0: wp.array2d(dtype=wp.float64),
):
    b = wp.tid()
    hh = h_hot_in[b]
    hc = h_cold_in[b]
    for j in range(n_nodes):
        h_hot_0[b, j] = hh
        h_cold_0[b, j] = hc


@wp.kernel
def hx_hot_sweep_kernel(
    n_cells: int,
    flow_mode: int,
    omega: wp.float64,
    m_hot: wp.array(dtype=wp.float64),
    m_cold: wp.array(dtype=wp.float64),
    h_hot_in: wp.array(dtype=wp.float64),
    length_m: wp.array(dtype=wp.float64),
    perimeter_m: wp.array(dtype=wp.float64),
    u_1p_W: wp.array(dtype=wp.float64),
    u_2p_W: wp.array(dtype=wp.float64),
    r_foul: wp.array(dtype=wp.float64),
    t_sat_h: wp.array(dtype=wp.float64),
    h_f_h: wp.array(dtype=wp.float64),
    h_g_h: wp.array(dtype=wp.float64),
    cp_lh: wp.array(dtype=wp.float64),
    cp_vh: wp.array(dtype=wp.float64),
    dh_h: wp.array(dtype=wp.float64),
    glide_h: wp.array(dtype=wp.float64),
    t_sat_c: wp.array(dtype=wp.float64),
    h_f_c: wp.array(dtype=wp.float64),
    h_g_c: wp.array(dtype=wp.float64),
    cp_lc: wp.array(dtype=wp.float64),
    cp_vc: wp.array(dtype=wp.float64),
    dh_c: wp.array(dtype=wp.float64),
    glide_c: wp.array(dtype=wp.float64),
    h_hot_prev: wp.array2d(dtype=wp.float64),
    h_cold_prev: wp.array2d(dtype=wp.float64),
    h_hot_next: wp.array2d(dtype=wp.float64),
):
    b = wp.tid()
    mh = m_hot[b]
    mc = m_cold[b]
    dA = (length_m[b] * perimeter_m[b]) / wp.float64(n_cells)
    one_minus_omega = wp.float64(1.0) - omega

    u1 = u_1p_W[b]
    u2 = u_2p_W[b]
    rf = r_foul[b]

    tsh = t_sat_h[b]
    hfh = h_f_h[b]
    hgh = h_g_h[b]
    cplh = cp_lh[b]
    cpvh = cp_vh[b]
    dhh = dh_h[b]
    glh = glide_h[b]

    tsc = t_sat_c[b]
    hfc = h_f_c[b]
    hgc = h_g_c[b]
    cplc = cp_lc[b]
    cpvc = cp_vc[b]
    dhc = dh_c[b]
    glc = glide_c[b]

    h_hot_next[b, 0] = h_hot_in[b]

    for j in range(n_cells):
        h_h_L = h_hot_next[b, j]
        if flow_mode == 1:
            h_c_cell_in = h_cold_prev[b, j + 1]
        else:
            h_c_cell_in = h_cold_prev[b, j]

        dq = cell_flux_hx(
            h_h_L,
            h_c_cell_in,
            flow_mode,
            mh,
            mc,
            dA,
            tsh,
            hfh,
            hgh,
            cplh,
            cpvh,
            dhh,
            glh,
            tsc,
            hfc,
            hgc,
            cplc,
            cpvc,
            dhc,
            glc,
            u1,
            u2,
            rf,
        )
        h_raw = h_h_L - dq / mh
        h_hot_next[b, j + 1] = omega * h_raw + one_minus_omega * h_hot_prev[b, j + 1]


@wp.kernel
def hx_cold_sweep_kernel(
    n_cells: int,
    flow_mode: int,
    omega: wp.float64,
    m_hot: wp.array(dtype=wp.float64),
    m_cold: wp.array(dtype=wp.float64),
    h_cold_in: wp.array(dtype=wp.float64),
    length_m: wp.array(dtype=wp.float64),
    perimeter_m: wp.array(dtype=wp.float64),
    u_1p_W: wp.array(dtype=wp.float64),
    u_2p_W: wp.array(dtype=wp.float64),
    r_foul: wp.array(dtype=wp.float64),
    t_sat_h: wp.array(dtype=wp.float64),
    h_f_h: wp.array(dtype=wp.float64),
    h_g_h: wp.array(dtype=wp.float64),
    cp_lh: wp.array(dtype=wp.float64),
    cp_vh: wp.array(dtype=wp.float64),
    dh_h: wp.array(dtype=wp.float64),
    glide_h: wp.array(dtype=wp.float64),
    t_sat_c: wp.array(dtype=wp.float64),
    h_f_c: wp.array(dtype=wp.float64),
    h_g_c: wp.array(dtype=wp.float64),
    cp_lc: wp.array(dtype=wp.float64),
    cp_vc: wp.array(dtype=wp.float64),
    dh_c: wp.array(dtype=wp.float64),
    glide_c: wp.array(dtype=wp.float64),
    h_hot_curr: wp.array2d(dtype=wp.float64),
    h_cold_prev: wp.array2d(dtype=wp.float64),
    h_cold_next: wp.array2d(dtype=wp.float64),
):
    b = wp.tid()
    mh = m_hot[b]
    mc = m_cold[b]
    dA = (length_m[b] * perimeter_m[b]) / wp.float64(n_cells)
    one_minus_omega = wp.float64(1.0) - omega

    u1 = u_1p_W[b]
    u2 = u_2p_W[b]
    rf = r_foul[b]

    tsh = t_sat_h[b]
    hfh = h_f_h[b]
    hgh = h_g_h[b]
    cplh = cp_lh[b]
    cpvh = cp_vh[b]
    dhh = dh_h[b]
    glh = glide_h[b]

    tsc = t_sat_c[b]
    hfc = h_f_c[b]
    hgc = h_g_c[b]
    cplc = cp_lc[b]
    cpvc = cp_vc[b]
    dhc = dh_c[b]
    glc = glide_c[b]

    if flow_mode == 1:
        h_cold_next[b, n_cells] = h_cold_in[b]
        for step in range(n_cells):
            j = n_cells - 1 - step
            h_h_cell_in = h_hot_curr[b, j]
            h_c_R = h_cold_next[b, j + 1]
            dq = cell_flux_hx(
                h_h_cell_in,
                h_c_R,
                flow_mode,
                mh,
                mc,
                dA,
                tsh,
                hfh,
                hgh,
                cplh,
                cpvh,
                dhh,
                glh,
                tsc,
                hfc,
                hgc,
                cplc,
                cpvc,
                dhc,
                glc,
                u1,
                u2,
                rf,
            )
            h_c_raw = h_c_R + dq / mc
            h_cold_next[b, j] = omega * h_c_raw + one_minus_omega * h_cold_prev[b, j]
    else:
        h_cold_next[b, 0] = h_cold_in[b]
        for j in range(n_cells):
            h_h_cell_in = h_hot_curr[b, j]
            h_c_L = h_cold_next[b, j]
            dq = cell_flux_hx(
                h_h_cell_in,
                h_c_L,
                flow_mode,
                mh,
                mc,
                dA,
                tsh,
                hfh,
                hgh,
                cplh,
                cpvh,
                dhh,
                glh,
                tsc,
                hfc,
                hgc,
                cplc,
                cpvc,
                dhc,
                glc,
                u1,
                u2,
                rf,
            )
            h_c_raw = h_c_L + dq / mc
            h_cold_next[b, j + 1] = omega * h_c_raw + one_minus_omega * h_cold_prev[b, j + 1]


@wp.kernel
def hx_profile_eval_kernel(
    n_cells: int,
    h_hot: wp.array2d(dtype=wp.float64),
    h_cold: wp.array2d(dtype=wp.float64),
    u_1p_W: wp.array(dtype=wp.float64),
    u_2p_W: wp.array(dtype=wp.float64),
    r_foul: wp.array(dtype=wp.float64),
    t_sat_h: wp.array(dtype=wp.float64),
    h_f_h: wp.array(dtype=wp.float64),
    h_g_h: wp.array(dtype=wp.float64),
    cp_lh: wp.array(dtype=wp.float64),
    cp_vh: wp.array(dtype=wp.float64),
    dh_h: wp.array(dtype=wp.float64),
    glide_h: wp.array(dtype=wp.float64),
    t_sat_c: wp.array(dtype=wp.float64),
    h_f_c: wp.array(dtype=wp.float64),
    h_g_c: wp.array(dtype=wp.float64),
    cp_lc: wp.array(dtype=wp.float64),
    cp_vc: wp.array(dtype=wp.float64),
    dh_c: wp.array(dtype=wp.float64),
    glide_c: wp.array(dtype=wp.float64),
    T_hot_out: wp.array2d(dtype=wp.float64),
    T_cold_out: wp.array2d(dtype=wp.float64),
    x_hot_out: wp.array2d(dtype=wp.float64),
    x_cold_out: wp.array2d(dtype=wp.float64),
    U_cell_W_out: wp.array2d(dtype=wp.float64),
):
    b = wp.tid()
    n_nodes = n_cells + 1
    half = wp.float64(0.5)
    for j in range(n_nodes):
        hh = h_hot[b, j]
        hc = h_cold[b, j]
        T_hot_out[b, j] = temp_from_h(
            hh, t_sat_h[b], h_f_h[b], h_g_h[b], cp_lh[b], cp_vh[b], dh_h[b], glide_h[b]
        )
        T_cold_out[b, j] = temp_from_h(
            hc, t_sat_c[b], h_f_c[b], h_g_c[b], cp_lc[b], cp_vc[b], dh_c[b], glide_c[b]
        )
        x_hot_out[b, j] = quality_smooth_01(hh, h_f_h[b], h_g_h[b])
        x_cold_out[b, j] = quality_smooth_01(hc, h_f_c[b], h_g_c[b])

    for j in range(n_cells):
        xmh = half * (x_hot_out[b, j] + x_hot_out[b, j + 1])
        xmc = half * (x_cold_out[b, j] + x_cold_out[b, j + 1])
        U_cell_W_out[b, j] = wp.float64(1000.0) * u_effective_kW_m2K(
            xmh, xmc, u_1p_W[b], u_2p_W[b], r_foul[b]
        )


@wp.kernel
def hx_observable_kernel(
    n_cells: int,
    flow_mode: int,
    metric_id: int,
    target_val: wp.float64,
    m_hot: wp.array(dtype=wp.float64),
    h_hot_in: wp.array(dtype=wp.float64),
    h_hot: wp.array2d(dtype=wp.float64),
    h_cold: wp.array2d(dtype=wp.float64),
    t_sat_h: wp.array(dtype=wp.float64),
    h_f_h: wp.array(dtype=wp.float64),
    h_g_h: wp.array(dtype=wp.float64),
    cp_lh: wp.array(dtype=wp.float64),
    cp_vh: wp.array(dtype=wp.float64),
    dh_h: wp.array(dtype=wp.float64),
    glide_h: wp.array(dtype=wp.float64),
    t_sat_c: wp.array(dtype=wp.float64),
    h_f_c: wp.array(dtype=wp.float64),
    h_g_c: wp.array(dtype=wp.float64),
    cp_lc: wp.array(dtype=wp.float64),
    cp_vc: wp.array(dtype=wp.float64),
    dh_c: wp.array(dtype=wp.float64),
    glide_c: wp.array(dtype=wp.float64),
    pred_out: wp.array(dtype=wp.float64),
    loss_out: wp.array(dtype=wp.float64),
):
    """Extract scalar observable & squared error for wp.Tape() backward pass.

    metric_id:
      0 -> T_hot_out_K
      1 -> T_cold_out_K
      2 -> quality_diff_leaky(h_hot_out)  (compare against quality_diff_leaky(h_target))
      3 -> duty_kW
    """
    b = wp.tid()
    hh_out = h_hot[b, n_cells]
    if flow_mode == 1:
        hc_out = h_cold[b, 0]
    else:
        hc_out = h_cold[b, n_cells]

    pred = wp.float64(0.0)
    if metric_id == 0:
        pred = temp_from_h(
            hh_out, t_sat_h[b], h_f_h[b], h_g_h[b], cp_lh[b], cp_vh[b], dh_h[b], glide_h[b]
        )
    elif metric_id == 1:
        pred = temp_from_h(
            hc_out, t_sat_c[b], h_f_c[b], h_g_c[b], cp_lc[b], cp_vc[b], dh_c[b], glide_c[b]
        )
    elif metric_id == 2:
        pred = quality_diff_leaky(hh_out, h_f_h[b], h_g_h[b])
    else:
        pred = m_hot[b] * (h_hot_in[b] - hh_out)

    pred_out[b] = pred
    diff = pred - target_val
    loss_out[b] = wp.float64(0.5) * diff * diff


# ---------------------------------------------------------------------------
# Public Pydantic Configs & Result Containers
# ---------------------------------------------------------------------------


class HXConfig(BaseModel):
    """Configuration for a 1D Multiphase Heat Exchanger simulation."""

    hot_species: str = "H2O"
    cold_species: str = "H2O"
    m_dot_hot: float = Field(default=0.5, gt=0.0)
    m_dot_cold: float = Field(default=2.5, gt=0.0)
    T_hot_in_K: float = Field(default=398.15, gt=10.0)
    P_hot_bar: float = Field(default=1.01325, gt=1e-4)
    x_hot_in: float | None = Field(default=None, ge=0.0, le=1.0)
    T_cold_in_K: float = Field(default=298.15, gt=10.0)
    P_cold_bar: float = Field(default=1.01325, gt=1e-4)
    x_cold_in: float | None = Field(default=None, ge=0.0, le=1.0)
    length_m: float = Field(default=6.0, gt=1e-4)
    perimeter_m: float = Field(default=1.2, gt=1e-4)
    area_m2: float | None = Field(default=None, gt=1e-4)
    flow_mode: Literal["counter_current", "co_current"] = "counter_current"
    u_1phase_W_m2K: float = Field(default=650.0, gt=1e-3)
    u_2phase_W_m2K: float = Field(default=2600.0, gt=1e-3)
    fouling_R_m2K_W: float = Field(default=0.0002, ge=0.0)
    single_phase_only: bool = False
    hot_cp_override_J_kgK: float | None = Field(default=None, gt=0.0)
    cold_cp_override_J_kgK: float | None = Field(default=None, gt=0.0)
    n_cells: int = Field(default=100, ge=10, le=500)
    n_sweeps: int = Field(default=130, ge=10, le=350)
    omega: float = Field(default=0.90, gt=0.1, le=1.0)

    def effective_perimeter_m(self) -> float:
        if self.area_m2 is not None:
            return float(self.area_m2) / float(self.length_m)
        return float(self.perimeter_m)

    def effective_area_m2(self) -> float:
        if self.area_m2 is not None:
            return float(self.area_m2)
        return float(self.length_m) * float(self.perimeter_m)


@dataclass
class HXResult:
    """Complete simulation output for a 1D Multiphase Heat Exchanger."""

    z_m: list[float]
    T_hot_K: list[float]
    T_hot_C: list[float]
    T_cold_K: list[float]
    T_cold_C: list[float]
    h_hot_J_kg: list[float]
    h_cold_J_kg: list[float]
    x_hot: list[float]
    x_cold: list[float]
    phase_hot: list[str]
    phase_cold: list[str]
    zones_hot: list[dict[str, Any]]
    U_W_m2K: list[float]
    Q_cum_kW: list[float]
    T_hot_out_K: float
    T_hot_out_C: float
    T_cold_out_K: float
    T_cold_out_C: float
    x_hot_out: float
    x_cold_out: float
    phase_hot_out: str
    phase_cold_out: str
    duty_W: float
    duty_kW: float
    Q_hot_W: float
    Q_cold_W: float
    energy_balance_rel_error: float
    min_approach_K: float
    pinch_z_m: float
    lmtd_K: float | None
    area_m2: float
    converged: bool
    sweeps: int
    device: str
    warnings: list[dict[str, str]] = field(default_factory=list)


@dataclass
class HXGoalSeekResult:
    """Result from wp.Tape() differentiable Goal-Seek on the Heat Exchanger."""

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
    hx_result: HXResult
    warnings: list[dict[str, str]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Internal Parameter Preparation & Kernel Execution
# ---------------------------------------------------------------------------


def _prepare_stream_thermo(
    species: str,
    T_in_K: float,
    P_bar: float,
    x_in: float | None,
    single_phase_only: bool,
    cp_override_J_kgK: float | None,
) -> dict[str, float]:
    """Prepare smooth enthalpy parameters in kJ/kg and kJ/(kg*K) for Warp kernels."""
    s = resolve_species(species)
    if single_phase_only or cp_override_J_kgK is not None:
        cp_val_J = cp_override_J_kgK if cp_override_J_kgK is not None else cp_liquid_J_kgK(s, T_in_K)
        cp_kJ = cp_val_J * 1e-3
        # Set saturation far above any physical temperature so T(h) = T_ref + h / cp_kJ linearly
        t_sat = 10000.0
        h_f = cp_kJ * (t_sat - 273.15)
        h_g = h_f + 1.0e5
        h_in = cp_kJ * (T_in_K - 273.15)
        return {
            "h_in": h_in,
            "t_sat": t_sat,
            "h_f": h_f,
            "h_g": h_g,
            "cp_l": cp_kJ,
            "cp_v": cp_kJ,
            "delta_h": 1.0,
            "eps_glide": 0.0,
        }

    t_sat, h_f_J, h_g_J, h_fg_J = saturation_enthalpies_J_kg(s, P_bar=P_bar, T_ref_K=273.15)
    cp_l_kJ = cp_liquid_J_kgK(s, 0.5 * (273.15 + t_sat)) * 1e-3
    cp_v_kJ = cp_vapor_J_kgK(s, max(T_in_K, t_sat)) * 1e-3
    h_in_J = specific_enthalpy_from_T_quality(
        s, T_K=T_in_K, P_bar=P_bar, vapor_quality=x_in, T_ref_K=273.15
    )
    h_f_kJ = h_f_J * 1e-3
    h_g_kJ = h_g_J * 1e-3
    h_fg_kJ = max(h_fg_J * 1e-3, 1.0)
    return {
        "h_in": h_in_J * 1e-3,
        "t_sat": t_sat,
        "h_f": h_f_kJ,
        "h_g": h_g_kJ,
        "cp_l": cp_l_kJ,
        "cp_v": cp_v_kJ,
        "delta_h": max(0.002 * h_fg_kJ, 0.2),
        "eps_glide": 0.01,
    }


def _phase_label_from_quality(x: float) -> str:
    if x <= 0.005:
        return "L"
    if x >= 0.995:
        return "V"
    return "2-Phase"


def _extract_phase_zones(z_m: list[float], x_arr: list[float], is_hot: bool) -> list[dict[str, Any]]:
    """Group axial profile into contiguous phase zones for UI plot shading."""
    if not z_m:
        return []
    labels = []
    for x in x_arr:
        if x <= 0.005:
            labels.append("Subcooled Liquid")
        elif x >= 0.995:
            labels.append("Superheated Vapor")
        else:
            labels.append("Condensing (2-Phase)" if is_hot else "Boiling (2-Phase)")
    zones: list[dict[str, Any]] = []
    start_idx = 0
    for i in range(1, len(labels)):
        if labels[i] != labels[start_idx]:
            zones.append({"label": labels[start_idx], "z_start": z_m[start_idx], "z_end": z_m[i]})
            start_idx = i
    zones.append({"label": labels[start_idx], "z_start": z_m[start_idx], "z_end": z_m[-1]})
    return zones


def _run_hx_forward_batch(
    configs: list[HXConfig],
    record_tape: bool = False,
    vary_param: str | None = None,
    metric_id: int = 0,
    target_val: float = 0.0,
) -> dict[str, Any]:
    """Execute batched 1D multiphase HX solver on Warp DEVICE (with optional SSA Tape)."""
    batch_size = len(configs)
    n_cells = configs[0].n_cells
    n_nodes = n_cells + 1
    n_sweeps = configs[0].n_sweeps
    omega = wp.float64(configs[0].omega)
    flow_mode_int = 1 if configs[0].flow_mode == "counter_current" else 0

    hot_params = [
        _prepare_stream_thermo(
            c.hot_species, c.T_hot_in_K, c.P_hot_bar, c.x_hot_in, c.single_phase_only, c.hot_cp_override_J_kgK
        )
        for c in configs
    ]
    cold_params = [
        _prepare_stream_thermo(
            c.cold_species, c.T_cold_in_K, c.P_cold_bar, c.x_cold_in, c.single_phase_only, c.cold_cp_override_J_kgK
        )
        for c in configs
    ]

    def arr(vals: list[float], req_grad: bool = False) -> wp.array:
        return wp.array(vals, dtype=wp.float64, device=DEVICE, requires_grad=req_grad)

    m_hot_wp = arr([c.m_dot_hot for c in configs], req_grad=(vary_param == "m_dot_hot"))
    m_cold_wp = arr([c.m_dot_cold for c in configs], req_grad=(vary_param == "m_dot_cold"))
    length_wp = arr([c.length_m for c in configs], req_grad=(vary_param == "length_m"))
    perim_wp = arr([c.effective_perimeter_m() for c in configs], req_grad=(vary_param == "area_m2"))
    u1_wp = arr([c.u_1phase_W_m2K for c in configs])
    u2_wp = arr([c.u_2phase_W_m2K for c in configs])
    rf_wp = arr([c.fouling_R_m2K_W for c in configs])

    h_hot_in_wp = arr([p["h_in"] for p in hot_params])
    t_sat_h_wp = arr([p["t_sat"] for p in hot_params])
    h_f_h_wp = arr([p["h_f"] for p in hot_params])
    h_g_h_wp = arr([p["h_g"] for p in hot_params])
    cp_lh_wp = arr([p["cp_l"] for p in hot_params])
    cp_vh_wp = arr([p["cp_v"] for p in hot_params])
    dh_h_wp = arr([p["delta_h"] for p in hot_params])
    gl_h_wp = arr([p["eps_glide"] for p in hot_params])

    h_cold_in_wp = arr([p["h_in"] for p in cold_params])
    t_sat_c_wp = arr([p["t_sat"] for p in cold_params])
    h_f_c_wp = arr([p["h_f"] for p in cold_params])
    h_g_c_wp = arr([p["h_g"] for p in cold_params])
    cp_lc_wp = arr([p["cp_l"] for p in cold_params])
    cp_vc_wp = arr([p["cp_v"] for p in cold_params])
    dh_c_wp = arr([p["delta_h"] for p in cold_params])
    gl_c_wp = arr([p["eps_glide"] for p in cold_params])

    req_state_grad = record_tape
    if record_tape:
        # Strict SSA buffer chain so wp.Tape() never sees an overwritten array element
        h_hot_bufs = [
            wp.zeros((batch_size, n_nodes), dtype=wp.float64, device=DEVICE, requires_grad=True)
            for _ in range(n_sweeps + 1)
        ]
        h_cold_bufs = [
            wp.zeros((batch_size, n_nodes), dtype=wp.float64, device=DEVICE, requires_grad=True)
            for _ in range(n_sweeps + 1)
        ]
    else:
        hh_a = wp.zeros((batch_size, n_nodes), dtype=wp.float64, device=DEVICE)
        hh_b = wp.zeros((batch_size, n_nodes), dtype=wp.float64, device=DEVICE)
        hc_a = wp.zeros((batch_size, n_nodes), dtype=wp.float64, device=DEVICE)
        hc_b = wp.zeros((batch_size, n_nodes), dtype=wp.float64, device=DEVICE)
        h_hot_bufs = [hh_a, hh_b]
        h_cold_bufs = [hc_a, hc_b]

    pred_wp = wp.zeros(batch_size, dtype=wp.float64, device=DEVICE, requires_grad=req_state_grad)
    loss_wp = wp.zeros(batch_size, dtype=wp.float64, device=DEVICE, requires_grad=req_state_grad)

    tape = wp.Tape() if record_tape else None

    def _run_kernels() -> tuple[wp.array, wp.array]:
        wp.launch(
            hx_init_kernel,
            dim=batch_size,
            inputs=[n_nodes, h_hot_in_wp, h_cold_in_wp, h_hot_bufs[0], h_cold_bufs[0]],
            device=DEVICE,
        )
        for s_idx in range(n_sweeps):
            if record_tape:
                hh_prev = h_hot_bufs[s_idx]
                hh_next = h_hot_bufs[s_idx + 1]
                hc_prev = h_cold_bufs[s_idx]
                hc_next = h_cold_bufs[s_idx + 1]
            else:
                hh_prev = h_hot_bufs[s_idx % 2]
                hh_next = h_hot_bufs[(s_idx + 1) % 2]
                hc_prev = h_cold_bufs[s_idx % 2]
                hc_next = h_cold_bufs[(s_idx + 1) % 2]

            wp.launch(
                hx_hot_sweep_kernel,
                dim=batch_size,
                inputs=[
                    n_cells,
                    flow_mode_int,
                    omega,
                    m_hot_wp,
                    m_cold_wp,
                    h_hot_in_wp,
                    length_wp,
                    perim_wp,
                    u1_wp,
                    u2_wp,
                    rf_wp,
                    t_sat_h_wp,
                    h_f_h_wp,
                    h_g_h_wp,
                    cp_lh_wp,
                    cp_vh_wp,
                    dh_h_wp,
                    gl_h_wp,
                    t_sat_c_wp,
                    h_f_c_wp,
                    h_g_c_wp,
                    cp_lc_wp,
                    cp_vc_wp,
                    dh_c_wp,
                    gl_c_wp,
                    hh_prev,
                    hc_prev,
                    hh_next,
                ],
                device=DEVICE,
            )
            wp.launch(
                hx_cold_sweep_kernel,
                dim=batch_size,
                inputs=[
                    n_cells,
                    flow_mode_int,
                    omega,
                    m_hot_wp,
                    m_cold_wp,
                    h_cold_in_wp,
                    length_m_wp := length_wp,
                    perim_wp,
                    u1_wp,
                    u2_wp,
                    rf_wp,
                    t_sat_h_wp,
                    h_f_h_wp,
                    h_g_h_wp,
                    cp_lh_wp,
                    cp_vh_wp,
                    dh_h_wp,
                    gl_h_wp,
                    t_sat_c_wp,
                    h_f_c_wp,
                    h_g_c_wp,
                    cp_lc_wp,
                    cp_vc_wp,
                    dh_c_wp,
                    gl_c_wp,
                    hh_next,
                    hc_prev,
                    hc_next,
                ],
                device=DEVICE,
            )
            _ = length_m_wp

        hh_final = h_hot_bufs[n_sweeps] if record_tape else h_hot_bufs[n_sweeps % 2]
        hc_final = h_cold_bufs[n_sweeps] if record_tape else h_cold_bufs[n_sweeps % 2]

        if record_tape:
            wp.launch(
                hx_observable_kernel,
                dim=batch_size,
                inputs=[
                    n_cells,
                    flow_mode_int,
                    metric_id,
                    wp.float64(target_val),
                    m_hot_wp,
                    h_hot_in_wp,
                    hh_final,
                    hc_final,
                    t_sat_h_wp,
                    h_f_h_wp,
                    h_g_h_wp,
                    cp_lh_wp,
                    cp_vh_wp,
                    dh_h_wp,
                    gl_h_wp,
                    t_sat_c_wp,
                    h_f_c_wp,
                    h_g_c_wp,
                    cp_lc_wp,
                    cp_vc_wp,
                    dh_c_wp,
                    gl_c_wp,
                    pred_wp,
                    loss_wp,
                ],
                device=DEVICE,
            )
        return hh_final, hc_final

    if tape is not None:
        with tape:
            hh_final, hc_final = _run_kernels()
    else:
        hh_final, hc_final = _run_kernels()

    T_hot_wp = wp.zeros((batch_size, n_nodes), dtype=wp.float64, device=DEVICE)
    T_cold_wp = wp.zeros((batch_size, n_nodes), dtype=wp.float64, device=DEVICE)
    x_hot_wp = wp.zeros((batch_size, n_nodes), dtype=wp.float64, device=DEVICE)
    x_cold_wp = wp.zeros((batch_size, n_nodes), dtype=wp.float64, device=DEVICE)
    U_cell_wp = wp.zeros((batch_size, n_cells), dtype=wp.float64, device=DEVICE)

    wp.launch(
        hx_profile_eval_kernel,
        dim=batch_size,
        inputs=[
            n_cells,
            hh_final,
            hc_final,
            u1_wp,
            u2_wp,
            rf_wp,
            t_sat_h_wp,
            h_f_h_wp,
            h_g_h_wp,
            cp_lh_wp,
            cp_vh_wp,
            dh_h_wp,
            gl_h_wp,
            t_sat_c_wp,
            h_f_c_wp,
            h_g_c_wp,
            cp_lc_wp,
            cp_vc_wp,
            dh_c_wp,
            gl_c_wp,
            T_hot_wp,
            T_cold_wp,
            x_hot_wp,
            x_cold_wp,
            U_cell_wp,
        ],
        device=DEVICE,
    )

    return {
        "tape": tape,
        "pred_wp": pred_wp,
        "loss_wp": loss_wp,
        "m_hot_wp": m_hot_wp,
        "m_cold_wp": m_cold_wp,
        "length_wp": length_wp,
        "perim_wp": perim_wp,
        "hot_params": hot_params,
        "cold_params": cold_params,
        "h_hot_np": hh_final.numpy(),
        "h_cold_np": hc_final.numpy(),
        "T_hot_np": T_hot_wp.numpy(),
        "T_cold_np": T_cold_wp.numpy(),
        "x_hot_np": x_hot_wp.numpy(),
        "x_cold_np": x_cold_wp.numpy(),
        "U_cell_np": U_cell_wp.numpy(),
    }


def _build_hx_result(config: HXConfig, batch_out: dict[str, Any], idx: int = 0) -> HXResult:
    """Convert raw Warp numpy buffers at batch index idx into an HXResult."""
    n_cells = config.n_cells
    z_m = np.linspace(0.0, config.length_m, n_cells + 1).tolist()

    hh_kJ = batch_out["h_hot_np"][idx]
    hc_kJ = batch_out["h_cold_np"][idx]
    T_hot_K = batch_out["T_hot_np"][idx]
    T_cold_K = batch_out["T_cold_np"][idx]
    x_hot = batch_out["x_hot_np"][idx]
    x_cold = batch_out["x_cold_np"][idx]
    U_W = batch_out["U_cell_np"][idx]

    Q_hot_kW = config.m_dot_hot * float(hh_kJ[0] - hh_kJ[-1])
    if config.flow_mode == "counter_current":
        T_cold_out_K = float(T_cold_K[0])
        x_cold_out = float(x_cold[0])
        Q_cold_kW = config.m_dot_cold * float(hc_kJ[0] - hc_kJ[-1])
    else:
        T_cold_out_K = float(T_cold_K[-1])
        x_cold_out = float(x_cold[-1])
        Q_cold_kW = config.m_dot_cold * float(hc_kJ[-1] - hc_kJ[0])

    T_hot_out_K = float(T_hot_K[-1])
    x_hot_out = float(x_hot[-1])

    q_scale = max(abs(Q_hot_kW), abs(Q_cold_kW), 1e-6)
    rel_err = abs(Q_hot_kW - Q_cold_kW) / q_scale
    duty_kW = 0.5 * (Q_hot_kW + Q_cold_kW)

    Q_cum_kW = (config.m_dot_hot * (hh_kJ[0] - hh_kJ)).tolist()

    dt_arr = T_hot_K - T_cold_K
    min_idx = int(np.argmin(dt_arr))
    min_approach = float(dt_arr[min_idx])
    pinch_z = float(z_m[min_idx])

    dt1 = float(T_hot_K[0] - T_cold_K[0])
    dt2 = float(T_hot_K[-1] - T_cold_K[-1])
    lmtd_K: float | None = None
    if dt1 > 1e-6 and dt2 > 1e-6:
        if abs(dt1 - dt2) < 1e-6:
            lmtd_K = 0.5 * (dt1 + dt2)
        else:
            lmtd_K = (dt1 - dt2) / math.log(dt1 / dt2)

    warnings: list[dict[str, str]] = []
    if min_approach <= 0.0:
        warnings.append(
            {
                "code": "HX_TEMP_CROSS",
                "severity": "error",
                "message": (
                    f"Thermodynamic temperature cross detected (min approach = {min_approach:.2f} K "
                    f"at z = {pinch_z:.2f} m)."
                ),
            }
        )
    elif min_approach < 3.0:
        warnings.append(
            {
                "code": "HX_TIGHT_PINCH",
                "severity": "warning",
                "message": (
                    f"Tight thermal pinch detected (min approach = {min_approach:.2f} K "
                    f"at z = {pinch_z:.2f} m < 3.0 K)."
                ),
            }
        )

    if rel_err >= 1e-3:
        warnings.append(
            {
                "code": "HX_ENERGY_IMBALANCE",
                "severity": "warning",
                "message": f"Energy balance closure relative error {rel_err:.2e} exceeds 1e-3.",
            }
        )

    x_hot_list = x_hot.tolist()
    x_cold_list = x_cold.tolist()

    return HXResult(
        z_m=z_m,
        T_hot_K=T_hot_K.tolist(),
        T_hot_C=(T_hot_K - 273.15).tolist(),
        T_cold_K=T_cold_K.tolist(),
        T_cold_C=(T_cold_K - 273.15).tolist(),
        h_hot_J_kg=(hh_kJ * 1000.0).tolist(),
        h_cold_J_kg=(hc_kJ * 1000.0).tolist(),
        x_hot=x_hot_list,
        x_cold=x_cold_list,
        phase_hot=[_phase_label_from_quality(v) for v in x_hot_list],
        phase_cold=[_phase_label_from_quality(v) for v in x_cold_list],
        zones_hot=_extract_phase_zones(z_m, x_hot_list, is_hot=True),
        U_W_m2K=U_W.tolist(),
        Q_cum_kW=Q_cum_kW,
        T_hot_out_K=T_hot_out_K,
        T_hot_out_C=T_hot_out_K - 273.15,
        T_cold_out_K=T_cold_out_K,
        T_cold_out_C=T_cold_out_K - 273.15,
        x_hot_out=x_hot_out,
        x_cold_out=x_cold_out,
        phase_hot_out=_phase_label_from_quality(x_hot_out),
        phase_cold_out=_phase_label_from_quality(x_cold_out),
        duty_W=duty_kW * 1000.0,
        duty_kW=duty_kW,
        Q_hot_W=Q_hot_kW * 1000.0,
        Q_cold_W=Q_cold_kW * 1000.0,
        energy_balance_rel_error=rel_err,
        min_approach_K=min_approach,
        pinch_z_m=pinch_z,
        lmtd_K=lmtd_K,
        area_m2=config.effective_area_m2(),
        converged=rel_err < 1e-3,
        sweeps=config.n_sweeps,
        device=DEVICE,
        warnings=warnings,
    )


def solve_hx(config: HXConfig) -> HXResult:
    """Solve a single 1D Multiphase Heat Exchanger on Warp DEVICE."""
    batch_out = _run_hx_forward_batch([config], record_tape=False)
    return _build_hx_result(config, batch_out, idx=0)


def solve_hx_batch(configs: list[HXConfig]) -> list[HXResult]:
    """Solve a batch of B Heat Exchanger designs in parallel on GPU/CPU."""
    if not configs:
        return []
    batch_out = _run_hx_forward_batch(configs, record_tape=False)
    return [_build_hx_result(cfg, batch_out, idx=i) for i, cfg in enumerate(configs)]


# ---------------------------------------------------------------------------
# wp.Tape() Differentiable Sensitivity & Goal-Seek Optimizer
# ---------------------------------------------------------------------------


_HX_METRIC_MAP = {
    "T_hot_out_K": 0,
    "T_hot_out_C": 0,
    "T_cold_out_K": 1,
    "T_cold_out_C": 1,
    "x_hot_out": 2,
    "duty_kW": 3,
}


def compute_hx_sensitivity_wp(
    config: HXConfig,
    vary_param: Literal["length_m", "m_dot_cold", "area_m2"],
    target_metric: Literal["T_hot_out_K", "T_hot_out_C", "T_cold_out_K", "T_cold_out_C", "x_hot_out", "duty_kW"],
    target_value: float = 0.0,
) -> tuple[float, float, float, HXResult]:
    """Run taped HX forward + wp.Tape().backward() to get exact adjoint sensitivity.

    Returns (metric_value_for_user, surrogate_pred, d_surrogate_d_param, hx_result).
    """
    if target_metric not in _HX_METRIC_MAP:
        raise ValueError(f"Unsupported HX target_metric: {target_metric!r}")
    metric_id = _HX_METRIC_MAP[target_metric]

    # Convert Celsius targets to Kelvin internally; convert quality target to leaky surrogate zero
    if target_metric in ("T_hot_out_C", "T_cold_out_C"):
        internal_target = float(target_value) + 273.15
    elif target_metric == "x_hot_out":
        hp = _prepare_stream_thermo(
            config.hot_species,
            config.T_hot_in_K,
            config.P_hot_bar,
            config.x_hot_in,
            config.single_phase_only,
            config.hot_cp_override_J_kgK,
        )
        h_target = hp["h_f"] + min(max(float(target_value), 0.0), 1.0) * (hp["h_g"] - hp["h_f"])
        xi = (h_target - hp["h_f"]) / max(hp["h_g"] - hp["h_f"], 1e-6)
        leak = 0.15
        d = 0.003
        sp0 = (max(xi, 0.0) + d * math.log1p(math.exp(-abs(xi) / d))) - d * math.log(2.0)
        sp1 = max(xi - 1.0, 0.0) + d * math.log1p(math.exp(-abs(xi - 1.0) / d))
        internal_target = leak * xi + (1.0 - leak) * (sp0 - sp1)
    else:
        internal_target = float(target_value)

    out = _run_hx_forward_batch(
        [config],
        record_tape=True,
        vary_param=vary_param,
        metric_id=metric_id,
        target_val=internal_target,
    )
    tape: wp.Tape = out["tape"]
    pred_wp: wp.array = out["pred_wp"]

    # Backpropagate pred_wp directly to obtain d(surrogate)/d(vary_param)
    tape.backward(loss=pred_wp)

    if vary_param == "length_m":
        grad_val = float(out["length_wp"].grad.numpy()[0])
    elif vary_param == "m_dot_cold":
        grad_val = float(out["m_cold_wp"].grad.numpy()[0])
    elif vary_param == "area_m2":
        # area = length_m * perimeter_m; we marked perim_wp requires_grad=True so d/dA = (1/L) * d/dP
        grad_val = float(out["perim_wp"].grad.numpy()[0]) / config.length_m
    else:
        raise ValueError(f"Unsupported HX vary_param: {vary_param!r}")

    tape.zero()
    hx_res = _build_hx_result(config, out, idx=0)
    pred_surrogate = float(pred_wp.numpy()[0])

    if target_metric == "T_hot_out_K":
        user_val = hx_res.T_hot_out_K
    elif target_metric == "T_hot_out_C":
        user_val = hx_res.T_hot_out_C
    elif target_metric == "T_cold_out_K":
        user_val = hx_res.T_cold_out_K
    elif target_metric == "T_cold_out_C":
        user_val = hx_res.T_cold_out_C
    elif target_metric == "x_hot_out":
        user_val = hx_res.x_hot_out
    else:
        user_val = hx_res.duty_kW

    return user_val, pred_surrogate - internal_target, grad_val, hx_res


def goal_seek_hx(
    config: HXConfig,
    vary_param: Literal["length_m", "m_dot_cold", "area_m2"],
    target_metric: Literal["T_hot_out_K", "T_hot_out_C", "T_cold_out_K", "T_cold_out_C", "x_hot_out", "duty_kW"],
    target_value: float,
    bounds: tuple[float, float] | None = None,
    tol_rel: float = 1e-3,
    max_iter: int = 25,
) -> HXGoalSeekResult:
    """Solve inverse HX design problem using wp.Tape() adjoint gradients + damped Gauss-Newton."""
    if bounds is None:
        if vary_param == "length_m":
            bounds = (0.1, 100.0)
        elif vary_param == "m_dot_cold":
            bounds = (0.02, 100.0)
        else:
            bounds = (0.1, 500.0)

    lo, hi = float(bounds[0]), float(bounds[1])
    initial_param = getattr(config, vary_param)
    if initial_param is None and vary_param == "area_m2":
        initial_param = config.effective_area_m2()
    theta = min(max(float(initial_param), lo), hi)

    extra_warnings: list[dict[str, str]] = []
    # Quick Second-Law feasibility pre-check
    if target_metric in ("T_hot_out_K", "T_hot_out_C"):
        t_req_K = target_value + (273.15 if target_metric == "T_hot_out_C" else 0.0)
        if t_req_K <= config.T_cold_in_K and config.T_hot_in_K > config.T_cold_in_K:
            extra_warnings.append(
                {
                    "code": "HX_INFEASIBLE_TARGET",
                    "severity": "error",
                    "message": (
                        f"Requested T_hot_out ({t_req_K:.2f} K) is at or below cold inlet "
                        f"temperature ({config.T_cold_in_K:.2f} K); violates Second Law."
                    ),
                }
            )

    history: list[dict[str, float]] = []
    best_theta = theta
    best_res: HXResult | None = None
    best_user_val = 0.0
    best_abs_err = float("inf")
    converged = False

    def _with_theta(val: float) -> HXConfig:
        updates: dict[str, Any] = {vary_param: val}
        if vary_param == "length_m" and config.area_m2 is not None:
            # Keep perimeter constant when solving for length_m
            updates["perimeter_m"] = config.effective_perimeter_m()
            updates["area_m2"] = None
        return config.model_copy(update=updates)

    for it in range(max_iter):
        cfg_i = _with_theta(theta)
        user_val, residual, grad, hx_res = compute_hx_sensitivity_wp(
            cfg_i, vary_param=vary_param, target_metric=target_metric, target_value=target_value
        )

        # Evaluate relative error in physical target units
        if target_metric in ("T_hot_out_K", "T_cold_out_K"):
            scale = max(abs(target_value), 1.0)
            abs_err = abs(user_val - target_value)
        elif target_metric in ("T_hot_out_C", "T_cold_out_C"):
            scale = max(abs(target_value) + 273.15, 1.0)
            abs_err = abs(user_val - target_value)
        elif target_metric == "x_hot_out":
            scale = 1.0
            abs_err = abs(residual)
        else:
            scale = max(abs(target_value), 1.0)
            abs_err = abs(user_val - target_value)

        rel_err = abs_err / scale
        history.append({"iter": float(it), "param": theta, "achieved": user_val, "rel_error": rel_err})

        if abs_err < best_abs_err:
            best_abs_err = abs_err
            best_theta = theta
            best_res = hx_res
            best_user_val = user_val

        if rel_err <= tol_rel and (target_metric != "x_hot_out" or abs(user_val - target_value) <= tol_rel):
            converged = True
            break

        if abs(grad) < 1e-12 or math.isnan(grad):
            break

        raw_step = -residual / grad
        # Trust-region cap to keep parameter positive and stable across phase boundaries
        max_step = 0.65 * theta
        step = max(min(raw_step, max_step), -max_step)

        # Backtracking line search on squared surrogate residual
        accepted = False
        alpha = 1.0
        for _ls in range(8):
            cand = min(max(theta + alpha * step, lo), hi)
            if abs(cand - theta) < 1e-12:
                alpha *= 0.5
                continue
            cand_cfg = _with_theta(cand)
            _, cand_res, _, _ = compute_hx_sensitivity_wp(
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
    final_rel_err = abs(best_user_val - target_value) / (
        1.0
        if target_metric == "x_hot_out"
        else max(abs(target_value) + (273.15 if target_metric.endswith("_C") else 0.0), 1.0)
    )
    did_converge = converged or (final_rel_err <= tol_rel)
    if not did_converge:
        extra_warnings.append(
            {
                "code": "HX_GOALSEEK_UNCONVERGED",
                "severity": "warning",
                "message": (
                    f"Goal-Seek reached {best_user_val:.3f} (target {target_value:.3f}) "
                    f"within bounds [{lo}, {hi}] — check for thermodynamic pinch or parameter bounds."
                ),
            }
        )
    all_warnings = extra_warnings + best_res.warnings
    return HXGoalSeekResult(
        converged=did_converge,
        vary_param=vary_param,
        target_metric=target_metric,
        target_value=target_value,
        achieved_value=best_user_val,
        initial_param_value=float(initial_param),
        optimal_param_value=best_theta,
        rel_error=final_rel_err,
        iterations=len(history),
        history=history,
        hx_result=best_res,
        warnings=all_warnings,
    )
