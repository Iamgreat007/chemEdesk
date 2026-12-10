"""Analytical and autodiff verification suite for chemEdesk Warp physics engines."""

from __future__ import annotations

import math

import pytest

from src.thermo import (
    SPECIES_ORDER,
    cp_liquid_J_kgK,
    gas_liquid_equilibrium_m,
    h_fg_J_kg,
    lle_distribution_params,
    mass_to_mol_fractions,
    mol_to_mass_fractions,
    p_sat_bar,
    resolve_species,
    t_sat_K,
)
from src.warp_hx import (
    HXConfig,
    compute_hx_sensitivity_wp,
    goal_seek_hx,
    solve_hx,
    solve_hx_batch,
)
from src.warp_mt import (
    MTConfig,
    analytical_colburn_ntu_recovery,
    analytical_kremser_recovery,
    compute_mt_sensitivity_wp,
    goal_seek_mt,
    solve_mt,
    solve_mt_batch,
)
from src.warp_runtime import DEVICE


def test_thermo_database_completeness():
    """All 13 curated species resolve cleanly and satisfy baseline physical checks."""
    assert len(SPECIES_ORDER) == 13
    expected_ids = {
        "H2O",
        "N2",
        "O2",
        "CO2",
        "NH3",
        "CH4",
        "CO",
        "H2",
        "CH3OH",
        "C2H5OH",
        "CH3COOH",
        "C5H5N",
        "C6H5Cl",
    }
    assert set(SPECIES_ORDER) == expected_ids

    for alias, target in [
        ("steam", "H2O"),
        ("Water/Steam", "H2O"),
        ("methanol", "CH3OH"),
        ("Acetic Acid", "CH3COOH"),
        ("pyridine", "C5H5N"),
        ("chlorobenzene", "C6H5Cl"),
    ]:
        assert resolve_species(alias).id == target

    # Water normal boiling point and latent heat accuracy
    t_boil_water = t_sat_K("H2O", 1.01325)
    assert abs(t_boil_water - 373.15) < 0.25
    assert abs(p_sat_bar("H2O", 373.15) - 1.01325) < 0.02
    assert 2.20e6 < h_fg_J_kg("H2O", P_bar=1.01325) < 2.30e6

    # Gas-liquid Henry and Liquid-Liquid distribution checks
    m_co2 = gas_liquid_equilibrium_m("CO2", T_K=298.15, P_bar=20.0)
    assert m_co2 > 0.0
    lle = lle_distribution_params("C5H5N", "C6H5Cl", "H2O", T_K=298.15)
    assert lle["K_D"] > 0.0 and lle["m_eq"] > 0.0

    # Mole <-> mass fraction round-trip
    z_in = {"CO": 0.25, "H2": 0.55, "CH3OH": 0.15, "N2": 0.05}
    w = mol_to_mass_fractions(z_in)
    z_back = mass_to_mol_fractions(w)
    for k, v in z_in.items():
        assert abs(z_back[k] - v) < 1e-12


@pytest.mark.parametrize(
    "m_hot,m_cold,cp_h,cp_c,u_val",
    [
        (1.0, 2.0, 4186.0, 4186.0, 800.0),   # Cr = 0.5
        (1.5, 2.0, 4186.0, 4186.0, 1200.0),  # Cr = 0.75
        (1.2, 1.2, 4186.0, 4186.0, 950.0),   # Balanced Cr = 1.0
    ],
)
def test_single_phase_countercurrent_lmtd(m_hot, m_cold, cp_h, cp_c, u_val):
    """Single-phase counter-current HX must match analytical LMTD / eps-NTU within 0.5%."""
    cfg = HXConfig(
        hot_species="H2O",
        cold_species="H2O",
        m_dot_hot=m_hot,
        m_dot_cold=m_cold,
        T_hot_in_K=363.15,
        T_cold_in_K=293.15,
        length_m=5.0,
        perimeter_m=1.2,
        flow_mode="counter_current",
        u_1phase_W_m2K=u_val,
        u_2phase_W_m2K=u_val,
        fouling_R_m2K_W=0.0,
        single_phase_only=True,
        hot_cp_override_J_kgK=cp_h,
        cold_cp_override_J_kgK=cp_c,
        n_cells=100,
    )
    res = solve_hx(cfg)
    assert res.energy_balance_rel_error < 1e-4

    # Analytical epsilon-NTU (equivalent to exact LMTD)
    C_h = m_hot * cp_h
    C_c = m_cold * cp_c
    C_min = min(C_h, C_c)
    C_max = max(C_h, C_c)
    C_r = C_min / C_max
    area = cfg.effective_area_m2()
    ntu = (u_val * area) / C_min
    if abs(C_r - 1.0) < 1e-9:
        eps = ntu / (1.0 + ntu)
    else:
        exp_term = math.exp(-ntu * (1.0 - C_r))
        eps = (1.0 - exp_term) / (1.0 - C_r * exp_term)

    Q_exact_W = eps * C_min * (cfg.T_hot_in_K - cfg.T_cold_in_K)
    T_h_out_exact = cfg.T_hot_in_K - Q_exact_W / C_h
    T_c_out_exact = cfg.T_cold_in_K + Q_exact_W / C_c

    duty_rel_err = abs(res.duty_W - Q_exact_W) / Q_exact_W
    assert duty_rel_err < 0.005  # < 0.5%
    assert abs(res.T_hot_out_K - T_h_out_exact) < 0.15
    assert abs(res.T_cold_out_K - T_c_out_exact) < 0.15


def test_multiphase_condensing_and_boiling_hx():
    """Multiphase condensing (x: 1 -> 0) and boiling HX obey smooth transitions and energy balance."""
    # 1. Superheated steam desuperheating -> condensing -> subcooling
    cfg_cond = HXConfig(
        hot_species="H2O",
        cold_species="H2O",
        m_dot_hot=0.25,
        m_dot_cold=4.0,
        T_hot_in_K=398.15,  # 125 C superheated steam at 1.013 bar
        P_hot_bar=1.01325,
        T_cold_in_K=298.15,  # 25 C cooling water
        P_cold_bar=2.5,
        length_m=8.0,
        perimeter_m=1.6,
        flow_mode="counter_current",
        u_1phase_W_m2K=650.0,
        u_2phase_W_m2K=2600.0,
        fouling_R_m2K_W=0.0002,
        n_cells=100,
    )
    res_cond = solve_hx(cfg_cond)
    assert res_cond.energy_balance_rel_error < 1e-3
    assert res_cond.x_hot[0] >= 0.99
    assert res_cond.x_hot_out <= 0.01
    assert res_cond.T_hot_out_K < 350.0  # subcooled below saturation
    # Monotonic temperature & enthalpy profiles along hot stream
    assert all(res_cond.h_hot_J_kg[i] >= res_cond.h_hot_J_kg[i + 1] - 1e-6 for i in range(len(res_cond.h_hot_J_kg) - 1))
    # Two-phase zone HTC enhancement must lift peak U above single-phase U
    assert max(res_cond.U_W_m2K) > 1.8 * min(res_cond.U_W_m2K)
    assert len(res_cond.zones_hot) >= 2

    # Fouling guardrail effect: higher fouling reduces heat duty
    res_fouled = solve_hx(cfg_cond.model_copy(update={"fouling_R_m2K_W": 0.0015}))
    assert res_fouled.duty_W < res_cond.duty_W

    # 2. Boiling cold water (x: 0.0 -> two-phase / vapor) heated by pressurized hot water
    cfg_boil = HXConfig(
        hot_species="H2O",
        cold_species="H2O",
        m_dot_hot=3.0,
        m_dot_cold=0.35,
        T_hot_in_K=455.0,
        P_hot_bar=20.0,
        T_cold_in_K=355.0,
        P_cold_bar=1.01325,
        length_m=6.0,
        perimeter_m=1.5,
        flow_mode="counter_current",
        u_1phase_W_m2K=700.0,
        u_2phase_W_m2K=2800.0,
        fouling_R_m2K_W=0.0001,
        n_cells=100,
    )
    res_boil = solve_hx(cfg_boil)
    assert res_boil.energy_balance_rel_error < 1e-3
    assert res_boil.x_cold[-1] <= 0.01  # cold enters subcooled at z=L
    assert res_boil.x_cold_out > 0.5     # exits boiled at z=0

    # 3. Tight pinch warning detection
    cfg_pinch = HXConfig(
        hot_species="H2O",
        cold_species="H2O",
        m_dot_hot=1.0,
        m_dot_cold=1.0,
        T_hot_in_K=360.0,
        T_cold_in_K=295.0,
        length_m=20.0,
        perimeter_m=3.0,
        u_1phase_W_m2K=2500.0,
        u_2phase_W_m2K=2500.0,
        single_phase_only=True,
        hot_cp_override_J_kgK=4186.0,
        cold_cp_override_J_kgK=4186.0,
        n_cells=100,
        n_sweeps=120,
    )
    res_pinch = solve_hx(cfg_pinch)
    assert any(w["code"] in ("HX_TIGHT_PINCH", "HX_TEMP_CROSS") for w in res_pinch.warnings)


@pytest.mark.parametrize(
    "mode,solute,carrier,solvent,f1,f2,m_eq,k1a",
    [
        ("absorption", "CO2", "N2", "H2O", 0.12, 0.27, 1.5, 0.08),      # lambda = 0.667 (A = 1.5)
        ("absorption", "CO2", "N2", "H2O", 0.12, 0.18, 1.5, 0.08),      # lambda = 1.0   (A = 1.0)
        ("extraction", "C5H5N", "C6H5Cl", "H2O", 0.10, 0.06, 0.75, 0.06),  # lambda = 1.25 (A = 0.8)
    ],
)
def test_linear_kremser_ntu_mass_transfer(mode, solute, carrier, solvent, f1, f2, m_eq, k1a):
    """Linear counter-current absorption/extraction matches analytical Kremser/NTU within 0.5%."""
    cfg = MTConfig(
        mode=mode,
        solute=solute,
        phase1_carrier=carrier,
        phase2_solvent=solvent,
        phase1_flow=f1,
        solvent_flow=f2,
        C1_in=12.0,
        C2_in=0.0,
        height_m=6.0,
        diameter_m=0.8,
        k1a_s=k1a,
        D_ax1_m2_s=0.0,
        D_ax2_m2_s=0.0,
        m_eq=m_eq,
        isotherm_type="linear",
        n_cells=80,
    )
    res = solve_mt(cfg)
    assert res.mass_balance_rel_error < 1e-4

    r_colburn = analytical_colburn_ntu_recovery(res.ntu_o1, res.stripping_factor_lambda) * 100.0
    r_kremser = analytical_kremser_recovery(res.equivalent_stages, res.stripping_factor_lambda) * 100.0
    assert abs(res.removal_pct - r_colburn) < 0.5
    assert abs(res.removal_pct - r_kremser) < 0.5


def test_axial_dispersion_and_nonlinear_pinch_guardrails():
    """Axial dispersion reduces removal while preserving mass balance; pinch emits warning."""
    cfg_plug = MTConfig(
        mode="extraction",
        solute="C5H5N",
        phase1_carrier="C6H5Cl",
        phase2_solvent="H2O",
        phase1_flow=0.08,
        solvent_flow=0.12,
        C1_in=15.0,
        C2_in=0.0,
        height_m=5.0,
        diameter_m=0.6,
        k1a_s=0.10,
        D_ax1_m2_s=0.0,
        D_ax2_m2_s=0.0,
        m_eq=0.65,
        isotherm_type="nonlinear_quadratic",
        alpha_nl=0.04,
    )
    res_plug = solve_mt(cfg_plug)

    cfg_disp = cfg_plug.model_copy(update={"D_ax1_m2_s": 0.015, "D_ax2_m2_s": 0.012})
    res_disp = solve_mt(cfg_disp)
    assert res_disp.mass_balance_rel_error < 1e-3
    assert res_disp.removal_pct < res_plug.removal_pct

    # Minimum solvent capacity violation (A < 1.0)
    cfg_low_s = cfg_plug.model_copy(update={"solvent_flow": 0.03, "m_eq": 1.2})
    res_low = solve_mt(cfg_low_s)
    assert res_low.mass_balance_rel_error < 1e-3
    assert any(w["code"] in ("MT_MIN_SOLVENT_VIOLATION", "MT_EQUILIBRIUM_PINCH") for w in res_low.warnings)


def test_warp_tape_gradients_and_goal_seek():
    """Verify wp.Tape() adjoints against finite differences and converge Goal-Seek targets (<0.5%)."""
    # 1. HX finite-difference gradient verification (length_m -> T_hot_out_K & x_hot_out)
    cfg_hx_sub = HXConfig(
        hot_species="H2O",
        cold_species="H2O",
        m_dot_hot=0.25,
        m_dot_cold=4.0,
        T_hot_in_K=398.15,
        P_hot_bar=1.01325,
        T_cold_in_K=298.15,
        P_cold_bar=2.0,
        length_m=8.0,
        perimeter_m=1.6,
        u_1phase_W_m2K=650.0,
        u_2phase_W_m2K=2600.0,
        fouling_R_m2K_W=0.0002,
        n_cells=80,
    )
    _, _, grad_wp_hx, _ = compute_hx_sensitivity_wp(cfg_hx_sub, vary_param="length_m", target_metric="T_hot_out_K")
    eps = 1e-4
    t_plus = solve_hx(cfg_hx_sub.model_copy(update={"length_m": cfg_hx_sub.length_m + eps})).T_hot_out_K
    t_minus = solve_hx(cfg_hx_sub.model_copy(update={"length_m": cfg_hx_sub.length_m - eps})).T_hot_out_K
    grad_fd_hx = (t_plus - t_minus) / (2.0 * eps)
    assert abs(grad_wp_hx - grad_fd_hx) / max(abs(grad_fd_hx), 1e-6) < 0.01

    cfg_hx = cfg_hx_sub.model_copy(update={"length_m": 3.2, "perimeter_m": 1.5})
    _, _, grad_wp_q, _ = compute_hx_sensitivity_wp(cfg_hx, vary_param="length_m", target_metric="x_hot_out")
    q_plus = solve_hx(cfg_hx.model_copy(update={"length_m": cfg_hx.length_m + eps})).x_hot_out
    q_minus = solve_hx(cfg_hx.model_copy(update={"length_m": cfg_hx.length_m - eps})).x_hot_out
    grad_fd_q = (q_plus - q_minus) / (2.0 * eps)
    assert abs(grad_wp_q - grad_fd_q) / max(abs(grad_fd_q), 1e-6) < 0.01

    # 2. HX Goal-Seek 1: Subcooled outlet temperature T_hot_out_C = 65.0 C via length_m
    gs_hx_temp = goal_seek_hx(
        cfg_hx.model_copy(update={"length_m": 2.5}),
        vary_param="length_m",
        target_metric="T_hot_out_C",
        target_value=65.0,
        bounds=(0.5, 25.0),
        tol_rel=1e-3,
    )
    assert gs_hx_temp.converged
    assert abs(gs_hx_temp.achieved_value - 65.0) < 0.5
    assert gs_hx_temp.rel_error < 0.005

    # 3. HX Goal-Seek 2: Two-phase outlet quality x_hot_out = 0.25 via m_dot_cold
    # Deliberately start at high coolant flow where outlet is subcooled (x=0) to prove leaky-softplus works!
    gs_hx_qual = goal_seek_hx(
        cfg_hx.model_copy(update={"length_m": 5.0, "m_dot_cold": 5.0}),
        vary_param="m_dot_cold",
        target_metric="x_hot_out",
        target_value=0.25,
        bounds=(0.1, 20.0),
        tol_rel=2e-3,
    )
    assert gs_hx_qual.converged
    assert abs(gs_hx_qual.achieved_value - 0.25) < 0.005

    # 4. MT finite-difference gradient verification (height_m -> removal_pct)
    cfg_mt = MTConfig(
        mode="absorption",
        solute="CO2",
        phase1_carrier="N2",
        phase2_solvent="H2O",
        phase1_flow=0.10,
        solvent_flow=0.25,
        C1_in=10.0,
        C2_in=0.0,
        height_m=4.0,
        diameter_m=0.8,
        k1a_s=0.09,
        m_eq=1.4,
        isotherm_type="linear",
        n_cells=60,
    )
    _, _, grad_wp_mt, _ = compute_mt_sensitivity_wp(cfg_mt, vary_param="height_m", target_metric="removal_pct")
    r_plus = solve_mt(cfg_mt.model_copy(update={"height_m": cfg_mt.height_m + eps})).removal_pct
    r_minus = solve_mt(cfg_mt.model_copy(update={"height_m": cfg_mt.height_m - eps})).removal_pct
    grad_fd_mt = (r_plus - r_minus) / (2.0 * eps)
    assert abs(grad_wp_mt - grad_fd_mt) / max(abs(grad_fd_mt), 1e-6) < 0.01

    # 5. MT Goal-Seek A: target 90% removal via height_m
    gs_mt_h = goal_seek_mt(
        cfg_mt.model_copy(update={"height_m": 2.5}),
        vary_param="height_m",
        target_metric="removal_pct",
        target_value=90.0,
        bounds=(0.3, 40.0),
        tol_rel=1e-3,
    )
    assert gs_mt_h.converged
    assert abs(gs_mt_h.achieved_value - 90.0) / 90.0 < 0.005

    # 6. MT Goal-Seek B: target 90% removal via solvent_flow
    gs_mt_s = goal_seek_mt(
        cfg_mt.model_copy(update={"height_m": 6.5, "solvent_flow": 0.16}),
        vary_param="solvent_flow",
        target_metric="removal_pct",
        target_value=90.0,
        bounds=(0.05, 5.0),
        tol_rel=1e-3,
    )
    assert gs_mt_s.converged
    assert abs(gs_mt_s.achieved_value - 90.0) / 90.0 < 0.005


def test_batched_warp_execution():
    """Verify batched HX and MT solvers execute identically across batch elements."""
    assert DEVICE in ("cpu", "cuda:0")
    hx_cfgs = [HXConfig(length_m=3.0 + 0.5 * i, n_cells=50, n_sweeps=70) for i in range(8)]
    hx_batch = solve_hx_batch(hx_cfgs)
    assert len(hx_batch) == 8
    assert hx_batch[-1].duty_kW > hx_batch[0].duty_kW

    mt_cfgs = [MTConfig(height_m=2.0 + 0.5 * i, n_cells=40, n_sweeps=70) for i in range(8)]
    mt_batch = solve_mt_batch(mt_cfgs)
    assert len(mt_batch) == 8
    assert mt_batch[-1].removal_pct > mt_batch[0].removal_pct
