"""Curated 13-species thermodynamic, phase-change, and equilibrium database.

All internal units are strict SI unless explicitly suffixed:
- Temperature: K
- Pressure: bar
- Molecular weight: kg/kmol (g/mol)
- Specific heat capacity: J/(kg*K)
- Specific enthalpy / latent heat: J/kg
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class SpeciesData:
    """Thermophysical, VLE, and phase-transfer parameters for one chemical species."""

    id: str
    name: str
    formula: str
    mw: float
    T_crit_K: float
    P_crit_bar: float
    T_boil_K: float
    acentric_omega: float
    antoine_A: float
    antoine_B: float
    antoine_C: float
    cp_liq_298_J_kgK: float
    cp_liq_slope_J_kgK2: float
    cp_vap_373_J_kgK: float
    cp_vap_slope_J_kgK2: float
    h_fg_nbp_J_kg: float
    henry_298_bar: float
    henry_dH_R_K: float
    liquid_density_kg_m3: float
    color: str


SPECIES_DB: dict[str, SpeciesData] = {
    "H2O": SpeciesData(
        id="H2O",
        name="Water",
        formula="H2O",
        mw=18.015,
        T_crit_K=647.10,
        P_crit_bar=220.64,
        T_boil_K=373.15,
        acentric_omega=0.344,
        antoine_A=5.07680,
        antoine_B=1659.793,
        antoine_C=-45.854,
        cp_liq_298_J_kgK=4186.0,
        cp_liq_slope_J_kgK2=0.35,
        cp_vap_373_J_kgK=2010.0,
        cp_vap_slope_J_kgK2=0.75,
        h_fg_nbp_J_kg=2_257_000.0,
        henry_298_bar=0.0317,
        henry_dH_R_K=5300.0,
        liquid_density_kg_m3=997.0,
        color="#38bdf8",
    ),
    "N2": SpeciesData(
        id="N2",
        name="Nitrogen",
        formula="N2",
        mw=28.013,
        T_crit_K=126.20,
        P_crit_bar=33.96,
        T_boil_K=77.36,
        acentric_omega=0.037,
        antoine_A=3.73620,
        antoine_B=264.651,
        antoine_C=-6.788,
        cp_liq_298_J_kgK=2040.0,
        cp_liq_slope_J_kgK2=0.0,
        cp_vap_373_J_kgK=1040.0,
        cp_vap_slope_J_kgK2=0.12,
        h_fg_nbp_J_kg=199_000.0,
        henry_298_bar=86500.0,
        henry_dH_R_K=1300.0,
        liquid_density_kg_m3=807.0,
        color="#94a3b8",
    ),
    "O2": SpeciesData(
        id="O2",
        name="Oxygen",
        formula="O2",
        mw=31.999,
        T_crit_K=154.58,
        P_crit_bar=50.43,
        T_boil_K=90.19,
        acentric_omega=0.022,
        antoine_A=3.95230,
        antoine_B=340.024,
        antoine_C=-4.144,
        cp_liq_298_J_kgK=1700.0,
        cp_liq_slope_J_kgK2=0.0,
        cp_vap_373_J_kgK=919.0,
        cp_vap_slope_J_kgK2=0.15,
        h_fg_nbp_J_kg=213_000.0,
        henry_298_bar=43800.0,
        henry_dH_R_K=1700.0,
        liquid_density_kg_m3=1141.0,
        color="#60a5fa",
    ),
    "CO2": SpeciesData(
        id="CO2",
        name="Carbon Dioxide",
        formula="CO2",
        mw=44.010,
        T_crit_K=304.13,
        P_crit_bar=73.77,
        T_boil_K=194.65,
        acentric_omega=0.224,
        antoine_A=4.72200,
        antoine_B=900.000,
        antoine_C=-36.000,
        cp_liq_298_J_kgK=2100.0,
        cp_liq_slope_J_kgK2=0.5,
        cp_vap_373_J_kgK=846.0,
        cp_vap_slope_J_kgK2=0.65,
        h_fg_nbp_J_kg=571_000.0,
        henry_298_bar=1635.0,
        henry_dH_R_K=2400.0,
        liquid_density_kg_m3=770.0,
        color="#f97316",
    ),
    "NH3": SpeciesData(
        id="NH3",
        name="Ammonia",
        formula="NH3",
        mw=17.031,
        T_crit_K=405.40,
        P_crit_bar=113.33,
        T_boil_K=239.82,
        acentric_omega=0.256,
        antoine_A=4.86886,
        antoine_B=1113.928,
        antoine_C=-10.409,
        cp_liq_298_J_kgK=4700.0,
        cp_liq_slope_J_kgK2=1.2,
        cp_vap_373_J_kgK=2175.0,
        cp_vap_slope_J_kgK2=1.1,
        h_fg_nbp_J_kg=1_371_000.0,
        henry_298_bar=0.93,
        henry_dH_R_K=4100.0,
        liquid_density_kg_m3=682.0,
        color="#22d3ee",
    ),
    "CH4": SpeciesData(
        id="CH4",
        name="Methane",
        formula="CH4",
        mw=16.043,
        T_crit_K=190.56,
        P_crit_bar=45.99,
        T_boil_K=111.66,
        acentric_omega=0.011,
        antoine_A=3.98950,
        antoine_B=443.028,
        antoine_C=-0.490,
        cp_liq_298_J_kgK=3480.0,
        cp_liq_slope_J_kgK2=0.0,
        cp_vap_373_J_kgK=2226.0,
        cp_vap_slope_J_kgK2=1.8,
        h_fg_nbp_J_kg=510_000.0,
        henry_298_bar=40200.0,
        henry_dH_R_K=1700.0,
        liquid_density_kg_m3=422.0,
        color="#facc15",
    ),
    "CO": SpeciesData(
        id="CO",
        name="Carbon Monoxide",
        formula="CO",
        mw=28.010,
        T_crit_K=132.86,
        P_crit_bar=34.94,
        T_boil_K=81.65,
        acentric_omega=0.045,
        antoine_A=3.81840,
        antoine_B=291.740,
        antoine_C=-5.150,
        cp_liq_298_J_kgK=2150.0,
        cp_liq_slope_J_kgK2=0.0,
        cp_vap_373_J_kgK=1040.0,
        cp_vap_slope_J_kgK2=0.14,
        h_fg_nbp_J_kg=215_000.0,
        henry_298_bar=58000.0,
        henry_dH_R_K=1300.0,
        liquid_density_kg_m3=789.0,
        color="#fb7185",
    ),
    "H2": SpeciesData(
        id="H2",
        name="Hydrogen",
        formula="H2",
        mw=2.016,
        T_crit_K=33.15,
        P_crit_bar=12.96,
        T_boil_K=20.27,
        acentric_omega=-0.219,
        antoine_A=3.54314,
        antoine_B=99.395,
        antoine_C=7.726,
        cp_liq_298_J_kgK=9660.0,
        cp_liq_slope_J_kgK2=0.0,
        cp_vap_373_J_kgK=14310.0,
        cp_vap_slope_J_kgK2=0.8,
        h_fg_nbp_J_kg=446_000.0,
        henry_298_bar=71000.0,
        henry_dH_R_K=500.0,
        liquid_density_kg_m3=71.0,
        color="#a78bfa",
    ),
    "CH3OH": SpeciesData(
        id="CH3OH",
        name="Methanol",
        formula="CH3OH",
        mw=32.042,
        T_crit_K=512.60,
        P_crit_bar=80.84,
        T_boil_K=337.85,
        acentric_omega=0.564,
        antoine_A=5.20409,
        antoine_B=1581.341,
        antoine_C=-33.500,
        cp_liq_298_J_kgK=2530.0,
        cp_liq_slope_J_kgK2=2.2,
        cp_vap_373_J_kgK=1470.0,
        cp_vap_slope_J_kgK2=1.9,
        h_fg_nbp_J_kg=1_100_000.0,
        henry_298_bar=0.25,
        henry_dH_R_K=5300.0,
        liquid_density_kg_m3=792.0,
        color="#34d399",
    ),
    "C2H5OH": SpeciesData(
        id="C2H5OH",
        name="Ethanol",
        formula="C2H5OH",
        mw=46.068,
        T_crit_K=513.90,
        P_crit_bar=61.48,
        T_boil_K=351.44,
        acentric_omega=0.644,
        antoine_A=5.24677,
        antoine_B=1598.673,
        antoine_C=-46.424,
        cp_liq_298_J_kgK=2440.0,
        cp_liq_slope_J_kgK2=2.5,
        cp_vap_373_J_kgK=1420.0,
        cp_vap_slope_J_kgK2=2.1,
        h_fg_nbp_J_kg=841_000.0,
        henry_298_bar=0.31,
        henry_dH_R_K=6400.0,
        liquid_density_kg_m3=789.0,
        color="#10b981",
    ),
    "CH3COOH": SpeciesData(
        id="CH3COOH",
        name="Acetic Acid",
        formula="CH3COOH",
        mw=60.052,
        T_crit_K=592.00,
        P_crit_bar=57.86,
        T_boil_K=391.05,
        acentric_omega=0.467,
        antoine_A=4.68206,
        antoine_B=1642.540,
        antoine_C=-39.764,
        cp_liq_298_J_kgK=2043.0,
        cp_liq_slope_J_kgK2=1.9,
        cp_vap_373_J_kgK=1110.0,
        cp_vap_slope_J_kgK2=1.6,
        h_fg_nbp_J_kg=405_000.0,
        henry_298_bar=0.014,
        henry_dH_R_K=6200.0,
        liquid_density_kg_m3=1049.0,
        color="#f472b6",
    ),
    "C5H5N": SpeciesData(
        id="C5H5N",
        name="Pyridine",
        formula="C5H5N",
        mw=79.100,
        T_crit_K=620.00,
        P_crit_bar=56.70,
        T_boil_K=388.41,
        acentric_omega=0.243,
        antoine_A=4.16272,
        antoine_B=1371.358,
        antoine_C=-58.496,
        cp_liq_298_J_kgK=1715.0,
        cp_liq_slope_J_kgK2=1.7,
        cp_vap_373_J_kgK=1050.0,
        cp_vap_slope_J_kgK2=1.5,
        h_fg_nbp_J_kg=444_000.0,
        henry_298_bar=0.55,
        henry_dH_R_K=4900.0,
        liquid_density_kg_m3=982.0,
        color="#c084fc",
    ),
    "C6H5Cl": SpeciesData(
        id="C6H5Cl",
        name="Chlorobenzene",
        formula="C6H5Cl",
        mw=112.556,
        T_crit_K=632.35,
        P_crit_bar=45.19,
        T_boil_K=404.87,
        acentric_omega=0.250,
        antoine_A=4.11083,
        antoine_B=1435.675,
        antoine_C=-55.124,
        cp_liq_298_J_kgK=1340.0,
        cp_liq_slope_J_kgK2=1.4,
        cp_vap_373_J_kgK=850.0,
        cp_vap_slope_J_kgK2=1.2,
        h_fg_nbp_J_kg=325_000.0,
        henry_298_bar=210.0,
        henry_dH_R_K=3500.0,
        liquid_density_kg_m3=1106.0,
        color="#818cf8",
    ),
}

_ALIASES: dict[str, str] = {
    "water": "H2O",
    "steam": "H2O",
    "water/steam": "H2O",
    "h2o": "H2O",
    "nitrogen": "N2",
    "n2": "N2",
    "oxygen": "O2",
    "o2": "O2",
    "carbon dioxide": "CO2",
    "carbon_dioxide": "CO2",
    "co2": "CO2",
    "ammonia": "NH3",
    "nh3": "NH3",
    "methane": "CH4",
    "ch4": "CH4",
    "carbon monoxide": "CO",
    "carbon_monoxide": "CO",
    "co": "CO",
    "hydrogen": "H2",
    "h2": "H2",
    "methanol": "CH3OH",
    "ch3oh": "CH3OH",
    "meoh": "CH3OH",
    "ethanol": "C2H5OH",
    "c2h5oh": "C2H5OH",
    "etoh": "C2H5OH",
    "acetic acid": "CH3COOH",
    "acetic_acid": "CH3COOH",
    "ch3cooh": "CH3COOH",
    "pyridine": "C5H5N",
    "c5h5n": "C5H5N",
    "chlorobenzene": "C6H5Cl",
    "c6h5cl": "C6H5Cl",
}

SPECIES_ORDER: list[str] = list(SPECIES_DB.keys())


def resolve_species(species: str | SpeciesData) -> SpeciesData:
    """Resolve canonical ID, formula, or common name into a SpeciesData entry."""
    if isinstance(species, SpeciesData):
        return species
    if species in SPECIES_DB:
        return SPECIES_DB[species]
    key = species.strip().lower()
    if key in _ALIASES:
        return SPECIES_DB[_ALIASES[key]]
    raise KeyError(f"Unknown chemical species: {species!r}")


def list_species() -> list[dict]:
    """Return UI-friendly metadata dictionaries for all 13 curated species."""
    return [
        {
            "id": s.id,
            "name": s.name,
            "formula": s.formula,
            "mw": s.mw,
            "T_boil_K": s.T_boil_K,
            "T_crit_K": s.T_crit_K,
            "P_crit_bar": s.P_crit_bar,
            "color": s.color,
        }
        for s in SPECIES_DB.values()
    ]


def p_sat_bar(species: str | SpeciesData, T_K: float) -> float:
    """Vapor pressure in bar via NIST Antoine equation (with smooth high-T extension)."""
    s = resolve_species(species)
    t_eff = max(float(T_K), 10.0)
    denom = t_eff + s.antoine_C
    if denom <= 5.0:
        denom = 5.0
    log10_p = s.antoine_A - s.antoine_B / denom
    log10_p = max(min(log10_p, 6.0), -12.0)
    return 10.0 ** log10_p


def t_sat_K(species: str | SpeciesData, P_bar: float) -> float:
    """Saturation temperature in K at pressure P_bar via analytical inverse Antoine."""
    s = resolve_species(species)
    p = max(float(P_bar), 1e-6)
    if p >= s.P_crit_bar:
        return s.T_crit_K
    log_p = math.log10(p)
    denom = s.antoine_A - log_p
    if denom <= 0.05:
        return s.T_crit_K
    t_val = s.antoine_B / denom - s.antoine_C
    return min(max(t_val, 15.0), s.T_crit_K)


def cp_liquid_J_kgK(species: str | SpeciesData, T_K: float = 298.15) -> float:
    """Liquid specific heat capacity in J/(kg*K)."""
    s = resolve_species(species)
    cp = s.cp_liq_298_J_kgK + s.cp_liq_slope_J_kgK2 * (float(T_K) - 298.15)
    return max(cp, 0.25 * s.cp_liq_298_J_kgK)


def cp_vapor_J_kgK(species: str | SpeciesData, T_K: float = 373.15) -> float:
    """Ideal/low-pressure vapor specific heat capacity in J/(kg*K)."""
    s = resolve_species(species)
    cp = s.cp_vap_373_J_kgK + s.cp_vap_slope_J_kgK2 * (float(T_K) - 373.15)
    return max(cp, 0.25 * s.cp_vap_373_J_kgK)


def h_fg_J_kg(
    species: str | SpeciesData,
    T_sat_val_K: float | None = None,
    P_bar: float = 1.01325,
) -> float:
    """Latent heat of vaporization in J/kg via Watson temperature scaling."""
    s = resolve_species(species)
    t_s = t_sat_K(s, P_bar) if T_sat_val_K is None else float(T_sat_val_K)
    if t_s >= s.T_crit_K - 0.5:
        return 0.0
    num = max(s.T_crit_K - t_s, 1.0)
    den = max(s.T_crit_K - s.T_boil_K, 1.0)
    return s.h_fg_nbp_J_kg * ((num / den) ** 0.38)


def saturation_enthalpies_J_kg(
    species: str | SpeciesData,
    P_bar: float = 1.01325,
    T_ref_K: float = 273.15,
) -> tuple[float, float, float, float]:
    """Return (T_sat_K, h_f_J_kg, h_g_J_kg, h_fg_J_kg) referenced to liquid at T_ref_K."""
    s = resolve_species(species)
    t_s = t_sat_K(s, P_bar)
    cp_l = cp_liquid_J_kgK(s, 0.5 * (T_ref_K + t_s))
    h_f = cp_l * (t_s - T_ref_K)
    h_fg = h_fg_J_kg(s, T_sat_val_K=t_s, P_bar=P_bar)
    h_g = h_f + h_fg
    return t_s, h_f, h_g, h_fg


def specific_enthalpy_from_T_quality(
    species: str | SpeciesData,
    T_K: float,
    P_bar: float = 1.01325,
    vapor_quality: float | None = None,
    T_ref_K: float = 273.15,
) -> float:
    """Compute pure-component specific enthalpy in J/kg from T, P, and optional quality."""
    s = resolve_species(species)
    t_s, h_f, h_g, h_fg = saturation_enthalpies_J_kg(s, P_bar=P_bar, T_ref_K=T_ref_K)
    cp_l = cp_liquid_J_kgK(s, 0.5 * (T_ref_K + t_s))
    cp_v = cp_vapor_J_kgK(s, max(float(T_K), t_s))
    if vapor_quality is not None and h_fg > 0.0:
        q = min(max(float(vapor_quality), 0.0), 1.0)
        if 0.0 < q < 1.0:
            return h_f + q * h_fg
        if q <= 0.0:
            return h_f - cp_l * (t_s - float(T_K)) if float(T_K) < t_s else h_f
        return h_g + cp_v * (float(T_K) - t_s) if float(T_K) > t_s else h_g
    if T_K < t_s:
        return h_f - cp_l * (t_s - float(T_K))
    return h_g + cp_v * (float(T_K) - t_s)


def henry_constant_bar(
    solute: str | SpeciesData,
    T_K: float = 298.15,
    solvent_promoter_factor: float = 1.0,
) -> float:
    """Henry's Law constant H(T) in bar (y_i = H(T)/P * x_i) via van 't Hoff scaling."""
    s = resolve_species(solute)
    t = max(float(T_K), 100.0)
    h_t = s.henry_298_bar * math.exp(s.henry_dH_R_K * (1.0 / 298.15 - 1.0 / t))
    return h_t / max(float(solvent_promoter_factor), 1e-6)


def gas_liquid_equilibrium_m(
    solute: str | SpeciesData,
    T_K: float = 298.15,
    P_bar: float = 1.01325,
    solvent_promoter_factor: float = 1.0,
) -> float:
    """Dimensionless gas/liquid Henry slope m = y*/x* = H(T)/P (or concentration slope)."""
    h_bar = henry_constant_bar(solute, T_K=T_K, solvent_promoter_factor=solvent_promoter_factor)
    return h_bar / max(float(P_bar), 1e-6)


# Curated LLE systems: (solute, phase1_raffinate_carrier, phase2_extract_solvent) -> (K_D_298, alpha_nl, dH_R)
# Here C1* = (1 / K_D) * C2 + alpha_nl * C2^2, where K_D = C2_extract / C1_raffinate at infinite dilution.
_LLE_SYSTEMS: dict[tuple[str, str, str], tuple[float, float, float]] = {
    ("C5H5N", "C6H5Cl", "H2O"): (1.65, 0.045, 900.0),
    ("C5H5N", "H2O", "C6H5Cl"): (0.61, 0.035, -900.0),
    ("CH3COOH", "H2O", "C6H5Cl"): (0.38, 0.020, 600.0),
    ("CH3COOH", "C6H5Cl", "H2O"): (2.60, 0.030, -600.0),
    ("C2H5OH", "C6H5Cl", "H2O"): (3.20, 0.020, 400.0),
    ("CH3OH", "C6H5Cl", "H2O"): (4.50, 0.015, 400.0),
}


def lle_distribution_params(
    solute: str | SpeciesData,
    raffinate_carrier: str | SpeciesData,
    extract_solvent: str | SpeciesData,
    T_K: float = 298.15,
) -> dict[str, float]:
    """Return Liquid-Liquid Extraction distribution K_D, slope m = 1/K_D, and alpha_nl."""
    s_sol = resolve_species(solute).id
    s_raf = resolve_species(raffinate_carrier).id
    s_ext = resolve_species(extract_solvent).id
    key = (s_sol, s_raf, s_ext)
    if key in _LLE_SYSTEMS:
        kd_298, alpha_nl, dh_r = _LLE_SYSTEMS[key]
    else:
        # Fallback polarity-based estimate using Henry volatility ratio
        h_sol = max(resolve_species(s_sol).henry_298_bar, 1e-3)
        kd_298 = 1.5 if s_ext == "H2O" and h_sol < 10.0 else 0.8
        alpha_nl = 0.02
        dh_r = 400.0
    kd = kd_298 * math.exp(dh_r * (1.0 / 298.15 - 1.0 / max(float(T_K), 150.0)))
    kd = max(kd, 1e-4)
    return {
        "K_D": kd,
        "m_eq": 1.0 / kd,
        "alpha_nl": alpha_nl,
    }


def vle_k_value(species: str | SpeciesData, T_K: float, P_bar: float) -> float:
    """Shortcut VLE equilibrium ratio K_i = y_i / x_i at (T_K, P_bar).

    Uses Raoult's Law (P_sat / P) for subcritical condensables and Wilson/Henry
    supercritical correlation for permanent gases (H2, N2, O2, CO, CH4).
    """
    s = resolve_species(species)
    p = max(float(P_bar), 1e-4)
    t = max(float(T_K), 20.0)
    if t < 0.96 * s.T_crit_K:
        return p_sat_bar(s, t) / p
    # Supercritical gases: smooth Wilson correlation bounded below by Henry estimate
    k_wilson = (s.P_crit_bar / p) * math.exp(5.373 * (1.0 + s.acentric_omega) * (1.0 - s.T_crit_K / t))
    k_henry = henry_constant_bar(s, t) / p
    return max(k_wilson, k_henry * 0.25, 1.05)


def normalize_fractions(fractions: Mapping[str, float]) -> dict[str, float]:
    """Canonicalize species keys and normalize non-negative fractions to sum to 1.0."""
    cleaned: dict[str, float] = {}
    for raw_k, raw_v in fractions.items():
        val = max(float(raw_v), 0.0)
        if val <= 0.0:
            continue
        sid = resolve_species(raw_k).id
        cleaned[sid] = cleaned.get(sid, 0.0) + val
    total = sum(cleaned.values())
    if total <= 0.0:
        raise ValueError("Composition fractions must contain at least one positive value.")
    return {k: v / total for k, v in cleaned.items()}


def mixture_mw(mole_fractions: Mapping[str, float]) -> float:
    """Compute mixture molecular weight in kg/kmol from mole fractions."""
    z = normalize_fractions(mole_fractions)
    return sum(frac * SPECIES_DB[sid].mw for sid, frac in z.items())


def mol_to_mass_fractions(mole_fractions: Mapping[str, float]) -> dict[str, float]:
    """Convert mole fractions to mass fractions (wt/wt)."""
    z = normalize_fractions(mole_fractions)
    masses = {sid: frac * SPECIES_DB[sid].mw for sid, frac in z.items()}
    total_mass = sum(masses.values())
    return {sid: m / total_mass for sid, m in masses.items()}


def mass_to_mol_fractions(mass_fractions: Mapping[str, float]) -> dict[str, float]:
    """Convert mass fractions (wt/wt) to mole fractions."""
    w = normalize_fractions(mass_fractions)
    moles = {sid: frac / SPECIES_DB[sid].mw for sid, frac in w.items()}
    total_mol = sum(moles.values())
    return {sid: n / total_mol for sid, n in moles.items()}


def mixture_cp_J_kgK(
    mass_fractions: Mapping[str, float],
    T_K: float,
    phase: str = "liquid",
) -> float:
    """Mass-averaged mixture specific heat capacity in J/(kg*K)."""
    w = normalize_fractions(mass_fractions)
    fn = cp_liquid_J_kgK if phase == "liquid" else cp_vapor_J_kgK
    return sum(frac * fn(sid, T_K) for sid, frac in w.items())


def stream_phase_and_enthalpy(
    mole_fractions: Mapping[str, float],
    T_K: float,
    P_bar: float = 1.01325,
    vapor_fraction: float | None = None,
    T_ref_K: float = 273.15,
) -> dict[str, float | str]:
    """Estimate mixture phase label ('L', 'V', or '2-Phase') and specific enthalpy (J/kg)."""
    z = normalize_fractions(mole_fractions)
    w = mol_to_mass_fractions(z)
    mw_mix = mixture_mw(z)

    if vapor_fraction is None:
        # Estimate vapor fraction via bubble/dew K-value check (Rachford-Rice shortcut)
        k_vals = {sid: vle_k_value(sid, T_K, P_bar) for sid in z}
        sum_kz = sum(z[sid] * k_vals[sid] for sid in z)
        sum_z_over_k = sum(z[sid] / max(k_vals[sid], 1e-12) for sid in z)
        if sum_kz <= 1.0:
            beta = 0.0
        elif sum_z_over_k <= 1.0:
            beta = 1.0
        else:
            # Bisect Rachford-Rice on [0, 1]
            lo, hi = 0.0, 1.0
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                rr = sum(z[sid] * (k_vals[sid] - 1.0) / (1.0 + mid * (k_vals[sid] - 1.0)) for sid in z)
                if rr > 0.0:
                    lo = mid
                else:
                    hi = mid
            beta = 0.5 * (lo + hi)
    else:
        beta = min(max(float(vapor_fraction), 0.0), 1.0)

    if beta <= 1e-6:
        phase = "L"
    elif beta >= 1.0 - 1e-6:
        phase = "V"
    else:
        phase = "2-Phase"

    # Mass-weighted specific enthalpy using pure-species reference enthalpies
    h_J_kg = 0.0
    for sid, w_i in w.items():
        # For mixture two-phase, blend saturated liquid and vapor enthalpies at system T/P
        t_s, h_f, h_g, _ = saturation_enthalpies_J_kg(sid, P_bar=P_bar, T_ref_K=T_ref_K)
        cp_l = cp_liquid_J_kgK(sid, 0.5 * (T_ref_K + T_K))
        cp_v = cp_vapor_J_kgK(sid, T_K)
        if phase == "L":
            h_i = cp_l * (T_K - T_ref_K)
        elif phase == "V":
            # Superheated or gas species at T_K
            if T_K >= t_s:
                h_i = h_g + cp_v * (T_K - t_s)
            else:
                # Vapor-phase gas below saturation (e.g. non-condensable carrier or partial pressure)
                h_i = h_g - cp_v * (t_s - T_K)
        else:
            h_l_i = cp_l * (T_K - T_ref_K)
            h_v_i = h_g + cp_v * (T_K - t_s)
            h_i = (1.0 - beta) * h_l_i + beta * h_v_i
        h_J_kg += w_i * h_i

    return {
        "phase": phase,
        "vapor_fraction": beta,
        "enthalpy_J_kg": h_J_kg,
        "mw_mix": mw_mix,
    }
