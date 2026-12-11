"""Directed-graph chemical plant flowsheet compiler, Wegstein recycle solver, and starter presets.

Converts Drawflow.js JSON graphs into executable unit-operation networks,
handles open flowsheets in topological order and recycle loops via bounded
Wegstein acceleration, delegates Multiphase HX and Mass Transfer Contactors to
NVIDIA Warp solvers, and computes plant-wide mass/energy balances & Sankey links.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field
from typing import Any

from src.thermo import (
    SPECIES_DB,
    cp_liquid_J_kgK,
    cp_vapor_J_kgK,
    mixture_cp_J_kgK,
    mixture_mw,
    mol_to_mass_fractions,
    normalize_fractions,
    resolve_species,
    stream_phase_and_enthalpy,
    vle_k_value,
)
from src.warp_hx import HXConfig, goal_seek_hx, solve_hx
from src.warp_mt import MTConfig, goal_seek_mt, solve_mt
from src.warp_runtime import DEVICE


_R_GAS = 8.314462618  # J / (mol * K)

_NODE_TYPE_COLORS: dict[str, str] = {
    "feed": "#38bdf8",
    "sink": "#22c55e",
    "mixer": "#818cf8",
    "splitter": "#a78bfa",
    "heater": "#fb923c",
    "reactor": "#f43f5e",
    "flash": "#2dd4bf",
    "hx": "#f97316",
    "mt_contactor": "#06b6d4",
}


# ---------------------------------------------------------------------------
# Stream State & Telemetry
# ---------------------------------------------------------------------------


@dataclass
class StreamState:
    """Physical state of a chemical process stream connecting unit operations."""

    species_molar_kmol_h: dict[str, float]
    T_K: float = 298.15
    P_bar: float = 1.01325
    vapor_fraction: float | None = None
    enthalpy_J_kg: float | None = None

    def copy(self) -> StreamState:
        return StreamState(
            species_molar_kmol_h=dict(self.species_molar_kmol_h),
            T_K=self.T_K,
            P_bar=self.P_bar,
            vapor_fraction=self.vapor_fraction,
            enthalpy_J_kg=self.enthalpy_J_kg,
        )

    @property
    def total_molar_kmol_h(self) -> float:
        return float(sum(max(v, 0.0) for v in self.species_molar_kmol_h.values()))

    @property
    def species_mass_kg_h(self) -> dict[str, float]:
        return {
            sid: max(n, 0.0) * SPECIES_DB[sid].mw
            for sid, n in self.species_molar_kmol_h.items()
            if n > 0.0 and sid in SPECIES_DB
        }

    @property
    def total_mass_kg_h(self) -> float:
        return float(sum(self.species_mass_kg_h.values()))

    @property
    def total_mass_kg_s(self) -> float:
        return self.total_mass_kg_h / 3600.0

    @property
    def mole_fractions(self) -> dict[str, float]:
        tot = self.total_molar_kmol_h
        if tot <= 1e-15:
            return {}
        return {sid: max(n, 0.0) / tot for sid, n in self.species_molar_kmol_h.items() if n > 0.0}

    @property
    def mass_fractions(self) -> dict[str, float]:
        masses = self.species_mass_kg_h
        tot = sum(masses.values())
        if tot <= 1e-15:
            return {}
        return {sid: m / tot for sid, m in masses.items() if m > 0.0}

    def phase_info(self) -> dict[str, Any]:
        z = self.mole_fractions
        if not z:
            return {"phase": "L", "vapor_fraction": 0.0, "enthalpy_J_kg": 0.0, "mw_mix": 18.015}
        info = stream_phase_and_enthalpy(z, self.T_K, self.P_bar, vapor_fraction=self.vapor_fraction)
        if self.enthalpy_J_kg is not None:
            info["enthalpy_J_kg"] = float(self.enthalpy_J_kg)
        return info

    def volumetric_flow_m3_s(self, force_phase: str | None = None) -> float:
        """Compute volumetric flow rate in m^3/s for Gas ('V') or Liquid ('L')."""
        tot_kmol_h = self.total_molar_kmol_h
        if tot_kmol_h <= 1e-15:
            return 0.0
        phase = force_phase or str(self.phase_info()["phase"])
        if phase == "V":
            mol_s = (tot_kmol_h * 1000.0) / 3600.0
            return mol_s * _R_GAS * max(self.T_K, 50.0) / max(self.P_bar * 1e5, 1e2)
        w = self.mass_fractions
        inv_rho = sum(frac / SPECIES_DB[sid].liquid_density_kg_m3 for sid, frac in w.items())
        rho_mix = 1.0 / max(inv_rho, 1e-9)
        return self.total_mass_kg_s / rho_mix

    def dominant_species(self) -> str:
        z = self.mole_fractions
        if not z:
            return "H2O"
        return max(z.items(), key=lambda kv: kv[1])[0]

    def to_telemetry_dict(
        self,
        edge_id: str,
        source_node: str,
        source_port: str,
        target_node: str,
        target_port: str,
        is_tear: bool = False,
    ) -> dict[str, Any]:
        z = self.mole_fractions
        w = self.mass_fractions
        p_info = self.phase_info()
        masses = self.species_mass_kg_h
        mol_pct = {sid: round(100.0 * val, 4) for sid, val in z.items()}
        wt_pct = {sid: round(100.0 * val, 4) for sid, val in w.items()}
        colors = {sid: SPECIES_DB[sid].color for sid in z if sid in SPECIES_DB}
        return {
            "id": edge_id,
            "source_node": source_node,
            "source_port": source_port,
            "target_node": target_node,
            "target_port": target_port,
            "is_tear": is_tear,
            "molar_flow_kmol_h": self.total_molar_kmol_h,
            "mass_flow_kg_h": self.total_mass_kg_h,
            "mass_flow_kg_s": self.total_mass_kg_s,
            "T_K": self.T_K,
            "T_C": self.T_K - 273.15,
            "P_bar": self.P_bar,
            "phase": p_info["phase"],
            "vapor_fraction": float(p_info["vapor_fraction"]),
            "enthalpy_J_kg": float(p_info["enthalpy_J_kg"]),
            "mw_mix": float(p_info["mw_mix"]),
            "mol_pct": mol_pct,
            "wt_pct": wt_pct,
            "species_molar_kmol_h": {k: v for k, v in self.species_molar_kmol_h.items() if v > 0.0},
            "species_mass_kg_h": masses,
            "species_colors": colors,
        }


# ---------------------------------------------------------------------------
# Graph Parsing, Cycle Detection, and Topological Compilation
# ---------------------------------------------------------------------------


@dataclass
class EdgeSpec:
    """Directed connection between two unit-op ports."""

    id: str
    source_node: str
    source_port: str
    target_node: str
    target_port: str
    is_tear: bool = False


@dataclass
class CompiledGraph:
    """Parsed Drawflow network ready for topological / Wegstein execution."""

    nodes: dict[str, dict[str, Any]]
    edges: list[EdgeSpec]
    edges_by_id: dict[str, EdgeSpec]
    incoming_by_node: dict[str, dict[str, EdgeSpec]]
    outgoing_by_node: dict[str, dict[str, list[EdgeSpec]]]
    topo_order: list[str]
    tear_edges: list[EdgeSpec]


def _extract_drawflow_nodes(drawflow_json: dict[str, Any]) -> dict[str, dict[str, Any]]:
    if "drawflow" in drawflow_json:
        home = drawflow_json["drawflow"].get("Home") or next(iter(drawflow_json["drawflow"].values()))
        raw_nodes = home.get("data", {})
    elif "nodes" in drawflow_json:
        raw_nodes = drawflow_json["nodes"]
    else:
        raw_nodes = drawflow_json
    if not isinstance(raw_nodes, dict) or not raw_nodes:
        raise ValueError("Drawflow JSON contains no unit-operation nodes.")
    return {str(k): v for k, v in raw_nodes.items()}


def _node_type(node: dict[str, Any]) -> str:
    raw = str(node.get("name") or node.get("class") or (node.get("data") or {}).get("unit_type") or "").strip().lower()
    aliases = {
        "heat_exchanger": "hx",
        "multiphase_hx": "hx",
        "contactor": "mt_contactor",
        "mass_transfer": "mt_contactor",
        "absorber": "mt_contactor",
        "extractor": "mt_contactor",
        "product": "sink",
        "product_sink": "sink",
        "feed_stream": "feed",
        "pump": "heater",
        "cooler": "heater",
        "conversion_reactor": "reactor",
        "flash_separator": "flash",
    }
    return aliases.get(raw, raw)


def compile_graph(drawflow_json: dict[str, Any]) -> CompiledGraph:
    """Parse Drawflow JSON, detect recycle tear edges via DFS, and compute topological order."""
    nodes = _extract_drawflow_nodes(drawflow_json)
    edges: list[EdgeSpec] = []
    edges_by_id: dict[str, EdgeSpec] = {}
    incoming_by_node: dict[str, dict[str, EdgeSpec]] = {nid: {} for nid in nodes}
    outgoing_by_node: dict[str, dict[str, list[EdgeSpec]]] = {nid: {} for nid in nodes}

    for src_id, node in nodes.items():
        outputs = node.get("outputs") or {}
        for src_port, port_obj in outputs.items():
            conns = (port_obj or {}).get("connections") or []
            for conn in conns:
                dst_id = str(conn["node"])
                if dst_id not in nodes:
                    continue
                # Drawflow exports target input port name under key "output" inside outputs.*.connections
                dst_port = str(conn.get("output") or conn.get("target_port") or "input_1")
                edge_id = f"{src_id}:{src_port}->{dst_id}:{dst_port}"
                edge = EdgeSpec(
                    id=edge_id,
                    source_node=src_id,
                    source_port=str(src_port),
                    target_node=dst_id,
                    target_port=dst_port,
                )
                edges.append(edge)
                edges_by_id[edge_id] = edge
                incoming_by_node[dst_id][dst_port] = edge
                outgoing_by_node[src_id].setdefault(str(src_port), []).append(edge)

    # DFS cycle detection starting from feed nodes first
    visited: set[str] = set()
    on_stack: set[str] = set()
    tear_edge_ids: set[str] = set()

    def _dfs(u: str) -> None:
        visited.add(u)
        on_stack.add(u)
        for port_edges in outgoing_by_node[u].values():
            for e in port_edges:
                v = e.target_node
                if v in on_stack:
                    e.is_tear = True
                    tear_edge_ids.add(e.id)
                elif v not in visited:
                    _dfs(v)
        on_stack.remove(u)

    feed_ids = [nid for nid, n in nodes.items() if _node_type(n) == "feed"]
    for fid in feed_ids:
        if fid not in visited:
            _dfs(fid)
    for nid in nodes:
        if nid not in visited:
            _dfs(nid)

    # Kahn topological sort on non-tear DAG
    in_deg: dict[str, int] = {nid: 0 for nid in nodes}
    adj: dict[str, list[str]] = {nid: [] for nid in nodes}
    for e in edges:
        if not e.is_tear:
            adj[e.source_node].append(e.target_node)
            in_deg[e.target_node] += 1

    queue = [nid for nid, deg in in_deg.items() if deg == 0]
    topo_order: list[str] = []
    while queue:
        u = queue.pop(0)
        topo_order.append(u)
        for v in adj[u]:
            in_deg[v] -= 1
            if in_deg[v] == 0:
                queue.append(v)

    if len(topo_order) != len(nodes):
        # Fallback: include any disconnected/remaining nodes deterministically
        remaining = [nid for nid in nodes if nid not in topo_order]
        topo_order.extend(remaining)

    tear_edges = [e for e in edges if e.is_tear]
    return CompiledGraph(
        nodes=nodes,
        edges=edges,
        edges_by_id=edges_by_id,
        incoming_by_node=incoming_by_node,
        outgoing_by_node=outgoing_by_node,
        topo_order=topo_order,
        tear_edges=tear_edges,
    )


# ---------------------------------------------------------------------------
# Unit Operation Evaluators
# ---------------------------------------------------------------------------


def _safe_float(val: Any, default: float) -> float:
    if val is None or val == "":
        return default
    return float(val)


def _eval_feed(data: dict[str, Any]) -> tuple[dict[str, StreamState], dict[str, Any], list[dict[str, str]]]:
    raw_comp = data.get("composition") or {"H2O": 1.0}
    z = normalize_fractions(raw_comp)
    T_K = _safe_float(data.get("T_C"), 25.0) + 273.15
    P_bar = max(_safe_float(data.get("P_bar"), 1.01325), 1e-4)

    if data.get("mass_flow_kg_s") is not None and data.get("molar_flow_kmol_h") is None:
        mw_mix = mixture_mw(z)
        molar_kmol_h = (float(data["mass_flow_kg_s"]) * 3600.0) / mw_mix
    else:
        molar_kmol_h = max(_safe_float(data.get("molar_flow_kmol_h"), 50.0), 0.0)

    vq = data.get("vapor_quality")
    vq_float = None if vq is None or vq == "" else min(max(float(vq), 0.0), 1.0)
    stream = StreamState(
        species_molar_kmol_h={sid: molar_kmol_h * frac for sid, frac in z.items()},
        T_K=T_K,
        P_bar=P_bar,
        vapor_fraction=vq_float,
    )
    info = {
        "label": data.get("label", "Feed Stream"),
        "molar_flow_kmol_h": stream.total_molar_kmol_h,
        "mass_flow_kg_h": stream.total_mass_kg_h,
        "T_C": T_K - 273.15,
        "P_bar": P_bar,
    }
    return {"output_1": stream}, info, []


def _eval_mixer(
    data: dict[str, Any], inlets: dict[str, StreamState]
) -> tuple[dict[str, StreamState], dict[str, Any], list[dict[str, str]]]:
    active = [s for s in inlets.values() if s.total_molar_kmol_h > 1e-15]
    if not active:
        any_in = next(iter(inlets.values()), StreamState(species_molar_kmol_h={}))
        return {"output_1": any_in.copy()}, {"label": data.get("label", "Mixer"), "inlet_count": len(inlets)}, []

    merged: dict[str, float] = {}
    cp_T_sum = 0.0
    cp_sum = 0.0
    p_min = min(s.P_bar for s in active)

    for s in active:
        for sid, n in s.species_molar_kmol_h.items():
            merged[sid] = merged.get(sid, 0.0) + max(n, 0.0)
        m_dot = s.total_mass_kg_s
        p_label = s.phase_info()["phase"]
        cp_mix = mixture_cp_J_kgK(s.mass_fractions, s.T_K, phase="vapor" if p_label == "V" else "liquid")
        heat_cap = m_dot * cp_mix
        cp_sum += heat_cap
        cp_T_sum += heat_cap * s.T_K

    T_out_K = cp_T_sum / max(cp_sum, 1e-12)
    out = StreamState(species_molar_kmol_h=merged, T_K=T_out_K, P_bar=p_min)
    return (
        {"output_1": out},
        {"label": data.get("label", "Mixer"), "inlet_count": len(inlets), "T_out_C": T_out_K - 273.15, "P_out_bar": p_min},
        [],
    )


def _eval_splitter(
    data: dict[str, Any], inlets: dict[str, StreamState], out_ports: list[str]
) -> tuple[dict[str, StreamState], dict[str, Any], list[dict[str, str]]]:
    s_in = inlets.get("input_1") or next(iter(inlets.values()), StreamState(species_molar_kmol_h={}))
    ports = sorted(out_ports) if out_ports else ["output_1", "output_2"]
    raw_ratios = data.get("split_ratios")
    if isinstance(raw_ratios, list) and len(raw_ratios) >= len(ports):
        ratios = [max(float(raw_ratios[i]), 0.0) for i in range(len(ports))]
    elif len(ports) == 2:
        ratios = [0.90, 0.10]
    else:
        ratios = [1.0 / len(ports)] * len(ports)

    tot_r = sum(ratios)
    if tot_r <= 1e-12:
        ratios = [1.0 / len(ports)] * len(ports)
    else:
        ratios = [r / tot_r for r in ratios]

    outputs: dict[str, StreamState] = {}
    for port, ratio in zip(ports, ratios):
        outputs[port] = StreamState(
            species_molar_kmol_h={sid: n * ratio for sid, n in s_in.species_molar_kmol_h.items()},
            T_K=s_in.T_K,
            P_bar=s_in.P_bar,
            vapor_fraction=s_in.vapor_fraction,
            enthalpy_J_kg=s_in.enthalpy_J_kg,
        )
    return outputs, {"label": data.get("label", "Splitter"), "split_ratios": dict(zip(ports, ratios))}, []


def _eval_heater(
    data: dict[str, Any], inlets: dict[str, StreamState]
) -> tuple[dict[str, StreamState], dict[str, Any], list[dict[str, str]]]:
    s_in = inlets.get("input_1") or next(iter(inlets.values()), StreamState(species_molar_kmol_h={}))
    T_out_K = _safe_float(data.get("T_out_C"), s_in.T_K - 273.15) + 273.15
    P_out_bar = max(_safe_float(data.get("P_out_bar"), s_in.P_bar), 1e-4)

    out = StreamState(
        species_molar_kmol_h=dict(s_in.species_molar_kmol_h),
        T_K=T_out_K,
        P_bar=P_out_bar,
    )
    h_in = float(s_in.phase_info()["enthalpy_J_kg"])
    h_out = float(out.phase_info()["enthalpy_J_kg"])
    duty_kW = s_in.total_mass_kg_s * (h_out - h_in) * 1e-3
    return (
        {"output_1": out},
        {
            "label": data.get("label", "Heater / Pump"),
            "T_in_C": s_in.T_K - 273.15,
            "T_out_C": T_out_K - 273.15,
            "P_out_bar": P_out_bar,
            "duty_kW": duty_kW,
        },
        [],
    )


def _eval_reactor(
    data: dict[str, Any], inlets: dict[str, StreamState]
) -> tuple[dict[str, StreamState], dict[str, Any], list[dict[str, str]]]:
    s_in = inlets.get("input_1") or next(iter(inlets.values()), StreamState(species_molar_kmol_h={}))
    raw_stoich = data.get("stoichiometry") or {"CO": -1.0, "H2": -2.0, "CH3OH": 1.0}
    stoich = {resolve_species(k).id: float(v) for k, v in raw_stoich.items()}
    key_raw = data.get("key_reactant")
    if key_raw:
        key_id = resolve_species(str(key_raw)).id
    else:
        neg = [sid for sid, nu in stoich.items() if nu < 0.0]
        key_id = neg[0] if neg else next(iter(stoich.keys()))

    conversion = min(max(_safe_float(data.get("conversion"), 0.25), 0.0), 1.0)
    nu_key = abs(stoich.get(key_id, -1.0))
    n_key_in = s_in.species_molar_kmol_h.get(key_id, 0.0)
    xi_target = conversion * n_key_in / max(nu_key, 1e-12)

    # Cap extent by limiting reactant so no species becomes negative
    max_xi = xi_target
    for sid, nu in stoich.items():
        if nu < 0.0:
            avail = s_in.species_molar_kmol_h.get(sid, 0.0)
            max_xi = min(max_xi, avail / abs(nu))

    warnings: list[dict[str, str]] = []
    if max_xi < xi_target - 1e-9 and n_key_in > 1e-12:
        warnings.append(
            {
                "code": "REACTOR_LIMITING_REACTANT",
                "severity": "warning",
                "message": (
                    f"{data.get('label', 'Reactor')}: co-reactant limited extent to "
                    f"{max_xi:.3f} kmol/h (requested {xi_target:.3f} kmol/h)."
                ),
            }
        )

    n_out = dict(s_in.species_molar_kmol_h)
    for sid, nu in stoich.items():
        n_out[sid] = max(n_out.get(sid, 0.0) + nu * max_xi, 0.0)

    T_out_K = _safe_float(data.get("T_out_C"), s_in.T_K - 273.15) + 273.15
    P_out_bar = max(_safe_float(data.get("P_out_bar"), s_in.P_bar), 1e-4)
    delta_h_rxn_kJ_mol = _safe_float(data.get("delta_H_rxn_kJ_mol"), 0.0)
    # 1 kmol/h * 1 kJ/mol = 1 MJ/h = 1000/3600 kW
    rxn_duty_kW = max_xi * delta_h_rxn_kJ_mol * (1000.0 / 3600.0)
    actual_conv = (max_xi * nu_key / n_key_in) if n_key_in > 1e-12 else 0.0

    out = StreamState(species_molar_kmol_h=n_out, T_K=T_out_K, P_bar=P_out_bar)
    return (
        {"output_1": out},
        {
            "label": data.get("label", "Conversion Reactor"),
            "key_reactant": key_id,
            "requested_conversion": conversion,
            "actual_conversion": actual_conv,
            "extent_kmol_h": max_xi,
            "duty_kW": rxn_duty_kW,
            "T_out_C": T_out_K - 273.15,
        },
        warnings,
    )


def _eval_flash(
    data: dict[str, Any], inlets: dict[str, StreamState]
) -> tuple[dict[str, StreamState], dict[str, Any], list[dict[str, str]]]:
    s_in = inlets.get("input_1") or next(iter(inlets.values()), StreamState(species_molar_kmol_h={}))
    T_K = _safe_float(data.get("T_C"), s_in.T_K - 273.15) + 273.15
    P_bar = max(_safe_float(data.get("P_bar"), s_in.P_bar), 1e-4)
    N_in = s_in.total_molar_kmol_h
    z = s_in.mole_fractions

    if N_in <= 1e-15 or not z:
        empty_v = StreamState(species_molar_kmol_h={}, T_K=T_K, P_bar=P_bar, vapor_fraction=1.0)
        empty_l = StreamState(species_molar_kmol_h={}, T_K=T_K, P_bar=P_bar, vapor_fraction=0.0)
        return {"output_1": empty_v, "output_2": empty_l}, {"label": data.get("label", "Flash Separator"), "vapor_fraction": 0.0}, []

    k_vals = {sid: vle_k_value(sid, T_K, P_bar) for sid in z}
    sum_kz = sum(z[sid] * k_vals[sid] for sid in z)
    sum_z_over_k = sum(z[sid] / max(k_vals[sid], 1e-12) for sid in z)

    if sum_kz <= 1.0:
        beta = 0.0
    elif sum_z_over_k <= 1.0:
        beta = 1.0
    else:
        lo, hi = 0.0, 1.0
        for _ in range(52):
            mid = 0.5 * (lo + hi)
            rr = sum(z[sid] * (k_vals[sid] - 1.0) / (1.0 + mid * (k_vals[sid] - 1.0)) for sid in z)
            if rr > 0.0:
                lo = mid
            else:
                hi = mid
        beta = 0.5 * (lo + hi)

    n_vap: dict[str, float] = {}
    n_liq: dict[str, float] = {}
    for sid, z_i in z.items():
        denom = 1.0 + beta * (k_vals[sid] - 1.0)
        x_i = z_i / max(denom, 1e-15)
        y_i = k_vals[sid] * x_i
        v_i = beta * N_in * y_i
        l_i = (1.0 - beta) * N_in * x_i
        # Exact closure adjustment so v_i + l_i == N_in * z_i identically
        n_in_i = s_in.species_molar_kmol_h.get(sid, 0.0)
        tot_i = v_i + l_i
        if tot_i > 1e-15:
            scale = n_in_i / tot_i
            v_i *= scale
            l_i *= scale
        if v_i > 0.0:
            n_vap[sid] = v_i
        if l_i > 0.0:
            n_liq[sid] = l_i

    vap_stream = StreamState(species_molar_kmol_h=n_vap, T_K=T_K, P_bar=P_bar, vapor_fraction=1.0)
    liq_stream = StreamState(species_molar_kmol_h=n_liq, T_K=T_K, P_bar=P_bar, vapor_fraction=0.0)
    return (
        {"output_1": vap_stream, "output_2": liq_stream},
        {
            "label": data.get("label", "Flash Separator"),
            "T_C": T_K - 273.15,
            "P_bar": P_bar,
            "vapor_fraction": beta,
            "K_values": k_vals,
        },
        [],
    )


def _build_hx_config_from_streams(
    data: dict[str, Any], s_hot: StreamState, s_cold: StreamState
) -> HXConfig:
    hot_sp = s_hot.dominant_species()
    cold_sp = s_cold.dominant_species()
    hot_p_info = s_hot.phase_info()
    cold_p_info = s_cold.phase_info()

    # Pure or near-pure dominant species uses multiphase saturation tables;
    # multi-component non-condensing blends use mixture Cp unless single_phase_only is overridden.
    hot_pure = max(s_hot.mole_fractions.values(), default=1.0) > 0.90
    cold_pure = max(s_cold.mole_fractions.values(), default=1.0) > 0.90
    sp_flag = bool(data.get("single_phase_only", False))

    hot_cp_ovr = None
    if not hot_pure or sp_flag:
        if s_hot.mass_fractions:
            hot_cp_ovr = mixture_cp_J_kgK(
                s_hot.mass_fractions, s_hot.T_K, phase="vapor" if hot_p_info["phase"] == "V" else "liquid"
            )
    cold_cp_ovr = None
    if not cold_pure or sp_flag:
        if s_cold.mass_fractions:
            cold_cp_ovr = mixture_cp_J_kgK(
                s_cold.mass_fractions, s_cold.T_K, phase="vapor" if cold_p_info["phase"] == "V" else "liquid"
            )

    return HXConfig(
        hot_species=hot_sp,
        cold_species=cold_sp,
        m_dot_hot=max(s_hot.total_mass_kg_s, 1e-4),
        m_dot_cold=max(s_cold.total_mass_kg_s, 1e-4),
        T_hot_in_K=s_hot.T_K,
        P_hot_bar=s_hot.P_bar,
        x_hot_in=s_hot.vapor_fraction,
        T_cold_in_K=s_cold.T_K,
        P_cold_bar=s_cold.P_bar,
        x_cold_in=s_cold.vapor_fraction,
        length_m=_safe_float(data.get("length_m"), 8.0),
        perimeter_m=_safe_float(data.get("perimeter_m"), 1.6),
        area_m2=None if data.get("area_m2") in (None, "") else float(data["area_m2"]),
        flow_mode=str(data.get("flow_mode", "counter_current")),
        u_1phase_W_m2K=_safe_float(data.get("u_1phase_W_m2K"), 650.0),
        u_2phase_W_m2K=_safe_float(data.get("u_2phase_W_m2K"), 2600.0),
        fouling_R_m2K_W=_safe_float(data.get("fouling_R_m2K_W"), 0.0002),
        single_phase_only=sp_flag,
        hot_cp_override_J_kgK=hot_cp_ovr,
        cold_cp_override_J_kgK=cold_cp_ovr,
        n_cells=int(_safe_float(data.get("n_cells"), 100)),
    )


def _eval_hx_node(
    data: dict[str, Any], inlets: dict[str, StreamState]
) -> tuple[dict[str, StreamState], dict[str, Any], list[dict[str, str]]]:
    s_hot = inlets.get("input_1")
    s_cold = inlets.get("input_2")
    if s_hot is None or s_cold is None or s_hot.total_molar_kmol_h <= 1e-12 or s_cold.total_molar_kmol_h <= 1e-12:
        out1 = s_hot.copy() if s_hot is not None else StreamState(species_molar_kmol_h={})
        out2 = s_cold.copy() if s_cold is not None else StreamState(species_molar_kmol_h={})
        return {"output_1": out1, "output_2": out2}, {"label": data.get("label", "Multiphase HX"), "skipped": True}, []

    cfg = _build_hx_config_from_streams(data, s_hot, s_cold)
    res = solve_hx(cfg)

    hot_out = StreamState(
        species_molar_kmol_h=dict(s_hot.species_molar_kmol_h),
        T_K=res.T_hot_out_K,
        P_bar=s_hot.P_bar,
        vapor_fraction=res.x_hot_out,
        enthalpy_J_kg=res.h_hot_J_kg[-1],
    )
    h_cold_out = res.h_cold_J_kg[0] if cfg.flow_mode == "counter_current" else res.h_cold_J_kg[-1]
    cold_out = StreamState(
        species_molar_kmol_h=dict(s_cold.species_molar_kmol_h),
        T_K=res.T_cold_out_K,
        P_bar=s_cold.P_bar,
        vapor_fraction=res.x_cold_out,
        enthalpy_J_kg=h_cold_out,
    )

    hx_detail = {
        "config": cfg.model_dump(),
        "z_m": res.z_m,
        "T_hot_C": res.T_hot_C,
        "T_cold_C": res.T_cold_C,
        "x_hot": res.x_hot,
        "x_cold": res.x_cold,
        "zones_hot": res.zones_hot,
        "U_W_m2K": res.U_W_m2K,
        "Q_cum_kW": res.Q_cum_kW,
        "T_hot_out_C": res.T_hot_out_C,
        "T_cold_out_C": res.T_cold_out_C,
        "x_hot_out": res.x_hot_out,
        "x_cold_out": res.x_cold_out,
        "duty_kW": res.duty_kW,
        "energy_balance_rel_error": res.energy_balance_rel_error,
        "min_approach_K": res.min_approach_K,
        "pinch_z_m": res.pinch_z_m,
        "lmtd_K": res.lmtd_K,
        "area_m2": res.area_m2,
        "device": res.device,
        "warnings": res.warnings,
    }
    return (
        {"output_1": hot_out, "output_2": cold_out},
        {
            "label": data.get("label", "Multiphase HX"),
            "duty_kW": res.duty_kW,
            "T_hot_out_C": res.T_hot_out_C,
            "T_cold_out_C": res.T_cold_out_C,
            "x_hot_out": res.x_hot_out,
            "min_approach_K": res.min_approach_K,
            "hx_detail": hx_detail,
        },
        list(res.warnings),
    )


def _build_mt_config_from_streams(
    data: dict[str, Any], s1: StreamState, s2: StreamState
) -> tuple[MTConfig, str, float, float]:
    mode = str(data.get("mode", "absorption"))
    solute_raw = str(data.get("solute", "CO2"))
    solute_id = resolve_species(solute_raw).id

    f1_m3_s = max(s1.volumetric_flow_m3_s(force_phase="V" if mode == "absorption" else "L"), 1e-6)
    f2_m3_s = max(s2.volumetric_flow_m3_s(force_phase="L"), 1e-6)

    n1_sol_mol_s = (s1.species_molar_kmol_h.get(solute_id, 0.0) * 1000.0) / 3600.0
    n2_sol_mol_s = (s2.species_molar_kmol_h.get(solute_id, 0.0) * 1000.0) / 3600.0
    c1_in = n1_sol_mol_s / f1_m3_s
    c2_in = n2_sol_mol_s / f2_m3_s

    carrier1 = max(
        ((sid, n) for sid, n in s1.species_molar_kmol_h.items() if sid != solute_id),
        key=lambda kv: kv[1],
        default=(s1.dominant_species(), 1.0),
    )[0]
    solvent2 = max(
        ((sid, n) for sid, n in s2.species_molar_kmol_h.items() if sid != solute_id),
        key=lambda kv: kv[1],
        default=(s2.dominant_species(), 1.0),
    )[0]

    cfg = MTConfig(
        mode="extraction" if mode == "extraction" else "absorption",
        solute=solute_id,
        phase1_carrier=carrier1,
        phase2_solvent=solvent2,
        phase1_flow=f1_m3_s,
        solvent_flow=f2_m3_s,
        C1_in=c1_in,
        C2_in=c2_in,
        height_m=_safe_float(data.get("height_m"), 6.0),
        diameter_m=_safe_float(data.get("diameter_m"), 0.8),
        k1a_s=_safe_float(data.get("k1a_s"), 0.08),
        D_ax1_m2_s=_safe_float(data.get("D_ax1_m2_s"), 0.0),
        D_ax2_m2_s=_safe_float(data.get("D_ax2_m2_s"), 0.0),
        m_eq=_safe_float(data.get("m_eq"), 0.015 if mode == "absorption" else 0.85),
        isotherm_type=str(data.get("isotherm_type", "linear")),
        alpha_nl=_safe_float(data.get("alpha_nl"), 0.0),
        beta_langmuir=_safe_float(data.get("beta_langmuir"), 0.0),
        n_cells=int(_safe_float(data.get("n_cells"), 60)),
    )
    return cfg, solute_id, f1_m3_s, f2_m3_s


def _eval_mt_node(
    data: dict[str, Any], inlets: dict[str, StreamState]
) -> tuple[dict[str, StreamState], dict[str, Any], list[dict[str, str]]]:
    s1 = inlets.get("input_1")
    s2 = inlets.get("input_2")
    if s1 is None or s2 is None or s1.total_molar_kmol_h <= 1e-12 or s2.total_molar_kmol_h <= 1e-12:
        out1 = s1.copy() if s1 is not None else StreamState(species_molar_kmol_h={})
        out2 = s2.copy() if s2 is not None else StreamState(species_molar_kmol_h={})
        return {"output_1": out1, "output_2": out2}, {"label": data.get("label", "Mass Transfer Contactor"), "skipped": True}, []

    cfg, solute_id, f1_m3_s, f2_m3_s = _build_mt_config_from_streams(data, s1, s2)
    res = solve_mt(cfg)

    n1_sol_in = s1.species_molar_kmol_h.get(solute_id, 0.0)
    n2_sol_in = s2.species_molar_kmol_h.get(solute_id, 0.0)
    # Exact molar transfer computed by Warp kernel (mol/s -> kmol/h), clamped safely within [ -n2_in, n1_in ]
    dn_kmol_h = res.solute_removed_mol_s * 3.6
    dn_kmol_h = max(min(dn_kmol_h, n1_sol_in), -n2_sol_in)

    n1_out = dict(s1.species_molar_kmol_h)
    n2_out = dict(s2.species_molar_kmol_h)
    n1_out[solute_id] = max(n1_sol_in - dn_kmol_h, 0.0)
    n2_out[solute_id] = max(n2_sol_in + dn_kmol_h, 0.0)

    out1 = StreamState(
        species_molar_kmol_h=n1_out,
        T_K=s1.T_K,
        P_bar=s1.P_bar,
        vapor_fraction=1.0 if cfg.mode == "absorption" else 0.0,
    )
    out2 = StreamState(
        species_molar_kmol_h=n2_out,
        T_K=s2.T_K,
        P_bar=s2.P_bar,
        vapor_fraction=0.0,
    )

    mt_detail = {
        "config": cfg.model_dump(),
        "mode": res.mode,
        "solute": solute_id,
        "z_m": res.z_m,
        "C1_mol_m3": res.C1_mol_m3,
        "C2_mol_m3": res.C2_mol_m3,
        "C1_star_mol_m3": res.C1_star_mol_m3,
        "C1_out": res.C1_out,
        "C2_out": res.C2_out,
        "removal_pct": res.removal_pct,
        "ntu_o1": res.ntu_o1,
        "htu_o1_m": res.htu_o1_m,
        "equivalent_stages": res.equivalent_stages,
        "absorption_factor_A": res.absorption_factor_A,
        "stripping_factor_lambda": res.stripping_factor_lambda,
        "s_min": res.s_min,
        "s_over_s_min": res.s_over_s_min,
        "min_driving_force": res.min_driving_force,
        "pinch_z_m": res.pinch_z_m,
        "mass_balance_rel_error": res.mass_balance_rel_error,
        "mccabe_thiele": res.mccabe_thiele,
        "device": res.device,
        "warnings": res.warnings,
    }
    return (
        {"output_1": out1, "output_2": out2},
        {
            "label": data.get("label", "Mass Transfer Contactor"),
            "mode": res.mode,
            "solute": solute_id,
            "removal_pct": res.removal_pct,
            "ntu_o1": res.ntu_o1,
            "absorption_factor_A": res.absorption_factor_A,
            "F1_m3_s": f1_m3_s,
            "F2_m3_s": f2_m3_s,
            "mt_detail": mt_detail,
        },
        list(res.warnings),
    )


def _eval_unit_op(
    node_id: str,
    node: dict[str, Any],
    inlets: dict[str, StreamState],
    out_ports: list[str],
) -> tuple[dict[str, StreamState], dict[str, Any], list[dict[str, str]]]:
    ntype = _node_type(node)
    data = node.get("data") or {}
    if ntype == "feed":
        return _eval_feed(data)
    if ntype == "sink":
        s_in = inlets.get("input_1") or next(iter(inlets.values()), StreamState(species_molar_kmol_h={}))
        return (
            {},
            {
                "label": data.get("label", "Product Sink"),
                "molar_flow_kmol_h": s_in.total_molar_kmol_h,
                "mass_flow_kg_h": s_in.total_mass_kg_h,
                "T_C": s_in.T_K - 273.15,
                "P_bar": s_in.P_bar,
                "phase": s_in.phase_info()["phase"],
                "mol_pct": {k: round(100.0 * v, 4) for k, v in s_in.mole_fractions.items()},
            },
            [],
        )
    if ntype == "mixer":
        return _eval_mixer(data, inlets)
    if ntype == "splitter":
        return _eval_splitter(data, inlets, out_ports)
    if ntype == "heater":
        return _eval_heater(data, inlets)
    if ntype == "reactor":
        return _eval_reactor(data, inlets)
    if ntype == "flash":
        return _eval_flash(data, inlets)
    if ntype == "hx":
        return _eval_hx_node(data, inlets)
    if ntype == "mt_contactor":
        return _eval_mt_node(data, inlets)
    raise ValueError(f"Unsupported unit operation type {ntype!r} on node {node_id!r}")


# ---------------------------------------------------------------------------
# Topological Pass + Damped Wegstein Recycle Loop Solver
# ---------------------------------------------------------------------------


def _execute_single_pass(
    graph: CompiledGraph, tear_guesses: dict[str, StreamState]
) -> tuple[dict[str, StreamState], dict[str, dict[str, Any]], list[dict[str, str]], dict[str, StreamState]]:
    edge_streams: dict[str, StreamState] = {eid: s.copy() for eid, s in tear_guesses.items()}
    node_results: dict[str, dict[str, Any]] = {}
    all_warnings: list[dict[str, str]] = []
    tear_outputs: dict[str, StreamState] = {}

    for nid in graph.topo_order:
        node = graph.nodes[nid]
        inlets: dict[str, StreamState] = {}
        for port, edge in graph.incoming_by_node[nid].items():
            if edge.id in edge_streams:
                inlets[port] = edge_streams[edge.id]

        out_ports = list(graph.outgoing_by_node[nid].keys())
        outputs, n_info, n_warns = _eval_unit_op(nid, node, inlets, out_ports)
        n_info["id"] = nid
        n_info["type"] = _node_type(node)
        node_results[nid] = n_info
        for w in n_warns:
            all_warnings.append({**w, "node_id": nid, "node_label": str(n_info.get("label", nid))})

        for port, port_edges in graph.outgoing_by_node[nid].items():
            stream_out = outputs.get(port)
            if stream_out is None:
                continue
            for edge in port_edges:
                if edge.is_tear:
                    tear_outputs[edge.id] = stream_out.copy()
                else:
                    edge_streams[edge.id] = stream_out.copy()

    return edge_streams, node_results, all_warnings, tear_outputs


def _flatten_tear_streams(
    tear_edges: list[EdgeSpec], streams: dict[str, StreamState], species_universe: list[str]
) -> list[float]:
    vec: list[float] = []
    for e in tear_edges:
        s = streams.get(e.id) or StreamState(species_molar_kmol_h={})
        for sid in species_universe:
            vec.append(float(s.species_molar_kmol_h.get(sid, 0.0)))
        vec.append(float(s.T_K))
    return vec


def _unflatten_tear_streams(
    tear_edges: list[EdgeSpec], vec: list[float], species_universe: list[str], ref_streams: dict[str, StreamState]
) -> dict[str, StreamState]:
    stride = len(species_universe) + 1
    out: dict[str, StreamState] = {}
    for idx, e in enumerate(tear_edges):
        base = idx * stride
        sp_map: dict[str, float] = {}
        for j, sid in enumerate(species_universe):
            val = max(vec[base + j], 0.0)
            if val > 0.0:
                sp_map[sid] = val
        T_K = min(max(vec[base + len(species_universe)], 150.0), 2000.0)
        p_bar = ref_streams[e.id].P_bar if e.id in ref_streams else 1.01325
        out[e.id] = StreamState(species_molar_kmol_h=sp_map, T_K=T_K, P_bar=p_bar)
    return out


def compile_and_solve_flowsheet(
    drawflow_json: dict[str, Any],
    max_recycle_iter: int = 100,
    recycle_tol: float = 1e-6,
) -> dict[str, Any]:
    """Compile a Drawflow JSON flowsheet, converge any recycle loops, and return full plant results."""
    t0 = time.perf_counter()
    graph = compile_graph(drawflow_json)

    has_recycle = len(graph.tear_edges) > 0
    recycle_iters = 0
    recycle_converged = True
    recycle_max_rel_err = 0.0

    if not has_recycle:
        edge_streams, node_results, warnings, _ = _execute_single_pass(graph, {})
    else:
        species_universe = list(SPECIES_DB.keys())
        curr_streams: dict[str, StreamState] = {
            e.id: StreamState(species_molar_kmol_h={}, T_K=298.15, P_bar=1.01325) for e in graph.tear_edges
        }
        x_curr = _flatten_tear_streams(graph.tear_edges, curr_streams, species_universe)
        x_prev: list[float] | None = None
        g_prev: list[float] | None = None
        recycle_converged = False

        for it in range(max_recycle_iter):
            recycle_iters = it + 1
            _, _, _, tear_out = _execute_single_pass(graph, curr_streams)
            g_curr = _flatten_tear_streams(graph.tear_edges, tear_out, species_universe)

            max_rel = 0.0
            for xi, gi in zip(x_curr, g_curr):
                denom = max(abs(gi), abs(xi), 1e-6)
                max_rel = max(max_rel, abs(gi - xi) / denom)
            recycle_max_rel_err = max_rel

            if it > 0 and max_rel < recycle_tol:
                curr_streams = tear_out
                recycle_converged = True
                break

            if x_prev is None or g_prev is None:
                x_next = list(g_curr)
            else:
                x_next = []
                for xi, xpi, gi, gpi in zip(x_curr, x_prev, g_curr, g_prev):
                    dx = xi - xpi
                    dg = gi - gpi
                    if abs(dx) > 1e-12:
                        s_slope = dg / dx
                        if abs(s_slope - 1.0) > 1e-6:
                            q = max(-4.0, min(0.5, s_slope / (s_slope - 1.0)))
                        else:
                            q = 0.0
                    else:
                        q = 0.0
                    x_next.append(q * xi + (1.0 - q) * gi)

            x_prev = x_curr
            g_prev = g_curr
            x_curr = x_next
            curr_streams = _unflatten_tear_streams(graph.tear_edges, x_curr, species_universe, tear_out)

        edge_streams, node_results, warnings, tear_out = _execute_single_pass(graph, curr_streams)
        for eid, st in tear_out.items():
            edge_streams[eid] = st

        if not recycle_converged:
            warnings.append(
                {
                    "code": "RECYCLE_UNCONVERGED",
                    "severity": "warning",
                    "message": f"Wegstein recycle loop finished {recycle_iters} iterations with max relative diff {recycle_max_rel_err:.2e}.",
                }
            )

    # Assemble stream telemetry dicts
    streams_out: dict[str, dict[str, Any]] = {}
    for edge in graph.edges:
        st = edge_streams.get(edge.id) or StreamState(species_molar_kmol_h={})
        streams_out[edge.id] = st.to_telemetry_dict(
            edge_id=edge.id,
            source_node=edge.source_node,
            source_port=edge.source_port,
            target_node=edge.target_node,
            target_port=edge.target_port,
            is_tear=edge.is_tear,
        )

    # Plant-wide mass & energy balance closure
    total_feed_kg_h = 0.0
    total_feed_kmol_h = 0.0
    total_product_kg_h = 0.0
    total_product_kmol_h = 0.0
    total_duty_kW = 0.0

    for nid, n_res in node_results.items():
        ntype = n_res["type"]
        if ntype == "feed":
            total_feed_kg_h += float(n_res.get("mass_flow_kg_h", 0.0))
            total_feed_kmol_h += float(n_res.get("molar_flow_kmol_h", 0.0))
        elif ntype == "sink":
            total_product_kg_h += float(n_res.get("mass_flow_kg_h", 0.0))
            total_product_kmol_h += float(n_res.get("molar_flow_kmol_h", 0.0))
        if "duty_kW" in n_res:
            total_duty_kW += float(n_res["duty_kW"])

    mass_err = abs(total_feed_kg_h - total_product_kg_h) / max(total_feed_kg_h, total_product_kg_h, 1e-12)

    # Build Sankey component-flow links across all edges
    sorted_nids = list(graph.nodes.keys())
    nid_to_idx = {nid: i for i, nid in enumerate(sorted_nids)}
    node_labels = [f"{node_results[nid].get('label', nid)} (#{nid})" for nid in sorted_nids]
    node_colors = [_NODE_TYPE_COLORS.get(node_results[nid]["type"], "#64748b") for nid in sorted_nids]
    sankey_links: list[dict[str, Any]] = []
    for edge in graph.edges:
        st_dict = streams_out[edge.id]
        src_idx = nid_to_idx[edge.source_node]
        dst_idx = nid_to_idx[edge.target_node]
        for sid, mass_val in st_dict["species_mass_kg_h"].items():
            if mass_val > 1e-4:
                mol_val = st_dict["species_molar_kmol_h"].get(sid, 0.0)
                sankey_links.append(
                    {
                        "source": src_idx,
                        "target": dst_idx,
                        "value_kg_h": round(mass_val, 4),
                        "value_kmol_h": round(mol_val, 4),
                        "species": sid,
                        "color": SPECIES_DB[sid].color,
                        "label": f"{sid}: {mass_val:.2f} kg/h ({mol_val:.2f} kmol/h)",
                    }
                )

    solve_ms = (time.perf_counter() - t0) * 1000.0
    plant_summary = {
        "total_feed_kg_h": total_feed_kg_h,
        "total_feed_kmol_h": total_feed_kmol_h,
        "total_product_kg_h": total_product_kg_h,
        "total_product_kmol_h": total_product_kmol_h,
        "mass_balance_rel_error": mass_err,
        "mass_balance_closed": mass_err < 1e-4,
        "total_duty_kW": total_duty_kW,
        "has_recycle": has_recycle,
        "recycle_iterations": recycle_iters,
        "recycle_converged": recycle_converged,
        "recycle_max_rel_err": recycle_max_rel_err,
        "node_count": len(graph.nodes),
        "stream_count": len(graph.edges),
    }

    return {
        "device": DEVICE,
        "solve_time_ms": round(solve_ms, 2),
        "topo_order": graph.topo_order,
        "tear_edge_ids": [e.id for e in graph.tear_edges],
        "nodes": node_results,
        "streams": streams_out,
        "stream_list": list(streams_out.values()),
        "plant_summary": plant_summary,
        "sankey": {
            "node_labels": node_labels,
            "node_colors": node_colors,
            "links": sankey_links,
        },
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Plant-Level wp.Tape() Goal-Seek Orchestrator
# ---------------------------------------------------------------------------


def run_flowsheet_goal_seek(
    drawflow_json: dict[str, Any],
    node_id: str,
    vary_param: str,
    target_metric: str,
    target_value: float,
    bounds: tuple[float, float] | None = None,
    tol_rel: float = 1e-3,
) -> dict[str, Any]:
    """Run wp.Tape() Goal-Seek on an HX or MT Contactor embedded in a flowsheet."""
    updated = copy.deepcopy(drawflow_json)
    nodes = _extract_drawflow_nodes(updated)
    nid = str(node_id)
    if nid not in nodes:
        raise ValueError(f"Node {nid!r} not found in flowsheet.")

    target_node = nodes[nid]
    ntype = _node_type(target_node)
    if ntype not in ("hx", "mt_contactor"):
        raise ValueError(f"Goal-Seek is supported for 'hx' and 'mt_contactor' units, got {ntype!r}.")

    # Run baseline flowsheet pass to obtain exact inlet stream states at node_id
    graph = compile_graph(updated)
    baseline = compile_and_solve_flowsheet(updated)

    def _get_inlet_stream(port: str) -> StreamState:
        edge = graph.incoming_by_node[nid].get(port)
        if edge is None:
            raise ValueError(f"Port {port!r} on node {nid!r} is not connected.")
        st_dict = baseline["streams"][edge.id]
        vf = float(st_dict["vapor_fraction"])
        return StreamState(
            species_molar_kmol_h=dict(st_dict["species_molar_kmol_h"]),
            T_K=float(st_dict["T_K"]),
            P_bar=float(st_dict["P_bar"]),
            vapor_fraction=vf if 0.0 < vf < 1.0 else None,
            enthalpy_J_kg=float(st_dict["enthalpy_J_kg"]),
        )

    s1 = _get_inlet_stream("input_1")
    s2 = _get_inlet_stream("input_2")
    node_data = target_node.setdefault("data", {})

    if ntype == "hx":
        cfg = _build_hx_config_from_streams(node_data, s1, s2)
        gs = goal_seek_hx(
            cfg,
            vary_param=vary_param,  # type: ignore[arg-type]
            target_metric=target_metric,  # type: ignore[arg-type]
            target_value=float(target_value),
            bounds=bounds,
            tol_rel=tol_rel,
        )
        if vary_param == "length_m":
            node_data["length_m"] = round(gs.optimal_param_value, 4)
        elif vary_param == "area_m2":
            node_data["area_m2"] = round(gs.optimal_param_value, 4)
        elif vary_param == "m_dot_cold":
            _scale_upstream_feed(nodes, graph, nid, "input_2", gs.optimal_param_value / max(gs.initial_param_value, 1e-12))

        gs_payload = {
            "converged": gs.converged,
            "vary_param": gs.vary_param,
            "target_metric": gs.target_metric,
            "target_value": gs.target_value,
            "achieved_value": gs.achieved_value,
            "initial_param_value": gs.initial_param_value,
            "optimal_param_value": gs.optimal_param_value,
            "rel_error": gs.rel_error,
            "iterations": gs.iterations,
            "history": gs.history,
            "warnings": gs.warnings,
        }
    else:
        cfg_mt, _, _, f2_init = _build_mt_config_from_streams(node_data, s1, s2)
        eff_bounds = bounds
        if eff_bounds is None and vary_param == "solvent_flow":
            eff_bounds = (max(1e-5, f2_init * 0.05), max(1.0, f2_init * 50.0))
        gs_mt = goal_seek_mt(
            cfg_mt,
            vary_param=vary_param,  # type: ignore[arg-type]
            target_metric=target_metric,  # type: ignore[arg-type]
            target_value=float(target_value),
            bounds=eff_bounds,
            tol_rel=tol_rel,
        )
        if vary_param == "height_m":
            node_data["height_m"] = round(gs_mt.optimal_param_value, 4)
        elif vary_param == "solvent_flow":
            _scale_upstream_feed(nodes, graph, nid, "input_2", gs_mt.optimal_param_value / max(gs_mt.initial_param_value, 1e-12))

        gs_payload = {
            "converged": gs_mt.converged,
            "vary_param": gs_mt.vary_param,
            "target_metric": gs_mt.target_metric,
            "target_value": gs_mt.target_value,
            "achieved_value": gs_mt.achieved_value,
            "initial_param_value": gs_mt.initial_param_value,
            "optimal_param_value": gs_mt.optimal_param_value,
            "rel_error": gs_mt.rel_error,
            "iterations": gs_mt.iterations,
            "history": gs_mt.history,
            "warnings": gs_mt.warnings,
        }

    sim_updated = compile_and_solve_flowsheet(updated)
    return {
        "goal_seek": gs_payload,
        "updated_drawflow": updated,
        "simulation": sim_updated,
    }


def _scale_upstream_feed(
    nodes: dict[str, dict[str, Any]],
    graph: CompiledGraph,
    target_nid: str,
    port: str,
    scale_factor: float,
) -> None:
    """Scale the upstream feed stream connected to (target_nid, port) after Goal-Seek."""
    curr = target_nid
    curr_port = port
    visited: set[str] = set()
    while curr not in visited:
        visited.add(curr)
        edge = graph.incoming_by_node[curr].get(curr_port)
        if edge is None:
            return
        src_id = edge.source_node
        src_node = nodes[src_id]
        if _node_type(src_node) == "feed":
            sdata = src_node.setdefault("data", {})
            if sdata.get("molar_flow_kmol_h") is not None:
                sdata["molar_flow_kmol_h"] = round(float(sdata["molar_flow_kmol_h"]) * scale_factor, 4)
            elif sdata.get("mass_flow_kg_s") is not None:
                sdata["mass_flow_kg_s"] = round(float(sdata["mass_flow_kg_s"]) * scale_factor, 4)
            return
        curr = src_id
        curr_port = "input_1"


# ---------------------------------------------------------------------------
# 4 Rookie Starter Plant Presets (Drawflow.js Format)
# ---------------------------------------------------------------------------


def _make_node(
    nid: str,
    unit_type: str,
    pos_x: int,
    pos_y: int,
    data: dict[str, Any],
    inputs: dict[str, list[tuple[str, str]]] | None = None,
    outputs: dict[str, list[tuple[str, str]]] | None = None,
) -> dict[str, Any]:
    in_dict = {
        port: {"connections": [{"node": str(src), "input": str(sport)} for src, sport in conns]}
        for port, conns in (inputs or {}).items()
    }
    out_dict = {
        port: {"connections": [{"node": str(dst), "output": str(dport)} for dst, dport in conns]}
        for port, conns in (outputs or {}).items()
    }
    return {
        "id": int(nid),
        "name": unit_type,
        "class": unit_type,
        "data": data,
        "html": "",
        "typenode": False,
        "inputs": in_dict,
        "outputs": out_dict,
        "pos_x": pos_x,
        "pos_y": pos_y,
    }


def _wrap_drawflow(nodes: dict[str, dict[str, Any]]) -> dict[str, Any]:
    return {"drawflow": {"Home": {"data": nodes}}}


STARTER_PRESETS: dict[str, dict[str, Any]] = {
    "steam_condenser": {
        "id": "steam_condenser",
        "name": "Steam Condenser & Subcooler",
        "category": "Multiphase Heat Transfer",
        "description": (
            "125 C superheated steam (0.25 kg/s) condenses across vapor quality x: 1.0 -> 0.0 "
            "and subcools against 25 C cooling water in a counter-current shell-and-tube HX."
        ),
        "recommended_goal_seek": {
            "node_id": "3",
            "vary_param": "length_m",
            "target_metric": "T_hot_out_C",
            "target_value": 65.0,
        },
        "drawflow": _wrap_drawflow(
            {
                "1": _make_node(
                    "1",
                    "feed",
                    80,
                    120,
                    {
                        "label": "Superheated Steam",
                        "molar_flow_kmol_h": 49.9584,
                        "T_C": 125.0,
                        "P_bar": 1.01325,
                        "composition": {"H2O": 1.0},
                    },
                    outputs={"output_1": [("3", "input_1")]},
                ),
                "2": _make_node(
                    "2",
                    "feed",
                    80,
                    340,
                    {
                        "label": "Cooling Water",
                        "molar_flow_kmol_h": 799.334,
                        "T_C": 25.0,
                        "P_bar": 2.5,
                        "composition": {"H2O": 1.0},
                    },
                    outputs={"output_1": [("3", "input_2")]},
                ),
                "3": _make_node(
                    "3",
                    "hx",
                    420,
                    210,
                    {
                        "label": "Steam Condenser",
                        "length_m": 8.0,
                        "perimeter_m": 1.6,
                        "flow_mode": "counter_current",
                        "u_1phase_W_m2K": 650.0,
                        "u_2phase_W_m2K": 2600.0,
                        "fouling_R_m2K_W": 0.0002,
                        "single_phase_only": False,
                    },
                    inputs={"input_1": [("1", "output_1")], "input_2": [("2", "output_1")]},
                    outputs={"output_1": [("4", "input_1")], "output_2": [("5", "input_1")]},
                ),
                "4": _make_node(
                    "4",
                    "sink",
                    780,
                    120,
                    {"label": "Subcooled Condensate"},
                    inputs={"input_1": [("3", "output_1")]},
                ),
                "5": _make_node(
                    "5",
                    "sink",
                    780,
                    340,
                    {"label": "Warm Cooling Water"},
                    inputs={"input_1": [("3", "output_2")]},
                ),
            }
        ),
    },
    "co2_scrubber": {
        "id": "co2_scrubber",
        "name": "CO2 Gas Scrubbing Column",
        "category": "Gas-Liquid Absorption",
        "description": (
            "15 mol% CO2 flue gas is scrubbed counter-currently by lean aqueous solvent "
            "with axial dispersion and Goal-Seek column sizing."
        ),
        "recommended_goal_seek": {
            "node_id": "3",
            "vary_param": "height_m",
            "target_metric": "removal_pct",
            "target_value": 90.0,
        },
        "drawflow": _wrap_drawflow(
            {
                "1": _make_node(
                    "1",
                    "feed",
                    80,
                    120,
                    {
                        "label": "Rich Flue Gas",
                        "molar_flow_kmol_h": 20.0,
                        "T_C": 30.0,
                        "P_bar": 2.0,
                        "composition": {"N2": 0.85, "CO2": 0.15},
                    },
                    outputs={"output_1": [("3", "input_1")]},
                ),
                "2": _make_node(
                    "2",
                    "feed",
                    80,
                    340,
                    {
                        "label": "Lean Solvent",
                        "molar_flow_kmol_h": 280.0,
                        "T_C": 25.0,
                        "P_bar": 2.0,
                        "composition": {"H2O": 1.0},
                    },
                    outputs={"output_1": [("3", "input_2")]},
                ),
                "3": _make_node(
                    "3",
                    "mt_contactor",
                    420,
                    210,
                    {
                        "label": "CO2 Absorber",
                        "mode": "absorption",
                        "solute": "CO2",
                        "height_m": 6.0,
                        "diameter_m": 0.9,
                        "k1a_s": 0.08,
                        "D_ax1_m2_s": 0.005,
                        "D_ax2_m2_s": 0.00015,
                        "m_eq": 0.0125,
                        "isotherm_type": "linear",
                        "alpha_nl": 0.0,
                    },
                    inputs={"input_1": [("1", "output_1")], "input_2": [("2", "output_1")]},
                    outputs={"output_1": [("4", "input_1")], "output_2": [("5", "input_1")]},
                ),
                "4": _make_node(
                    "4",
                    "sink",
                    780,
                    120,
                    {"label": "Clean Vent Gas"},
                    inputs={"input_1": [("3", "output_1")]},
                ),
                "5": _make_node(
                    "5",
                    "sink",
                    780,
                    340,
                    {"label": "CO2-Rich Solvent"},
                    inputs={"input_1": [("3", "output_2")]},
                ),
            }
        ),
    },
    "pyridine_extractor": {
        "id": "pyridine_extractor",
        "name": "Pyridine-Chlorobenzene Extractor",
        "category": "Liquid-Liquid Extraction",
        "description": (
            "Liquid-liquid extraction of Pyridine from Chlorobenzene into Water with "
            "convex nonlinear equilibrium isotherm and solvent-pinch warning detection."
        ),
        "recommended_goal_seek": {
            "node_id": "3",
            "vary_param": "solvent_flow",
            "target_metric": "removal_pct",
            "target_value": 85.0,
        },
        "drawflow": _wrap_drawflow(
            {
                "1": _make_node(
                    "1",
                    "feed",
                    80,
                    120,
                    {
                        "label": "Organic Feed",
                        "molar_flow_kmol_h": 30.0,
                        "T_C": 25.0,
                        "P_bar": 1.5,
                        "composition": {"C6H5Cl": 0.85, "C5H5N": 0.15},
                    },
                    outputs={"output_1": [("3", "input_1")]},
                ),
                "2": _make_node(
                    "2",
                    "feed",
                    80,
                    340,
                    {
                        "label": "Water Extractant",
                        "molar_flow_kmol_h": 120.0,
                        "T_C": 25.0,
                        "P_bar": 1.5,
                        "composition": {"H2O": 1.0},
                    },
                    outputs={"output_1": [("3", "input_2")]},
                ),
                "3": _make_node(
                    "3",
                    "mt_contactor",
                    420,
                    210,
                    {
                        "label": "LLE Extractor",
                        "mode": "extraction",
                        "solute": "C5H5N",
                        "height_m": 5.0,
                        "diameter_m": 0.45,
                        "k1a_s": 0.0035,
                        "D_ax1_m2_s": 0.00015,
                        "D_ax2_m2_s": 0.00012,
                        "m_eq": 0.85,
                        "isotherm_type": "nonlinear_quadratic",
                        "alpha_nl": 0.00018,
                    },
                    inputs={"input_1": [("1", "output_1")], "input_2": [("2", "output_1")]},
                    outputs={"output_1": [("4", "input_1")], "output_2": [("5", "input_1")]},
                ),
                "4": _make_node(
                    "4",
                    "sink",
                    780,
                    120,
                    {"label": "Chlorobenzene Raffinate"},
                    inputs={"input_1": [("3", "output_1")]},
                ),
                "5": _make_node(
                    "5",
                    "sink",
                    780,
                    340,
                    {"label": "Pyridine Extract"},
                    inputs={"input_1": [("3", "output_2")]},
                ),
            }
        ),
    },
    "methanol_recycle_plant": {
        "id": "methanol_recycle_plant",
        "name": "Reactor + Flash + Recycle/Purge Plant",
        "category": "Reaction & Recycle Loop",
        "description": (
            "CO + 2 H2 -> CH3OH synthesis loop with 50 bar Flash separator, "
            "90% gas recycle converged via damped Wegstein iteration, and 10% purge."
        ),
        "recommended_goal_seek": None,
        "drawflow": _wrap_drawflow(
            {
                "1": _make_node(
                    "1",
                    "feed",
                    40,
                    140,
                    {
                        "label": "Fresh Syngas",
                        "molar_flow_kmol_h": 100.0,
                        "T_C": 40.0,
                        "P_bar": 50.0,
                        "composition": {"CO": 0.315, "H2": 0.655, "N2": 0.030},
                    },
                    outputs={"output_1": [("2", "input_1")]},
                ),
                "2": _make_node(
                    "2",
                    "mixer",
                    250,
                    180,
                    {"label": "Syngas Mixer"},
                    inputs={"input_1": [("1", "output_1")], "input_2": [("7", "output_1")]},
                    outputs={"output_1": [("3", "input_1")]},
                ),
                "3": _make_node(
                    "3",
                    "heater",
                    460,
                    180,
                    {"label": "Feed Preheater", "T_out_C": 250.0, "P_out_bar": 50.0},
                    inputs={"input_1": [("2", "output_1")]},
                    outputs={"output_1": [("4", "input_1")]},
                ),
                "4": _make_node(
                    "4",
                    "reactor",
                    670,
                    180,
                    {
                        "label": "Methanol Reactor",
                        "stoichiometry": {"CO": -1.0, "H2": -2.0, "CH3OH": 1.0},
                        "key_reactant": "CO",
                        "conversion": 0.28,
                        "T_out_C": 250.0,
                        "P_out_bar": 50.0,
                        "delta_H_rxn_kJ_mol": -90.7,
                    },
                    inputs={"input_1": [("3", "output_1")]},
                    outputs={"output_1": [("5", "input_1")]},
                ),
                "5": _make_node(
                    "5",
                    "heater",
                    880,
                    180,
                    {"label": "Effluent Condenser", "T_out_C": 35.0, "P_out_bar": 50.0},
                    inputs={"input_1": [("4", "output_1")]},
                    outputs={"output_1": [("6", "input_1")]},
                ),
                "6": _make_node(
                    "6",
                    "flash",
                    1090,
                    180,
                    {"label": "HP Flash Drum", "T_C": 35.0, "P_bar": 50.0},
                    inputs={"input_1": [("5", "output_1")]},
                    outputs={"output_1": [("7", "input_1")], "output_2": [("8", "input_1")]},
                ),
                "7": _make_node(
                    "7",
                    "splitter",
                    820,
                    410,
                    {"label": "Recycle / Purge Splitter", "split_ratios": [0.90, 0.10]},
                    inputs={"input_1": [("6", "output_1")]},
                    outputs={"output_1": [("2", "input_2")], "output_2": [("9", "input_1")]},
                ),
                "8": _make_node(
                    "8",
                    "sink",
                    1310,
                    120,
                    {"label": "Crude Methanol Product"},
                    inputs={"input_1": [("6", "output_2")]},
                ),
                "9": _make_node(
                    "9",
                    "sink",
                    1120,
                    430,
                    {"label": "Purge Gas"},
                    inputs={"input_1": [("7", "output_2")]},
                ),
            }
        ),
    },
}


def list_presets() -> list[dict[str, Any]]:
    """Return metadata + Drawflow payloads for all 4 starter plants."""
    return [copy.deepcopy(p) for p in STARTER_PRESETS.values()]


def get_preset(preset_id: str) -> dict[str, Any]:
    if preset_id not in STARTER_PRESETS:
        raise KeyError(f"Unknown preset_id: {preset_id!r}")
    return copy.deepcopy(STARTER_PRESETS[preset_id])
