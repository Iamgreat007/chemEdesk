"""End-to-end flowsheet compiler, Wegstein recycle, and FastAPI REST verification."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app import app

client = TestClient(app)


def test_health_and_presets_endpoints():
    """Verify /api/health and /api/presets return expected metadata and all 4 starter plants."""
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    h_data = r_health.json()
    assert h_data["status"] == "ok"
    assert h_data["species_count"] == 13
    assert h_data["device"] in ("cpu", "cuda:0")

    r_presets = client.get("/api/presets")
    assert r_presets.status_code == 200
    presets = r_presets.json()["presets"]
    preset_ids = {p["id"] for p in presets}
    assert preset_ids == {
        "steam_condenser",
        "co2_scrubber",
        "pyridine_extractor",
        "methanol_recycle_plant",
    }

    r_missing = client.get("/api/presets/does_not_exist")
    assert r_missing.status_code == 404


@pytest.mark.parametrize(
    "preset_id",
    ["steam_condenser", "co2_scrubber", "pyridine_extractor", "methanol_recycle_plant"],
)
def test_all_starter_plants_mass_balance_closure(preset_id: str):
    """All 4 starter plants must solve via POST /api/simulate with mass balance closure < 1e-4."""
    preset = client.get(f"/api/presets/{preset_id}").json()
    res = client.post("/api/simulate", json={"drawflow": preset["drawflow"]})
    assert res.status_code == 200
    payload = res.json()

    summary = payload["plant_summary"]
    assert summary["mass_balance_rel_error"] < 1e-4
    assert summary["mass_balance_closed"] is True
    assert summary["total_feed_kg_h"] > 0.0
    assert summary["total_product_kg_h"] > 0.0

    # Every stream must expose valid telemetry, phase badge, and normalized mol%/wt%
    assert len(payload["stream_list"]) > 0
    for st in payload["stream_list"]:
        assert st["molar_flow_kmol_h"] > 0.0
        assert st["mass_flow_kg_h"] > 0.0
        assert st["phase"] in ("L", "V", "2-Phase")
        assert abs(sum(st["mol_pct"].values()) - 100.0) < 0.05
        assert abs(sum(st["wt_pct"].values()) - 100.0) < 0.05

    # Sankey diagram links must be populated with positive mass flows
    assert len(payload["sankey"]["links"]) > 0
    assert all(lnk["value_kg_h"] > 0.0 for lnk in payload["sankey"]["links"])


def test_starter_plant_specific_physics():
    """Verify unit-specific physics, recycle convergence, and pinch warnings across the 4 presets."""
    # 1. Steam Condenser & Subcooler
    sim_hx = client.post("/api/simulate", json={"preset_id": "steam_condenser"}).json()
    hx_node = sim_hx["nodes"]["3"]
    hx_detail = hx_node["hx_detail"]
    assert hx_detail["x_hot"][0] >= 0.99
    assert hx_detail["x_hot_out"] <= 0.01
    assert hx_detail["energy_balance_rel_error"] < 1e-3
    assert len(hx_detail["Q_cum_kW"]) == len(hx_detail["T_hot_C"])
    assert len(hx_detail["zones_hot"]) >= 2

    # 2. CO2 Gas Scrubbing Column
    sim_co2 = client.post("/api/simulate", json={"preset_id": "co2_scrubber"}).json()
    mt_co2 = sim_co2["nodes"]["3"]["mt_detail"]
    assert mt_co2["mass_balance_rel_error"] < 1e-3
    assert mt_co2["removal_pct"] > 80.0
    assert "op_C1" in mt_co2["mccabe_thiele"]
    vent_stream = sim_co2["streams"]["3:output_1->4:input_1"]
    rich_solvent = sim_co2["streams"]["3:output_2->5:input_1"]
    assert vent_stream["mol_pct"]["CO2"] < 3.5
    assert rich_solvent["species_molar_kmol_h"].get("CO2", 0.0) > 2.0

    # 3. Pyridine-Chlorobenzene Extractor (nonlinear isotherm + solvent pinch warning)
    sim_lle = client.post("/api/simulate", json={"preset_id": "pyridine_extractor"}).json()
    mt_lle = sim_lle["nodes"]["3"]["mt_detail"]
    assert mt_lle["mass_balance_rel_error"] < 1e-3
    assert sim_lle["streams"]["3:output_2->5:input_1"]["species_molar_kmol_h"].get("C5H5N", 0.0) > 1.0
    assert any(w["code"] in ("MT_MIN_SOLVENT_VIOLATION", "MT_EQUILIBRIUM_PINCH") for w in sim_lle["warnings"])

    # 4. Reactor + Flash + Recycle/Purge Plant (Wegstein loop convergence)
    sim_rec = client.post("/api/simulate", json={"preset_id": "methanol_recycle_plant"}).json()
    summary = sim_rec["plant_summary"]
    assert summary["has_recycle"] is True
    assert summary["recycle_converged"] is True
    assert summary["recycle_max_rel_err"] < 1e-5

    # Overall CO conversion with 90% recycle must far exceed single-pass 28% conversion
    fresh_co = sim_rec["streams"]["1:output_1->2:input_1"]["species_molar_kmol_h"]["CO"]
    purge_co = sim_rec["streams"]["7:output_2->9:input_1"]["species_molar_kmol_h"].get("CO", 0.0)
    prod_co = sim_rec["streams"]["6:output_2->8:input_1"]["species_molar_kmol_h"].get("CO", 0.0)
    overall_co_conv = 1.0 - (purge_co + prod_co) / fresh_co
    assert overall_co_conv > 0.65

    # Liquid flash bottom product should be high-purity Methanol
    meoh_product = sim_rec["streams"]["6:output_2->8:input_1"]
    assert meoh_product["phase"] == "L"
    assert meoh_product["mol_pct"]["CH3OH"] > 95.0

    # Inert N2 species balance closure around entire recycle loop
    fresh_n2 = sim_rec["streams"]["1:output_1->2:input_1"]["species_molar_kmol_h"]["N2"]
    out_n2 = (
        sim_rec["streams"]["7:output_2->9:input_1"]["species_molar_kmol_h"].get("N2", 0.0)
        + sim_rec["streams"]["6:output_2->8:input_1"]["species_molar_kmol_h"].get("N2", 0.0)
    )
    assert abs(fresh_n2 - out_n2) / fresh_n2 < 1e-4


def test_goal_seek_api_hx_and_mt():
    """Verify POST /api/goal-seek converges and updates full plant flowsheet cleanly."""
    # 1. Steam Condenser: solve tube length L for T_hot_out_C = 65.0 C
    p_hx = client.get("/api/presets/steam_condenser").json()
    r_gs_hx = client.post(
        "/api/goal-seek",
        json={
            "drawflow": p_hx["drawflow"],
            "node_id": "3",
            "vary_param": "length_m",
            "target_metric": "T_hot_out_C",
            "target_value": 65.0,
        },
    )
    assert r_gs_hx.status_code == 200
    d_hx = r_gs_hx.json()
    assert d_hx["goal_seek"]["converged"] is True
    assert abs(d_hx["goal_seek"]["achieved_value"] - 65.0) < 0.5
    assert abs(d_hx["simulation"]["nodes"]["3"]["T_hot_out_C"] - 65.0) < 0.5
    assert d_hx["simulation"]["plant_summary"]["mass_balance_rel_error"] < 1e-4

    # 2. CO2 Scrubber: solve column height H for 90% removal
    p_co2 = client.get("/api/presets/co2_scrubber").json()
    r_gs_co2 = client.post(
        "/api/goal-seek",
        json={
            "drawflow": p_co2["drawflow"],
            "node_id": "3",
            "vary_param": "height_m",
            "target_metric": "removal_pct",
            "target_value": 90.0,
        },
    )
    assert r_gs_co2.status_code == 200
    d_co2 = r_gs_co2.json()
    assert d_co2["goal_seek"]["converged"] is True
    assert abs(d_co2["goal_seek"]["achieved_value"] - 90.0) < 0.5
    assert d_co2["simulation"]["plant_summary"]["mass_balance_rel_error"] < 1e-4

    # 3. Pyridine Extractor: solve solvent flow S for 85% extraction (updates upstream feed!)
    p_lle = client.get("/api/presets/pyridine_extractor").json()
    r_gs_lle = client.post(
        "/api/goal-seek",
        json={
            "drawflow": p_lle["drawflow"],
            "node_id": "3",
            "vary_param": "solvent_flow",
            "target_metric": "removal_pct",
            "target_value": 85.0,
        },
    )
    assert r_gs_lle.status_code == 200
    d_lle = r_gs_lle.json()
    assert d_lle["goal_seek"]["converged"] is True
    assert abs(d_lle["goal_seek"]["achieved_value"] - 85.0) < 0.5
    assert abs(d_lle["simulation"]["nodes"]["3"]["removal_pct"] - 85.0) < 0.5
    assert d_lle["simulation"]["plant_summary"]["mass_balance_rel_error"] < 1e-4


def test_static_frontend_served():
    """Verify FastAPI serves index.html, styles.css, and app.js cleanly."""
    r_idx = client.get("/")
    assert r_idx.status_code == 200
    assert "drawflow" in r_idx.text.lower()
    assert "plotly" in r_idx.text.lower()

    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200
