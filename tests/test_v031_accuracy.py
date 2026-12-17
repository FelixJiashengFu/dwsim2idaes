"""Regression tests for the v0.3.1 accuracy fixes.

1. DWSIM's ReactionHeat is kJ/kmol per mole of base reactant (not kJ/kg).
2. Two-phase feeds are fixed by their vapour fraction, not their temperature.
3. The SmoothVLE temperature smoothing is tightened from IDAES' 0.01 K.
4. Saved DWSIM results that do not close a unit's mass balance are reported.
"""
import math

import pyomo.environ as pyo
import pytest
from idaes.core.solvers import get_solver

import fixture
from dwsim2idaes import convert, convert_file, read_flowsheet, validate
from dwsim2idaes import runtime as rt
from dwsim2idaes.codegen import reference_mass_imbalance

need_ipopt = pytest.mark.skipif(
    not get_solver().available(exception_flag=False), reason="ipopt unavailable"
)

DH = 124300.0          # J/mol of propane converted, as DWSIM stores it (kJ/kmol)


def _rxn(conv):
    (pkg,) = conv.reactions.values()
    (r,) = pkg["reactions"].values()
    return r


@pytest.mark.parametrize("nu", [1.0, 2.0])
def test_reaction_heat_is_per_mole_of_base_reactant(tmp_path, nu):
    path = fixture.conversion_reactor_flowsheet(tmp_path / "pdh.dwxmz", dh_rxn=DH, nu=nu)
    fs = read_flowsheet(path)
    (rx,) = fs.reaction_defs.values()
    assert rx.reaction_heat == DH                     # no molar-mass factor (44 g/mol)
    # IDAES wants J per mol of reaction extent: |nu_base| mol of propane per extent
    assert _rxn(convert(fs))["dh_rxn_ref"] == pytest.approx(DH * nu)


def test_reaction_heat_from_formation_enthalpies(tmp_path, monkeypatch):
    # no ReactionHeat stored: sum(nu_i * Hf_i[kJ/kg] * MW_i) / |nu_base|, as DWSIM computes it
    hf_kj_kg = {"Propane": -104680.0 / 44.09562, "Propylene": 20230.0 / 42.07974, "Hydrogen": 0.0}
    comps = {n: dict(fixture.COMPOUNDS[n], IG_Enthalpy_of_Formation_25C=repr(h)) for n, h in hf_kj_kg.items()}
    monkeypatch.setattr(fixture, "COMPOUNDS", dict(fixture.COMPOUNDS, **comps))
    path = fixture.conversion_reactor_flowsheet(tmp_path / "pdh.dwxmz", dh_rxn=0.0, nu=2.0)
    (rx,) = read_flowsheet(path).reaction_defs.values()
    assert rx.reaction_heat == pytest.approx(20230.0 + 104680.0, rel=1e-9)


@pytest.mark.solve
@need_ipopt
@pytest.mark.parametrize("nu", [1.0, 2.0])
def test_isothermal_reactor_duty_follows_dwsim_formula(tmp_path, nu):
    """DWSIM Reactor_Conversion: Q = H_out - H_in + ReactionHeat * |dN_base|."""
    duty = {}
    for dh in (0.0, DH):
        path = fixture.conversion_reactor_flowsheet(tmp_path / f"r{dh:g}.dwxmz", dh_rxn=dh, nu=nu)
        v = validate(convert_file(path), keep_model=True)
        assert v.optimal
        duty[dh] = pyo.value(v.model.fs.u_PDH_REACTOR.heat_duty[0])
    converted = 0.60 * 10.0 * 0.90                       # mol/s of propane
    assert duty[DH] - duty[0.0] == pytest.approx(DH * converted, rel=1e-6)


def _two_phase_feed_flash(path, T=355.5):
    z = {"Ethanol": 0.35, "Water": 0.65}
    streams = [
        fixture.stream("MAT-in", "FEED", T, 101325.0, 10.0, z, 0.35),
        fixture.stream("MAT-vap", "VAP", 355.5, 101325.0, 3.5, {"Ethanol": 0.56, "Water": 0.44}, 1.0),
        fixture.stream("MAT-liq", "LIQ", 355.5, 101325.0, 6.5, {"Ethanol": 0.24, "Water": 0.76}, 0.0),
    ]
    units = [fixture.unit("FL-1", "FLASH", "Vessel", ["MAT-in"], ["MAT-vap", "MAT-liq"])]
    nrtl = {("Ethanol", "Water"): dict(A12=-109.63, A21=1332.31, B12=0.0, B21=0.0, C12=0.0, C21=0.0,
                                       alpha12=0.3031)}
    return fixture.write(path, streams, units, compounds=("Ethanol", "Water"), package="NRTL", nrtl=nrtl)


def test_two_phase_feed_is_fixed_by_vapor_fraction(tmp_path):
    conv = convert_file(_two_phase_feed_flash(tmp_path / "f.dwxmz"))
    assert "vapor_fraction=0.35)" in conv.code


@pytest.mark.solve
@need_ipopt
def test_two_phase_feed_keeps_dwsim_phase_split(tmp_path):
    # a feed temperature 0.3 K off the IDAES value must not move the phase split
    v = validate(convert_file(_two_phase_feed_flash(tmp_path / "f.dwxmz", T=355.8)), keep_model=True)
    assert v.optimal and v.degrees_of_freedom == 0
    sb = v.model.fs.u_FLASH.control_volume.properties_in[0]
    assert pyo.value(sb.phase_frac["Vap"]) == pytest.approx(0.35, abs=1e-6)
    assert not sb.temperature.fixed


def test_smooth_vle_smoothing_is_tightened(tmp_path):
    from dwsim2idaes import load_module
    mod = load_module(convert_file(_two_phase_feed_flash(tmp_path / "f.dwxmz")).code)
    m = mod.build_model()
    eps = [p for p in m.component_objects(pyo.Param, descend_into=True)
           if p.local_name.startswith(("eps_1_", "eps_2_"))]
    assert eps
    assert {pyo.value(p) for p in eps} == {0.01, 0.0005}          # IDAES defaults
    assert rt.set_vle_smoothing(m) == len(eps)
    for p in eps:
        assert pyo.value(p) == rt.SMOOTH_VLE_EPS_K[0 if p.local_name.startswith("eps_1_") else 1]
    rt._reset_vle_smoothing(m)
    assert {pyo.value(p) for p in eps} == {0.01, 0.0005}


def test_complementarity_smoothing_scales_with_flow(tmp_path):
    # Pyomo stores default-valued Params sparsely; v0.3.0 changed none of them
    from dwsim2idaes import load_module
    m = load_module(convert_file(fixture.cooler_flash(tmp_path / "cf.dwxmz")).code).build_model()
    mod_streams = load_module(convert_file(fixture.cooler_flash(tmp_path / "cf2.dwxmz")).code).STREAMS
    rt.set_initial_guess(m, mod_streams)
    eps = [p for p in m.component_objects(pyo.Param, descend_into=True)
           if p.local_name.startswith(("eps_t_", "eps_z_"))]
    assert eps and rt.set_vle_smoothing(m, rel=1e-4) == len(eps)
    for p in eps:
        assert pyo.value(p) == pytest.approx(max(1e-4 * pyo.value(p.parent_block().flow_mol), 1e-8))
    snap = rt._snapshot(m)
    rt._reset_vle_smoothing(m)
    assert {pyo.value(p) for p in eps} == {1e-4}                  # IDAES default
    rt._restore(snap)
    assert pyo.value(eps[0]) == pytest.approx(1e-4 * pyo.value(eps[0].parent_block().flow_mol))


def test_reference_mass_imbalance_is_reported(tmp_path):
    fs = read_flowsheet(fixture.cooler_flash(tmp_path / "cf.dwxmz"))
    assert convert(fs).reference_imbalance == {}
    s2 = fs.stream_by_tag("S2")
    s2.flow_mass *= 1.05 if math.isfinite(s2.flow_mass) else 1.0
    s2.flow_mol *= 1.05
    rel = reference_mass_imbalance(fs, fs.unit_by_tag("COOLER"))
    assert rel == pytest.approx(0.05 / 1.05, rel=1e-6)
    conv = convert(fs)
    assert set(conv.reference_imbalance) == {"COOLER", "FLASH"}
    assert any("do not close the mass balance" in n for n in conv.notes)


@pytest.mark.solve
@need_ipopt
def test_inconsistent_two_phase_feed_keeps_dwsim_temperature(tmp_path):
    # 330 K is ~25 K below the IDAES bubble point of this feed, so its saved vapour
    # fraction (0.35) is not a small model offset: the DWSIM temperature is kept
    v = validate(convert_file(_two_phase_feed_flash(tmp_path / "f.dwxmz", T=330.0)), keep_model=True)
    assert v.optimal
    m = v.model
    sb = m.fs.u_FLASH.control_volume.properties_in[0]
    assert sb.temperature.fixed and pyo.value(sb.temperature) == pytest.approx(330.0)
    assert not any(c.active for c in rt._feed_vf_constraints(m))
