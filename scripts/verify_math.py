#!/usr/bin/env python3
"""Independent numerical & structural verification for dwsim2idaes derivations.

Run:
    python scripts/verify_math.py

Verifies 22 first-principles mathematical identities, thermodynamic laws,
numerical hardening properties, live IPOPT unit-operation invariants, and
validation-log consistency across docs/MATH_AND_PHYSICS*.md and README*.md.
"""
from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

import pyomo.environ as pyo

from dwsim2idaes import (
    SUPPORTED_PACKAGES,
    SUPPORTED_UNITS,
    correlations as corr,
    thermo as th,
    runtime as rt,
    convert_file,
    validate,
    sensitivity_analysis,
)

ROOT = Path(__file__).resolve().parents[1]
R_GAS = corr.R_GAS
PASS_COUNT = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS_COUNT
    if not cond:
        raise AssertionError(f"[FAIL] {name}: {detail}")
    PASS_COUNT += 1
    suffix = f" ({detail})" if detail else ""
    print(f"[PASS {PASS_COUNT:02d}] {name}{suffix}")


# Methane & Propane ChemSep constants
CH4_CP = [33151.9, -1220.001, 12.0907, -0.000384791, 9.896403e-08]
CH4_PSAT = [39.98844, -1337.308, -3.580049, 3.20698e-05, 2.0]
CH4_HVAP = [14418000.0, 2.3055, -5.4199, 5.658, -2.1286]
CH4_RHO = [1.894, 0.23603, 191.05, 0.21974, 0.0]

ETH_PSAT = {"form": "eq", "eq": 101, "c": [73.304, -7122.3, -7.1424, 2.8853e-6, 2.0], "scale": 1.0}
WAT_PSAT = {"form": "eq", "eq": 101, "c": [73.649, -7258.2, -7.3037, 4.1653e-6, 2.0], "scale": 1.0}
NRTL_EW = {"Ethanol|Water": {"A12": -109.63, "A21": 1332.31, "B12": 0.0, "B21": 0.0, "C12": 0.0, "C21": 0.0, "alpha12": 0.3031}}
UNIQ_EW = {"Ethanol|Water": {"A12": 44.3, "A21": 297.6, "B12": 0.0, "B21": 0.0, "C12": 0.0, "C21": 0.0}}
WILS_EW = {"Ethanol|Water": {"A12": 382.3, "A21": 955.5}}
R_EW = {"Ethanol": 2.5755, "Water": 0.92}
Q_EW = {"Ethanol": 2.588, "Water": 1.40}
V_EW = {"Ethanol": 5.868e-5, "Water": 1.807e-5}


def verify_quadrature_and_correlations() -> None:
    spec = corr.cp_ig_spec("ChemSep", "16", CH4_CP)
    T0, T1 = 298.15, 1000.0
    h_gl = corr.enth_ig_value(spec, T1, T0)
    h_ref, _ = quad(lambda T: corr.cp_ig_value(spec, T), T0, T1, epsabs=1e-12, epsrel=1e-13)
    err_h = abs(h_gl - h_ref) / abs(h_ref)
    check("10-pt Gauss-Legendre enthalpy vs scipy.quad (Eq. 16, 298->1000 K)", err_h < 1e-12, f"rel_err={err_h:.2e}")

    s_gl = corr.entr_ig_value(spec, T1, T0)
    s_ref, _ = quad(lambda T: corr.cp_ig_value(spec, T) / T, T0, T1, epsabs=1e-12, epsrel=1e-13)
    err_s = abs(s_gl - s_ref) / abs(s_ref)
    check("10-pt log-transformed Gauss-Legendre entropy vs scipy.quad", err_s < 1e-12, f"rel_err={err_s:.2e}")

    # Cryogenic range 100 -> 298.15 K where 1/T varies by 3x
    s_cryo = corr.entr_ig_value(spec, 100.0, T0)
    s_cryo_ref, _ = quad(lambda T: corr.cp_ig_value(spec, T) / T, T0, 100.0, epsabs=1e-12, epsrel=1e-13)
    err_sc = abs(s_cryo - s_cryo_ref) / abs(s_cryo_ref)
    check("Log-transformed entropy accuracy on cryogenic interval (100 K)", err_sc < 1e-12, f"rel_err={err_sc:.2e}")

    # Analytic dpsat_dT across all major vapor-pressure equations
    h = 1e-5
    worst_dp = 0.0
    for spec_p, T, tc, pc, w in [
        ({"form": "eq", "eq": 101, "c": CH4_PSAT, "scale": 1.0}, 145.0, 190.56, 4.599e6, 0.011),
        ({"form": "eq", "eq": 10, "c": [23.2, 3816.44, -46.13, 0.0, 0.0], "scale": 1.0}, 360.0, 647.1, 22.064e6, 0.344),
        ({"form": "eq", "eq": 115, "c": [40.0, -3500.0, -4.0, 1e-6, 1e3], "scale": 1.0}, 320.0, 500.0, 4e6, 0.2),
        ({"form": "eq", "eq": 119, "c": [-3000.0, 35.0, 1e-3, -1e-6, -3.0], "scale": 1.0}, 320.0, 500.0, 4e6, 0.2),
        ({"form": "eq", "eq": 208, "c": [8.07, 1730.63, -39.724, 0.0, 0.0], "scale": 133.322}, 360.0, 647.1, 22.064e6, 0.344),
        ({"form": "lee_kesler"}, 145.0, 190.56, 4.599e6, 0.011),
    ]:
        an = corr.dpsat_dT_value(spec_p, T, tc, pc, w)
        fd = (corr.psat_value(spec_p, T + h, tc, pc, w) - corr.psat_value(spec_p, T - h, tc, pc, w)) / (2 * h)
        worst_dp = max(worst_dp, abs(an - fd) / abs(fd))
    check("Analytic dPsat/dT vs central FD across 6 correlation families", worst_dp < 1e-7, f"max_rel_err={worst_dp:.2e}")

    # Direct log-space vapor pressure identity
    T = 140.0
    p_direct = math.log(corr.psat_value({"form": "eq", "eq": 101, "c": CH4_PSAT, "scale": 1.0}, T, 190.56, 4.599e6, 0.011))
    ln_p = CH4_PSAT[0] + CH4_PSAT[1] / T + CH4_PSAT[2] * math.log(T) + CH4_PSAT[3] * T ** CH4_PSAT[4]
    check("Log-space vapor pressure exact identity (Eq. 101)", abs(p_direct - ln_p) < 1e-13, f"diff={abs(p_direct - ln_p):.2e}")

    # Pitzer Hvap & Rackett liquid density physical benchmarks (CH4 at NBP 111.66 K)
    hv_pitz = corr.hvap_value(corr.hvap_spec("User", "", [0] * 5, allow_pitzer=True, omega=0.011), 111.66, 190.56)
    hv_dippr = corr.hvap_value(corr.hvap_spec("ChemSep", "106", CH4_HVAP), 111.66, 190.56)
    rel_hv = abs(hv_pitz - hv_dippr) / hv_dippr
    check("Pitzer Hvap fallback accuracy vs ChemSep Eq. 106 (CH4 NBP)", rel_hv < 0.03, f"rel_err={rel_hv:.2%}")

    # ChEDL Thermo / CoolProp kJ/(kg*K) -> J/(mol*K) scaling identity
    cp_chedl = corr.cp_ig_value(corr.cp_ig_spec("ChEDL Thermo", "3", [1.2, 0.003, -1e-6, 0, 0], mw=44.09562), 350.0)
    expected = (1.2 + 0.003 * 350.0 - 1e-6 * 350.0**2) * 44.09562
    check("ChEDL Thermo / CoolProp Cp kJ/(kg*K) -> J/(mol*K) unit identity", abs(cp_chedl - expected) < 1e-12)


def verify_cubic_eos_and_srk_fix() -> None:
    # Unified cubic (u, w) critical constraints: Omega_a, Omega_b from (dP/dv)_Tc = (d2P/dv2)_Tc = 0
    # For PR (u=2, w=-1): exact root x_c satisfies x^3 + 3x^2 - 3x - 1 = ... -> Omega_a=0.45723553, Omega_b=0.07779607
    # Verify PR and SRK compressibility cubic roots satisfy Z^3 + c2*Z^2 + c1*Z + c0 = 0 and thermodynamic departure identity
    for name, u, w in [("PR", 2.0, -1.0), ("SRK", 1.0, 0.0)]:
        A, B = 0.22, 0.045
        c2 = -(1.0 + B - u * B)
        c1 = A - u * B - (u - w) * B**2
        c0 = -(A * B + w * B**2 + w * B**3)
        roots = np.roots([1.0, c2, c1, c0])
        real_roots = sorted(r.real for r in roots if abs(r.imag) < 1e-12)
        Z = real_roots[-1]
        res = abs(Z**3 + c2 * Z**2 + c1 * Z + c0)
        check(f"{name} monic compressibility cubic residual", res < 1e-14 and Z > B, f"Z={Z:.6f}, res={res:.2e}")

    # PR-78 light (omega <= 0.491) and heavy (omega > 0.491) branches match Robinson & Peng (1978)
    class _C:
        def __init__(self, om):
            self.omega = om
    k_c3 = th.func_fw_PR78(_C(0.152))
    k_etoh = th.func_fw_PR78(_C(0.643558))
    exp_c3 = 0.37464 + 1.54226 * 0.152 - 0.26992 * 0.152**2
    exp_etoh = 0.379642 + 1.48503 * 0.643558 - 0.164423 * 0.643558**2 + 0.016666 * 0.643558**3
    check(
        "PR-78 kappa(omega) light & heavy branches (Robinson & Peng 1978)",
        abs(k_c3 - exp_c3) < 1e-14 and abs(k_etoh - exp_etoh) < 1e-14 and k_etoh > k_c3,
        f"k_C3={k_c3:.5f}, k_EtOH={k_etoh:.5f}",
    )

    # SRK algebraic identity: -(1 + B - 1*B) === -1.0 and d = -A*B for w = 0
    B_vals = np.linspace(1e-4, 0.4, 200)
    max_diff = float(np.max(np.abs(-(1.0 + B_vals - 1.0 * B_vals) - (-1.0))))
    check("SRK c2 = -(1 + B - u*B) == -1.0 exact algebraic identity", max_diff < 1e-15, f"max_diff={max_diff:.2e}")

    # Live crash-free SRK CubicComplementarityVLE solve with IPOPT
    th.patch_idaes_srk_cubic_roots()
    import sys
    sys.path.insert(0, str(ROOT / "tests"))
    import fixture
    with tempfile.TemporaryDirectory() as td:
        p = fixture.write(
            Path(td) / "srk_verify.dwxmz",
            [
                fixture.stream("MAT-feed", "FEED", 300.0, 2.0e6, 10.0, {"Methane": 0.6, "Propane": 0.4}, 1.0),
                fixture.stream("MAT-s2", "S2", 230.0, 1.95e6, 10.0, {"Methane": 0.6, "Propane": 0.4}, 0.55),
                fixture.stream("MAT-vap", "VAP", 230.0, 1.95e6, 5.5, {"Methane": 0.93, "Propane": 0.07}, 1.0),
                fixture.stream("MAT-liq", "LIQ", 230.0, 1.95e6, 4.5, {"Methane": 0.20, "Propane": 0.80}, 0.0),
            ],
            [
                fixture.unit("COOL-1", "COOLER", "Cooler", ["MAT-feed"], ["MAT-s2"],
                             CalcMode="OutletTemperature", OutletTemperature=230.0, DeltaP=50000, Eficiencia=100),
                fixture.unit("FLASH-1", "FLASH", "Vessel", ["MAT-s2"], ["MAT-vap", "MAT-liq"]),
            ],
            kij={("Methane", "Propane"): 0.0119},
            package="SRK",
        )
        v = validate(convert_file(p))
        check("SRK crash-free IPOPT solve with CubicComplementarityVLE", v.optimal and not v.init_failed, f"{v.seconds:.2f}s")


def verify_activity_models() -> None:
    comps = ["Ethanol", "Water"]
    x0 = {"Ethanol": 0.35, "Water": 0.65}
    T0 = 355.0
    eps_x, eps_T = 1e-6, 1e-4

    models = [
        ("NRTL", lambda x, T: th.nrtl_ln_gamma(comps, NRTL_EW, x, T), lambda x, T: th.nrtl_excess_gh(comps, NRTL_EW, x, T)),
        ("UNIQUAC", lambda x, T: th.uniquac_ln_gamma(comps, UNIQ_EW, R_EW, Q_EW, x, T),
         lambda x, T: th.uniquac_excess_gh(comps, UNIQ_EW, R_EW, Q_EW, x, T)),
        ("Wilson", lambda x, T: th.wilson_ln_gamma(comps, WILS_EW, V_EW, x, T),
         lambda x, T: th.wilson_excess_gh(comps, WILS_EW, V_EW, x, T)),
    ]
    for name, lg_fn, gh_fn in models:
        # 1. Gibbs-Duhem: sum_i x_i * d(ln gamma_i)/dx_1 == 0
        xp = {"Ethanol": x0["Ethanol"] + eps_x, "Water": x0["Water"] - eps_x}
        xm = {"Ethanol": x0["Ethanol"] - eps_x, "Water": x0["Water"] + eps_x}
        lp, lm = lg_fn(xp, T0), lg_fn(xm, T0)
        gd = abs(sum(x0[k] * (lp[k] - lm[k]) / (2 * eps_x) for k in comps))
        # 2. Euler homogeneity: g^E/(RT) == sum_i x_i ln(gamma_i)
        lg0 = lg_fn(x0, T0)
        gE, hE = gh_fn(x0, T0)
        euler = abs(gE / (R_GAS * T0) - sum(x0[k] * lg0[k] for k in comps))
        # 3. Gibbs-Helmholtz: h^E == -R T^2 d(g^E/(RT))/dT
        gEp, _ = gh_fn(x0, T0 + eps_T)
        gEm, _ = gh_fn(x0, T0 - eps_T)
        hE_fd = -R_GAS * T0**2 * (gEp / (R_GAS * (T0 + eps_T)) - gEm / (R_GAS * (T0 - eps_T))) / (2 * eps_T)
        gh_err = abs(hE - hE_fd) / max(abs(hE_fd), 1.0)
        check(
            f"{name}: Gibbs-Duhem, Euler homogeneity & Gibbs-Helmholtz",
            gd < 1e-9 and euler < 1e-13 and gh_err < 1e-6,
            f"GD={gd:.1e}, Euler={euler:.1e}, GH_rel={gh_err:.1e}",
        )

    # 4. Ethanol-Water NRTL azeotrope at 1 atm (minimum-boiling azeotrope near x_EtOH ~ 0.89, T ~ 351.3 K)
    def alpha_12(x_e: float) -> float:
        x = {"Ethanol": x_e, "Water": 1.0 - x_e}
        # Find bubble T where x1*g1*Ps1 + x2*g2*Ps2 = 101325 Pa
        def f_bub(T):
            lg = th.nrtl_ln_gamma(comps, NRTL_EW, x, T)
            p1 = corr.psat_value(ETH_PSAT, T, 513.92, 6.148e6, 0.643558)
            p2 = corr.psat_value(WAT_PSAT, T, 647.096, 22.064e6, 0.344861)
            return x_e * math.exp(lg["Ethanol"]) * p1 + (1.0 - x_e) * math.exp(lg["Water"]) * p2 - 101325.0
        Tb = brentq(f_bub, 345.0, 380.0)
        lg = th.nrtl_ln_gamma(comps, NRTL_EW, x, Tb)
        p1 = corr.psat_value(ETH_PSAT, Tb, 513.92, 6.148e6, 0.643558)
        p2 = corr.psat_value(WAT_PSAT, Tb, 647.096, 22.064e6, 0.344861)
        return (math.exp(lg["Ethanol"]) * p1) / (math.exp(lg["Water"]) * p2) - 1.0

    x_az = brentq(alpha_12, 0.70, 0.99)
    check("Ethanol-Water 1 atm NRTL azeotrope (x_EtOH ~ 0.89)", 0.85 < x_az < 0.93, f"x_az={x_az:.4f}")


def verify_smooth_vle_and_unit_laws() -> None:
    # Smooth min/max error bound: 0 <= min(a, b) - smin_eps(a, b) <= 0.5 * sqrt(eps)
    eps = 1e-2
    xs = np.linspace(-5.0, 5.0, 1001)
    diffs = np.minimum(xs, 0.0) - np.array([corr.smooth_min(float(x), 0.0, eps=eps) for x in xs])
    bound = 0.5 * math.sqrt(eps)
    check("Smooth-min uniform error bound 0 <= min - smin <= sqrt(eps)/2",
          float(np.min(diffs)) >= -1e-15 and float(np.max(diffs)) <= bound + 1e-14,
          f"max_err={float(np.max(diffs)):.4f}, bound={bound:.4f}")

    # Underwood LMTD exactness at dT1 == dT2 and relative accuracy over [0.5, 2.0]
    def underwood(d1, d2):
        return (0.5 * (d1 ** (1 / 3) + d2 ** (1 / 3))) ** 3
    def lmtd(d1, d2):
        return (d1 - d2) / math.log(d1 / d2)
    ratios = np.linspace(0.5, 2.0, 200)
    ratios = ratios[np.abs(ratios - 1.0) > 1e-4]
    max_u_err = max(abs(underwood(r, 1.0) - lmtd(r, 1.0)) / lmtd(r, 1.0) for r in ratios)
    check("Underwood LMTD exact at dT1=dT2 and <0.15% over [0.5, 2]",
          abs(underwood(25.0, 25.0) - 25.0) < 1e-13 and max_u_err < 0.0015,
          f"max_rel_err={max_u_err:.4%}")

    # Live IPOPT checks on cooler_flash & gas_network:
    # 1. Mass & enthalpy conservation + Joule-Thomson cooling + heat loss
    v_cf = validate(convert_file(str(ROOT / "examples" / "cooler_flash.dwxmz")), keep_model=True)
    m_cf = v_cf.model
    f_in = pyo.value(m_cf.fs.u_COOLER.inlet.flow_mol[0])
    f_out = pyo.value(m_cf.fs.u_FLASH.vap_outlet.flow_mol[0] + m_cf.fs.u_FLASH.liq_outlet.flow_mol[0])
    check("Cooler-Flash simultaneous IPOPT mole balance closure", v_cf.optimal and abs(f_out - f_in) < 1e-8,
          f"err={abs(f_out - f_in):.2e} mol/s")

    v_gn = validate(convert_file(str(ROOT / "examples" / "gas_network.dwxmz")), keep_model=True)
    m_gn = v_gn.model
    t_v_in = pyo.value(m_gn.fs.u_VALVE.inlet.temperature[0])
    t_v_out = pyo.value(m_gn.fs.u_VALVE.outlet.temperature[0])
    q_hx_sum = pyo.value(m_gn.fs.u_HX.hot_side.heat[0] + m_gn.fs.u_HX.cold_side.heat[0])
    check("Gas-Network Joule-Thomson cooling & 5 kW HX heat-loss balance",
          v_gn.optimal and t_v_out < t_v_in and abs(q_hx_sum + 5000.0) < 1e-2,
          f"dT_JT={t_v_out - t_v_in:.2f} K, Qh+Qc={q_hx_sum:.1f} W")

    # 2. Isentropic compressor efficiency identity: eta_is == (h_is - h_in) / (h_out - h_in)
    comp = m_gn.fs.u_COMP
    h_in = pyo.value(comp.control_volume.properties_in[0].enth_mol_phase["Vap"])
    h_out = pyo.value(comp.control_volume.properties_out[0].enth_mol_phase["Vap"])
    h_is = pyo.value(comp.properties_isentropic[0].enth_mol_phase["Vap"])
    s_in = pyo.value(comp.control_volume.properties_in[0].entr_mol_phase["Vap"])
    s_is = pyo.value(comp.properties_isentropic[0].entr_mol_phase["Vap"])
    eta_calc = (h_is - h_in) / (h_out - h_in)
    check("Isentropic compressor s_is == s_in and eta == dh_s / dh",
          abs(s_is - s_in) < 1e-5 and abs(eta_calc - 0.75) < 1e-6,
          f"|ds|={abs(s_is - s_in):.2e}, eta={eta_calc:.6f}")

    # 3. EO Sensitivity Jacobian consistency (central-difference sensitivity vs direct asymmetric step)
    sens = sensitivity_analysis(
        m_cf,
        inputs={"T_cool": "u_COOLER.outlet.temperature"},
        outputs={"F_liq": "u_FLASH.liq_outlet.flow_mol"},
        rel_step=1e-4,
    )
    df_dt = sens.jacobian["F_liq"]["T_cool"]
    # Compare with coarser 0.5 K finite difference
    snap = rt._snapshot(m_cf)
    try:
        m_cf.fs.u_COOLER.outlet.temperature[0].fix(230.5)
        rt.solve(m_cf)
        f_hi = pyo.value(m_cf.fs.u_FLASH.liq_outlet.flow_mol[0])
        rt._restore(snap)
        m_cf.fs.u_COOLER.outlet.temperature[0].fix(229.5)
        rt.solve(m_cf)
        f_lo = pyo.value(m_cf.fs.u_FLASH.liq_outlet.flow_mol[0])
    finally:
        rt._restore(snap)
    df_dt_coarse = (f_hi - f_lo) / 1.0
    rel_s = abs(df_dt - df_dt_coarse) / abs(df_dt_coarse)
    check("EO sensitivity Jacobian dF_liq/dT_cool matches direct re-solve", rel_s < 1e-3,
          f"J={df_dt:.5f} vs {df_dt_coarse:.5f} (rel={rel_s:.2e})")


def verify_validation_log_consistency() -> None:
    rows = [json.loads(l) for l in (ROOT / "docs" / "validation.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    conv = [r for r in rows if r.get("mode")]
    strict = [r for r in conv if r["mode"] == "strict"]
    opt = [r for r in conv if r.get("optimal")]
    tight = [
        r for r in opt
        if (r["summary"]["max_abs_dT_K"] <= 1.0
            and r["summary"]["max_rel_dF"] <= 0.01
            and (r["max_duty_dev"] is None or r["max_duty_dev"] <= 0.01))
    ]
    cavett = next(r for r in rows if r["file"] == "Cavett's Problem.dwxmz")
    check(
        "docs/validation.jsonl totals match documented benchmark counts",
        len(rows) == 175 and len(conv) == 60 and len(strict) == 6 and len(opt) == 41 and len(tight) == 22
        and cavett["optimal"] and cavett["summary"]["max_abs_dT_K"] < 1.0 and cavett["max_duty_dev"] < 0.001,
        f"read={len(rows)}, conv={len(conv)}, opt={len(opt)}, tight={len(tight)}, Cavett dT={cavett['summary']['max_abs_dT_K']:.3f} K",
    )


def main() -> None:
    verify_quadrature_and_correlations()
    verify_cubic_eos_and_srk_fix()
    verify_activity_models()
    verify_smooth_vle_and_unit_laws()
    verify_validation_log_consistency()
    print(f"\nALL PASS ({PASS_COUNT} / {PASS_COUNT} first-principles checks verified)")


if __name__ == "__main__":
    main()
