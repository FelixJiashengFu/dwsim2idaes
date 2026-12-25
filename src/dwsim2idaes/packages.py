"""Which property package of a file a unit is converted with.

Every unit of a DWSIM file names a property package, and so does every stream. The saved
results show what each of them is used for (175 sample files, 29 of which have units and
streams with different packages):

* The saved state of a stream is that of the stream's own package: its phase split, its
  enthalpy and, if the unit passes on pressure and enthalpy, its temperature. This holds
  for 99 of the 101 streams that can tell two packages apart; the other two are copies
  made by a Recycle block.
* The package a unit names only calculates inside the unit: the phase split of a vessel,
  the composition of an equilibrium reactor, the isentropic step of a compressor, the duty
  of a heater.

A converted unit has one package for its inlets and outlets. It gets the one of its outlet
streams, except where the named package decides what the products are, and for heaters
where the named package reproduces the outlet as well and the duty better.
"""
from __future__ import annotations

import logging
import math
from dataclasses import replace
from typing import Dict, Iterable, List, Tuple

from .ir import Flowsheet, Stream, Unit

_log = logging.getLogger("dwsim2idaes")

# the package they name decides the composition or the temperature of their products
DECIDED_INSIDE = {"Vessel", "Reactor_Equilibrium", "Reactor_Gibbs", "Reactor_Conversion", "ShortcutColumn",
                  "DistillationColumn", "AbsorptionColumn", "CapeOpenUO", "Compressor", "Expander"}
# a vapour fraction this close to the saved one counts as reproduced
SPLIT_TOL = 0.01
OWN_STATE = "the saved state of a stream is that of its own package"


def _flowing(fs: Flowsheet, ids: Iterable[str]) -> List[Stream]:
    streams = [fs.streams[i] for i in ids if i in fs.streams]
    largest = max((s.flow_mol for s in fs.streams.values() if math.isfinite(s.flow_mol)), default=0.0)
    return [s for s in streams if s.flow_mol > 1e-9 * largest]


def _stream_package(fs: Flowsheet, u: Unit) -> str:
    """The package the outlets of ``u`` share, "" if there is no such package.

    A heat exchanger is converted side by side with the packages of its inlets.
    """
    streams = _flowing(fs, (u.inlets if u.kind == "HeatExchanger" else u.outlets).values())
    ids = {s.package_id for s in streams}
    return ids.pop() if len(ids) == 1 and ids <= set(fs.packages) else ""


def _same_data(fs: Flowsheet, a: str, b: str) -> bool:
    """True if two packages of the file become the same IDAES package."""
    from .thermo import ThermoError, thermo_spec
    names = [n for n in fs.compounds if any(s.z.get(n, 0.0) > 1e-12 for s in fs.streams.values())]
    try:
        specs = [thermo_spec(fs, fs.packages[i], names) for i in (a, b)]
    except ThermoError:
        return False
    for spec in specs:
        spec.pop("notes")
    return specs[0] == specs[1]


def _outlet(fs: Flowsheet, u: Unit, package_id: str) -> Tuple[float, float]:
    """``(error of the vapour fraction of the outlet, relative error of the duty)`` of a
    heater with one package of the file, at the saved temperatures. Nothing is solved."""
    import numpy as np

    from .audit import _Package, _stored_duty
    from .equilibrium import flash, fugacity_model
    from .thermo import thermo_spec
    (inlet,), (out,) = (_flowing(fs, ports.values()) for ports in (u.inlets, u.outlets))
    names = [n for n in fs.compounds if max(inlet.z.get(n, 0.0), out.z.get(n, 0.0)) > 1e-12]
    spec = thermo_spec(fs, fs.packages[package_id], names)
    spec.pop("notes")
    package = _Package(spec, names, fs)
    # with the saved phase split: a flash can turn a saturated inlet over
    h_in = package.enthalpy(inlet)

    z, y, x = (package.composition(c) for c in (out.z, out.vapor.x, out.liquid.x))
    package.set_state(out, z)
    model = fugacity_model(package.sb)
    # without the saved K-values a flash can end in another liquid, e.g. pure water
    ln_k = np.log([max(y[j], 1e-60) / max(x[j], 1e-60) for j in model.comps]) if x and y else None
    found = flash(model, out.temperature, np.array([max(z[j], 1e-60) for j in model.comps]), ln_k)
    vf = found.vapor_fraction
    if found.phase == "two":
        h_out = sum(share * package.phase_enthalpy(phase, dict(zip(model.comps, c.tolist())))
                    for phase, share, c in (("Vap", vf, found.y), ("Liq", 1.0 - vf, found.x)))
    else:
        h_out = package.phase_enthalpy("Liq" if found.phase == "Liq" else "Vap", z)
    if math.isnan(vf):                  # one fluid phase: "vapour" and "liquid" are only names
        vf = round(out.vapor_fraction)
    duty = _stored_duty(u)
    return abs(vf - out.vapor_fraction), (out.flow_mol * (h_out - h_in) - duty) / max(abs(duty), 1.0)


def _heater_keeps(fs: Flowsheet, u: Unit, other: str) -> Tuple[bool, str]:
    """``(True to keep the package a heater or cooler names, reason)``.

    Its duty is saved by the named package, its outlet by ``other``, so the file has a
    number for each. The outlet counts first, then the duty.
    """
    given = u.params.get("CalcMode") in ("OutletTemperature", "TemperatureChange", "OutletVaporFraction")
    if not given and all(s.spec_type == "Temperature_and_Pressure" for s in _flowing(fs, u.outlets.values())):
        return True, ""                 # DWSIM 5: the named package found the temperature for the duty
    try:
        (split, first), (_, second) = (_outlet(fs, u, i) for i in (u.package_id, other))
    except Exception as err:            # e.g. a package that is not supported
        _log.debug("%s not evaluated with both packages: %s", u.tag, str(err)[:120])
        return False, OWN_STATE
    if split > SPLIT_TOL:
        return False, f"the first misses the saved phase split of the outlet by {split:.2g}"
    return abs(first) <= abs(second), (f"both reproduce the outlet, and the duty deviates by {first:+.1%} with the "
                                       f"first and {second:+.1%} with the second")


def with_used_packages(fs: Flowsheet, kinds: Iterable[str]) -> Flowsheet:
    """``fs`` with the package each unit of the given ``kinds`` is converted with.

    A unit keeps its own if the converter does not know the other. The result is a copy; a
    unit that gets another package than the one it names is listed in its notes.
    """
    from .thermo import SUPPORTED_PACKAGES
    units: Dict[str, Unit] = dict(fs.units)
    notes = list(fs.notes)
    for uid, u in fs.units.items():
        other = _stream_package(fs, u)
        if (u.kind not in kinds or u.kind in DECIDED_INSIDE or not other or other == u.package_id
                or fs.packages[other].kind not in SUPPORTED_PACKAGES
                or u.package_id not in fs.packages or _same_data(fs, u.package_id, other)):
            continue
        keep, reason = _heater_keeps(fs, u, other) if u.kind in ("Heater", "Cooler") else (False, OWN_STATE)
        if keep:
            continue
        units[uid] = replace(u, package_id=other)
        named, own = (fs.packages[i].tag or fs.packages[i].kind for i in (u.package_id, other))
        notes.append(f"{u.kind} '{u.tag}' names the property package '{named}', but DWSIM calculated the streams it "
                     f"{'takes in' if u.kind == 'HeatExchanger' else 'produces'} with '{own}'; it is converted with "
                     f"'{own}' ({reason})")
    return replace(fs, units=units, notes=notes) if notes != fs.notes else fs
