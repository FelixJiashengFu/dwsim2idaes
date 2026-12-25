"""Which property package of a file a unit is converted with.

Every unit of a DWSIM file names a property package, and so does every stream. The saved
results show what each of them is used for (175 sample files, 29 of which have units and
streams with different packages):

* The saved state of a stream is that of the stream's own package: its phase split, its
  enthalpy and, if the unit passes on pressure and enthalpy, its temperature. This holds
  for 99 of the 101 streams that can tell two packages apart; the other two are copies
  made by a Recycle block.
* The package a unit names only calculates inside the unit: the phase split of a vessel,
  the composition of an equilibrium reactor, the duty of a heater.

A converted unit has one package for its inlets and outlets. It gets the one of its outlet
streams, except where the named package decides what the products are.
"""
from __future__ import annotations

import logging
import math
from dataclasses import replace
from typing import Dict, Iterable, List, Optional

from .ir import Flowsheet, Stream, Unit

_log = logging.getLogger("dwsim2idaes")

# the package they name decides the composition of their products
SEPARATES_OR_REACTS = {"Vessel", "Reactor_Equilibrium", "Reactor_Gibbs", "Reactor_Conversion", "ShortcutColumn",
                       "DistillationColumn", "AbsorptionColumn"}
# their saved duty or power comes from the package they name
_WITH_DUTY = {"Heater", "Cooler", "Compressor", "Expander"}
_TEMPERATURE_GIVEN = {"OutletTemperature", "TemperatureChange", "OutletVaporFraction"}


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


def _unit_found_temperature(fs: Flowsheet, u: Unit) -> bool:
    """True if ``u`` calculated the temperature of its outlet with the package it names.

    DWSIM 5 passes temperature and pressure on in that case, later versions the enthalpy.
    """
    return (u.kind in _WITH_DUTY and u.params.get("CalcMode") not in _TEMPERATURE_GIVEN
            and all(s.spec_type == "Temperature_and_Pressure" for s in _flowing(fs, u.outlets.values())))


def _outlet_temperature(fs: Flowsheet, u: Unit, package_id: str) -> Optional[float]:
    """The outlet temperature, K, that the saved duty of ``u`` gives with a package.

    None if the package cannot be evaluated or gives none within 200 K of the saved one.
    """
    import numpy as np

    from .audit import _Package, _stored_duty
    from .equilibrium import flash, fugacity_model
    from .thermo import thermo_spec

    ins, outs = _flowing(fs, u.inlets.values()), _flowing(fs, u.outlets.values())
    names = [n for n in fs.compounds if any(s.z.get(n, 0.0) > 1e-12 for s in ins + outs)]
    try:
        spec = thermo_spec(fs, fs.packages[package_id], names)
        spec.pop("notes")
        package = _Package(spec, names, fs)

        def enthalpy(s: Stream, T: float) -> float:
            """W, with the phase split the package itself finds next to the saved one."""
            z, y, x = (package.composition(c) for c in (s.z, s.vapor.x, s.liquid.x))
            package.set_state(replace(s, temperature=T), z)
            model = fugacity_model(package.sb)
            # without the saved K-values a flash can end in another liquid, e.g. pure water
            ln_k = np.log([max(y[j], 1e-60) / max(x[j], 1e-60) for j in model.comps]) if x and y else None
            found = flash(model, T, np.array([max(z[j], 1e-60) for j in model.comps]), ln_k)
            if found.phase != "two":
                return s.flow_mol * package.phase_enthalpy("Liq" if found.phase == "Liq" else "Vap", z)
            return s.flow_mol * sum(share * package.phase_enthalpy(phase, dict(zip(model.comps, x.tolist())))
                                    for phase, share, x in (("Vap", found.vapor_fraction, found.y),
                                                            ("Liq", 1.0 - found.vapor_fraction, found.x)))

        target = sum(enthalpy(s, s.temperature) for s in ins) + _stored_duty(u)
        lo, hi = outs[0].temperature - 200.0, outs[0].temperature + 200.0
        # approach from the saved temperature: correlations need not hold 200 K away
        step, T = 5.0, outs[0].temperature
        below = sum(enthalpy(s, T) for s in outs) < target
        while lo < T < hi:
            following = T + (step if below else -step)
            if (sum(enthalpy(s, following) for s in outs) < target) != below:
                lo, hi = sorted((T, following))
                break
            T, step = following, 2.0 * step
        else:
            return None
        while hi - lo > 1e-3:
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if sum(enthalpy(s, mid) for s in outs) < target else (lo, mid)
        return 0.5 * (lo + hi)
    except Exception as err:            # a hint for a choice, never worth a failure
        _log.debug("no outlet temperature of %s with %s: %s", u.tag, package_id, str(err)[:120])
        return None


def with_used_packages(fs: Flowsheet, kinds: Iterable[str]) -> Flowsheet:
    """``fs`` with the package each unit of the given ``kinds`` is converted with.

    A copy; a unit that gets another package than the one it names is listed in its notes.
    """
    units: Dict[str, Unit] = dict(fs.units)
    notes = list(fs.notes)
    for uid, u in fs.units.items():
        other = _stream_package(fs, u)
        if (u.kind not in kinds or u.kind in SEPARATES_OR_REACTS or not other or other == u.package_id
                or u.package_id not in fs.packages or _same_data(fs, u.package_id, other)):
            continue
        named, own = (fs.packages[i].tag or fs.packages[i].kind for i in (u.package_id, other))
        what = f"{u.kind} '{u.tag}' names the property package '{named}', but the streams it "
        what += f"{'takes in' if u.kind == 'HeatExchanger' else 'produces'} were calculated with '{own}'"
        if _unit_found_temperature(fs, u):
            saved = _flowing(fs, u.outlets.values())[0].temperature
            found = [_outlet_temperature(fs, u, i) for i in (u.package_id, other)]
            if None not in found:
                keep = abs(found[0] - saved) <= abs(found[1] - saved)
                notes.append(f"{what}; with its saved duty the outlet gets {found[0]:.1f} K with '{named}' and "
                             f"{found[1]:.1f} K with '{own}' (saved: {saved:.1f} K), so it is converted with "
                             f"'{named if keep else own}'")
                if not keep:
                    units[uid] = replace(u, package_id=other)
                continue
        units[uid] = replace(u, package_id=other)
        notes.append(f"{what}; it is converted with '{own}', which reproduces them"
                     + (f" (its saved duty can be that of '{named}')" if u.kind in _WITH_DUTY else ""))
    return replace(fs, units=units, notes=notes) if notes != fs.notes else fs
