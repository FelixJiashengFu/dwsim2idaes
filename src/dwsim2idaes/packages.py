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
streams, except where the named package decides what the products are, and for heaters and
compressors where the named package reproduces the outlet as well and the duty better.
"""
from __future__ import annotations

import logging
import math
from dataclasses import replace
from typing import Dict, Iterable, List, Tuple

from .ir import Flowsheet, Stream, Unit

_log = logging.getLogger("dwsim2idaes")

# the package they name decides the composition of their products
SEPARATES_OR_REACTS = {"Vessel", "Reactor_Equilibrium", "Reactor_Gibbs", "Reactor_Conversion", "ShortcutColumn",
                       "DistillationColumn", "AbsorptionColumn", "CapeOpenUO"}
# their duty or power is saved by the package they name
WITH_DUTY = {"Heater", "Cooler", "Compressor", "Expander"}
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


class _Trial:
    """A unit at its saved state, evaluated with one package of the file. Nothing is solved."""

    def __init__(self, fs: Flowsheet, u: Unit, package_id: str):
        from .audit import _Package, _stored_duty
        from .thermo import thermo_spec
        self.ins, self.outs = _flowing(fs, u.inlets.values()), _flowing(fs, u.outlets.values())
        names = [n for n in fs.compounds if any(s.z.get(n, 0.0) > 1e-12 for s in self.ins + self.outs)]
        spec = thermo_spec(fs, fs.packages[package_id], names)
        spec.pop("notes")
        self.package = _Package(spec, names, fs)
        self.duty = _stored_duty(u)
        # with the saved phase split: a flash can turn a saturated inlet over
        self.target = sum(s.flow_mol * self.package.enthalpy(s) for s in self.ins) + self.duty

    def state(self, s: Stream, T: float) -> Tuple[float, float]:
        """Vapour fraction (NaN: one fluid phase) and enthalpy flow, W, of a stream at ``T``,
        with the phase split the package finds next to the saved one."""
        import numpy as np

        from .equilibrium import flash, fugacity_model
        package = self.package
        z, y, x = (package.composition(c) for c in (s.z, s.vapor.x, s.liquid.x))
        package.set_state(replace(s, temperature=T), z)
        model = fugacity_model(package.sb)
        # without the saved K-values a flash can end in another liquid, e.g. pure water
        ln_k = np.log([max(y[j], 1e-60) / max(x[j], 1e-60) for j in model.comps]) if x and y else None
        found = flash(model, T, np.array([max(z[j], 1e-60) for j in model.comps]), ln_k)
        if found.phase != "two":
            h = package.phase_enthalpy("Liq" if found.phase == "Liq" else "Vap", z)
        else:
            h = sum(share * package.phase_enthalpy(phase, dict(zip(model.comps, c.tolist())))
                    for phase, share, c in (("Vap", found.vapor_fraction, found.y),
                                            ("Liq", 1.0 - found.vapor_fraction, found.x)))
        return found.vapor_fraction, s.flow_mol * h

    def excess(self, T: float) -> float:
        """Enthalpy flow of the outlets at ``T`` above what the saved duty gives, W."""
        return sum(self.state(s, T)[1] for s in self.outs) - self.target

    def split_error(self) -> float:
        """Largest error of the vapour fraction of an outlet at its saved temperature."""
        found = [(s.vapor_fraction, self.state(s, s.temperature)[0]) for s in self.outs]
        return max(min(saved, 1.0 - saved) if math.isnan(vf) else abs(vf - saved) for saved, vf in found)

    def temperature(self) -> float:
        """Outlet temperature, K, for the saved duty; ArithmeticError if none is near."""
        low = high = self.outs[0].temperature
        step, below = 5.0, self.excess(low) < 0.0
        while (self.excess(high if below else low) < 0.0) == below:     # away from the saved one
            if step > 160.0:
                raise ArithmeticError("no outlet temperature near the saved one")
            low, high = (high, high + step) if below else (low - step, low)
            step *= 2.0
        while high - low > 1e-3:
            mid = 0.5 * (low + high)
            low, high = (mid, high) if self.excess(mid) < 0.0 else (low, mid)
        return 0.5 * (low + high)


def _temperature_given(fs: Flowsheet, u: Unit) -> bool:
    """False if ``u`` calculated its outlet temperature with the package it names.

    DWSIM 5 then passes temperature and pressure on; later versions pass the enthalpy, and
    the outlet stream finds the temperature.
    """
    return (u.params.get("CalcMode") in ("OutletTemperature", "TemperatureChange", "OutletVaporFraction")
            or any(s.spec_type != "Temperature_and_Pressure" for s in _flowing(fs, u.outlets.values())))


def _keep_named(fs: Flowsheet, u: Unit, other: str) -> Tuple[bool, str]:
    """``(True to keep the package a heater or compressor names, reason)``.

    Its duty is saved by the named package, its outlet by ``other``, so the file has a
    number for each. The outlet counts first, then the duty.
    """
    try:
        trials = [_Trial(fs, u, i) for i in (u.package_id, other)]
        if not _temperature_given(fs, u):
            saved = trials[0].outs[0].temperature
            T = [t.temperature() for t in trials]
            keep = abs(T[0] - saved) <= 2.0 * abs(T[1] - saved)         # it did find this temperature
            return keep, (f"with the saved duty the outlet gets {T[0]:.1f} K with the first and {T[1]:.1f} K "
                          f"with the second, {saved:.1f} K in the file")
        error = trials[0].split_error()
        if error > SPLIT_TOL:
            return False, f"the first misses the saved phase split of the outlet by {error:.2g}"
        q = max(abs(trials[0].duty), 1.0)
        gaps = [t.excess(t.outs[0].temperature) / q for t in trials]
        return abs(gaps[0]) <= abs(gaps[1]), (f"both reproduce the outlet, and the duty deviates by {gaps[0]:+.1%} "
                                              f"with the first and {gaps[1]:+.1%} with the second")
    except Exception as err:            # e.g. a package that is not supported
        _log.debug("%s not evaluated with both packages: %s", u.tag, str(err)[:120])
        return False, OWN_STATE


def with_used_packages(fs: Flowsheet, kinds: Iterable[str]) -> Flowsheet:
    """``fs`` with the package each unit of the given ``kinds`` is converted with.

    A unit keeps its own if the converter does not know the other. A copy; a unit that gets another package than the one it names is listed in its notes.
    """
    from .thermo import SUPPORTED_PACKAGES
    units: Dict[str, Unit] = dict(fs.units)
    notes = list(fs.notes)
    for uid, u in fs.units.items():
        other = _stream_package(fs, u)
        if (u.kind not in kinds or u.kind in SEPARATES_OR_REACTS or not other or other == u.package_id
                or fs.packages[other].kind not in SUPPORTED_PACKAGES
                or u.package_id not in fs.packages or _same_data(fs, u.package_id, other)):
            continue
        keep, reason = _keep_named(fs, u, other) if u.kind in WITH_DUTY else (False, OWN_STATE)
        if keep:
            continue
        units[uid] = replace(u, package_id=other)
        named, own = (fs.packages[i].tag or fs.packages[i].kind for i in (u.package_id, other))
        notes.append(f"{u.kind} '{u.tag}' names the property package '{named}', but DWSIM calculated the streams it "
                     f"{'takes in' if u.kind == 'HeatExchanger' else 'produces'} with '{own}'; it is converted with "
                     f"'{own}' ({reason})")
    return replace(fs, units=units, notes=notes) if notes != fs.notes else fs
