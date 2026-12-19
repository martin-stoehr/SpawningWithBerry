"""Simulation input: one section per component, read from YAML (or the legacy keyword format).

    system:              the molecule (geometry, charge, spin, masses)
    initial_conditions:  how the initial basis function is sampled (and the run's random seed)
    electronic:          the electronic-structure provider, as it would run on its own
    continuity:          the driver's continuity checks of consecutive electronic structures
    dynamics:            propagation (time steps, substepping, phases, couplings)
    spawning:            when and how new basis functions are spawned
    energy:              energy and norm bookkeeping
    ensemble:            several initial conditions in one run
    output:              files, checkpoints, observables

Every section is a frozen dataclass handed to the component that owns it.  `load_config` reads a YAML
input (``*.yaml``/``*.yml``) or the older flat keyword format, which `legacy_to_sections` translates; the
same translation reads the flat configurations stored by older histories and checkpoints.
"""

from __future__ import annotations

import dataclasses
import math
import re
import shlex
import types
import typing
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

AU_TIME_PER_FS = 41.34137333518211
BOHR_PER_ANGSTROM = 1.8897261254578281
HESSIAN_FROM_PROVIDER = "provider"  # `hessian: provider`: request it at the reference geometry
_INF = float("inf")


class ConfigError(ValueError):
    """Raised for a configuration error with source context."""


_TIME = {"time": True}  # field metadata: a number in atomic units, or a string "VALUE au|fs"
_PATH = {"path": True}  # field metadata: a path, relative to the input file


@dataclasses.dataclass(frozen=True)
class ObservableSpec:
    kind: Literal["bond", "angle", "dihedral"]
    name: str
    atoms: tuple[int, ...]

    def __post_init__(self) -> None:
        expected = {"bond": 2, "angle": 3, "dihedral": 4}.get(self.kind)
        if expected is None or len(self.atoms) != expected:
            raise ConfigError(
                f"observable {self.name!r}: kind must be bond/angle/dihedral with 2/3/4 atoms"
            )


# ----------------------------------------------------------------------------------- sections


@dataclasses.dataclass(frozen=True)
class SystemConfig:
    """The molecule: geometry (and its units), total charge, spin (2S), optional atomic masses (amu)."""

    geometry: Path = dataclasses.field(default=None, metadata=_PATH)
    units: Literal["angstrom", "bohr"] = "angstrom"
    charge: int = 0
    spin: int = 0
    masses: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if self.geometry is None:
            raise ConfigError("system.geometry is required")
        _choice("system.units", self.units, ("angstrom", "bohr"))


@dataclasses.dataclass(frozen=True)
class InitialConditionsConfig:
    """Initial basis function: ``method`` direct (geometry at rest), file (``momenta``), or wigner
    (from a ``hessian`` file with ``hessian_units``, or ``hessian: provider``); ``state`` it starts in;
    ``seed`` of the run's random numbers (initial condition and later random choices)."""

    method: Literal["direct", "file", "wigner"] = "file"
    state: int = 0
    seed: int = 0
    momenta: Path | None = dataclasses.field(default=None, metadata=_PATH)
    hessian: Path | Literal["provider"] | None = dataclasses.field(default=None, metadata=_PATH)
    hessian_units: str | None = None
    temperature: float = 0.0
    max_bond_strain: float | None = 0.3  # None: no check
    min_wavenumber: float = 1.0  # cm^-1: softer modes are not sampled

    def __post_init__(self) -> None:
        _choice("initial_conditions.method", self.method, ("direct", "file", "wigner"))
        if self.method == "wigner" and self.hessian is None:
            raise ConfigError(
                "initial_conditions.hessian is required for Wigner initial conditions"
            )
        if self.hessian == HESSIAN_FROM_PROVIDER:
            if self.hessian_units is not None:
                raise ConfigError(
                    "initial_conditions.hessian_units applies to a Hessian file; "
                    "`hessian: provider` is in atomic units"
                )
        elif self.hessian is not None:
            from .geometry import HESSIAN_UNITS

            if self.hessian_units is None or self.hessian_units.lower() not in HESSIAN_UNITS:
                raise ConfigError(
                    "initial_conditions.hessian_units is required with a Hessian file: one of "
                    f"{sorted(HESSIAN_UNITS)}, got {self.hessian_units!r}"
                )
        if not self.min_wavenumber >= 0:
            raise ConfigError("initial_conditions.min_wavenumber must be >= 0 (cm^-1)")
        if self.max_bond_strain is not None and not self.max_bond_strain > 0:
            raise ConfigError("initial_conditions.max_bond_strain must be positive (or none)")


@dataclasses.dataclass(frozen=True)
class ElectronicConfig:
    """The electronic-structure provider, configured as it would run on its own.

    ``settings`` are the provider's own (in the input under the provider's name, e.g. ``seqm:``),
    and they select its method (seqm: the ``casci`` or ``cvx_ci`` block);
    ``interface`` are aims-berry's per-basis-function settings around it; ``workers`` evaluates
    independent requests in parallel processes (for providers without batched evaluation);
    ``memory_limit`` bounds the GPU memory of one batched engine call (seqm), as a size with units
    (``"40 GB"``) or a fraction of the device memory (``0.8``); none: all device memory."""

    provider: str = ""
    states: int = 1
    device: str | None = None  # None: dynamics.device
    settings: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    interface: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    workers: int = 1
    memory_limit: float | str | None = None

    def __post_init__(self) -> None:
        if not self.provider:
            raise ConfigError("electronic.provider is required")
        if self.memory_limit is not None:
            from .electronic.memory import parse_memory_limit

            try:
                parse_memory_limit(self.memory_limit)
            except ValueError as exc:
                raise ConfigError(f"electronic.{exc}") from None
        if self.states < 1:
            raise ConfigError("electronic.states must be positive")
        if self.workers < 1:
            raise ConfigError("electronic.workers must be positive")
        if self.device is not None:
            _device("electronic.device", self.device)
        object.__setattr__(self, "settings", _frozen(self.settings))
        object.__setattr__(self, "interface", _frozen(self.interface))


@dataclasses.dataclass(frozen=True)
class ContinuityConfig:
    """Checks of a basis function's consecutive electronic structures: minimum overlap of each root
    with the same root of the previous step, the energy change against the trapezoidal gradient
    prediction (Eh); ``error`` refines the nuclear step, ``record`` only logs."""

    ci_root_overlap_min: float = 0.0
    energy_gradient_tolerance: float = _INF
    policy: Literal["error", "record"] = "error"

    def __post_init__(self) -> None:
        _choice("continuity.policy", self.policy, ("error", "record"))
        if not 0 <= self.ci_root_overlap_min <= 1:
            raise ConfigError("continuity.ci_root_overlap_min must be in [0, 1]")
        if not self.energy_gradient_tolerance > 0:
            raise ConfigError("continuity.energy_gradient_tolerance must be positive")


@dataclasses.dataclass(frozen=True)
class DynamicsConfig:
    time_step: float = dataclasses.field(default=1.0, metadata=_TIME)
    simulation_time: float = dataclasses.field(default=100.0, metadata=_TIME)
    coupling_time_step: float | None = dataclasses.field(default=None, metadata=_TIME)
    min_coefficient_time_step: float | None = dataclasses.field(default=None, metadata=_TIME)
    min_nuclear_time_step: float | None = dataclasses.field(default=None, metadata=_TIME)
    adaptive_classical_timestep: bool = True
    nuclear_substepping: Literal["global", "tbf"] = "tbf"
    tbf_phase: Literal["frozen", "lagrangian"] = "lagrangian"
    quantum_integrator: Literal["cayley", "rk45"] = "cayley"
    coupling_mode: Literal["auto", "npi", "nac"] = "auto"
    nac_gap_threshold: float = _INF
    gaussian_widths: tuple[float, ...] = ()
    electronic_retries: int = 2
    device: str = "cpu"

    def __post_init__(self) -> None:
        if self.time_step <= 0 or self.simulation_time < 0:
            raise ConfigError(
                "dynamics.time_step must be positive and dynamics.simulation_time non-negative"
            )
        if (
            self.coupling_time_step is not None
            and not 0 < self.coupling_time_step <= self.time_step
        ):
            raise ConfigError("dynamics.coupling_time_step must be in (0, time_step]")
        floor = self.min_coefficient_time_step
        if floor is not None and not 0 < floor <= self.time_step:
            raise ConfigError("dynamics.min_coefficient_time_step must be in (0, time_step]")
        if self.min_nuclear_time_step is not None:
            upper = self.coupling_time_step or self.time_step
            if not 0 < self.min_nuclear_time_step <= upper:
                raise ConfigError(
                    "dynamics.min_nuclear_time_step must be in (0, coupling_time_step]"
                )
        _choice("dynamics.nuclear_substepping", self.nuclear_substepping, ("global", "tbf"))
        _choice("dynamics.tbf_phase", self.tbf_phase, ("frozen", "lagrangian"))
        _choice("dynamics.quantum_integrator", self.quantum_integrator, ("cayley", "rk45"))
        _choice("dynamics.coupling_mode", self.coupling_mode, ("auto", "npi", "nac"))
        if self.nac_gap_threshold <= 0:
            raise ConfigError("dynamics.nac_gap_threshold must be positive")
        if self.electronic_retries < 0:
            raise ConfigError("dynamics.electronic_retries must be >= 0")
        _device("dynamics.device", self.device)

    @property
    def nsteps(self) -> int:
        return round(self.simulation_time / self.time_step)


@dataclasses.dataclass(frozen=True)
class SpawningConfig:
    strategy: Literal["nac", "coupling_optimized"] = "nac"
    momentum: Literal["nac", "isotropic"] = "nac"
    metric: Literal["projected", "nac_norm", "tdc"] = "projected"
    threshold: float = 0.01
    population: float = 1.0e-3
    overlap_max: float = 0.8
    cooldown: float = 0.0
    max_trajectories: int = 100
    max_energy_gap: float = _INF
    pair_overlap_threshold: float = 0.0
    overlap_threshold: float = 1.0e-3
    regularization_threshold: float = 1.0e-8

    def __post_init__(self) -> None:
        _choice("spawning.strategy", self.strategy, ("nac", "coupling_optimized"))
        _choice("spawning.momentum", self.momentum, ("nac", "isotropic"))
        _choice("spawning.metric", self.metric, ("projected", "nac_norm", "tdc"))
        if not 0 <= self.pair_overlap_threshold < 1:
            raise ConfigError("spawning.pair_overlap_threshold must be in [0, 1)")


@dataclasses.dataclass(frozen=True)
class EnergyConfig:
    tolerance: float = 5.0e-3
    quantum_policy: Literal["record", "error"] = "record"
    classical_policy: Literal["record", "error"] = "error"
    classical_tolerance: float | None = None
    classical_numerical_margin: float = 0.0
    norm_tolerance: float = 1.0e-6
    cumulative_norm_tolerance: float = 1.0e-8

    def __post_init__(self) -> None:
        _choice("energy.quantum_policy", self.quantum_policy, ("record", "error"))
        _choice("energy.classical_policy", self.classical_policy, ("record", "error"))
        if self.classical_tolerance is not None and self.classical_tolerance <= 0:
            raise ConfigError("energy.classical_tolerance must be positive")
        if self.classical_numerical_margin < 0:
            raise ConfigError("energy.classical_numerical_margin must be non-negative")
        if self.norm_tolerance <= 0 or self.cumulative_norm_tolerance <= 0:
            raise ConfigError(
                "energy.norm_tolerance and cumulative_norm_tolerance must be positive"
            )


@dataclasses.dataclass(frozen=True)
class EnsembleConfig:
    """Several initial conditions in one run: one member per seed in output.run_directory/seed-<seed>;
    ``transport`` auto uses worker processes when the electronic structure runs on a GPU."""

    seeds: tuple[int, ...] = ()
    transport: Literal["auto", "serial", "threads", "processes"] = "auto"
    max_wait: float = 1.0
    cpu_workers: int | None = None
    member_threads: int | None = None
    server_threads: int | None = None

    def __post_init__(self) -> None:
        _choice("ensemble.transport", self.transport, ("auto", "serial", "threads", "processes"))
        if self.max_wait <= 0:
            raise ConfigError("ensemble.max_wait must be positive")
        for name in ("cpu_workers", "member_threads", "server_threads"):
            value = getattr(self, name)
            if value is not None and value < 1:
                raise ConfigError(f"ensemble.{name} must be positive")
        if len(set(self.seeds)) != len(self.seeds):
            raise ConfigError("ensemble.seeds must be distinct")


@dataclasses.dataclass(frozen=True)
class OutputConfig:
    run_directory: Path = dataclasses.field(default=Path("run"), metadata=_PATH)
    every: int = 1
    readable: bool = True
    xyz: bool = False
    checkpoint_keep: int = 2
    observables: tuple[ObservableSpec, ...] = ()

    def __post_init__(self) -> None:
        if self.every < 1:
            raise ConfigError("output.every must be positive")


_SECTIONS: dict[str, type] = {
    "system": SystemConfig,
    "initial_conditions": InitialConditionsConfig,
    "electronic": ElectronicConfig,
    "continuity": ContinuityConfig,
    "dynamics": DynamicsConfig,
    "spawning": SpawningConfig,
    "energy": EnergyConfig,
    "ensemble": EnsembleConfig,
    "output": OutputConfig,
}


@dataclasses.dataclass(frozen=True)
class SimulationConfig:
    system: SystemConfig
    electronic: ElectronicConfig
    initial_conditions: InitialConditionsConfig = dataclasses.field(
        default_factory=InitialConditionsConfig
    )
    continuity: ContinuityConfig = dataclasses.field(default_factory=ContinuityConfig)
    dynamics: DynamicsConfig = dataclasses.field(default_factory=DynamicsConfig)
    spawning: SpawningConfig = dataclasses.field(default_factory=SpawningConfig)
    energy: EnergyConfig = dataclasses.field(default_factory=EnergyConfig)
    ensemble: EnsembleConfig = dataclasses.field(default_factory=EnsembleConfig)
    output: OutputConfig = dataclasses.field(default_factory=OutputConfig)
    source: Path | None = None

    def __post_init__(self) -> None:
        if not 0 <= self.initial_conditions.state < self.electronic.states:
            raise ConfigError("initial_conditions.state must be in [0, electronic.states)")
        if self.dynamics.coupling_mode == "nac" and self.spawning.metric == "tdc":
            raise ConfigError("spawning.metric tdc requires dynamics.coupling_mode auto or npi")

    @property
    def provider_device(self) -> str:
        return self.electronic.device or self.dynamics.device

    def with_changes(self, **sections: Mapping[str, Any]) -> SimulationConfig:
        """A copy with fields of the named sections changed: ``with_changes(dynamics={"time_step": 5.0})``
        (values as the dataclasses hold them: times in au, paths as Paths)."""
        changes: dict[str, Any] = {}
        for name, fields in sections.items():
            if name == "source":
                changes["source"] = fields
                continue
            if name not in _SECTIONS:
                raise ConfigError(f"unknown section {name!r}")
            changes[name] = dataclasses.replace(getattr(self, name), **dict(fields))
        return dataclasses.replace(self, **changes)

    def to_dict(self) -> dict[str, Any]:
        """Nested plain data (JSON/YAML), the provider's settings under its name."""
        data: dict[str, Any] = {}
        for name in _SECTIONS:
            section = getattr(self, name)
            values = {
                field.name: _plain(getattr(section, field.name))
                for field in dataclasses.fields(section)
            }
            if name == "electronic":
                values[section.provider] = values.pop("settings")
            data[name] = values
        data["source"] = None if self.source is None else str(self.source)
        return data


# ------------------------------------------------------------------------------ building


def config_from_dict(data: Mapping[str, Any], base: Path | None = None) -> SimulationConfig:
    """A configuration from nested data (a YAML input, `SimulationConfig.to_dict`), or from the flat
    dictionaries that older histories and checkpoints stored (translated by `legacy_to_sections`).
    Relative paths are taken relative to ``base``."""
    if not any(name in data for name in _SECTIONS):
        data = legacy_to_sections(data)
    unknown = sorted(set(data) - set(_SECTIONS) - {"source"})
    if unknown:
        raise ConfigError(f"unknown sections {unknown}; sections are {sorted(_SECTIONS)}")
    sections: dict[str, Any] = {}
    for name, cls in _SECTIONS.items():
        values = data.get(name) or {}
        if not isinstance(values, Mapping):
            raise ConfigError(f"{name} must be a mapping, got {type(values).__name__}")
        values = dict(values)
        if name == "electronic":
            values = _electronic_values(values)
        sections[name] = _build(cls, values, name, base)
    source = data.get("source")
    return SimulationConfig(**sections, source=None if source is None else Path(source))


def _electronic_values(values: dict[str, Any]) -> dict[str, Any]:
    """``electronic: {provider: seqm, seqm: {...}}``: the provider's own settings under its name."""
    provider = values.get("provider")
    if "method" in values:
        raise ConfigError(
            "electronic.method: the provider's settings select the method, as for a standalone "
            "run (seqm: a casci or cvx_ci block in electronic.seqm; pyscf: method in "
            "electronic.pyscf)"
        )
    if provider and provider in values:
        if "settings" in values:
            raise ConfigError(f"electronic: give the provider settings once (as {provider!r})")
        values["settings"] = values.pop(provider)
    return values


def _build(cls: type, values: dict[str, Any], name: str, base: Path | None):
    hints = typing.get_type_hints(cls)
    fields = {field.name: field for field in dataclasses.fields(cls)}
    unknown = sorted(set(values) - set(fields))
    if unknown:
        raise ConfigError(f"{name}: unknown keys {unknown}; known: {sorted(fields)}")
    converted = {}
    for key, value in values.items():
        field = fields[key]
        where = f"{name}.{key}"
        try:
            if field.metadata.get("time") and value is not None:
                value = _time_value(value)
            if (name, key) == ("ensemble", "seeds") and isinstance(value, str):
                value = parse_seeds(value)
            converted[key] = _convert(value, hints[key], where)
            if field.metadata.get("path"):
                converted[key] = _resolve(converted[key], base)
        except (TypeError, ValueError) as exc:
            if isinstance(exc, ConfigError):
                raise
            raise ConfigError(f"{where}: {exc}") from exc
    return cls(**converted)


def _convert(value: Any, hint: Any, where: str) -> Any:
    origin, arguments = typing.get_origin(hint), typing.get_args(hint)
    if origin in (typing.Union, types.UnionType):
        if value is None and type(None) in arguments:
            return None
        # literals first: `hessian: provider` is the literal, not a path named "provider"
        options = sorted(
            (a for a in arguments if a is not type(None)),
            key=lambda a: typing.get_origin(a) is not Literal,
        )
        for option in options:
            try:
                return _convert(value, option, where)
            except (TypeError, ValueError):
                continue
        raise ConfigError(f"{where}: {value!r} is none of {[_name(a) for a in arguments]}")
    if origin is Literal:
        if value not in arguments:
            raise ConfigError(f"{where} must be one of {list(arguments)}, got {value!r}")
        return value
    if origin is tuple:
        items = value if isinstance(value, (list, tuple)) else [value]
        return tuple(_convert(item, arguments[0], where) for item in items)
    if origin in (Mapping, dict) or hint is Mapping:
        if not isinstance(value, Mapping):
            raise ConfigError(f"{where} must be a mapping, got {value!r}")
        return dict(value)
    if hint is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"{where} must be true or false, got {value!r}")
        return value
    if hint is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{where} must be an integer, got {value!r}")
        return value
    if hint is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            if isinstance(value, str) and value.strip().lower() in {"inf", "+inf", "infinity"}:
                return _INF
            raise ConfigError(f"{where} must be a number, got {value!r}")
        return float(value)
    if hint is str:
        if not isinstance(value, str):
            raise ConfigError(f"{where} must be a string, got {value!r}")
        return value
    if hint is Path:
        if not isinstance(value, (str, Path)):
            raise ConfigError(f"{where} must be a path, got {value!r}")
        return Path(value)
    if hint is ObservableSpec:
        if isinstance(value, ObservableSpec):
            return value
        if not isinstance(value, Mapping) or set(value) != {"kind", "name", "atoms"}:
            raise ConfigError(f"{where}: an observable is {{kind, name, atoms}}, got {value!r}")
        return ObservableSpec(
            str(value["kind"]), str(value["name"]), tuple(int(a) for a in value["atoms"])
        )
    raise TypeError(f"{where}: unsupported field type {hint!r}")


def _name(hint: Any) -> str:
    return getattr(hint, "__name__", str(hint))


def _resolve(value: Any, base: Path | None) -> Any:
    if isinstance(value, Path) and base is not None and not value.is_absolute():
        return (base / value).resolve()
    return value


def _time_value(value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError(f"expected a time, got {value!r}")
    if isinstance(value, (int, float)):
        return float(value)
    tokens = str(value).split() if isinstance(value, str) else list(map(str, value))
    if not tokens or len(tokens) > 2:
        raise ValueError(f"expected VALUE [au|fs], got {value!r}")
    number = float(tokens[0])
    unit = tokens[1].lower() if len(tokens) == 2 else "au"
    if unit in {"au", "a.u."}:
        return number
    if unit in {"fs", "femtosecond", "femtoseconds"}:
        return number * AU_TIME_PER_FS
    raise ValueError(f"unsupported time unit {unit!r}")


def _choice(where: str, value: Any, allowed: tuple[str, ...]) -> None:
    if value not in allowed:
        raise ConfigError(f"{where} must be one of {list(allowed)}, got {value!r}")


def _device(where: str, value: str) -> None:
    device = str(value).lower()
    if not (device in {"cpu", "cuda"} or (device.startswith("cuda:") and device[5:].isdigit())):
        raise ConfigError(f"{where} must be cpu, cuda, or cuda:N")


class _FrozenDict(dict):
    """A dict that refuses changes (settings of a frozen config); hashable by content."""

    def _refuse(self, *args, **kwargs):
        raise TypeError("configuration settings are read-only; use SimulationConfig.with_changes")

    __setitem__ = __delitem__ = clear = pop = popitem = setdefault = update = _refuse  # type: ignore

    def __hash__(self) -> int:  # type: ignore[override]
        return hash(repr(sorted(self.items(), key=lambda item: item[0])))

    def __deepcopy__(self, memo):
        import copy

        return _FrozenDict({key: copy.deepcopy(value, memo) for key, value in self.items()})

    def __reduce__(self):
        return (_FrozenDict, (dict(self),))


def _frozen(value: Any) -> Any:
    if isinstance(value, Mapping):
        return _FrozenDict({str(key): _frozen(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_frozen(item) for item in value)
    return value


def _plain(value: Any) -> Any:
    """JSON/YAML data: paths as strings, tuples as lists, infinities as "inf"."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, ObservableSpec):
        return {"kind": value.kind, "name": value.name, "atoms": list(value.atoms)}
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, float) and math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return value


# ---------------------------------------------------------------------------------- YAML


def _yaml_loader():
    """PyYAML's safe loader with YAML 1.2 scalars: ``1e-10`` is a float (YAML 1.1 needs a dot), only
    true/false are booleans (not yes/no/on/off), no octal or sexagesimal integers."""
    import yaml

    class Loader(yaml.SafeLoader):
        pass

    Loader.yaml_implicit_resolvers = {
        key: [
            (tag, regexp)
            for tag, regexp in resolvers
            if tag
            not in ("tag:yaml.org,2002:bool", "tag:yaml.org,2002:int", "tag:yaml.org,2002:float")
        ]
        for key, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
    }
    rules = (
        ("tag:yaml.org,2002:bool", r"^(?:true|True|TRUE|false|False|FALSE)$", "tTfF"),
        ("tag:yaml.org,2002:int", r"^(?:[-+]?[0-9]+|0o[0-7]+|0x[0-9a-fA-F]+)$", "-+0123456789"),
        (
            "tag:yaml.org,2002:float",
            r"^(?:[-+]?(?:\.[0-9]+|[0-9]+(?:\.[0-9]*)?)(?:[eE][-+]?[0-9]+)?"
            r"|[-+]?\.(?:inf|Inf|INF)|\.(?:nan|NaN|NAN))$",
            "-+.0123456789",
        ),
    )
    for tag, pattern, first in rules:
        Loader.add_implicit_resolver(tag, re.compile(pattern), list(first))

    def integer(loader, node):  # decimal unless 0o/0x (YAML 1.1 reads a leading 0 as octal)
        text = loader.construct_scalar(node).replace("_", "")
        lower = text.lower().lstrip("+-")
        sign = -1 if text.startswith("-") else 1
        if lower.startswith("0o"):
            return sign * int(lower[2:], 8)
        if lower.startswith("0x"):
            return sign * int(lower[2:], 16)
        return int(text, 10)

    Loader.add_constructor("tag:yaml.org,2002:int", integer)
    return Loader


def load_yaml(text: str) -> Any:
    import yaml

    return yaml.load(text, Loader=_yaml_loader())


def dump_yaml(
    config: SimulationConfig, *, defaults: bool = True, relative_to: str | Path | None = None
) -> str:
    """The configuration as a YAML input that loads back to the same configuration.

    ``defaults=False`` leaves out the fields at their default (and sections left empty), which
    gives the input as a person would write it.  ``relative_to``: the directory the input will be
    in; paths inside it are written relative to it (they are read relative to the input).
    """
    import yaml

    base = None if relative_to is None else Path(relative_to).expanduser().resolve()
    data: dict[str, Any] = {}
    for name in _SECTIONS:
        section = getattr(config, name)
        values: dict[str, Any] = {}
        for field in dataclasses.fields(section):
            value = getattr(section, field.name)
            if not defaults and field.name not in _ALWAYS_WRITTEN.get(name, ()):
                if field.default is not dataclasses.MISSING and _same(value, field.default):
                    continue
                if field.default_factory is not dataclasses.MISSING and _same(
                    value, field.default_factory()
                ):
                    continue
            values[field.name] = _plain(_relative(value, base))
        if name == "electronic":
            values[section.provider] = values.pop("settings", {})
        if values or defaults:
            data[name] = values
    dumper = _yaml_dumper()
    return "\n".join(  # a blank line between sections
        yaml.dump({name: values}, Dumper=dumper, sort_keys=False, width=100)
        for name, values in data.items()
    )


def _yaml_dumper():
    """Mappings as blocks, lists of scalars inline (``atoms: [0, 1]``)."""
    import yaml

    class Dumper(yaml.SafeDumper):
        pass

    def sequence(dumper, value):
        inline = all(not isinstance(item, (Mapping, list, tuple)) for item in value)
        return dumper.represent_sequence("tag:yaml.org,2002:seq", value, flow_style=inline)

    def mapping(dumper, value):
        return dumper.represent_mapping("tag:yaml.org,2002:map", value.items(), flow_style=False)

    Dumper.add_representer(list, sequence)
    Dumper.add_representer(dict, mapping)
    return Dumper


# Written even at their default: what a reader needs to know which calculation an input is.
_ALWAYS_WRITTEN = {
    "system": ("geometry",),
    "electronic": ("provider", "states", "settings"),
}


def _same(value: Any, default: Any) -> bool:
    if isinstance(value, Mapping) and isinstance(default, Mapping):
        return dict(value) == dict(default)
    try:
        return bool(value == default) and type(value) is type(default)
    except Exception:  # incomparable values are not the default
        return False


def _relative(value: Any, base: Path | None) -> Any:
    if base is None:
        return value
    if isinstance(value, Path):
        return value.relative_to(base) if value.is_relative_to(base) else value
    if isinstance(value, tuple):
        return tuple(_relative(item, base) for item in value)
    return value


def load_config(path: str | Path) -> SimulationConfig:
    """A YAML input (``*.yaml``, ``*.yml``) or one in the legacy keyword format (anything else)."""
    source = Path(path).expanduser().resolve()
    if source.suffix.lower() in {".yaml", ".yml"}:
        try:
            data = load_yaml(source.read_text())
        except Exception as exc:  # yaml.YAMLError with line and column
            raise ConfigError(f"{source}: {exc}") from exc
        if not isinstance(data, Mapping):
            raise ConfigError(f"{source}: the input must be a mapping of sections")
        try:
            config = config_from_dict({**data, "source": str(source)}, base=source.parent)
        except ConfigError as exc:
            raise ConfigError(f"{source}: {exc}") from exc
        return config
    return _load_legacy(source)


# -------------------------------------------------------------------- legacy keyword format


# flat keyword -> (section, field)
_LEGACY_FIELDS: dict[str, tuple[str, str]] = {
    "geometry": ("system", "geometry"),
    "geometry_units": ("system", "units"),
    "charge": ("system", "charge"),
    "spin": ("system", "spin"),
    "nuclear_masses": ("system", "masses"),
    "initial_condition": ("initial_conditions", "method"),
    "initial_state": ("initial_conditions", "state"),
    "random_seed": ("initial_conditions", "seed"),
    "momenta": ("initial_conditions", "momenta"),
    "hessian": ("initial_conditions", "hessian"),
    "hessian_units": ("initial_conditions", "hessian_units"),
    "temperature": ("initial_conditions", "temperature"),
    "max_initial_bond_strain": ("initial_conditions", "max_bond_strain"),
    "wigner_min_wavenumber": ("initial_conditions", "min_wavenumber"),
    "provider": ("electronic", "provider"),
    "num_states": ("electronic", "states"),
    "electronic_device": ("electronic", "device"),
    "time_step": ("dynamics", "time_step"),
    "simulation_time": ("dynamics", "simulation_time"),
    "coupling_time_step": ("dynamics", "coupling_time_step"),
    "min_time_step": ("dynamics", "min_coefficient_time_step"),
    "minimum_nuclear_time_step": ("dynamics", "min_nuclear_time_step"),
    "adaptive_classical_timestep": ("dynamics", "adaptive_classical_timestep"),
    "nuclear_substepping": ("dynamics", "nuclear_substepping"),
    "tbf_phase": ("dynamics", "tbf_phase"),
    "quantum_integrator": ("dynamics", "quantum_integrator"),
    "coupling_mode": ("dynamics", "coupling_mode"),
    "nac_gap_threshold": ("dynamics", "nac_gap_threshold"),
    "gaussian_widths": ("dynamics", "gaussian_widths"),
    "electronic_retries": ("dynamics", "electronic_retries"),
    "device": ("dynamics", "device"),
    "spawn_strategy": ("spawning", "strategy"),
    "spawn_momentum": ("spawning", "momentum"),
    "spawn_metric": ("spawning", "metric"),
    "spawn_threshold": ("spawning", "threshold"),
    "population_to_spawn": ("spawning", "population"),
    "spawn_overlap_max": ("spawning", "overlap_max"),
    "spawn_cooldown": ("spawning", "cooldown"),
    "max_trajectories": ("spawning", "max_trajectories"),
    "max_energy_gap": ("spawning", "max_energy_gap"),
    "pair_overlap_threshold": ("spawning", "pair_overlap_threshold"),
    "overlap_threshold": ("spawning", "overlap_threshold"),
    "regularization_threshold": ("spawning", "regularization_threshold"),
    "energy_tolerance": ("energy", "tolerance"),
    "quantum_energy_policy": ("energy", "quantum_policy"),
    "classical_energy_policy": ("energy", "classical_policy"),
    "classical_energy_tolerance": ("energy", "classical_tolerance"),
    "classical_energy_numerical_margin": ("energy", "classical_numerical_margin"),
    "norm_tolerance": ("energy", "norm_tolerance"),
    "cumulative_norm_tolerance": ("energy", "cumulative_norm_tolerance"),
    "ensemble_seeds": ("ensemble", "seeds"),
    "ensemble_transport": ("ensemble", "transport"),
    "ensemble_max_wait": ("ensemble", "max_wait"),
    "ensemble_cpu_workers": ("ensemble", "cpu_workers"),
    "ensemble_member_threads": ("ensemble", "member_threads"),
    "ensemble_server_threads": ("ensemble", "server_threads"),
    "run_directory": ("output", "run_directory"),
    "output_every": ("output", "every"),
    "write_readable": ("output", "readable"),
    "write_xyz": ("output", "xyz"),
    "checkpoint_keep": ("output", "checkpoint_keep"),
    "observables": ("output", "observables"),
}
# provider options that belong to the driver's continuity checks
_LEGACY_CONTINUITY = {
    "ci_root_overlap_min": "ci_root_overlap_min",
    "energy_gradient_consistency_tolerance": "energy_gradient_tolerance",
    "continuity_policy": "policy",
}
_LEGACY_PYSCF = ("scf_method", "basis", "active_electrons", "active_orbitals", "state_weights")
# Serialized configs (checkpoints, histories) written before these keywords existed ran with these
# values; keep them so that restarts continue exactly as started (Hessians were read in Eh/bohr^2
# before hessian_units existed).
_LEGACY_DEFAULTS = {
    "tbf_phase": "frozen",
    "nuclear_substepping": "global",
    "hessian_units": "hartree/bohr^2",
}


def legacy_to_sections(flat: Mapping[str, Any]) -> dict[str, Any]:
    """Nested input data from the flat keyword format (or a flat stored configuration).

    Provider options become the provider's settings, except the continuity options
    (``ci_root_overlap_min``, ``energy_gradient_consistency_tolerance``, ``continuity_policy``) and
    ``electronic_workers``; the PySCF keywords (``basis``, ``scf_method``, active space, state weights)
    are PySCF's settings.
    """
    values = {**_LEGACY_DEFAULTS, **dict(flat)}
    method = values.pop("electronic_method", None)
    if values.get("hessian") in (None, HESSIAN_FROM_PROVIDER) and "hessian_units" not in flat:
        values["hessian_units"] = None  # the legacy default, not units given with the input
    provider = str(values.get("provider", ""))
    options = dict(values.pop("provider_options", ()) or ())
    nested: dict[str, dict[str, Any]] = {name: {} for name in _SECTIONS}
    settings: dict[str, Any] = {}
    for key, value in values.items():
        if key in ("source",):
            continue
        if key in _LEGACY_PYSCF:
            if provider == "pyscf":
                settings[key] = list(value) if isinstance(value, tuple) else value
            continue
        if key not in _LEGACY_FIELDS:
            raise ConfigError(f"unknown keyword {key!r}")
        section, field = _LEGACY_FIELDS[key]
        nested[section][field] = value
    if provider == "pyscf":
        settings.setdefault("scf_method", "rhf")
        settings.setdefault("basis", "sto-3g")
    # electronic_method: for seqm the excited-state block of PySEQM's parameters; PySCF provides
    # SA-CASSCF only; the other providers have a single method and ignored it.
    if provider == "seqm":
        method = str(options.pop("excited_method", method or "casci")).lower()
        method = method if method in {"casci", "cvx"} else "casci"
    elif provider == "pyscf":
        settings["method"] = str(method or "sa_casscf").lower()
        if settings["method"] != "sa_casscf":
            raise ConfigError(
                f"electronic_method {method!r}: the pyscf provider provides sa_casscf"
            )
    for key, value in options.items():
        if key in _LEGACY_CONTINUITY:
            nested["continuity"][_LEGACY_CONTINUITY[key]] = value
        elif key == "electronic_workers":
            nested["electronic"]["workers"] = int(value)
        else:
            settings[key] = list(value) if isinstance(value, tuple) else value
    if provider == "seqm":  # PySEQM's own parameters, and aims-berry's interface settings
        from .electronic.seqm import legacy_settings

        settings, nested["electronic"]["interface"] = legacy_settings(settings, method)
    nested["electronic"]["settings"] = settings
    observables = nested["output"].get("observables")
    if observables:
        nested["output"]["observables"] = [
            o
            if isinstance(o, (Mapping, ObservableSpec))
            else {"kind": o[0], "name": o[1], "atoms": list(o[2])}
            for o in observables
        ]
    result: dict[str, Any] = {name: section for name, section in nested.items() if section}
    if values.get("source") is not None:
        result["source"] = str(values["source"])
    return result


_SCALAR_TYPES: dict[str, type] = {
    "provider": str,
    "geometry": Path,
    "geometry_units": str,
    "num_states": int,
    "initial_state": int,
    "random_seed": int,
    "initial_condition": str,
    "momenta": Path,
    "hessian": Path,
    "hessian_units": str,
    "temperature": float,
    "max_initial_bond_strain": float,
    "wigner_min_wavenumber": float,
    "electronic_method": str,
    "scf_method": str,
    "basis": str,
    "charge": int,
    "spin": int,
    "active_electrons": int,
    "active_orbitals": int,
    "coupling_mode": str,
    "quantum_integrator": str,
    "spawn_strategy": str,
    "spawn_momentum": str,
    "spawn_metric": str,
    "spawn_threshold": float,
    "population_to_spawn": float,
    "spawn_overlap_max": float,
    "spawn_cooldown": float,
    "max_trajectories": int,
    "max_energy_gap": float,
    "nac_gap_threshold": float,
    "pair_overlap_threshold": float,
    "overlap_threshold": float,
    "regularization_threshold": float,
    "energy_tolerance": float,
    "quantum_energy_policy": str,
    "classical_energy_policy": str,
    "adaptive_classical_timestep": bool,
    "nuclear_substepping": str,
    "tbf_phase": str,
    "ensemble_transport": str,
    "ensemble_max_wait": float,
    "ensemble_cpu_workers": int,
    "ensemble_member_threads": int,
    "ensemble_server_threads": int,
    "classical_energy_tolerance": float,
    "classical_energy_numerical_margin": float,
    "norm_tolerance": float,
    "cumulative_norm_tolerance": float,
    "output_every": int,
    "write_readable": bool,
    "write_xyz": bool,
    "checkpoint_keep": int,
    "electronic_retries": int,
    "run_directory": Path,
    "device": str,
    "electronic_device": str,
}
_TIME_KEYS = {
    "time_step",
    "coupling_time_step",
    "simulation_time",
    "min_time_step",
    "minimum_nuclear_time_step",
}
_OPTIONAL_SCALARS = {"max_initial_bond_strain"}  # `none` disables
_LIST_KEYS = {"state_weights", "gaussian_widths", "nuclear_masses"}
_REQUIRED = {"provider", "geometry", "num_states", "initial_state", "time_step", "simulation_time"}


def parse_seeds(tokens: list[str] | str) -> tuple[int, ...]:
    """Seeds from ``FIRST:STOP`` (STOP exclusive), commas, or separate values."""
    if isinstance(tokens, str):
        tokens = [tokens]
    seeds: list[int] = []
    for token in (part for text in tokens for part in text.split(",") if part):
        if ":" in token:
            first, stop = (int(value) for value in token.split(":"))
            if stop <= first:
                raise ValueError(f"empty seed range {token!r}")
            seeds.extend(range(first, stop))
        else:
            seeds.append(int(token))
    if not seeds:
        raise ValueError("expected one or more seeds")
    return tuple(seeds)


def _atom_value(text: str) -> Any:
    lower = text.lower()
    if lower in {"true", "yes", "on"}:
        return True
    if lower in {"false", "no", "off"}:
        return False
    if lower in {"none", "null"}:
        return None
    try:
        return int(text)
    except ValueError:
        try:
            return float(text)
        except ValueError:
            return text


def _load_legacy(source: Path) -> SimulationConfig:
    """The flat, space-delimited keyword format (``KEY VALUE...`` per line)."""
    raw: dict[str, Any] = {}
    provider_options: list[tuple[str, Any]] = []
    observables: list[dict[str, Any]] = []
    for lineno, line in enumerate(source.read_text().splitlines(), 1):
        try:
            tokens = shlex.split(line, comments=True, posix=True)
        except ValueError as exc:
            raise ConfigError(f"{source}:{lineno}: {exc}") from exc
        if not tokens:
            continue
        key, values = tokens[0], tokens[1:]
        try:
            if key == "provider_option":
                if len(values) < 2:
                    raise ValueError("provider_option requires NAME VALUE")
                value: Any = (
                    _atom_value(values[1])
                    if len(values) == 2
                    else tuple(_atom_value(v) for v in values[1:])
                )
                provider_options.append((values[0], value))
                continue
            if key == "observable":
                if len(values) < 4:
                    raise ValueError("observable requires KIND NAME ATOM...")
                observables.append(
                    {"kind": values[0], "name": values[1], "atoms": [int(v) for v in values[2:]]}
                )
                continue
            if key in raw:
                raise ValueError(f"duplicate key {key!r}")
            if key in _TIME_KEYS:
                raw[key] = _time_value(values)
            elif key == "ensemble_seeds":
                raw[key] = parse_seeds(values)
            elif key in _LIST_KEYS:
                if not values:
                    raise ValueError("expected one or more numeric values")
                raw[key] = tuple(map(float, values))
            elif key in _SCALAR_TYPES:
                if len(values) != 1:
                    raise ValueError("expected exactly one value")
                typ = _SCALAR_TYPES[key]
                if typ is bool:
                    value = _atom_value(values[0])
                    if not isinstance(value, bool):
                        raise ValueError("expected true/false, yes/no, or on/off")
                    raw[key] = value
                elif key in _OPTIONAL_SCALARS and values[0].lower() in {"none", "null"}:
                    raw[key] = None
                elif key == "hessian" and values[0] == HESSIAN_FROM_PROVIDER:
                    raw[key] = HESSIAN_FROM_PROVIDER
                else:
                    raw[key] = str(typ(values[0])) if typ is Path else typ(values[0])
            else:
                raise ValueError(f"unknown keyword {key!r}")
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"{source}:{lineno}: {exc}") from exc
    missing = sorted(_REQUIRED - raw.keys())
    if missing:
        raise ConfigError(f"{source}: missing required keywords: {', '.join(missing)}")
    raw["provider_options"] = tuple(provider_options)
    if observables:
        raw["observables"] = observables
    # a fresh input runs with the current defaults, not with those of older stored configurations
    for key, current in {"tbf_phase": "lagrangian", "nuclear_substepping": "tbf"}.items():
        raw.setdefault(key, current)
    raw.setdefault("hessian_units", None)
    if raw.get("hessian") not in (None, HESSIAN_FROM_PROVIDER) and raw.get("hessian_units") is None:
        raise ConfigError(f"{source}: hessian_units is required with a hessian file")
    raw["source"] = str(source)
    try:
        return config_from_dict(legacy_to_sections(raw), base=source.parent)
    except ConfigError as exc:
        raise ConfigError(f"{source}: {exc}") from exc
