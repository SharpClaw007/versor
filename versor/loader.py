"""Program model + .vsr JSON serialization and validation.

A chain is a directed graph: vertex id -> list of outgoing edges. Entry
vertex of every chain is vertex 0. Branch vertices (2+ outgoing edges) must
carry a guard on every edge.

Load-time lint: every segment is decoded under the identity frame and a
warning (not a fault) is emitted for dead-zone or zero-length segments.
This cannot catch frame-dependent ambiguity; the runtime check remains.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from .decode import DECODERS, get_decoder
from .errors import LoadError, VersorFault

VERSION = "0.1"


@dataclass
class Edge:
    seg: np.ndarray          # raw R^3 segment vector
    to: int                  # target vertex id
    guard: np.ndarray | None = None  # frame-local unit guard normal


@dataclass
class Chain:
    id: int
    vertices: dict[int, list[Edge]]  # vertex id -> outgoing edges
    comment: str = ""
    entry: int = 0


@dataclass
class MachineSpec:
    name: str = "m0"
    chain: int = 0
    P0: np.ndarray = None            # zeros(3) filled in __post_init__
    F0: tuple = (1.0, 0.0, 0.0, 0.0)  # [w, x, y, z], unit
    S0: float = 1.0

    def __post_init__(self):
        if self.P0 is None:
            self.P0 = np.zeros(3)


def _default_machines() -> list[MachineSpec]:
    return [MachineSpec()]


@dataclass
class Program:
    chains: list[Chain]  # index == chain id
    name: str = ""
    version: str = VERSION
    decoder: str = "cubic26"
    machines: list[MachineSpec] = field(default_factory=_default_machines)
    warnings: list[str] = field(default_factory=list)


def _vec3(x, what: str) -> np.ndarray:
    if not (isinstance(x, (list, tuple)) and len(x) == 3):
        raise LoadError(f"{what}: expected [x, y, z], got {x!r}")
    try:
        return np.array([float(c) for c in x])
    except (TypeError, ValueError):
        raise LoadError(f"{what}: non-numeric component in {x!r}")


def _vec4(x, what: str) -> np.ndarray:
    if not (isinstance(x, (list, tuple)) and len(x) == 4):
        raise LoadError(f"{what}: expected [w, x, y, z], got {x!r}")
    try:
        return np.array([float(c) for c in x])
    except (TypeError, ValueError):
        raise LoadError(f"{what}: non-numeric component in {x!r}")


def from_dict(data: dict) -> Program:
    if not isinstance(data, dict):
        raise LoadError("program must be a JSON object")
    version = str(data.get("version", VERSION))
    name = str(data.get("name", ""))
    decoder = str(data.get("decoder", "cubic26"))
    if decoder not in DECODERS:
        raise LoadError(f"unknown decoder {decoder!r}; available: {sorted(DECODERS)}")
    raw_chains = data.get("chains")
    if not isinstance(raw_chains, list) or not raw_chains:
        raise LoadError("program needs a non-empty 'chains' list")

    warnings: list[str] = []
    by_id: dict[int, Chain] = {}
    for rc in raw_chains:
        cid = rc.get("id")
        if not isinstance(cid, int) or cid < 0:
            raise LoadError(f"chain id must be a non-negative int, got {cid!r}")
        if cid in by_id:
            raise LoadError(f"duplicate chain id {cid}")
        vertices: dict[int, list[Edge]] = {}
        for rv in rc.get("vertices", []):
            vid = rv.get("id")
            if not isinstance(vid, int):
                raise LoadError(f"chain {cid}: vertex id must be int, got {vid!r}")
            if vid in vertices:
                raise LoadError(f"chain {cid}: duplicate vertex id {vid}")
            edges = []
            for re_ in rv.get("out", []):
                seg = _vec3(re_.get("seg"), f"chain {cid} vertex {vid} seg")
                to = re_.get("to")
                if not isinstance(to, int):
                    raise LoadError(f"chain {cid} vertex {vid}: edge 'to' must be int")
                guard = None
                if "guard" in re_:
                    guard = _vec3(re_["guard"], f"chain {cid} vertex {vid} guard")
                    gn = float(np.linalg.norm(guard))
                    if gn < 1e-9:
                        raise LoadError(f"chain {cid} vertex {vid}: zero guard vector")
                    if abs(gn - 1.0) > 1e-6:
                        warnings.append(
                            f"chain {cid} vertex {vid}: guard not unit norm "
                            f"(|g| = {gn:.6g}), normalizing")
                        guard = guard / gn
                edges.append(Edge(seg=seg, to=to, guard=guard))
            vertices[vid] = edges
        if 0 not in vertices:
            raise LoadError(f"chain {cid}: missing entry vertex 0")
        by_id[cid] = Chain(id=cid, vertices=vertices, comment=str(rc.get("comment", "")))

    ids = sorted(by_id)
    if ids != list(range(len(ids))):
        raise LoadError(f"chain ids must be contiguous from 0, got {ids}")
    chains = [by_id[i] for i in ids]

    # structural validation
    for ch in chains:
        for vid, edges in ch.vertices.items():
            for e in edges:
                if e.to not in ch.vertices:
                    raise LoadError(
                        f"chain {ch.id} vertex {vid}: edge target {e.to} does not exist")
            if len(edges) >= 2:
                missing = [i for i, e in enumerate(edges) if e.guard is None]
                if missing:
                    raise LoadError(
                        f"chain {ch.id} vertex {vid}: branch vertex has "
                        f"{len(edges)} edges but edges {missing} lack guards")
            elif len(edges) == 1 and edges[0].guard is not None:
                warnings.append(
                    f"chain {ch.id} vertex {vid}: guard on single-edge vertex "
                    f"(ignored at runtime)")

    raw_machines = data.get("machines")
    if raw_machines is None:
        machines = _default_machines()
    else:
        if not isinstance(raw_machines, list) or not raw_machines:
            raise LoadError("'machines' must be a non-empty list")
        machines = []
        seen_names: set[str] = set()
        for i, rm in enumerate(raw_machines):
            if not isinstance(rm, dict):
                raise LoadError(f"machine {i}: expected an object, got {rm!r}")
            mchain = rm.get("chain")
            if not isinstance(mchain, int) or not (0 <= mchain < len(chains)):
                raise LoadError(
                    f"machine {i}: 'chain' must be a valid chain id, got {mchain!r}")
            mname = str(rm.get("name", f"m{i}"))
            if mname in seen_names:
                raise LoadError(f"machine {i}: duplicate machine name {mname!r}")
            seen_names.add(mname)
            P0 = _vec3(rm["P0"], f"machine {i} P0") if "P0" in rm else np.zeros(3)
            if "F0" in rm:
                F0v = _vec4(rm["F0"], f"machine {i} F0")
                fn = float(np.linalg.norm(F0v))
                if fn < 1e-9:
                    raise LoadError(f"machine {i}: zero F0 quaternion")
                if abs(fn - 1.0) > 1e-6:
                    warnings.append(
                        f"machine {i}: F0 not unit norm (|F0| = {fn:.6g}), "
                        f"normalizing")
                    F0v = F0v / fn
                F0 = tuple(float(c) for c in F0v)
            else:
                F0 = (1.0, 0.0, 0.0, 0.0)
            try:
                S0 = float(rm.get("S0", 1.0))
            except (TypeError, ValueError):
                raise LoadError(
                    f"machine {i}: S0 must be a number, got {rm.get('S0')!r}")
            machines.append(MachineSpec(name=mname, chain=mchain, P0=P0, F0=F0, S0=S0))

    prog = Program(chains=chains, name=name, version=version, decoder=decoder,
                   machines=machines, warnings=warnings)
    warnings.extend(lint(prog))
    return prog


def lint(prog: Program) -> list[str]:
    """Decode every segment under the identity frame; warn on dead zones."""
    dec = get_decoder(prog.decoder)
    warnings = []
    for ch in prog.chains:
        for vid, edges in ch.vertices.items():
            for i, e in enumerate(edges):
                n = float(np.linalg.norm(e.seg))
                where = f"chain {ch.id} vertex {vid} edge {i}"
                if n < 1e-6:
                    warnings.append(f"{where}: zero-length segment (will fault)")
                    continue
                try:
                    dec.decode(e.seg / n)
                except VersorFault as f:
                    warnings.append(
                        f"{where}: {f.kind} under identity frame ({f.message})")
    return warnings


def _is_default_machines(machines: list[MachineSpec]) -> bool:
    if len(machines) != 1:
        return False
    m = machines[0]
    d = MachineSpec()
    return (m.name == d.name and m.chain == d.chain and m.S0 == d.S0
            and np.allclose(m.P0, d.P0) and np.allclose(m.F0, d.F0))


def to_dict(prog: Program) -> dict:
    return {
        "version": prog.version,
        "name": prog.name,
        "decoder": prog.decoder,
        "chains": [
            {
                "id": ch.id,
                **({"comment": ch.comment} if ch.comment else {}),
                "vertices": [
                    {
                        "id": vid,
                        "out": [
                            {
                                "seg": [float(c) for c in e.seg],
                                "to": e.to,
                                **({"guard": [float(c) for c in e.guard]}
                                   if e.guard is not None else {}),
                            }
                            for e in edges
                        ],
                    }
                    for vid, edges in sorted(ch.vertices.items())
                ],
            }
            for ch in prog.chains
        ],
        **({"machines": [
            {
                "chain": m.chain,
                "name": m.name,
                "P0": [float(c) for c in m.P0],
                "F0": [float(c) for c in m.F0],
                "S0": m.S0,
            }
            for m in prog.machines
        ]} if not _is_default_machines(prog.machines) else {}),
    }


def load(path: str) -> Program:
    with open(path) as f:
        try:
            data = json.load(f)
        except json.JSONDecodeError as e:
            raise LoadError(f"{path}: invalid JSON: {e}")
    return from_dict(data)


def save(prog: Program, path: str) -> None:
    with open(path, "w") as f:
        json.dump(to_dict(prog), f, indent=2)
        f.write("\n")
