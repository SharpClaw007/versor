# Design: multi-machine shared-space concurrency + whitepaper compiler/concurrency sections

Date: 2026-07-27
Status: approved (design discussion in session; this file is the record)

Two work items, one arc:

1. **Whitepaper update for compiler arc #3** (deferred 2026-07-07): document
   orientation-specialized chain cloning, routed register spilling, and the
   VHL calling convention.
2. **Multi-machine shared-space concurrency**: N Versor machines stepping in
   one shared `R^3` / lattice memory, plus minimal VHL support.

## Decisions (locked in design discussion)

| Question | Decision |
|---|---|
| Scheduling | Lockstep round-robin, machine-id order, deterministic |
| Shared state | Lattice memory `M` only; everything else per-machine |
| Spawn model | Multi-root `.vsr` (`machines` field); absent = current behavior |
| VHL scope | Yes — minimal v4: `machine` blocks + channels |
| VHL comms | Blocking 1-slot channels, `send`/`recv`, flag+data cell pair |
| Fault scope | Isolate: faulting machine halts, world continues |

## 1. Execution model (`versor/world.py`, new)

- **World** = one shared memory dict `M` + N `Machine` instances. Private per
  machine: `P, F, S, A, R[0..3], CS, AUX, DS, OUT, IN, chain/vertex, skip`,
  step counter, step budget.
- **Rounds**: each round, every non-halted machine executes exactly one
  `step()`, in machine-id order. World halts when all machines have halted.
- **Memory visibility**: machine *i*'s write in round *r* is visible to
  machine *j > i* later in round *r*, and to everyone from round *r+1*.
  Round-robin is a total serialization — the world is equivalent to one
  sequential machine over the product state. This becomes a whitepaper
  proposition (determinism).
- **Faults**: `VersorFault` from a machine's step is caught by the world;
  that machine halts with `halt_reason = "fault: <kind>"`; others continue.
- **Deadlock**: no special detection. Mutually-waiting machines orbit until
  their per-machine step budgets exhaust (each faults `StepBudgetExhausted`).
  Testable, well-defined.
- **API**: `World(program, *, decoder=None, inputs=None, step_budget=...)`,
  `World.run() -> WorldResult`. `WorldResult` holds a per-machine list of
  `RunResult`-shaped records (out, displacement, halt_reason, steps) plus
  `rounds`. `inputs`: optional list, one input buffer per machine.

### Machine changes (`versor/machine.py`, minimal)

Two injection points only:

- `memory=` kwarg: pre-existing dict to use as `M` (shared by the world).
  Default `None` = fresh private dict (current behavior).
- `chain0=` kwarg: entry chain id (default 0). `P0/F0/S0` kwargs already
  exist.

No changes to `step()` semantics. Single-machine runs are bit-for-bit
unchanged.

## 2. `.vsr` format (`versor/loader.py`)

Optional top-level field:

```json
"machines": [
  {"name": "alice", "chain": 0, "P0": [0,0,0], "F0": [1,0,0,0], "S0": 1.0},
  {"name": "bob",   "chain": 3, "P0": [0,40,0]}
]
```

- All fields except `chain` optional (`name` defaults `m<i>`, `P0` zeros,
  `F0` identity, `S0` 1.0).
- Absent `machines` field ⇒ implicit `[{"chain": 0}]` — existing files load
  and run identically; existing goldens untouched.
- Validation: non-empty list, chain ids exist, `F0` normalized (warn +
  normalize like guards).
- `Program` gains a `machines: list[MachineSpec]` field; `to_dict` emits it
  only when non-default.

## 3. Toolchain

- **asm** (`versor/asm.py`): `.machine <name> <entry-chain-label> [at x y z]`
  directive emitting the `machines` entry.
- **CLI** (`versor/cli.py`): `versor run` detects multi-machine programs,
  runs a `World`, prints per-machine output labeled `[name] ...`. Existing
  flags (`--trace`, `--decoder`, `--input`) extend naturally; `--input` may
  repeat, one per machine.
- **viz** (`versor/viz.py`): render/animate accept multiple traces, one
  color per machine (world collects a `Trace` per machine).
- **Playground JS port** (`docs/playground/`): mirror the world loop and
  `machines` field in JS. Golden-file parity is CI-enforced and
  non-optional: new multi-machine goldens added to `tools/make_golden.py`
  and the node --test suite.

## 4. VHL v4 (`versor/vhl.py`)

Grammar additions (top level only):

```
chan doorbell
machine alice {
    send(doorbell, 42)
}
machine bob {
    let x = recv(doorbell)
    print x
}
```

- A file with no `machine` blocks compiles exactly as today (sequential,
  single machine). Mixing top-level statements with `machine` blocks is a
  CompileError. `chan`/`send`/`recv` outside concurrent mode is a
  CompileError.
- Each `machine` block compiles as an independent program unit (own chain
  set, own register/spill state) into one shared `.vsr`, with a `machines`
  entry per block.
- `send(ch, expr)` is a statement; `recv(ch)` is an expression (factor).
  Channels always force the icosa32 dialect (they need PUSHA/POPA).

### Spatial layout (collision-free by construction)

Compiled machines share absolute space, so per-machine bands are required:

- Machine *m* start pose: `P0 = [0, MACHINE_DY * m, 0]`, identity frame.
  The compiler's position tracker is seeded with that origin, so routing
  stays exact.
- Spill band per machine: `SPILL_BASE + [0, -SPILL_MACHINE_DY * m, 0]`
  (today `SPILL_BASE = [300, -300, 0]`, stride 2 on x — unchanged for
  machine 0 / sequential mode).
- Channel band: `CHAN_BASE = [-300, 300, 0]`, channel *c* gets **flag cell**
  at `CHAN_BASE + [CHAN_STRIDE * c, 0, 0]` and **data cell** one cell above
  (`+ [0, 0, 1]`). Both clear of every spill band and every trace origin.
- Constants (`MACHINE_DY`, `SPILL_MACHINE_DY`, `CHAN_STRIDE`) chosen at
  implementation; requirement is disjointness of all bands for reasonable
  program sizes (≤ 16 machines, ≤ 64 channels, ≤ 64 spill slots each).

### Channel protocol (blocking, 1-slot, SPSC)

Flag cell holds occupancy (empty = zero vector / absent, full = nonzero);
data cell holds the value. `send(0)` is unambiguous because the flag, not
the value, carries occupancy.

- **send**: eval expr → A; `PUSHA` (park value; A now dead); route to flag
  cell; **orbit** — loop: `LOAD` flag, if nonzero take a displacement-closed
  wait loop back to the load (reuse while-loop machinery); when flag == 0:
  `POPA`, route to data cell, `STORE` value; then write nonzero flag
  (**data before flag** — receiver can never observe flag set with stale
  data); route home.
- **recv**: route to flag cell; orbit until flag nonzero; `LOAD` data cell
  → A (park on data stack); clear flag (store zero — **after** reading
  data; sender can never see empty before the value is out); route home;
  value lands in a register/variable per normal eval.
- Waiting is literally the machine orbiting the mailbox cell — this is the
  whitepaper's "waiting = closed orbit" picture and shows up in traces.

### SPSC enforced statically

Compiler counts, per channel, the machines containing `send` and the
machines containing `recv`. More than one sender or more than one receiver
is a CompileError. Reason (documented in the error message and paper): flag
test and flag write are different ticks, so two senders race — both can
observe "empty" in the same round and one message is silently lost. The
TOCTOU window is geometric (two machines orbiting the same cell) and the
paper shows it rather than the runtime hiding it.

Also errors: `send`/`recv` on undeclared channel; a channel with a sender
but no receiver (or vice versa) gets a warning, not an error (deadlock is
legal, just noted).

## 5. Tests

- `tests/test_world.py`: determinism (two runs, identical output);
  same-round visibility (machine 0 STOREs, machine 1 LOADs same round);
  fault isolation (one machine faults, other finishes and its OUT is
  intact); deadlock (both orbit, both exhaust budgets); backward compat
  (no-`machines` file: World of 1 == plain Machine run, and existing
  `run_program` path untouched); loader validation errors.
- `tests/test_vhl4.py`: parse errors (mixed top-level, undeclared chan,
  MPSC rejection with 2 senders and with 2 receivers); ping-pong
  round-trip; `send(doorbell, 0)` delivered; producer/consumer loop (N
  values through one channel); sequential-mode regression (v3 programs
  compile byte-identical).
- Goldens: ≥ 2 multi-machine `.vsr` goldens through `tools/make_golden.py`;
  JS parity in node --test.
- Example showpiece: `examples/` two machines trading values while their
  traces interleave in space; viz screenshot for README.

## 6. Whitepaper (`docs/whitepaper.md`)

Current §12 is "Open problems". Restructure:

- **New §12 "Compiling to Versor"** (arc #3 material):
  - 12.1 Orientation-specialized chain cloning: `v ↦ F v F⁻¹` per call-site
    frame class; entry frames compose down the call tree; clone set finite
    iff the generated rotation group is finite; guards untouched
    (orientation-as-argument survives). Lévy C: 8 chains → 31 clones.
    Closes old open problem 1's remaining clause.
  - 12.2 Register allocation as path planning: routed spills, harmless
    movers (read-ops can't fault), A-parking discipline, join-point
    invariance rule.
  - 12.3 The VHL calling convention as displacement calculus (data-stack
    convention over §5's displacement semantics).
- **New §13 "Concurrent machines"**:
  - Determinism proposition: lockstep round-robin ⇒ world = product-state
    sequential machine; output a pure function of (program, inputs).
  - Communication requires travel: latency = routed path length in steps;
    bandwidth-vs-distance tradeoff is geometric.
  - Waiting = orbiting: blocking is a displacement-closed loop at the
    mailbox; deadlock = mutual orbits (screw-motion picture from §7).
  - The sender race, shown geometrically (why SPSC is enforced).
- **§14 Open problems**: renumbered; strike the cloning clause from old
  problem 1 (now §12.1); add any new opens (e.g. channel cell-area/latency
  optimality) sparingly.
- Update: Contents, §11 correspondence table (world.py, vhl v4 rows),
  internal cross-refs, README pointers, `docs/calcs.py` if any new numbers
  appear in §12–13. Rule holds: paper, calcs.py, tests stay consistent.

## 7. Build order

1. Whitepaper §12 (independent of code; unblocks the deferred item first).
2. `world.py` + `machine.py` injection points + `test_world.py`.
3. Loader `machines` field + asm directive + CLI.
4. VHL v4 (chan/machine/send/recv, bands, SPSC checks) + `test_vhl4.py`.
5. Playground JS world loop + multi-machine goldens (CI parity).
6. viz multi-trace + example showpiece.
7. Whitepaper §13 + renumbering + README/reference updates.

## Non-goals (YAGNI)

- No collision/position-interaction semantics between machines.
- No merged OUT buffer; output is per-machine, CLI labels it.
- No CLI composition of separate `.vsr` files (`versor run a.vsr b.vsr`).
- No dynamic spawn (machine count is static in the artifact).
- No multi-producer/multi-consumer channels; no buffered channels.
- No scheduler variants (seeded random, quanta) — round-robin only.
