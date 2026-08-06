<div align="center">

<img src="docs/brand/versor-logo.svg" alt="Versor logo — a colored instruction polyline with start and end markers" width="76" height="76" />

# VERSOR

### A language where the program is the path.

Every instruction is a vector: its direction selects the opcode, its magnitude is
the operand, and a quaternion frame decides what everything means. Programs are
polylines through 3D space; memory is space itself; a function's return value is
its net displacement. This is the reference implementation — interpreter,
assembler, a tiny high-level language, 3D execution visualizer, physical
export, and continuous program-space tools.
**[Try it in the browser →](https://sharpclaw007.github.io/versor/playground/)**

[![Playground](https://img.shields.io/badge/playground-live-14b8a6)](https://sharpclaw007.github.io/versor/playground/)
[![CI](https://github.com/SharpClaw007/versor/actions/workflows/ci.yml/badge.svg)](https://github.com/SharpClaw007/versor/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-2-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![Spec](https://img.shields.io/badge/spec-v0.1-a855f7)](versor-design.md)
[![Whitepaper](https://img.shields.io/badge/math-whitepaper-11557C)](docs/whitepaper.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

<br />

<img src="docs/screenshots/hero-helix.png" alt="Execution trace of helix.vsr: an octagonal corkscrew of teal and purple segments descending through 3D space, with a dashed net-displacement chord" width="100%" />

</div>

---

## Overview

**Versor** (n.) — in geometric algebra, a unit multivector that enacts a rotation.
Here: the machine's orientation frame, the thing that turns raw vectors into meaning.

The machine walks a polyline. Each segment is decoded *relative to the current
frame* — rotate the frame and the same raw vectors downstream mean different
instructions. Because 3D rotations don't commute, frame rotation is the
expressive core of the language: the hero image above is one identical
frame-local program repeated eight times, corkscrewed through world space purely
by an accumulating twist. Full language definition in
[`versor-design.md`](versor-design.md); the mathematics — quaternion double
cover, decoding as sphere partitions, the frame-covariance theorem, loops as
screw motions, and the geometry of program space — is worked out in the
[whitepaper](docs/whitepaper.md), with every numeric claim reproduced by
[`docs/calcs.py`](docs/calcs.py).

## Features

- **Vector ISA** — direction quantized against the frame picks the opcode;
  magnitude is the immediate operand. Four pluggable decoders: `cubic26`
  (26 opcodes, component thresholds), `icosa32` and `sphere32` (the full
  **Versor-32** ISA: + INP/SWAP, PUSHA/POPA, MULR/LOADP on the extra
  icosahedral cones), and `sphere26` (optimized base-26 packing). The
  nearest-neighbor decoders put ~91–92% of the sphere in play vs cubic's 72%.
- **Executable memory** — `EXEC` (LOAD with n ≥ 2) runs the arrival cell's
  stored vector under the live frame, movement included: chained EXECs walk
  code laid down in space by STORE. Self-modifying programs, spec Q4.
- **Sim(3) scale channel** — `CALL chain 0.55` scales the callee's whole
  geometry; RET restores it. Self-similar recursion from the call stack
  (`zoom.vsr`), spec Q2.
- **Orientation frame** — a unit quaternion the program itself rotates with
  **ROTF/ROTG/ROTH**; non-commutativity of SO(3) is a feature, not a bug.
- **Functions are shapes** — `CALL` executes a stored chain under the caller's
  live frame: *orientation is the argument*, net displacement is the return value.
- **Memory is space** — values live at spatial cells, the machine's position is
  the pointer, and walking is pointer arithmetic.
- **Loops are helices** — a loop is literally a cycle in the chain graph; in
  space each lap is the same shape translated by the body's net displacement.
- **First-class visualizer** — every run can render its trace (segments colored
  by opcode class, branch diamonds, dashed net-displacement chord) or an
  execution GIF with a machine cursor, live frame triad, and a step/opcode/
  accumulator/OUT HUD.
- **Fluent builder** — authors programs in frame-local intent and tracks the
  authoring frame, so helpers still emit correct raw vectors after rotations.
- **Assembler** — a text syntax (`.vasm`) with labels, named chains, guard
  shorthand, and `pi`-expression angles; `versor asm` compiles it to `.vsr`,
  and `versor run` executes it directly.
- **VHL** — a tiny high-level language (`let` / `print` / `while` / `if` /
  `repeat`, functions with recursion, `input()`) compiling to chains; register
  allocation is a 3-slot pool and spilling is literally a path-planning
  problem, so the compiler routes to spatial memory with harmless mover
  instructions (`versor/vhl.py`, `versor/route.py`).
- **Many machines, one space** — machines share the lattice and step lockstep
  round-robin, which makes the world a deterministic sequential
  machine over the product state. VHL wires them with blocking SPSC channels
  built from two cells; a blocked machine *orbits* its mailbox
  (`versor/world.py`, whitepaper §13).
- **Browser playground** — the interpreter and assembler ported to JS
  ([bit-parity with Python enforced in CI](docs/playground/test/)), with an
  orbitable three.js trace, live frame triad, and step/opcode/OUT HUD.
- **Turing complete, mechanized** — `versor/minsky.py` compiles two-counter
  Minsky machines to chains; the reduction runs end to end in the tests.
- **Continuous program space** — a program is a point of ℝ^{3m}: interpolate
  between implementations, measure per-segment robustness, and repair
  scrambled programs with an evolution strategy (`versor/synth.py`).
- **Physical export** — a run is a toolpath: `versor export` emits G-code
  (plot a computation on a pen plotter), OBJ polylines, and printable STL
  tube meshes.
- **Load-time lint + located faults** — dead-zone warnings at load;
  `AmbiguousDirection`, `DivisionByZero`, `CallStackOverflow`, `StackUnderflow`,
  `StepBudgetExhausted` and friends carry step/chain/vertex.

## Showcase

<table>
  <tr>
    <td width="50%">
      <img src="examples/renders/countdown.png" alt="Countdown trace: five translated copies of the same loop body descending as a staircase" /><br />
      <sub><b>countdown.vsr</b> — a loop is a cycle in the graph; the trace shows each lap as the same shape, translated. Prints 5 4 3 2 1.</sub>
    </td>
    <td width="50%">
      <img src="examples/renders/add_two.png" alt="add_two trace: two calls to the same chain diverging after a purple frame rotation" /><br />
      <sub><b>add_two.vsr</b> — the same function called twice; a π frame rotation (purple) flips its branch, so the two calls sweep different displacements. Prints 0.6, then −2.5.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%">
      <img src="examples/renders/hello.png" alt="hello trace: a long staircase of teal segments whose lengths are the character codes" /><br />
      <sub><b>hello.vsr</b> — OUT in char mode; the program is the skyline of its character codes. Prints <code>Hello, world!</code></sub>
    </td>
    <td width="50%">
      <img src="examples/renders/fib.png" alt="fib trace: a dense repeated loop body stepping diagonally through space" /><br />
      <sub><b>fib.vsr</b> — iterative Fibonacci in four registers; the counter's decrement unit is minted each lap by NORMing the counter itself. Prints 1 2 3 5 8 13 21 34.</sub>
    </td>
  </tr>
</table>

> Every image is a real execution trace rendered by `versor/viz.py` — regenerate
> them all with `python examples/make_examples.py`.

### Watch it compute

`versor run FILE --animate out.gif` renders the execution itself: the path
grows step by step, the black cursor is the machine, the RGB triad is the live
orientation frame `F` (watch it twist on every purple segment), and the HUD
tracks step, opcode, accumulator, and the OUT buffer.

<table>
  <tr>
    <td width="50%">
      <img src="docs/screenshots/countdown.gif" alt="Animated countdown execution: the cursor walks the loop while the HUD prints 5 4 3 2 1" /><br />
      <sub><b>countdown.vsr</b> — five laps of the cycle; the HUD's OUT line fills up as the loop drains the accumulator.</sub>
    </td>
    <td width="50%">
      <img src="docs/screenshots/helix.gif" alt="Animated helix execution: the frame triad rotates 45 degrees each lap, curling the path into a corkscrew" /><br />
      <sub><b>helix.vsr</b> — the triad turns 45° per lap, so the same frame-local instructions corkscrew through world space.</sub>
    </td>
  </tr>
</table>

## Tech stack

| Layer         | Technology                                                        |
|---------------|-------------------------------------------------------------------|
| Language      | [Python](https://www.python.org/) 3.11+                           |
| Numerics      | [NumPy](https://numpy.org/) + hand-rolled unit quaternions        |
| Visualization | [Matplotlib](https://matplotlib.org/) (3D traces, GIF animation)  |
| Testing       | [pytest](https://docs.pytest.org/)                                |

## Project structure

```
versor/
├── quat.py        # Hand-rolled unit quaternions
├── decode.py      # Pluggable decoders: cubic26, icosa32, sphere26
├── isa.py         # Opcode table: sign triple -> handler
├── machine.py     # Machine state + step() + run()
├── world.py       # N machines, one lattice, lockstep round-robin
├── loader.py      # .vsr JSON <-> chain graphs, validation, lint
├── builder.py     # Fluent authoring API with frame tracking
├── asm.py         # .vasm text assembler (front-end over the builder)
├── vhl.py         # VHL: let/print/while/fn/machine+chan -> chains
├── route.py       # Harmless-mover path planning for spills and channels
├── clone.py       # Orientation-specialized chain cloning (whitepaper 12.1)
├── minsky.py      # Two-counter Minsky machines -> chains (spec Q1)
├── interp.py      # Program-space lerp + interpolant classification
├── synth.py       # Robustness maps + (1+lambda) evolutionary search
├── export.py      # G-code / OBJ / STL export of executed traces
├── trace.py       # Per-step execution records
├── viz.py         # 3D renders + execution GIFs
├── cli.py         # python -m versor run|asm|vhl|export|lint
└── examples.py    # The milestone programs, one source of truth
docs/
├── whitepaper.md  # The mathematics (+ calcs.py reproducing every number)
└── playground/    # Browser playground: JS port + three.js, parity-tested
tests/             # 414 tests: everything above, incl. milestone acceptance
examples/          # .vsr / .vasm / .vhl programs, renders, demo scripts
tools/             # sphere26 optimizer, golden-file generator
tooling/           # .vasm TextMate grammar
```

## Getting started

| Requirement | Version | Notes                        |
|-------------|---------|------------------------------|
| Python      | 3.11+   | CI: Linux 3.11/3.14, macOS + Windows 3.12 |

```bash
# from a clone (dev):
python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'
# or grab the wheel from the latest GitHub release:
pip install 'versor-0.4.0-py3-none-any.whl[lsp]'   # puts `versor` on PATH
```

**Editor support:** install `versor-0.4.0.vsix` from the
[release](https://github.com/SharpClaw007/versor/releases) into VS Code
(`code --install-extension versor-*.vsix`) for `.vasm`/`.vhl` highlighting
plus LSP diagnostics, hover docs, go-to-definition, and completion — the
extension launches `versor lsp` from your PATH. Any LSP-capable editor can
run `versor lsp` directly. There's also `versor repl` for line-at-a-time
experimentation with a live machine (`:state`, `:mem`, `:trace out.png`).
The one-page language manual is [`docs/reference.md`](docs/reference.md).

| Command                                        | Description                              |
|------------------------------------------------|------------------------------------------|
| `python -m versor run FILE.vsr`                | Run a program (also accepts `.vasm`)     |
| `python -m versor run FILE.vsr --trace out.png`| Also render the executed path            |
| `python -m versor run FILE.vsr --animate out.gif` | Execution GIF (cursor, frame triad, HUD); `--fps`, `--spin` |
| `python -m versor run FILE.vsr --decoder icosa32` | Override the program's decoder        |
| `python -m versor run FILE.vsr --input 6,7`    | Feed scalars to `INP` (`--input-text` for chars); repeat the flag to feed each machine |
| `python -m versor run multi.vhl`               | Multi-machine program: labeled `[name]` output, one world |
| `python -m versor asm FILE.vasm [-o out.vsr]`  | Assemble Versor assembly to `.vsr`       |
| `python -m versor vhl FILE.vhl [-o out.vsr]`   | Compile VHL to `.vsr` (run also takes `.vhl`) |
| `python -m versor export FILE --gcode/--obj/--stl` | Toolpath / mesh export of a run      |
| `python -m versor lint FILE.vsr`               | Validate + dead-zone lint                |
| `python -m versor repl`                        | Interactive machine, one instruction at a time |
| `python -m versor lsp`                         | Language server (stdio) for editors      |
| `python examples/make_examples.py`             | Regenerate all example .vsr + renders    |
| `python examples/interpolate.py`               | Regenerate the interpolation study       |
| `python examples/synthesize.py`                | Regenerate robustness + evolution plots  |
| `python -m pytest`                             | Run the test suite                       |

Programs are authored in Versor assembly (hand-writing raw vectors is possible
but masochistic):

```asm
.name countdown

.chain entry
        LOADI 1
        MOVR r0                          ; R0 = unit decrement
        LOADI 5                          ; A = counter
loop:   OUT
        SUB r0
        BR -x: HALT -> end, +x: NOP -> loop
        ; exit listed first: wins the tie when A hits (0,0,0)
```

```bash
$ python -m versor run examples/countdown.vasm
5
4
3
2
1
```

...or with the Python builder, which the assembler compiles down to:

```python
from versor import ProgramBuilder, Machine, arm

b = ProgramBuilder("countdown")
c = b.chain("entry")
c.loadi(1).movr(0).loadi(5)
c.label("loop")
c.out().sub(0)
c.branch(
    arm("HALT", 1.0, guard=(-1, 0, 0), to="end"),
    arm("NOP", 1.0, guard=(1, 0, 0), to="loop"),
)
print(Machine(b.build()).run().out)   # [5.0, 4.0, 3.0, 2.0, 1.0]
```

Both front-ends track an *authoring frame*: after `ROTH pi` (or `c.roth(pi)`),
later instructions emit raw vectors pre-rotated so they still decode to the
intended opcode at runtime — see [`examples/add_two.vasm`](examples/add_two.vasm)
for chains, `CALL` by name, and frame rotation in assembly.

## Semantics notes

<details>
<summary><strong>Design decisions — spec ambiguities resolved in v0.1</strong></summary>

1. **Scalar A.x is frame-local.** OUT, JMPP, and DOT's x-slot read/write
   `(F⁻¹AF).x`, consistent with LOADI's `A = F·(n,0,0)·F⁻¹`. Required for M1
   frame covariance: a chain rotated together with its frame produces identical
   output.
2. **Non-root chain end = implicit RET** (spec §5 wins over the literal §3.2
   step 6). Only running off the root chain halts.
3. **Move-then-execute.** `P += v_raw` happens before the handler runs:
   STORE/LOAD address the *arrival* cell, CALL pushes the post-move position,
   RET computes displacement after its own move. Consequence: the returned
   displacement is exactly the callee's swept segments (including its RET
   segment, excluding the caller's CALL segment).
4. **Zero-accumulator branch:** `A_normalized` is taken as the zero vector, all
   guard dots are 0, and the tie rule picks the first listed edge. Countdown
   exits by listing its exit edge first.
5. **RET restores the caller's frame** (that is why CALL pushes it); frame
   changes are callee-local. Position is deliberately not restored.
6. **RET with an empty call stack** is a `StackUnderflow` fault, not a halt.
7. **JMPP** tests `A.x > ε` (not `> 0`) to keep exact-zero results from
   floating-point residue out of the skip path.

</details>

<details>
<summary><strong>Spec errata found during implementation</strong></summary>

- §3.3 dead-zone formula `|v_i − t| < 0.05` misses the negative boundary
  (`v_i = −0.35` passes it). Implemented as `||v_i| − t| < 0.05`.
- §8's example JSON is not a working countdown (its guards are orthogonal to A;
  ADD/SCALE grow the accumulator). Treated as a format illustration;
  `examples/countdown.vsr` is the real one.
- §4's POPF row says "restore `(F, P)`" and "*not* position" in the same line;
  frame-only restore implemented, per open question 3.

</details>

## Continuous program space

A program with fixed topology is a point of $\mathbb{R}^{3m}$ — behavior is
a piecewise-constant function on that space, and the repo ships tools that
treat it as one (whitepaper §8):

<table>
  <tr>
    <td width="50%">
      <img src="docs/screenshots/robustness.png" alt="Horizontal bar chart of per-segment perturbation tolerance for countdown; LOADI segments show zero tolerance" /><br />
      <sub><b>Robustness map</b> (<code>versor/synth.py</code>) — how far each segment can move before behavior changes. Value-carrying LOADIs have tolerance <em>zero</em> (their magnitude IS the output); structure-carrying segments tolerate 0.15–0.31.</sub>
    </td>
    <td width="50%">
      <img src="docs/screenshots/evolution.png" alt="Fitness curve of an evolution strategy repairing a scrambled countdown over 75 generations" /><br />
      <sub><b>Evolutionary repair</b> — a (1+16) evolution strategy recovers exact countdown behavior from a fully scrambled program in 75 generations. No AST operators, no grammar: mutation is Gaussian noise on geometry.</sub>
    </td>
  </tr>
</table>

And the flagship trick — **compute Y while drawing X**. Behavior and shape
are both functions of the same geometry, so one evolution strategy can
optimize both at once: below, countdown keeps printing 5 4 3 2 1 *exactly*
while its trace is bent into a swoosh. Mutation is masked by the robustness
map (value-carrying segments keep their magnitudes — their lengths <em>are</em>
the outputs — and contribute direction only), and the loop's five laps
become the sawtooth of the up-stroke: the iteration is part of the glyph.
Regenerate with `python examples/shapewrite.py`.

<img src="docs/screenshots/shapewrite.png" alt="Before/after: countdown's staircase trace evolved into a swoosh shape while still printing 5 4 3 2 1" width="100%" />

## The compiler transform: orientation specialization

A callee's raw vectors decode under the caller's *live* frame, so recursive
geometry with turns (Koch, Lévy) is impossible to author directly — every
rotated call site silently reinterprets the callee
(`versor/clone.py` docstring has the algebra). `specialize()` fixes it the
way a compiler would: one clone of each chain per reachable entry frame,
segments conjugated by `v ↦ FvF⁻¹`, CALLs retargeted. Guards are untouched,
so *intentional* frame-dependence (orientation-as-argument) survives; only
the accidental reinterpretation is removed. The clone set is finite exactly
when the rotation angles generate a finite group.

<img src="examples/renders/levy.png" alt="The Levy C curve drawn by a specialized recursive Versor program, viewed from above" width="70%" />

<sub><b>levy.vsr</b> — the Lévy C curve, authored naively (turn 45°, recurse
at 1/√2 scale, turn −90°, recurse, turn 45°), which faults if run directly.
`specialize()` expands 8 chains into 31 orientation clones and the fractal
draws itself: cloning × the Sim(3) scale channel, composed.</sub>

## Concurrency: many machines, one space

A program can declare several machines (VHL caps its `machine` blocks at 16)
sharing one lattice. They step **lockstep round-robin** — one
`step()` each per round, in declaration order — so the world is a
deterministic sequential machine over the product state: same program, same
interleaving, every run, down to the round. A write by machine *i* is visible
to *j > i* in the same round and to everyone in the next; a faulting machine
halts alone. That is the entire memory model (`versor/world.py`, whitepaper
§13).

VHL wires machines together with blocking single-producer/single-consumer
channels, and a channel is not a primitive — it is **two lattice cells**, a
flag and a data word, at an address every machine agrees on. Two consequences
fall straight out of the geometry:

- **A message is a journey.** Memory is position, so neither party can touch
  the mailbox without walking to it. The compiler's layout stops being an
  allocation table and becomes a floorplan: private compute regions, private
  spill arenas, one shared channel band 424 units away.
- **Waiting is orbiting.** A blocked machine is not stopped — nothing can stop
  it — so it runs a displacement-closed 8-instruction lap around the flag cell,
  re-reading it each time. Deadlock is two orbits that never break: visible in
  a render as periodic motion, and terminating in `StepBudgetExhausted` rather
  than hanging.

```
# examples/relay.vhl — alice counts down; bob prints what it receives
# and echoes it back, until alice signals done by sending 0.
chan fwd
chan back
machine alice {
    let n = 3
    while n {
        send(fwd, n)
        let n = recv(back) - 1
    }
    send(fwd, 0)
}
machine bob {
    let going = 1
    while going {
        let x = recv(fwd)
        if x {
            print x
            send(back, x)
        } else {
            let going = 0
        }
    }
}
```

```bash
$ python -m versor run examples/relay.vhl
-- [alice] halted: HALT after 418 steps
-- [alice] net displacement: (299.566, -300.077, 0.143178)
[bob] 3
[bob] 2
[bob] 1
-- [bob] halted: HALT after 476 steps
-- [bob] net displacement: (299.566, -320.077, 0.143178)
```

476 rounds to relay three numbers, because the handshake is *physical*.
`--trace out.png` draws every machine in one scene, and `--input` repeats
(the *i*-th use feeds machine *i*). Assembly gets the same world through a
`.machine NAME CHAIN [at x y z]` directive, and `.vsr` files carry a
`machines` array.

<img src="examples/renders/relay.png" alt="Trace of relay.vhl: two nearly coincident polylines forming a long thin triangle between the compute origin, the channel band, and the spill arena" width="70%" />

<sub><b>relay.vhl</b> — the commute, drawn. The green dot is where both
machines start; the far vertex up-left is the shared channel band at
<i>x</i> ≈ −300, <i>y</i> ≈ 300, and the red end marker down-right is the
private spill arena at <i>x</i> ≈ 300, <i>y</i> ≈ −300. alice (blue) is almost
entirely hidden under bob (orange): both walk the same routes, because the
floorplan is the same for both.</sub>

## M6 — the icosahedral dialect & program interpolation

**`icosa32` decoder.** Icosahedral symmetry has orbit sizes 12/20/30, so a
26-direction icosahedral set does not exist — the stretch goal as written is
geometrically impossible. `icosa32` keeps the 26-opcode ISA over 32
nearest-neighbor cones (12 icosahedron vertices + 20 face normals): the 8
corner opcodes map *exactly* (`(±1,±1,±1)/√3` are dodecahedron vertices), the
12 edge opcodes sit 13.3° from their icosa vertices, the 6 face opcodes take
axis-heavy dodecahedron vertices 20.9° out, and the 6 leftover directions are
reserved (`ReservedDirection` fault) for a future ISA extension. Programs
authored on corner/edge cone centers run identically under both decoders;
cubic face directions land on an exact icosa32 Voronoi tie and fault as
ambiguous — the builder's `decoder=` parameter re-aims segments at the right
cone centers, and `.vsr` files carry a `decoder` field.

**Program interpolation.** Two extensionally-equal countdowns
(`countdown.vsr`, `countdown_b.vsr`: same graph, same output, different
segment geometry) define a straight line in program space; lerping every
segment and running each interpolant maps what survives between them:

<img src="docs/screenshots/interpolation.png" alt="Outcome strip along interpolation parameter t: green and amber equivalent spans separated by two red fault bands around t=0.25 and t=0.75" width="100%" />

<sub><b>82.5% of the line still prints 5 4 3 2 1.</b> The red bands are
decode dead zones where the lerped loop-filler segment crosses cone
boundaries; in the wide amber middle it has left NOP's cone entirely and
decodes as PROJ — a different program with identical behavior. Regenerate with
<code>python examples/interpolate.py</code>.</sub>

## Milestones

| Milestone | Deliverable                                            | Status |
|-----------|--------------------------------------------------------|--------|
| M0        | Quaternions & decode                                   | ✅     |
| M1        | Straight-line programs + frame covariance              | ✅     |
| M2        | Branch & loop (`countdown.vsr`)                        | ✅     |
| M3        | Functions, orientation-as-argument (`add_two.vsr`)     | ✅     |
| M4        | Position-addressed memory (`memory.vsr`)               | ✅     |
| M5        | Showpieces (`hello.vsr`, `fib.vsr`) + renders          | ✅     |
| M6        | Icosahedral decoder + program interpolation (stretch)  | ✅     |

### Beyond the spec

`.vasm` assembler · VHL compiler (functions, recursion, routed register
spilling) · orientation-specialized chain cloning · concurrent machines with
SPSC channels · `sphere26` optimized decoder · mechanized
Minsky reduction (Turing completeness, spec Q1) · robustness maps +
evolutionary synthesis · G-code/OBJ/STL export ·
[browser playground](https://sharpclaw007.github.io/versor/playground/)
(JS port, parity-tested in CI) · execution GIFs · the
[whitepaper](docs/whitepaper.md) · and the three once-deferred extensions,
now shipped: executable memory (`EXEC`, spec Q4), the Sim(3) scale channel
(spec Q2), and the Versor-32 extended ISA (INP/SWAP, PUSHA/POPA,
MULR/LOADP) — design history in [`docs/design-v03.md`](docs/design-v03.md).

## License

**MIT.** Copyright © 2026 Juan Reyes. See [LICENSE](LICENSE) for full terms.
