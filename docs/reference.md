# Versor language reference

One page: everything you need to write Versor. Formal treatment in the
[whitepaper](whitepaper.md); original spec in
[`versor-design.md`](../versor-design.md).

## The machine

| State | Meaning |
|---|---|
| `P ∈ ℝ³` | Position — also the memory pointer. |
| `F` (unit quaternion) | Orientation frame; instructions decode relative to it. |
| `s > 0` | Sim(3) scale; movement is `P += s·v`. Starts 1. |
| `A ∈ ℝ³` | Accumulator. |
| `R0..R3 ∈ ℝ³` | Registers. |
| `M : ℤ³ → ℝ³` | Memory, one vector per unit cell; `cell(P) = ⌊P⌋`. |
| call stack | `(chain, vertex, F, P, s)` per CALL; depth ≤ 1024. |
| aux stack | `(F, P, s)` per PUSHF. |
| data stack | vectors, PUSHA/POPA (Versor-32). |
| OUT / IN | Output buffer; input buffer for INP (Versor-32). |

**Execution step:** pick the next segment `v` (at a branch, by guards),
decode `F⁻¹vF`'s direction to an opcode and read `|v|` as the operand `n`,
move `P += s·v`, then run the opcode. *Every instruction moves.* Halting:
`HALT`, running off the root chain, or a fault. Step budget defaults to 10⁶.

**Scalars** live in the frame-local x slot: LOADI writes it, OUT/JMPP/DOT
read or write it as `(F⁻¹AF).x`.

**Branches:** each arm has a frame-local guard normal; the machine takes the
arm maximizing `dot(F·g·F⁻¹, Â)`. First-listed wins ties; `|A| < ε` makes
every dot zero, so the zero accumulator takes the first arm — list the exit
arm first.

**Functions:** CALL runs another chain under the caller's live frame
(orientation is the argument) and scale (frac of the CALL magnitude, factor
`2^(2f−1)` in `[0.5, 2)`). RET (or chain end) returns the callee's net
displacement in A and restores F and s — never P.

**Register indices** encode as magnitude: `idx = ⌊n⌋ mod 4`. Chain ids in
CALL the same way. Operands are magnitudes, hence strictly positive; there
are no negative immediates (use SUB).

**Worlds (v0.5):** a program may declare several machines (`.machine` in
`.vasm`, `machine` blocks in VHL — VHL caps itself at 16; `.vasm`/`.vsr` do
not). They share the memory `M` and nothing else
— separate pose, accumulator, registers, stacks, IN/OUT. A *round* steps every
non-halted machine exactly once in machine-id order, so machine `i`'s write is
visible to `j > i` in the same round and to everyone from the next round on;
the world is a deterministic sequential machine over the product state and a
faulting machine halts alone. The atomic unit is one `step()` — normally one
instruction, but an `EXEC` chain executes up to 65 with nothing interleaved.
Details in [whitepaper §13](whitepaper.md#13-concurrent-machines).

## Opcodes

Directions are frame-local sign triples (cubic26 cone centers); the four
decoders place their cones differently but keep these names.

| Dir | Op | Effect |
|---|---|---|
| (+1, 0, 0) | `LOADI n` | A = n in the frame-local x slot |
| (−1, 0, 0) | `STORE` | M[cell(P)] = A (arrival cell) |
| (0, +1, 0) | `LOAD` | A = M[cell(P)]; **n ≥ 2 = EXEC**: execute the cell's vector (movement included, chains walk stored code, depth ≤ 64) |
| (0, −1, 0) | `MOVR r` | R[idx] = A |
| (0, 0, +1) | `MOVA r` | A = R[idx] |
| (0, 0, −1) | `HALT` | halt; root net displacement is the result |
| (+1, +1, 0) | `ADD r` | A += R[idx] |
| (+1, −1, 0) | `SUB r` | A −= R[idx] |
| (−1, +1, 0) | `SCALE n` | A ·= n |
| (−1, −1, 0) | `DOT r` | A = A·R[idx] (scalar, x slot) |
| (+1, 0, +1) | `CROSS r` | A = A × R[idx] |
| (+1, 0, −1) | `NORM` | A = A/\|A\| (fault on zero) |
| (−1, 0, +1) | `PROJ r` | A = proj(A, R[idx]) |
| (−1, 0, −1) | `REJ r` | A −= proj(A, R[idx]) |
| (0, +1, +1) | `ROTF θ` | rotate frame about its own x by θ |
| (0, +1, −1) | `ROTG θ` | ... about its own y |
| (0, −1, +1) | `ROTH θ` | ... about its own z |
| (0, −1, −1) | `OUT` | emit frame-local A.x; **n ≥ 2**: as chr(round) |
| (+1, +1, +1) | `CALL c [scale]` | call chain ⌊n⌋; frac(n) scales (Sim(3)) |
| (+1, +1, −1) | `RET` | return displacement; restore F, s (not P) |
| (+1, −1, +1) | `JMPZ` | \|A\| < ε → skip next segment (it still moves) |
| (+1, −1, −1) | `JMPP` | frame-local A.x > ε → skip next |
| (−1, +1, +1) | `PUSHF` | push (F, P, s) |
| (−1, +1, −1) | `POPF` | restore F and s — not P |
| (−1, −1, +1) | `NOP` | move only |
| (−1, −1, −1) | `FAULT n` | deliberate fault |

**Versor-32 extended opcodes** (need `.decoder icosa32` or `sphere32`;
they live on the six extra icosahedral cones, keyed by name):

| Op | Effect |
|---|---|
| `INP` | next input scalar into the x slot (fault when exhausted) |
| `SWAP r` | A ↔ R[idx] |
| `PUSHA` / `POPA` | data stack push/pop of A |
| `MULR r` | A ·= frame-local x of R[idx] (variable × variable) |
| `LOADP` | A = P (read-only) |

## Decoders

| Name | Cones | Usable sphere | Notes |
|---|---|---|---|
| `cubic26` | 26 | 72.2 % | default; component thresholds at ±0.35, dead band ±0.05 |
| `icosa32` | 32 | 91.3 % | icosahedron vertices + face normals; full Versor-32 ISA |
| `sphere26` | 26 | 92.4 % | optimized base-26 packing (min separation 38.17°) |
| `sphere32` | 32 | 91.3 % | optimized Versor-32 packing (converges to the icosahedral 37.38°) |

Decode faults (`AmbiguousDirection`) rather than guesses near cone walls.
Programs are authored on cone centers — the builder, assembler, and VHL do
this for you, tracking the authoring frame through rotations.

## Assembly (`.vasm`)

```asm
; comment            # also a comment
.name countdown
.decoder cubic26     ; optional

.chain entry         ; first chain = entry point
        LOADI 1
        MOVR r0              ; registers r0..r3, or a raw magnitude
        LOADI 5
loop:   OUT                  ; label: names the vertex before the next op
        SUB r0
        BR -x: HALT -> end, +x: NOP -> loop
.chain fn            ; CALL fn | CALL 1 | CALL fn 0.55 (scaled)
        NOP 2                ; unlabeled branch targets = dead ends

.machine alice entry            ; optional; without any .machine the whole
.machine bob   fn at 0 10 0     ;   file is one machine on chain 0
```

- Guards: `+x -x +y -y +z -z` or explicit `(gx,gy,gz)`.
- Angles: floats or `pi`, `pi/2`, `3pi/4`.
- `-> label` on any instruction jumps (cycles without guards).
- `SEG (x,y,z)` / `SEGRAW (x,y,z)` / `OP MNEMONIC n` escape hatches.
- Pseudo-ops: `OUTC` (char OUT), `EXEC` (executing LOAD).
- `.machine NAME CHAIN [at x y z]` declares a machine: its entry chain (label
  or id) and its start position, which defaults to the origin. Declaration
  order is machine-id order, which is round-robin order. Machines share
  memory, so give them distinct starts unless aliasing is the point.
- Unlike VHL, hand-written machines may rotate their frames — and a stored
  vector is read back through whatever frame the reader holds. VHL's channel
  flag convention (a `+x` unit means *full*, tested by frame-local `±x`
  guards) presumes every machine sits in the identity frame, which VHL
  guarantees because it emits no `ROT*` at all. A `.vasm` machine that rotates
  will read a different frame-local component of the same flag, so any
  cross-machine protocol has to fix a frame first.

## VHL (`.vhl`)

```
fn fib(n) {                  # functions compile to chains; recursion works
    if n - 2 {               # if/while test: expr > 0
        return fib(n - 1) + fib(n - 2)
    }
    if n { return 1 }        # (block braces per line: `if n {` ... `}`)
    return 0                 # falling off the end returns 0
}
let i = 1
while 10 - i {
    print fib(i)
    let i = i + 1
}
repeat 2 { print 0 }         # repeat: counted-loop sugar, runs ceil(n) times
```

Statements: `let`, `print`, `return`, `repeat/while/if expr { ... }`
(`} else {` on one line). Expressions: `+ − * ( )` with constant folding,
`input()`, and calls; `*` by a constant compiles to SCALE,
variable×variable to MULR. Functions use a data-stack calling convention
(PUSHA/POPA; caller saves live registers), so any of fn/input()/var×var
selects the icosa32 dialect. Programs with more than three live variables
**spill to spatial memory**: the compiler tracks the machine's static
position, closes every loop body and if-arm to zero net displacement (so
position is trip-count-independent), and routes to per-variable cells with
harmless mover instructions (`versor/route.py`) — register allocation as
path planning. Variables spill wholesale at loop/branch entry so their
homes are identical at every join point. Expression temporaries never
spill, and position (hence spilling) is lost after a function call.

**Evaluation order** is not source order. Call arguments go left to right and
`+` evaluates left then right, but `−` and variable×variable evaluate the
**right** operand first — the general path parks the right operand in a
register and then computes the left into A. (When one operand is already a
register-resident variable the other side is evaluated first, whichever it
is.) Pure arithmetic cannot tell, but a blocking `recv` can:
`recv(c) - recv(d)` takes from `d` first, so it deadlocks against a sender
that must fill `c` twice before `d`, while `recv(d) - recv(c)` succeeds.
Write channel reads as separate `let`s whenever the order matters.

### Concurrency (v4)

```
chan fwd                     # channels are top level; ≤ 64 of them
chan back
machine alice {              # ≤ 16 machines; no top-level statements
    let n = 3                #   alongside machine blocks
    while n {
        send(fwd, n)         # blocking send
        let n = recv(back) - 1
    }
    send(fwd, 0)
}
machine bob {
    let going = 1
    while going {
        let x = recv(fwd)    # blocking receive
        if x {
            print x
            send(back, x)
        } else {
            let going = 0
        }
    }
}
```

- `chan`, `machine`, `send`, `recv` are **reserved words** — the one place v4
  is not backward compatible, since a v3 program using them as variable or
  function names no longer parses.
- Each channel is one slot, **single producer / single consumer**: at most one
  sending and one receiving *machine*, checked at compile time (two `send`s in
  the same machine are fine). Multiple writers would race — see
  [whitepaper §13.4](whitepaper.md#134-the-sender-race).
- `send`/`recv` block by orbiting the channel's flag cell, 8 instructions per
  look. A deadlocked world therefore does not hang: every participant burns
  its step budget and halts with `StepBudgetExhausted`.
- `fn` bodies may not use channels (a function shared by two machines would
  break SPSC), and any channel operation after a function call in a machine
  body is a `CompileError` — a call makes the position statically unknown, and
  a channel cell has to be routed to.
- Machines share memory but get private spill arenas; machine `i` starts at
  `(0, 10i, 0)`.
- Concurrent programs always compile to the `icosa32` dialect — channel codegen
  parks values on the Versor-32 data stack — even machine blocks that never
  touch a channel. Its cone centers are not axis-aligned, so recovering an
  operand as `|v|` round-trips through floating point: after `print 99` the
  OUT buffer holds `99.00000000000001`, in concurrent mode and in any other
  icosa32 program. Printed output is unaffected (`out_text` formats with
  `%.6g`, so you see `99`) — but the raw value is what `RunResult.out`, the
  Python API, and any equality comparison see. Round before comparing.

## Faults

`AmbiguousDirection` · `ZeroLengthSegment` · `DivisionByZero` ·
`CallStackOverflow` · `StackUnderflow` · `StepBudgetExhausted` ·
`ExplicitFault` · `InvalidCharCode` · `ExecEmptyCell` · `ExecDepthExceeded`
· `ScaleOverflow` · `InputExhausted`. All carry step/chain/vertex.

## CLI

```
versor run FILE[.vsr|.vasm|.vhl] [--decoder D] [--input 6,7|--input-text s]
           [--trace out.png] [--animate out.gif] [--steps N]
versor asm FILE.vasm [-o out.vsr]      versor vhl FILE.vhl [-o out.vsr]
versor export FILE --gcode/--obj/--stl  versor lint FILE
```

Multi-machine programs run through the world: output lines are prefixed
`[name]`, and each machine reports its own halt reason and net displacement.
`--steps` is a *per-machine* budget. `--trace`/`--animate` draw every machine
in one scene, one colour each.

`--input` and `--input-text` repeat: the *i*-th occurrence feeds machine *i*
(`--input 6,7 --input 8` gives machine 0 `[6, 7]` and machine 1 `[8]`). For a
given machine the `--input` at its index wins over the `--input-text` at that
index; a machine past the end of both gets no input and its first `INP`
faults.
