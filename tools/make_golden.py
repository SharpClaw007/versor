"""Regenerate docs/playground/test/golden.json: reference outputs from the
Python interpreter that the JS port must reproduce.

Usage: python tools/make_golden.py
"""
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from versor import Machine, Trace, to_dict  # noqa: E402
from versor.examples import ALL, countdown  # noqa: E402
from versor.loader import MachineSpec  # noqa: E402
from versor.minsky import DecJz, Inc, compile_minsky  # noqa: E402
from versor.world import run_world  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "docs", "playground",
                   "test", "golden.json")
EXAMPLES = os.path.join(os.path.dirname(__file__), "..", "examples")


def record(name, prog, vasm=None, input=None):
    if len(prog.machines) > 1:
        # Multi-machine program: run the shared-memory world, not a lone
        # Machine. Store per-machine out_text (rendered text, not raw `out`)
        # since that is what the JS World parity test compares.
        wr = run_world(prog, inputs=input)
        entry = {
            "name": name,
            "program": to_dict(prog),
            "machines": [
                {
                    "name": wr.names[i],
                    "outText": wr.out_text(i),
                    "haltReason": wr.machines[i].halt_reason,
                    "steps": wr.machines[i].steps,
                }
                for i in range(len(wr.machines))
            ],
            "rounds": wr.rounds,
        }
    else:
        trace = Trace()
        m = Machine(prog, trace=trace, input=input)
        res = m.run()
        entry = {
            "name": name,
            "program": to_dict(prog),
            "expected": {
                "out": list(res.out),
                "haltReason": res.halt_reason,
                "steps": res.steps,
                "displacement": [float(c) for c in res.displacement],
                "opcodes": trace.opcodes(),
            },
        }
    if vasm is not None:
        entry["vasm"] = vasm
    if input is not None:
        entry["input"] = input
    return entry


def main():
    entries = []
    for name, fn in ALL.items():
        entries.append(record(name, fn().build()))
    entries.append(record("countdown-icosa32",
                          countdown(4, decoder="icosa32").build()))
    entries.append(record("countdown-sphere26",
                          countdown(4, decoder="sphere26").build()))
    entries.append(record(
        "minsky-transfer",
        compile_minsky([DecJz(2, next=1, zero=2), Inc(1, next=0)],
                       c1=3, c2=4, emit_counters=True).build()))

    from versor import ProgramBuilder
    b = ProgramBuilder("exec-trampoline")
    c = b.chain()
    c.loadi(9).store(0.5).op("MOVR", 2.0).exec_cell(2.5).out().halt()
    entries.append(record("exec-trampoline", b.build()))

    b = ProgramBuilder("v32-ops", decoder="icosa32")
    c = b.chain()
    c.inp().movr(1).inp().mulr(1).pusha().loadi(5).swap(1) \
     .popa().out().loadp().out().halt()
    entries.append(record("v32-ops", b.build(), input=[6.0, 7.0]))

    entries.append(record("countdown-sphere32",
                          countdown(4, decoder="sphere32").build()))

    scaled_src = """
.chain main
        CALL fn 0.6
        OUT
        HALT
.chain fn
        NOP 4
"""
    from versor.asm import assemble as _assemble
    entries.append(record("vasm-scaled-call", _assemble(scaled_src).build(),
                          vasm=scaled_src))

    for vasm_name in ("countdown", "add_two"):
        path = os.path.join(EXAMPLES, f"{vasm_name}.vasm")
        with open(path) as f:
            src = f.read()
        from versor.asm import assemble
        entries.append(record(f"vasm-{vasm_name}", assemble(src).build(),
                              vasm=src))

    # --- multi-machine (World) goldens ---
    # Hand-built two-machine program: same-round STORE/LOAD visibility (m0's
    # STORE and m1's LOAD are both their 3rd step, so they land in the same
    # world round, id order m0 < m1) plus fault isolation (m0 explicitly
    # faults right after; m1 keeps running to a normal HALT). The STORE/LOAD
    # arrival cell is (1, -1, 0) at P=(1.5, -0.5, 0.5) — 0.5 margin from every
    # cell boundary on all three axes (see task-4 review: don't reuse the
    # visibility test's boundary-landing geometry, which sits exactly on a
    # cell wall in y and z).
    b = ProgramBuilder("world-store-load-visibility", decoder="cubic26")
    writer = b.chain("writer")
    writer.loadi(5.0)                        # A = (5, 0, 0)-ish
    writer.op("NOP", 0.5 * math.sqrt(3))      # P += (-0.5, -0.5, 0.5)
    writer.op("STORE", 3.0)                   # P += (-3, 0, 0); STORE at arrival cell
    writer.fault(1.0)                         # mid-run explicit fault
    reader = b.chain("reader")
    reader.op("SUB", math.sqrt(2))            # P += (1, -1, 0); A unaffected (R is zero)
    reader.op("CROSS", 0.5 * math.sqrt(2))    # P += (0.5, 0, 0.5)
    reader.op("LOAD", 0.5)                    # P += (0, 0.5, 0); LOAD at arrival cell
    reader.out()
    reader.halt()
    world_prog = b.build()
    world_prog.machines = [MachineSpec(name="writer", chain=0),
                           MachineSpec(name="reader", chain=1)]
    entries.append(record("world-store-load-visibility", world_prog))

    # VHL v4 channel ping-pong (task 8): alice sends 21 over `req`, bob
    # doubles it and replies over `rsp`; alice prints 42. Exercises SPSC
    # channels end to end through the shared-memory world.
    from versor.vhl import compile_vhl
    pingpong_src = """
        chan req
        chan rsp
        machine alice {
            send(req, 21)
            print recv(rsp)
        }
        machine bob {
            let x = recv(req)
            send(rsp, x + x)
        }
    """
    entries.append(record("world-vhl-pingpong", compile_vhl(pingpong_src).build()))

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(entries, f)
    print(f"{OUT}: {len(entries)} golden programs")


if __name__ == "__main__":
    main()
