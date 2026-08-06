"""Reproduces every numeric claim in docs/whitepaper.md.

Usage: python docs/calcs.py [N_SAMPLES]
"""
import itertools
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402

from versor.decode import PHI, Cubic26, Icosa32, Sphere26, Sphere32  # noqa: E402
from versor.errors import VersorFault  # noqa: E402


def sphere_samples(n, seed=0):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def cubic26_partition(n):
    """Monte Carlo measure of the cubic-26 cells and dead zone."""
    dec = Cubic26()
    v = sphere_samples(n)
    counts = {"face": 0, "edge": 0, "corner": 0, "dead": 0}
    for x in v:
        try:
            triple = dec.decode(x)
        except VersorFault:
            counts["dead"] += 1
            continue
        counts[{1: "face", 2: "edge", 3: "corner"}[sum(map(abs, triple))]] += 1
    print("cubic-26 sphere partition (fraction of S^2):")
    for k, c in counts.items():
        print(f"  {k:>6}: {c / n:.4f} total"
              + (f"  ({c / n / {'face': 6, 'edge': 12, 'corner': 8}[k]:.4f} per cell)"
                 if k != "dead" else ""))


def nn_partition(dec, n):
    v = sphere_samples(n)
    ok = dead = reserved = 0
    for x in v:
        try:
            dec.decode(x)
            ok += 1
        except VersorFault as f:
            if f.kind == "ReservedDirection":
                reserved += 1
            else:
                dead += 1
    print(f"{dec.name} partition: assigned {ok / n:.4f}, "
          f"reserved {reserved / n:.4f}, dead zone {dead / n:.4f} "
          f"(margin {dec.margin})")


def icosa_angles():
    e_cos = (1 + PHI) / (math.sqrt(2) * math.sqrt(1 + PHI ** 2))
    f_cos = PHI / math.sqrt(3)
    print(f"phi^2 + phi^-2 = {PHI**2 + PHI**-2:.12f}  (exactly 3)")
    print(f"edge assignment angle:  cos = (1+phi)/(sqrt(2)sqrt(1+phi^2)) "
          f"= {e_cos:.6f} -> {math.degrees(math.acos(e_cos)):.2f} deg")
    print(f"face assignment angle:  cos = phi/sqrt(3) "
          f"= {f_cos:.6f} -> {math.degrees(math.acos(f_cos)):.2f} deg")
    # minimum angular gap within each nearest-neighbor direction set
    for dec in (Icosa32(), Sphere26(), Sphere32()):
        m = dec._matrix
        dots = np.clip(m @ m.T, -1, 1)
        np.fill_diagonal(dots, -1)
        print(f"closest pair of {dec.name} directions: "
              f"{math.degrees(math.acos(dots.max())):.2f} deg apart")


def interpolation_bands():
    """Closed-form fault bands for the countdown A->B lerp (whitepaper 7.2).

    The loop-back filler lerps NOP=(-1,-1,1)/sqrt(3) -> PUSHF=(-1,1,1)/sqrt(3);
    with s = 2t-1 the normalized y component is s/sqrt(2+s^2), and decoding
    faults when |y_hat| lands in the dead band (0.30, 0.40).
    """
    def s_for(y):
        return math.sqrt(y * y * 2 / (1 - y * y))
    bands = []
    for lo, hi in [(0.30, 0.40)]:
        s0, s1 = s_for(lo), s_for(hi)
        bands.append(((1 - s1) / 2, (1 - s0) / 2))
        bands.append(((1 + s0) / 2, (1 + s1) / 2))
    for t0, t1 in sorted(bands):
        print(f"predicted fault band: t in ({t0:.4f}, {t1:.4f})"
              f"  width {t1 - t0:.4f}")
    print(f"predicted viable fraction: {1 - sum(b - a for a, b in bands):.4f}")


def levy_clone_counts():
    """Orientation-specialized clone counts for the Levy C curve (§12.1).

    levy(d) authors d+1 raw chains (entry + one per level). Its only frame
    ops are ROTH by pi/4 and 3pi/2, both multiples of pi/4 about z, so the
    generated rotation group is cyclic of order 8. Entry frames per level
    saturate at 4 (alternating the odd and the even multiples of pi/4),
    giving 1 + 1 + 2 + 3 + 4(d-3) = 4d - 5 clones for d >= 3.
    """
    from versor.clone import specialize          # noqa: E402
    from versor.examples import levy             # noqa: E402

    print("Levy C curve, orientation specialization:")
    for d in range(1, 10):
        raw = levy(d).build()
        spec = specialize(raw)
        closed = 4 * d - 5 if d >= 3 else (2, 4)[d - 1]
        assert len(spec.chains) == closed, (d, len(spec.chains), closed)
        print(f"  depth {d}: {len(raw.chains):2d} raw chains -> "
              f"{len(spec.chains):2d} clones")

    raw9 = levy(9).build()
    spec9 = specialize(raw9)
    per_level: dict[str, int] = {}
    for ch in spec9.chains:
        level = ch.comment.split(" [entry F=")[0]
        per_level[level] = per_level.get(level, 0) + 1
    frames = {ch.comment.split("[entry F=")[1] for ch in spec9.chains}
    print(f"  examples/levy.vsr = specialize(levy(9)): "
          f"{len(raw9.chains)} raw -> {len(spec9.chains)} clones")
    print(f"  clones per level: {list(per_level.values())}")
    print(f"  distinct entry frames: {len(frames)}  (cyclic group of order 8)")


def mover_span():
    """Harmless movers positively span R^3 in every shipped decoder (§12.2).

    Six of the seven movers form three antipodal opcode pairs -- ADD/DOT,
    SUB/SCALE, CROSS/REJ -- whose key triples are exact negations. Their
    three lines are linearly independent, so the 2^3 sign orthants of that
    basis are 8 simplicial cones covering R^3: every target lies in some
    3-subset's cone with an exact nonnegative solution.
    """
    from versor.route import MOVERS, mover_dirs, route   # noqa: E402

    pairs = [("ADD", "DOT"), ("SUB", "SCALE"), ("CROSS", "REJ")]
    rng = np.random.default_rng(0)
    targets = rng.normal(size=(2000, 3)) * rng.uniform(0.1, 50, (2000, 1))
    print("harmless-mover routing (7 movers, C(7,3) = 35 candidate bases):")
    for name in ("cubic26", "icosa32", "sphere26", "sphere32"):
        dirs = mover_dirs(name)
        anti = all(np.allclose(dirs[a], -dirs[b], atol=1e-12) for a, b in pairs)
        basis = np.column_stack([dirs[a] for a, _ in pairs])
        nondeg = sum(abs(np.linalg.det(np.column_stack([dirs[m] for m in c])))
                     > 1e-9
                     for c in itertools.combinations(MOVERS, 3))
        worst = 0.0
        for t in targets:
            ops = route(t, name)
            net = sum((dirs[m] * n for m, n in ops), np.zeros(3))
            worst = max(worst, float(np.linalg.norm(net - t)))
        assert anti and worst < 1e-9
        print(f"  {name:9s} antipodal pairs {anti}, "
              f"|det| = {abs(np.linalg.det(basis)):.4f}, "
              f"{nondeg}/35 nondegenerate, max residual {worst:.2e}")


def concurrency_costs():
    """Every number quoted in whitepaper §13 (concurrent machines).

    The world runs lockstep round-robin, so for VHL machines -- which never
    emit EXEC -- one round is one instruction per live machine, and "rounds"
    and "instructions" below are the same unit.
    """
    from versor.builder import ProgramBuilder                 # noqa: E402
    from versor.machine import Machine                        # noqa: E402
    from versor.route import mover_dirs, route                # noqa: E402
    from versor.vhl import (CHAN_BASE, CHAN_STRIDE,           # noqa: E402
                            MACHINE_DY, MAX_CHANNELS, MAX_MACHINES,
                            SPILL_BASE, SPILL_MACHINE_DY, SPILL_STRIDE,
                            compile_vhl)
    from versor.world import World                            # noqa: E402

    print("concurrent machines (§13):")

    # --- §13.1 atomicity: the world's unit is one step(), and one step runs
    # 1 instruction unless it is EXEC, which nests. A trail of K exec-hops
    # ending in a LOADI runs K+1 instructions inside the triggering LOAD.
    def exec_trail(k):
        b = ProgramBuilder("t")
        b.chain().halt()
        m = Machine(b.build())
        for j in range(1, k + 1):
            m.M[(0, 3 * j, 0)] = np.array([0.0, 3.0, 0.0])   # LOAD 3 = EXEC
        m.M[(0, 3 * (k + 1), 0)] = np.array([6.0, 0.0, 0.0])  # LOADI 6
        m.P = np.array([0.5, 3.5, 0.0])                       # cell (0, 3, 0)
        try:
            m.do_exec()
        except VersorFault as f:
            return f.kind
        return m.steps

    assert exec_trail(63) == 64 and exec_trail(64) == "ExecDepthExceeded"
    print(f"  atomic unit = one step(): 1 instruction, or up to "
          f"{1 + exec_trail(63)} under nested EXEC (depth cap 64); "
          f"limits {MAX_MACHINES} machines, {MAX_CHANNELS} channels")
    assert (MAX_MACHINES, MAX_CHANNELS) == (16, 64)

    # --- §13.2 floorplan: two disjoint slabs, both strided by 2
    flag0 = CHAN_BASE + np.array([0.5, 0.5, 0.5])
    chan_x = (CHAN_BASE[0], CHAN_BASE[0] + CHAN_STRIDE * (MAX_CHANNELS - 1))
    spill_y = (SPILL_BASE[1] - SPILL_MACHINE_DY * (MAX_MACHINES - 1),
               SPILL_BASE[1])
    home_dist = float(np.linalg.norm(flag0))
    assert (chan_x, spill_y) == ((-300.0, -174.0), (-450.0, -300.0))
    assert (CHAN_STRIDE, SPILL_STRIDE, MACHINE_DY) == (2.0, 2.0, 10.0)
    print(f"  channel band x in [{chan_x[0]:.0f}, {chan_x[1]:.0f}], "
          f"y = {CHAN_BASE[1]:.0f}, z in {{0, 1}}; "
          f"spill band y in [{spill_y[0]:.0f}, {spill_y[1]:.0f}], "
          f"x >= {SPILL_BASE[0]:.0f}")
    print(f"  machine 0 home -> channel 0 flag: {home_dist:.2f} units")

    def run(src, budget=1_000_000):
        w = World(compile_vhl(src).build(), traces=True, step_budget=budget)
        return w, w.run()

    # --- icosa32 operand round-trip (docs/reference.md): concurrent mode
    # always selects icosa32, whose cone centers are not axis-aligned, so an
    # operand recovered as |v| carries rounding. out_text's %.6g hides it;
    # the raw OUT buffer does not.
    _, r99 = run("machine a {\n    print 99\n}\n")
    raw99 = r99.machines[0].out[0]
    assert repr(raw99) == "99.00000000000001" and r99.out_text(0) == "99"
    print(f"  icosa32 operand round-trip: print 99 -> OUT holds {raw99!r}, "
          f"out_text renders {r99.out_text(0)!r}")

    # --- §13.5 the one message of slack: send returns once the flag is set,
    # so a sender can halt with an undelivered value still in the slot.
    _, rs = run("chan c\nmachine s {\n    send(c, 1)\n    send(c, 2)\n}\n"
                "machine t {\n    print recv(c)\n}\n")
    assert ([m.halt_reason for m in rs.machines] == ["HALT", "HALT"]
            and [round(v) for v in rs.machines[1].out] == [1])
    print("  channel slack: 2 sends vs 1 recv -> both HALT cleanly, "
          "receiver got [1], value 2 left undelivered")

    # --- §13.2 one-shot handoff: instruction cost of send and recv
    w, r = run("chan c\nmachine s {\n    send(c, 1)\n}\n"
               "machine t {\n    let x = recv(c)\n}\n")
    ops = [[rec.opcode for rec in m.trace.records] for m in w.machines]
    lengths = [len(o) for o in ops]
    # sender: 2 prologue (LOADI/MOVR for the reserved unit) + send + HALT.
    # receiver: 2 prologue + recv (with 2 wasted orbit laps) + MOVR + HALT.
    send_cost = lengths[0] - 3
    recv_cost = lengths[1] - 4 - 2 * 8
    assert (r.rounds, lengths, send_cost, recv_cost) == (44, [26, 44], 23, 24)
    print(f"  one-shot handoff: {r.rounds} rounds "
          f"(sender {lengths[0]} steps, receiver {lengths[1]}); "
          f"unblocked send = {send_cost} instructions, recv = {recv_cost}")

    # --- §13.4 the TOCTOU window: flag test -> data write -> flag write
    mem = [k for k, o in enumerate(ops[0]) if o in ("LOAD", "STORE")]
    test, data_w, flag_w = mem[0], mem[1], mem[2]
    assert (data_w - test, flag_w - test) == (6, 13)
    print(f"  sender window: flag test +{data_w - test} rounds -> data write, "
          f"+{flag_w - test} rounds -> flag write")

    # --- §13.3 the wait orbit: period and displacement closure
    flags = [CHAN_BASE + np.array([CHAN_STRIDE * c + 0.5, 0.5, 0.5])
             for c in range(MAX_CHANNELS)]
    def orbits(world):
        periods, closure = set(), 0.0
        for m in world.machines:
            prev = {}
            for k, rec in enumerate(m.trace.records):
                if rec.opcode != "LOAD":
                    continue
                near = [c for c, f in enumerate(flags)
                        if abs(rec.P1 - f).max() < 0.3]
                if not near:
                    continue
                c = near[0]
                if c in prev:
                    pk, pp = prev[c]
                    periods.add(k - pk)
                    if k - pk == 8:
                        closure = max(closure, float(abs(rec.P1 - pp).max()))
                prev[c] = (k, rec.P1.copy())
        return periods, closure

    PING = ("chan req\nchan rsp\n"
            "machine alice {\n    send(req, 21)\n    print recv(rsp)\n}\n"
            "machine bob {\n    let x = recv(req)\n    send(rsp, x + x)\n}\n")
    wp, rp = run(PING)
    periods, closure = orbits(wp)
    assert periods == {8} and closure < 1e-15
    assert rp.rounds == 91 and round(rp.machines[0].out[0]) == 42
    print(f"  wait orbit: {periods.pop()} instructions per lap, "
          f"net displacement {closure:.1e} (cell margin 0.5)")
    print(f"  ping-pong (send 21, double, send back): {rp.rounds} rounds, "
          f"out {rp.machines[0].out[0]:.0f}")

    # --- §13.2 relay showpiece + travel distances
    with open(os.path.join(os.path.dirname(__file__), os.pardir,
                           "examples", "relay.vhl")) as f:
        relay = f.read()
    _, rr = run(relay)
    assert rr.rounds == 476 and [round(v) for v in rr.machines[1].out] == [3, 2, 1]
    print(f"  examples/relay.vhl: {rr.rounds} rounds, "
          f"bob prints {[round(v) for v in rr.machines[1].out]}")
    # distance walked, back on the one-shot handoff world `w` above
    walked = [sum(float(np.linalg.norm(rec.P1 - rec.P0))
                  for rec in m.trace.records) for m in w.machines]
    assert [round(d) for d in walked] == [1089, 1100]
    print(f"  a whole-program single send walks {walked[0]:.0f} units, "
          f"a single recv {walked[1]:.0f} -- distance is free in time: "
          f"magnitude is the operand")

    # --- §13.2 / open problem 7: routing residue grows with route length
    dirs = mover_dirs("icosa32")
    rng = np.random.default_rng(1)
    res = {}
    for scale in (1, 1000):
        worst = 0.0
        for _ in range(300):
            t = rng.normal(size=3)
            t = t / np.linalg.norm(t) * scale
            net = sum((dirs[m] * n for m, n in route(t, "icosa32")),
                      np.zeros(3))
            worst = max(worst, float(np.linalg.norm(net - t)))
        res[scale] = worst
    assert res[1] < 1e-15 < res[1000] < 1e-9
    print(f"  routing residue: {res[1]:.1e} at unit distance, "
          f"{res[1000]:.1e} at 1000 units (margin 0.5)")


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2_000_000
    print(f"[{n:,} sphere samples]")
    cubic26_partition(n)
    nn_partition(Icosa32(), n // 4)
    nn_partition(Sphere26(), n // 4)
    nn_partition(Sphere32(), n // 4)
    icosa_angles()
    interpolation_bands()
    levy_clone_counts()
    mover_span()
    concurrency_costs()


if __name__ == "__main__":
    main()
