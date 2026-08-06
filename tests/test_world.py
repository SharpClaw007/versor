"""World: N machines, lockstep round-robin, one shared lattice memory."""
import pytest

from versor.builder import ProgramBuilder
from versor.loader import MachineSpec
from versor.machine import Machine
from versor.world import World, run_world


def _store_then_halt():
    b = ProgramBuilder("w", decoder="cubic26")
    c = b.chain("m")
    c.loadi(7).op("STORE", 0.5)   # A=7-ish vector, store at arrival cell
    c.halt()
    return b.build()


def test_memory_kwarg_is_shared_not_copied():
    prog = _store_then_halt()
    shared = {}
    m = Machine(prog, memory=shared)
    m.run()
    assert m.M is shared
    assert shared, "STORE must land in the injected dict"


def test_chain0_selects_entry_chain():
    b = ProgramBuilder("w")
    b.chain("a").loadi(1).out().halt()
    b.chain("b").loadi(2).out().halt()
    prog = b.build()
    m = Machine(prog, chain0=1)
    r = m.run()
    assert r.out[0] == pytest.approx(2.0)


def test_defaults_unchanged():
    prog = _store_then_halt()
    m = Machine(prog)
    assert m.M == {} and m.chain == 0


def test_chain0_out_of_range_raises():
    prog = _store_then_halt()
    with pytest.raises(ValueError):
        Machine(prog, chain0=1)
    with pytest.raises(ValueError):
        Machine(prog, chain0=-1)


# --- World: lockstep round-robin over shared memory ---

def _two_machine_prog(chain_builders):
    """chain_builders: list of fns taking a ChainBuilder. Returns Program
    with machines[i] entering chain i."""
    b = ProgramBuilder("w", decoder="cubic26")
    for f in chain_builders:
        f(b.chain())
    prog = b.build()
    prog.machines = [MachineSpec(name=f"m{i}", chain=i)
                     for i in range(len(chain_builders))]
    return prog


def test_round_robin_same_round_visibility():
    # Both machines start at the same origin point (default P0/F0). Round 1:
    # m0 runs LOADI (-> P=(3,0,0)), m1 runs NOP (-> P off toward (-1,-1,0)-ish).
    # Round 2: m0 runs STORE 3.5 (arrival cell (-1,0,0), still holding
    # A=(3,0,0) from the LOADI) *then*, same round, m1 runs LOAD 0.7 (arrival
    # cell also (-1,0,0) by construction) — id order means m0's write in
    # round 2 precedes m1's read in round 2. Magnitudes were picked by
    # probing Machine.cell() after each step until both arrival cells
    # coincided (see task-4 notes); this is not incidental.
    def writer(c): c.loadi(3.0).op("STORE", 3.5); c.halt()
    def reader(c): c.nop(); c.op("LOAD", 0.7); c.out(); c.halt()
    prog = _two_machine_prog([writer, reader])
    r = run_world(prog)
    assert r.machines[0].halt_reason == "HALT"
    assert r.machines[1].halt_reason == "HALT"
    assert r.machines[1].out[0] == pytest.approx(3.0)
    # Pins lockstep round-robin against a run-to-completion impostor: m0
    # only needs 3 steps (LOADI/STORE/HALT) but the world still spends a
    # 4th round stepping m1 (NOP/LOAD/OUT/HALT) one-at-a-time.
    assert r.rounds == 4


def test_deterministic():
    prog = _two_machine_prog([lambda c: c.loadi(1).out().halt(),
                              lambda c: c.loadi(2).out().halt()])
    r1, r2 = run_world(prog), run_world(prog)
    assert [m.out for m in r1.machines] == [m.out for m in r2.machines]
    assert r1.rounds == r2.rounds
    # Pins the actual round count (3: LOADI, OUT, HALT in lockstep) so a
    # run-to-completion world (which would still pass the equality checks
    # above) can't masquerade as round-robin.
    assert r1.rounds == 3


def test_fault_isolation():
    def faulter(c): c.ret()                     # StackUnderflow immediately
    def worker(c): c.loadi(5).out(); c.halt()
    r = run_world(_two_machine_prog([faulter, worker]))
    assert r.machines[0].halt_reason.startswith("fault: StackUnderflow")
    assert r.machines[1].out[0] == pytest.approx(5.0)
    assert r.machines[1].halt_reason == "HALT"  # actual HALT reason (isa.py)


def test_deadlock_exhausts_budgets():
    def spinner(c):
        c.label("top").nop().op("NOP", 1.0, to="top")
    r = run_world(_two_machine_prog([spinner, spinner]), step_budget=200)
    assert all(m.halt_reason == "fault: StepBudgetExhausted"
               for m in r.machines)
    # Round 200 leaves both machines at steps == step_budget (not yet
    # faulted); round 201 is where Machine.step()'s budget check fires for
    # both, in lockstep. A run-to-completion world would exhaust one
    # machine's budget entirely before ever touching the other and land on
    # a different round count.
    assert r.rounds == 201


def test_single_machine_world_matches_plain_run():
    from versor.machine import run_program
    b = ProgramBuilder("w")
    b.chain().loadi(4).out().halt()
    prog = b.build()
    assert run_world(prog).machines[0].out == run_program(prog).out


def test_non_versor_fault_escapes(monkeypatch):
    """World.run() must only swallow VersorFault — any other exception from
    Machine.step() (a bug, not a machine-level fault) should propagate and
    blow up the world, not be silently absorbed like a per-machine fault."""
    def boom(self):
        raise RuntimeError("not a VersorFault")

    monkeypatch.setattr(Machine, "step", boom)
    prog = _two_machine_prog([lambda c: c.loadi(1).out().halt(),
                              lambda c: c.loadi(2).out().halt()])
    with pytest.raises(RuntimeError):
        run_world(prog)


# --- CLI: multi-machine `versor run` ---

def test_cli_multi_machine_output(tmp_path, capsys):
    from versor import cli, loader
    b = ProgramBuilder("w")
    b.chain().loadi(1).out().halt()
    b.chain().loadi(2).out().halt()
    prog = b.build()
    prog.machines = [MachineSpec(name="alice", chain=0),
                     MachineSpec(name="bob", chain=1)]
    p = tmp_path / "multi.vsr"
    loader.save(prog, str(p))
    assert cli.main(["run", str(p)]) == 0
    out = capsys.readouterr().out
    assert "[alice] 1" in out and "[bob] 2" in out


def test_cli_multi_machine_reports_per_machine_halt_reason(tmp_path, capsys):
    from versor import cli, loader
    b = ProgramBuilder("w")
    b.chain().ret()                       # StackUnderflow immediately
    b.chain().loadi(5).out().halt()
    prog = b.build()
    prog.machines = [MachineSpec(name="faulter", chain=0),
                     MachineSpec(name="worker", chain=1)]
    p = tmp_path / "multi_fault.vsr"
    loader.save(prog, str(p))
    cli.main(["run", str(p)])
    err = capsys.readouterr().err
    assert "[faulter] halted: fault: StackUnderflow" in err
    assert "[worker] halted: HALT" in err


def test_cli_multi_machine_input_is_per_machine(tmp_path, capsys):
    from versor import cli, loader
    b = ProgramBuilder("w", decoder="icosa32")
    b.chain().inp().out().halt()
    b.chain().inp().out().halt()
    prog = b.build()
    prog.machines = [MachineSpec(name="a", chain=0),
                     MachineSpec(name="b", chain=1)]
    p = tmp_path / "multi_input.vsr"
    loader.save(prog, str(p))
    assert cli.main(["run", str(p), "--input", "11", "--input", "22"]) == 0
    out = capsys.readouterr().out
    assert "[a] 11" in out and "[b] 22" in out


def test_cli_multi_machine_trace_renders_multi_color_png(tmp_path, capsys):
    from versor import cli, loader
    b = ProgramBuilder("w")
    b.chain().loadi(1).out().halt()
    b.chain().loadi(2).out().halt()
    prog = b.build()
    prog.machines = [MachineSpec(name="alice", chain=0),
                     MachineSpec(name="bob", chain=1)]
    p = tmp_path / "multi_trace.vsr"
    loader.save(prog, str(p))
    out = tmp_path / "out.png"
    assert cli.main(["run", str(p), "--trace", str(out)]) == 0
    err = capsys.readouterr().err
    assert "trace image" in err
    assert out.exists() and out.stat().st_size > 0


def test_cli_multi_machine_all_faulted_trace_skips_cleanly(tmp_path, capsys):
    """Every machine faults on its very first step (RET with an empty call
    stack -> StackUnderflow, raised inside step() before Machine.step()
    ever reaches its trace.record() call — see machine.py:244-258), so
    every trace is empty. Both --trace and --animate must skip rendering
    instead of crashing (viz.animate raises ValueError on an empty trace;
    viz.render would silently make a near-blank PNG) — same "nothing to
    show" behavior the single-machine path gets for free from its
    `if trace is not None and len(trace):` guard (cli.py, cmd_run)."""
    from versor import cli, loader
    b = ProgramBuilder("w")
    b.chain().ret()                       # StackUnderflow immediately
    b.chain().ret()                       # StackUnderflow immediately
    prog = b.build()
    prog.machines = [MachineSpec(name="a", chain=0),
                     MachineSpec(name="b", chain=1)]
    p = tmp_path / "multi_all_faulted.vsr"
    loader.save(prog, str(p))
    png = tmp_path / "out.png"
    gif = tmp_path / "out.gif"
    code = cli.main(["run", str(p), "--trace", str(png), "--animate", str(gif)])
    err = capsys.readouterr().err
    assert code == 1                      # fault: StackUnderflow on both
    assert "[a] halted: fault: StackUnderflow" in err
    assert "[b] halted: fault: StackUnderflow" in err
    assert not png.exists()
    assert not gif.exists()


def test_cli_single_machine_input_unchanged(tmp_path, capsys):
    from versor import cli, loader
    b = ProgramBuilder("w", decoder="icosa32")
    b.chain().inp().out().halt()
    prog = b.build()
    p = tmp_path / "single_input.vsr"
    loader.save(prog, str(p))
    assert cli.main(["run", str(p), "--input", "9,10"]) == 0
    out = capsys.readouterr().out
    assert out.strip() == "9"
