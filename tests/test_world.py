"""World: N machines, lockstep round-robin, one shared lattice memory."""
import pytest

from versor.builder import ProgramBuilder
from versor.machine import Machine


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
