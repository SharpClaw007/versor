"""VHL v4: machine blocks + channels (parsing and plain concurrent compile)."""
import pytest

from versor.vhl import CompileError, compile_vhl
from versor.world import run_world


def compile_run(src, **kw):
    return run_world(compile_vhl(src).build(), **kw)


def test_two_machines_print_independently():
    r = compile_run("""
        machine alice { print 1 }
        machine bob   { print 2 }
    """)
    assert r.names == ["alice", "bob"]
    assert r.machines[0].out[0] == pytest.approx(1.0)
    assert r.machines[1].out[0] == pytest.approx(2.0)

def test_machines_share_fns():
    r = compile_run("""
        fn double(x) { return x + x }
        machine a { print double(3) }
        machine b { print double(4) }
    """)
    assert r.machines[0].out[0] == pytest.approx(6.0)
    assert r.machines[1].out[0] == pytest.approx(8.0)

def test_sequential_mode_regression():
    from versor.machine import run_program
    out = run_program(compile_vhl("let x = 3\nprint x + 1\n").build()).out
    assert out[0] == pytest.approx(4.0)

def test_mixed_toplevel_rejected():
    with pytest.raises(CompileError):
        compile_vhl("print 1\nmachine a { print 2 }\n")

def test_chan_outside_concurrent_rejected():
    with pytest.raises(CompileError):
        compile_vhl("chan c\nprint 1\n")

def test_undeclared_channel():
    with pytest.raises(CompileError):
        compile_vhl("machine a { send(nosuch, 1) }\nmachine b { let x = recv(nosuch) }\n")

def test_two_senders_rejected():
    src = """
        chan c
        machine a { send(c, 1) }
        machine b { send(c, 2) }
        machine r { let x = recv(c) }
    """
    with pytest.raises(CompileError, match="sender"):
        compile_vhl(src)

def test_two_receivers_rejected():
    src = """
        chan c
        machine s { send(c, 1) }
        machine a { let x = recv(c) }
        machine b { let x = recv(c) }
    """
    with pytest.raises(CompileError, match="receiver"):
        compile_vhl(src)
