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


# --- review round: fix 1 (SPSC counts machines, not statements), fix 2
# (send reaching codegen must not be silently dropped), fix 3 (fn bodies
# can't own a channel) ---

def test_two_sends_from_one_machine_is_legal_spsc():
    """Two sends from the SAME machine are one sender, not two — must not
    trip the 'multiple senders' check. With Task 8's codegen the program
    compiles and runs: the receiver takes both values in order."""
    src = """
        chan c
        machine a {
            send(c, 1)
            send(c, 2)
        }
        machine b {
            print recv(c)
            print recv(c)
        }
    """
    r = compile_run(src)
    assert r.machines[1].out == pytest.approx([1.0, 2.0])

def test_send_nested_in_control_flow_passes_spsc_walk():
    """A send buried inside if-inside-while must still be found by the SPSC
    walk (statement lists stay flat, so no recursion issue) and must compile
    to working codegen inside both a branch arm and a loop body."""
    src = """
        chan c
        machine a {
            let n = 3
            while n {
                if n {
                    send(c, n)
                }
                let n = n - 1
            }
        }
        machine b {
            let k = 3
            while k {
                print recv(c)
                let k = k - 1
            }
        }
    """
    r = compile_run(src)
    assert r.machines[1].out == pytest.approx([3.0, 2.0, 1.0])

def test_fn_body_channel_use_rejected():
    src = """
        fn f() { send(c, 1) }
        chan c
        machine a { print 1 }
    """
    with pytest.raises(CompileError, match="function"):
        compile_vhl(src)

def test_duplicate_channel_rejected():
    with pytest.raises(CompileError):
        compile_vhl("chan c\nchan c\nmachine a { print 1 }\n")

def test_too_many_machines_rejected():
    src = "".join(f"machine m{i} {{ print {i} }}\n" for i in range(17))
    with pytest.raises(CompileError):
        compile_vhl(src)

def test_too_many_channels_rejected():
    src = ("".join(f"chan c{i}\n" for i in range(65))
           + "machine a { print 1 }\n")
    with pytest.raises(CompileError):
        compile_vhl(src)

def test_machine_control_flow_runs_through_world():
    """Multi-line machine body with while/if — no channels — must compile
    and actually execute correctly through run_world."""
    src = """
        machine a {
            let n = 3
            while n {
                if n - 1 {
                    print n
                }
                let n = n - 1
            }
        }
    """
    r = compile_run(src)
    assert r.machines[0].out == pytest.approx([3.0, 2.0])


# --- Task 8: channel codegen (flag + data lattice cells, orbit-wait loops) ---

def test_pingpong():
    r = compile_run("""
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
    """)
    assert r.machines[0].out[0] == pytest.approx(42.0)

def test_send_zero_is_delivered():
    r = compile_run("""
        chan c
        machine s { send(c, 0) }
        machine t { print recv(c) + 5 }
    """)
    assert r.machines[1].out[0] == pytest.approx(5.0)

def test_producer_consumer_loop():
    r = compile_run("""
        chan c
        machine prod {
            let i = 4
            while i {
                send(c, i)
                let i = i - 1
            }
        }
        machine cons {
            let i = 4
            while i {
                print recv(c)
                let i = i - 1
            }
        }
    """)
    assert [pytest.approx(v) for v in (4.0, 3.0, 2.0, 1.0)] == r.machines[1].out

def test_deadlock_two_receivers_of_nothing():
    """Each machine blocks on a channel the other only writes *after* its own
    recv returns: nobody ever sets a flag, both orbit their wait loop until
    the step budget runs out. (Multi-line bodies: a `{ ... }` written on one
    line holds at most one statement.)"""
    r = compile_run("""
        chan a
        chan b
        machine x {
            let v = recv(a)
            send(b, v)
        }
        machine y {
            let v = recv(b)
            send(a, v)
        }
    """, step_budget=3000)
    assert all(m.halt_reason == "fault: StepBudgetExhausted" for m in r.machines)


# --- Task 10: the relay showpiece — two machines trading a counter through
# two channels, home bands and channel band interleaved in the trace ---

def test_relay_example():
    with open("examples/relay.vhl") as f:
        src = f.read()
    r = compile_run(src, step_budget=200_000)
    assert [round(v) for v in r.machines[1].out] == [3, 2, 1]
    assert r.names == ["alice", "bob"]
    assert all(m.halt_reason == "HALT" for m in r.machines)  # both halt cleanly
