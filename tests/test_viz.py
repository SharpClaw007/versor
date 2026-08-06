import os

from versor import Machine, Trace
from versor.examples import straightline
from versor.viz import animate, render


def _traced():
    trace = Trace()
    m = Machine(straightline().build(), trace=trace)
    m.run()
    return trace, m


def test_render_writes_png(tmp_path):
    trace, _ = _traced()
    out = str(tmp_path / "t.png")
    assert render(trace, out, figsize=(4, 3.5)) == out
    assert os.path.getsize(out) > 0


def test_animate_writes_gif(tmp_path):
    trace, m = _traced()
    out = str(tmp_path / "t.gif")
    assert animate(trace, out, out=m.OUT, fps=4, dpi=40,
                   figsize=(4, 3.5), hold=2, spin=1.0) == out
    assert os.path.getsize(out) > 0


def test_render_multi_trace(tmp_path):
    from versor.world import World
    from versor.vhl import compile_vhl
    prog = compile_vhl(
        "chan c\nmachine s { send(c, 3) }\nmachine t { print recv(c) }\n"
    ).build()
    w = World(prog, traces=True)
    w.run()
    out = tmp_path / "multi.png"
    render([m.trace for m in w.machines], str(out), names=w.names)
    assert out.exists() and out.stat().st_size > 0


def test_animate_multi_trace(tmp_path):
    from versor.world import World
    from versor.vhl import compile_vhl
    prog = compile_vhl(
        "chan c\nmachine s { send(c, 3) }\nmachine t { print recv(c) }\n"
    ).build()
    w = World(prog, traces=True)
    w.run()
    out = tmp_path / "multi.gif"
    animate([m.trace for m in w.machines], str(out), names=w.names,
            fps=4, dpi=40, figsize=(4, 3.5), hold=2)
    assert out.exists() and out.stat().st_size > 0
