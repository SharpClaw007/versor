"""N machines, one shared lattice memory, lockstep round-robin.

Round r: every non-halted machine steps once, in machine-id order.
Machine i's write in round r is visible to j > i in round r and to all
from r+1 — a total serialization, so the world is equivalent to one
sequential machine over the product state (whitepaper §13 determinism).
Faults isolate: the faulting machine halts, the world continues."""
from __future__ import annotations

from dataclasses import dataclass

from .errors import VersorFault
from .machine import DEFAULT_STEP_BUDGET, Machine, RunResult
from .quat import Quat
from .trace import Trace


@dataclass
class WorldResult:
    machines: list        # RunResult per machine, by id
    names: list
    rounds: int

    def out_text(self, i: int = 0) -> str:
        return self.machines[i].out_text()


class World:
    def __init__(self, program, *, decoder=None,
                 step_budget: int = DEFAULT_STEP_BUDGET,
                 inputs: list | None = None, traces: bool = False):
        self.M: dict = {}
        self.names = [s.name for s in program.machines]
        self.machines = [
            Machine(program, decoder=decoder, step_budget=step_budget,
                    memory=self.M, chain0=s.chain, P0=s.P0,
                    F0=Quat(*s.F0), S0=s.S0,
                    input=(inputs[i] if inputs and i < len(inputs) else None),
                    trace=Trace() if traces else None)
            for i, s in enumerate(program.machines)]
        self.rounds = 0

    def run(self) -> WorldResult:
        while any(not m.halted for m in self.machines):
            self.rounds += 1
            for m in self.machines:
                if m.halted:
                    continue
                try:
                    m.step()
                except VersorFault:
                    pass    # machine.fault() already set halt_reason
        results = [RunResult(out=m.OUT, displacement=m.P - m._P_start,
                             halt_reason=m.halt_reason, steps=m.steps)
                   for m in self.machines]
        return WorldResult(machines=results, names=self.names,
                           rounds=self.rounds)


def run_world(program, **kw) -> WorldResult:
    return World(program, **kw).run()
