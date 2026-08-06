"""VHL — a tiny high-level language that compiles to Versor chains.

The interesting compiler problems in Versor are geometric: storage is four
registers plus position-addressed memory, and every instruction moves the
machine. VHL keeps values in registers (spilling to spatial memory is the
path-planning problem, versor/route.py territory); the allocator is a
3-slot pool with R0 reserved as the unit vector.

v3 language:

    fn square(x) {              # functions compile to chains; recursion
        return x * x            # works (the call stack is the machine's)
    }
    let n = input()
    while n {                   # while / if test: expr > 0
        if n - 3 {
            print square(n)
        } else {
            print 0 - n
        }
        let n = n - 1
    }
    repeat 2 { print 100 }      # repeat: counted loop sugar

v4 adds concurrent `machine` blocks sharing one lattice, wired together by
blocking single-producer/single-consumer channels:

    chan c
    machine prod { send(c, 41) }
    machine cons { print recv(c) + 1 }

A channel is two lattice cells at a fixed absolute address (CHAN_BASE): a
flag (zero = empty, the +x unit = full) and a data word. `send` waits for
the flag to clear, writes data, then sets the flag; `recv` waits for the
flag to set, reads data, then clears the flag. Waiting is an *orbit* — a
while-shaped loop that keeps re-LOADing the flag — so a blocked machine is
still stepping and the world stays lockstep-deterministic. Ordering is the
whole synchronisation story: the world runs one instruction per machine per
round, so "data before flag" on the sender and "data before clear" on the
receiver need no atomic primitive to be safe.

Calling convention (data stack, so any of fn/input()/var*var selects the
icosa32 dialect): the caller PUSHAs its live registers, then the arguments
left-to-right, and CALLs; the callee POPAs parameters right-to-left into
its own registers and PUSHAs its result (falling off the end returns 0);
the caller POPAs the result and restores its registers. Parking the result
during restoration needs one free register — with three general registers,
a call with live locals can exhaust them (a CompileError, not a spill).
"""
from __future__ import annotations

import re

import numpy as np

from .builder import ChainBuilder, ProgramBuilder, arm
from .errors import LoadError
from .loader import MachineSpec
from .route import route

NUM_RE = r"\d+(?:\.\d+)?"
TOKEN_RE = re.compile(rf"\s*({NUM_RE}|[A-Za-z_]\w*|[(),+\-*={{}}])")
KEYWORDS = {"let", "print", "repeat", "while", "if", "else", "fn", "return",
            "input", "chan", "machine", "send", "recv"}

MAX_MACHINES = 16
MAX_CHANNELS = 64


class CompileError(LoadError):
    pass


def _err(ln: int, msg: str) -> CompileError:
    return CompileError(f"line {ln}: {msg}")


def _tokenize(text: str, ln: int) -> list[str]:
    out, pos = [], 0
    while pos < len(text):
        m = TOKEN_RE.match(text, pos)
        if not m:
            raise _err(ln, f"cannot tokenize {text[pos:].strip()!r}")
        out.append(m.group(1))
        pos = m.end()
    return out


class _ExprParser:
    """expr := term (('+'|'-') term)* ; term := factor ('*' factor)* ;
    factor := NUM | NAME | NAME(args) | input() | '(' expr ')' | '-' factor
    Constant folding on numeric subtrees."""

    def __init__(self, tokens: list[str], ln: int):
        self.t = tokens
        self.i = 0
        self.ln = ln

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def take(self):
        tok = self.peek()
        self.i += 1
        return tok

    def parse(self):
        node = self.expr()
        if self.peek() is not None:
            raise _err(self.ln, f"unexpected {self.peek()!r} after expression")
        return node

    def expr(self):
        node = self.term()
        while self.peek() in ("+", "-"):
            op = self.take()
            rhs = self.term()
            if node[0] == "num" and rhs[0] == "num":
                node = ("num", node[1] + rhs[1] if op == "+"
                        else node[1] - rhs[1])
            else:
                node = ("add" if op == "+" else "sub", node, rhs)
        return node

    def term(self):
        node = self.factor()
        while self.peek() == "*":
            self.take()
            rhs = self.factor()
            if node[0] == "num" and rhs[0] == "num":
                node = ("num", node[1] * rhs[1])
            elif rhs[0] == "num":
                node = ("mul", node, rhs[1])
            elif node[0] == "num":
                node = ("mul", rhs, node[1])
            else:
                node = ("mulvar", node, rhs)  # MULR (Versor-32)
        return node

    def factor(self):
        tok = self.take()
        if tok is None:
            raise _err(self.ln, "unexpected end of expression")
        if tok == "(":
            node = self.expr()
            if self.take() != ")":
                raise _err(self.ln, "missing ')'")
            return node
        if tok == "-":
            node = self.factor()
            if node[0] == "num":
                return ("num", -node[1])
            return ("neg", node)
        if re.fullmatch(NUM_RE, tok):
            return ("num", float(tok))
        if tok == "input" and self.peek() == "(":
            self.take()
            if self.take() != ")":
                raise _err(self.ln, "input takes no arguments: input()")
            return ("inp",)
        if tok == "recv" and self.peek() == "(":
            self.take()
            name_tok = self.take()
            if (name_tok is None or not re.fullmatch(r"[A-Za-z_]\w*", name_tok)
                    or name_tok in KEYWORDS):
                raise _err(self.ln, "expected: recv(CHAN)")
            if self.take() != ")":
                raise _err(self.ln, "expected: recv(CHAN)")
            return ("recv", name_tok)
        if re.fullmatch(r"[A-Za-z_]\w*", tok) and tok not in KEYWORDS:
            if self.peek() == "(":
                self.take()
                args = []
                if self.peek() != ")":
                    while True:
                        args.append(self.expr())
                        nxt = self.take()
                        if nxt == ")":
                            break
                        if nxt != ",":
                            raise _err(self.ln, "expected ',' or ')' in call")
                else:
                    self.take()
                return ("call", tok, args)
            return ("var", tok)
        raise _err(self.ln, f"unexpected token {tok!r} in expression")


# ---------- parsing to statement lists ----------

def _finish_block_header(tokens_after_open: list[str], ln: int,
                          body: list[tuple], in_fn: bool) -> bool:
    """Handle whatever follows a fn/machine header's opening '{'. Either
    nothing (standard multi-line block: caller keeps capturing subsequent
    lines into `body`) or an inline single statement plus the matching '}'
    (the whole block written on one line, e.g. `fn f(x) { return x }`).
    Returns True iff the caller should keep capturing (multi-line form)."""
    if not tokens_after_open:
        return True
    if tokens_after_open[-1] != "}":
        raise _err(ln, "expected a matching '}' to close the block")
    inline = tokens_after_open[:-1]
    if inline:
        kind = _classify(inline, ln, in_fn=in_fn)
        if kind[0] in ("repeat", "while", "if"):
            raise _err(ln, "an inline block body cannot open a nested "
                           "block — use the multi-line form")
        body.append(kind)
    return False


def _parse_units(src: str):
    """Split source into main statements + {fn name: (params, stmts, ln)} +
    declared channel names + machine blocks.
    Statements: (kind, ...); block structure stays flat with begin/close.
    Sequential files (no `machine` blocks) get chans == [] and
    machines == [], with `main` populated exactly as in v1-v3."""
    main: list[tuple] = []
    fns: dict[str, tuple] = {}
    chans: list[str] = []
    machines: list[tuple] = []       # (name, stmts, decl_ln)
    seen_machines: set[str] = set()
    target = main            # where statements currently go
    fn_depth = 0              # brace depth inside a fn body
    machine_depth = 0         # brace depth inside a machine body
    block_depth = 0           # brace depth in the current target

    for ln, raw in enumerate(src.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        tokens = _tokenize(line, ln)

        if tokens[0] == "chan":
            if target is not main or block_depth:
                raise _err(ln, "chan must be declared at top level")
            if (len(tokens) != 2 or not re.fullmatch(r"[A-Za-z_]\w*", tokens[1])
                    or tokens[1] in KEYWORDS):
                raise _err(ln, "expected: chan NAME")
            name = tokens[1]
            if name in chans:
                raise _err(ln, f"duplicate channel {name!r}")
            chans.append(name)
            continue

        if tokens[0] == "machine":
            if target is not main:
                raise _err(ln, "nested machine is not allowed")
            if block_depth:
                raise _err(ln, "machine must be declared at top level")
            if len(tokens) < 3 or tokens[2] != "{":
                raise _err(ln, "expected: machine NAME {")
            name = tokens[1]
            if name in KEYWORDS or not re.fullmatch(r"[A-Za-z_]\w*", name):
                raise _err(ln, f"bad machine name {name!r}")
            if name in seen_machines:
                raise _err(ln, f"duplicate machine {name!r}")
            seen_machines.add(name)
            body: list[tuple] = []
            machines.append((name, body, ln))
            if _finish_block_header(tokens[3:], ln, body, in_fn=False):
                target = body
                machine_depth = 1
            continue

        if tokens[0] == "fn":
            if target is not main:
                raise _err(ln, "nested fn is not allowed")
            if block_depth:
                raise _err(ln, "fn must be declared at top level")
            if len(tokens) < 5 or tokens[2] != "(":
                raise _err(ln, "expected: fn NAME(a, b, ...) {")
            try:
                close_paren = tokens.index(")", 3)
            except ValueError:
                raise _err(ln, "expected: fn NAME(a, b, ...) {")
            if (close_paren + 1 >= len(tokens)
                    or tokens[close_paren + 1] != "{"):
                raise _err(ln, "expected: fn NAME(a, b, ...) {")
            name = tokens[1]
            if name in KEYWORDS or not re.fullmatch(r"[A-Za-z_]\w*", name):
                raise _err(ln, f"bad function name {name!r}")
            if name in fns:
                raise _err(ln, f"duplicate function {name!r}")
            params = [t for t in tokens[3:close_paren] if t != ","]
            if any(not re.fullmatch(r"[A-Za-z_]\w*", p) or p in KEYWORDS
                   for p in params):
                raise _err(ln, "parameters must be plain names")
            if len(params) != len(set(params)):
                raise _err(ln, "duplicate parameter names")
            body: list[tuple] = []
            fns[name] = (params, body, ln)
            if _finish_block_header(tokens[close_paren + 2:], ln, body,
                                     in_fn=True):
                target = body
                fn_depth = 1
            continue

        if tokens == ["}"] and target is not main and block_depth == 0:
            if fn_depth == 1:
                target = main
                fn_depth = 0
                continue
            if machine_depth == 1:
                target = main
                machine_depth = 0
                continue

        kind = _classify(tokens, ln, in_fn=fn_depth == 1)
        target.append(kind)
        if kind[0] in ("repeat", "while", "if"):
            block_depth += 1
        elif kind[0] == "close":
            if block_depth == 0 and target is not main:
                # shouldn't happen (handled above), defensive
                raise _err(ln, "unmatched '}'")
            block_depth = max(0, block_depth - 1)
        # 'else' closes one block and opens another: depth unchanged

    if target is not main:
        what = "machine" if machine_depth else "fn"
        raise CompileError(f"unclosed {what} body at end of file")
    if machines and main:
        raise CompileError(
            "top-level statements cannot mix with machine blocks")
    return main, fns, chans, machines


def _classify(tokens: list[str], ln: int, in_fn: bool) -> tuple:
    if tokens == ["}"]:
        return ("close", ln)
    if tokens[0] == "}" and tokens[1:] == ["else", "{"]:
        return ("else", ln)
    head = tokens[0]
    if head == "let":
        if len(tokens) < 4 or tokens[2] != "=" or not re.fullmatch(
                r"[A-Za-z_]\w*", tokens[1]) or tokens[1] in KEYWORDS:
            raise _err(ln, "expected: let NAME = expr")
        return ("let", tokens[1], _ExprParser(tokens[3:], ln).parse(), ln)
    if head == "print":
        return ("print", _ExprParser(tokens[1:], ln).parse(), ln)
    if head == "return":
        if not in_fn:
            raise _err(ln, "return outside a function")
        node = (_ExprParser(tokens[1:], ln).parse() if len(tokens) > 1
                else ("num", 0.0))
        return ("return", node, ln)
    if head in ("repeat", "while", "if"):
        if tokens[-1] != "{":
            raise _err(ln, f"expected: {head} expr {{")
        return (head, _ExprParser(tokens[1:-1], ln).parse(), ln)
    if head == "send":
        if (len(tokens) < 6 or tokens[1] != "(" or tokens[-1] != ")"
                or not re.fullmatch(r"[A-Za-z_]\w*", tokens[2])
                or tokens[2] in KEYWORDS or tokens[3] != ","):
            raise _err(ln, "expected: send(CHAN, expr)")
        chan_name = tokens[2]
        node = _ExprParser(tokens[4:-1], ln).parse()
        return ("send", chan_name, node, ln)
    raise _err(ln, f"unknown statement {head!r} "
                   "(statements: let, print, repeat, while, if, fn, return, "
                   "send)")


def _uses_extended(node) -> bool:
    if node[0] in ("inp", "mulvar", "call"):
        return True
    return any(isinstance(c, tuple) and _uses_extended(c) for c in node[1:])


def _stmts_use_extended(stmts) -> bool:
    for s in stmts:
        for part in s[1:-1]:
            if isinstance(part, tuple) and _uses_extended(part):
                return True
    return False


def _walk_expr(node):
    """Yield `node` and every descendant expr node (call args included —
    those live in a list, not the tuple positions the other node kinds use)."""
    yield node
    if node[0] == "call":
        for arg in node[2]:
            yield from _walk_expr(arg)
    else:
        for part in node[1:]:
            if isinstance(part, tuple):
                yield from _walk_expr(part)


def _channel_roles(stmts):
    """Yield (role, chan_name, ln) for every send/recv reachable from a flat
    statement list — a machine body, in concurrent mode. `send` is itself a
    sender use; its value expression (and any let/print/return/condition
    expression) is walked for nested `recv` receiver uses."""
    for s in stmts:
        kind, ln = s[0], s[-1]
        expr = None
        if kind == "let":
            expr = s[2]
        elif kind in ("print", "return", "repeat", "while", "if"):
            expr = s[1]
        elif kind == "send":
            yield ("sender", s[1], ln)
            expr = s[2]
        if expr is not None:
            for n in _walk_expr(expr):
                if n[0] == "recv":
                    yield ("receiver", n[1], ln)


def _stmts_use_channel(stmts) -> bool:
    return next(_channel_roles(stmts), None) is not None


# ---------- code generation ----------

SPILL_BASE = np.array([300.0, -300.0, 0.0])  # first slot's cell corner
SPILL_STRIDE = 2.0                           # cells between slots (x axis)

# Channel arena. Machines share one lattice, so a channel's cells must be at
# the same absolute address for every machine — unlike spill slots, which are
# per-machine private and therefore offset by machine id. Channel c owns two
# cells one apart in z: the flag (empty / full) and the data word. The x
# stride of 2 leaves an empty column between channels so a routing overshoot
# of up to half a cell can never touch a neighbour's flag.
CHAN_BASE = np.array([-300.0, 300.0, 0.0])   # channel 0's flag-cell corner
CHAN_STRIDE = 2.0                            # cells between channels (x axis)
MACHINE_DY = 10.0            # y offset between machine origins
SPILL_MACHINE_DY = 10.0      # y offset between machines' private spill arenas


class _TrackedChain(ChainBuilder):
    """ChainBuilder that reports every emission to the compiler so it can
    maintain the machine's statically-known position (the basis of routed
    spilling)."""

    tracker = None

    def _emit(self, local_vec, to=None):
        raw = self._Fa.rotate(np.asarray(local_vec, dtype=float))
        super()._emit(local_vec, to)
        if self.tracker is not None:
            self.tracker.on_move(raw, to)
        return self

    def seg_raw(self, raw_vec, to=None):
        super().seg_raw(raw_vec, to)
        if self.tracker is not None:
            self.tracker.on_move(np.asarray(raw_vec, dtype=float), to)
        return self

    def branch(self, *arms):
        super().branch(*arms)
        return self

    def label(self, name):
        super().label(name)
        if self.tracker is not None:
            self.tracker.on_label(name)
        return self

    def at(self, name):
        super().at(name)
        if self.tracker is not None:
            self.tracker.on_at(name)
        return self


class _ChainCompiler:
    def __init__(self, chain, fn_ids: dict[str, tuple[int, int]],
                 decoder: str = "cubic26", track: bool = False,
                 origin: np.ndarray | None = None,
                 spill_base: np.ndarray | None = None,
                 chans: dict[str, int] | None = None):
        self.c = chain
        self.fn_ids = fn_ids  # name -> (chain id, arity)
        self.chans = chans if chans is not None else {}  # name -> channel idx
        self.decoder = decoder
        self.vars: dict[str, tuple[str, int]] = {}  # name -> (kind, reg|slot)
        self.free = [3, 2, 1]
        self.owners: dict[int, str] = {}
        self.label_n = 0
        self.track = track
        origin = np.zeros(3) if origin is None else np.asarray(origin, dtype=float)
        self.pos = origin.copy() if track else None
        self.labels_pos: dict[str, np.ndarray | None] = {}
        self.n_slots = 0
        self.spill_base = (SPILL_BASE if spill_base is None
                            else np.asarray(spill_base, dtype=float))
        if track and isinstance(chain, _TrackedChain):
            chain.tracker = self

    # --- position bookkeeping (tracker callbacks) ---

    def on_move(self, raw: np.ndarray, to):
        if self.pos is not None:
            self.pos = self.pos + raw
        if isinstance(to, str):
            self.pos = self.labels_pos.get(to)

    def on_label(self, name: str):
        self.labels_pos[name] = None if self.pos is None else self.pos.copy()

    def on_at(self, name: str):
        if name in self.labels_pos:
            p = self.labels_pos[name]
            self.pos = None if p is None else p.copy()
        # unknown label (dead-code vertex): keep current pos; never executed

    def dir_vec(self, mnemonic: str, n: float) -> np.ndarray:
        return self.c._dirs[mnemonic] * n

    def route_to(self, target: np.ndarray, ln: int):
        """Emit harmless movers taking the machine from self.pos to target.
        Requires A dead and R0 = unit."""
        if self.pos is None:
            raise _err(ln, "spill needs a statically-known position — a "
                           "function call made it unknown here")
        for mnemonic, n in route(target - self.pos, self.decoder):
            self.c.op(mnemonic, n)

    # --- spill slots ---

    def slot_center(self, k: int) -> np.ndarray:
        return self.spill_base + np.array([SPILL_STRIDE * k + 0.5, 0.5, 0.5])

    def store_a_to_slot(self, k: int, ln: int):
        """A (live) -> M[slot k]. Parks A on the data stack while routing."""
        center = self.slot_center(k)
        popa_vec = self.dir_vec("POPA", 1.0)
        store_vec = self.dir_vec("STORE", 0.5)
        self.c.pusha()
        self.route_to(center - store_vec - popa_vec, ln)
        self.c.popa()
        self.c.store(0.5)

    def load_slot_to_a(self, k: int, ln: int):
        """M[slot k] -> A. A is dead before a load by construction."""
        center = self.slot_center(k)
        load_vec = self.dir_vec("LOAD", 0.5)
        self.route_to(center - load_vec, ln)
        self.c.load(0.5)

    def spill_all_reg_vars(self, ln: int):
        """Move every register-resident variable to memory. Called before
        loops and branches: a variable's home must be identical at every
        join point (loop tops, arm merges) — a mid-body victimization would
        be compiled once but executed every iteration, clobbering the
        variable's live slot with stale register contents."""
        if not self.track:
            return
        for r in sorted(list(self.owners)):
            w = self.owners.get(r, "")
            if not (w.startswith("var ") or w.startswith("param ")):
                continue
            if self.pos is None:
                raise _err(ln, "register pressure at a loop/branch needs a "
                               "statically-known position — a function call "
                               "made it unknown here")
            name = w.split(" ", 1)[1]
            k = self.n_slots
            self.n_slots += 1
            self.c.mova(r)
            self.store_a_to_slot(k, ln)
            self.vars[name] = ("mem", k)
            self.release(r)

    def spill_victim(self, ln: int) -> int:
        """Move one register-resident variable to a memory slot; free its
        register. A may be live: it rides the data stack around the trip."""
        candidates = sorted(r for r, w in self.owners.items()
                            if w.startswith("var ") or w.startswith("param "))
        if not candidates:
            return -1
        if not self.track:
            return -1
        if self.pos is None:
            raise _err(ln, "out of registers, and spilling needs a "
                           "statically-known position — a function call "
                           "made it unknown here")
        r = candidates[0]
        name = self.owners[r].split(" ", 1)[1]
        k = self.n_slots
        self.n_slots += 1
        self.c.pusha()          # save live A
        self.c.mova(r)          # A = victim value
        self.store_a_to_slot(k, ln)
        self.c.popa()           # restore A
        self.vars[name] = ("mem", k)
        self.release(r)
        return r

    # --- channels: a flag cell + a data cell, shared by all machines ---

    def chan_flag_center(self, c: int) -> np.ndarray:
        """Centre of channel c's flag cell. Empty (or never written) reads as
        A = 0; full reads as the +x unit."""
        return CHAN_BASE + np.array([CHAN_STRIDE * c + 0.5, 0.5, 0.5])

    def chan_data_center(self, c: int) -> np.ndarray:
        """Centre of channel c's data cell, one cell up in z from the flag."""
        return self.chan_flag_center(c) + np.array([0.0, 0.0, 1.0])

    def chan_index(self, ch: str, ln: int) -> int:
        if ch not in self.chans:
            raise _err(ln, f"undeclared channel {ch!r}")
        return self.chans[ch]

    def emit_wait(self, center: np.ndarray, until_empty: bool, ln: int):
        """Orbit the flag cell until it reads (empty | full).

        Requires A dead; leaves the machine at a statically-known position
        (the branch-arm NOP past the flag-load site) and A clobbered.

        Structurally identical to the `while` template — label, test, branch,
        zero-net-displacement body, back-edge — so the same static-position
        invariant holds: the loop's position is trip-count-independent, which
        is what lets code after an unbounded wait keep spilling.

        Frame safety: VHL codegen never emits a rotation, so every VHL machine
        runs the identity frame from first instruction to halt. The +x unit
        one machine STOREs into the flag is therefore read back verbatim by
        the other, and `branch_on_a`'s frame-local (±1, 0, 0) guards test it
        correctly. No frame negotiation between machines is needed — and this
        is the whole reason a bare direction can serve as the flag."""
        load_vec = self.dir_vec("LOAD", 0.5)
        top, again, done = self.fresh("cwt"), self.fresh("cwa"), self.fresh("cwd")
        self.route_to(center - load_vec, ln)
        self.c.label(top)
        self.c.load(0.5)                       # A = flag (0 or the +x unit)
        if until_empty:
            self.branch_on_a(again, done)      # flag > 0: occupied, keep waiting
        else:
            self.branch_on_a(done, again)      # flag > 0: full, proceed
        self.c.at(again)
        self.close_cycle_to(top, done, ln)
        self.c.op("NOP", 1.0, to=top)
        self.c.at(done)

    def emit_send(self, ch: str, node, ln: int):
        """Blocking send: wait for the flag to clear, write the data cell,
        then set the flag. Data strictly before flag — the world serializes
        one instruction per machine per round, so a receiver that sees the
        flag set has necessarily already seen the data write."""
        if self.pos is None:
            raise _err(ln, "send needs a statically-known position — a "
                           "function call made it unknown here")
        entry = self.pos.copy()
        c = self.chan_index(ch, ln)
        flag, data = self.chan_flag_center(c), self.chan_data_center(c)
        store_vec = self.dir_vec("STORE", 0.5)
        popa_vec = self.dir_vec("POPA", 1.0)
        loadi_vec = self.dir_vec("LOADI", 1.0)
        self.eval(node, ln)                    # A = value
        if self.pos is None:
            raise _err(ln, "send needs a statically-known position — a "
                           "function call in its value expression made it "
                           "unknown here")
        self.c.pusha()                         # park; A dead for routing
        self.emit_wait(flag, until_empty=True, ln=ln)
        self.route_to(data - store_vec - popa_vec, ln)
        self.c.popa()
        self.c.store(0.5)                      # data BEFORE flag
        self.route_to(flag - store_vec - loadi_vec, ln)
        self.c.loadi(1.0)                      # A = +x unit (nonzero flag)
        self.c.store(0.5)
        self.route_to(entry, ln)               # displacement-neutral statement

    def emit_recv(self, ch: str, ln: int):
        """Blocking receive, leaving the value in A at the entry position.

        A-deadness on entry: recv is a *factor*, and every binary-op path in
        `eval` parks its already-evaluated operand in a register (`movr`)
        before descending into the other side — see `add`/`sub`/`mulvar` and
        `combine_commutative`'s re-check discipline. So A holds nothing live
        when a factor starts, which is what lets the wait loop route freely.

        The value rides the data stack across the flag-clearing trip, because
        every mover in a route clobbers A."""
        if self.pos is None:
            raise _err(ln, "recv needs a statically-known position — a "
                           "function call made it unknown here")
        entry = self.pos.copy()
        c = self.chan_index(ch, ln)
        flag, data = self.chan_flag_center(c), self.chan_data_center(c)
        load_vec = self.dir_vec("LOAD", 0.5)
        store_vec = self.dir_vec("STORE", 0.5)
        popa_vec = self.dir_vec("POPA", 1.0)
        # R0 is the reserved unit vector, so MOVA R0 / SUB R0 zeroes A from
        # a known-finite value with two fixed-magnitude (idx + 0.5) ops. It
        # has to be spelled this way rather than with `zero_a`: zero_a picks
        # a scratch register, so its displacement is allocation-dependent and
        # cannot be pre-subtracted from a route target — and a route emitted
        # *after* zeroing would clobber the zero right back out of A.
        mova0_vec = self.dir_vec("MOVA", 0.5)
        sub0_vec = self.dir_vec("SUB", 0.5)
        self.emit_wait(flag, until_empty=False, ln=ln)
        self.route_to(data - load_vec, ln)
        self.c.load(0.5)                       # A = value (data read FIRST)
        self.c.pusha()                         # park value; A dead again
        self.route_to(flag - mova0_vec - sub0_vec - store_vec, ln)
        self.c.mova(0).sub(0)                  # A = R0 - R0 = exactly 0
        self.c.store(0.5)                      # flag cleared AFTER data read
        self.route_to(entry - popa_vec, ln)
        self.c.popa()                          # A = value, back at entry

    def alloc(self, what: str, ln: int) -> int:
        if not self.free:
            spilled = self.spill_victim(ln)
            if spilled >= 0:
                self.owners[spilled] = what
                self.free.remove(spilled)
                return spilled
            held = ", ".join(f"R{r} = {w}" for r, w in sorted(self.owners.items()))
            raise _err(ln, f"out of registers allocating {what} "
                           f"(3 available; held: {held}). Spilling applies "
                           "only to named variables in main")
        r = self.free.pop()
        self.owners[r] = what
        return r

    def release(self, r: int):
        del self.owners[r]
        self.free.append(r)

    def fresh(self, kind: str) -> str:
        self.label_n += 1
        return f"{kind}{self.label_n}"

    # --- expressions: value ends in the frame-local x slot of A ---

    def zero_a(self, ln: int):
        t = self.alloc("zero-temp", ln)
        self.c.movr(t).sub(t)
        self.release(t)

    def negate_a(self, ln: int):
        t = self.alloc("neg-temp", ln)
        self.c.movr(t).sub(t).sub(t)
        self.release(t)

    def eval(self, node, ln: int):
        kind = node[0]
        if kind == "num":
            v = node[1]
            if v > 1e-9:
                self.c.loadi(v)
            elif v < -1e-9:
                self.c.loadi(-v)
                self.negate_a(ln)
            else:
                self.zero_a(ln)
        elif kind == "var":
            name = node[1]
            if name not in self.vars:
                raise _err(ln, f"undefined variable {name!r}")
            where, idx = self.vars[name]
            if where == "reg":
                self.c.mova(idx)
            else:
                self.load_slot_to_a(idx, ln)
        elif kind == "add":
            for a, b in ((node[1], node[2]), (node[2], node[1])):
                if (b[0] == "var" and b[1] in self.vars
                        and self.vars[b[1]][0] == "reg"):
                    self.eval(a, ln)
                    self.combine_commutative("add", b, ln)
                    return
            t = self.alloc("add-temp", ln)
            self.eval(node[1], ln)
            self.c.movr(t)
            self.eval(node[2], ln)
            self.c.add(t)
            self.release(t)
        elif kind == "sub":
            if (node[2][0] == "var" and node[2][1] in self.vars
                    and self.vars[node[2][1]][0] == "reg"):
                self.eval(node[1], ln)
                w = self.vars[node[2][1]]
                if w[0] == "reg":  # still there after evaluating the left
                    self.c.sub(w[1])
                    return
                # spilled during eval(left): left is in A, right in memory
                t = self.alloc("sub-temp", ln)
                self.c.movr(t)                      # t = left
                self.load_slot_to_a(w[1], ln)       # A = right
                self.c.swap(t)                      # A = left, t = right
                self.c.sub(t)                       # A = left - right
                self.release(t)
                return
            t = self.alloc("sub-temp", ln)
            self.eval(node[2], ln)
            self.c.movr(t)
            self.eval(node[1], ln)
            self.c.sub(t)
            self.release(t)
        elif kind == "mul":
            k = node[2]
            self.eval(node[1], ln)
            if k > 1e-9:
                self.c.scale(k)
            elif k < -1e-9:
                self.c.scale(-k)
                self.negate_a(ln)
            else:
                self.zero_a(ln)
        elif kind == "neg":
            self.eval(node[1], ln)
            self.negate_a(ln)
        elif kind == "inp":
            self.c.inp()
        elif kind == "mulvar":
            a, b = node[1], node[2]
            if (b[0] == "var" and b[1] in self.vars
                    and self.vars[b[1]][0] == "reg"):
                self.eval(a, ln)
                self.combine_commutative("mulr", b, ln)
            elif (a[0] == "var" and a[1] in self.vars
                    and self.vars[a[1]][0] == "reg"):
                self.eval(b, ln)
                self.combine_commutative("mulr", a, ln)
            else:
                t = self.alloc("mul-temp", ln)
                self.eval(b, ln)
                self.c.movr(t)
                self.eval(a, ln)
                self.c.mulr(t)
                self.release(t)
        elif kind == "call":
            self.eval_call(node[1], node[2], ln)
        elif kind == "recv":
            self.emit_recv(node[1], ln)
        else:  # pragma: no cover
            raise _err(ln, f"internal: unknown node {kind}")

    def combine_commutative(self, op_name: str, var_node, ln: int):
        """A = A <op> var, tolerating the variable having been spilled while
        the left operand was evaluated (evaluation can trigger a spill, so
        location must be re-checked at emission time)."""
        w = self.vars[var_node[1]]
        if w[0] == "reg":
            getattr(self.c, op_name)(w[1])
            return
        t = self.alloc(f"{op_name}-temp", ln)
        self.c.movr(t)                  # t = left operand
        self.load_slot_to_a(w[1], ln)   # A = spilled variable
        getattr(self.c, op_name)(t)     # commutative: A = var <op> left
        self.release(t)

    def eval_call(self, name: str, args: list, ln: int):
        if name not in self.fn_ids:
            raise _err(ln, f"undefined function {name!r}")
        cid, arity = self.fn_ids[name]
        if len(args) != arity:
            raise _err(ln, f"{name} takes {arity} argument(s), got {len(args)}")
        # In tracked main, the result-park register is reserved BEFORE the
        # call: allocating it afterwards could need a spill, and the call
        # makes the position unknown. In functions (no spilling) parking
        # stays lazy — argument temps are released again by call time.
        park = None
        if self.track and self.owners:
            park = self.alloc("call-result", ln)
        live = sorted(r for r in self.owners if r != park)
        for r in live:
            self.c.mova(r).pusha()
        for a in args:
            self.eval(a, ln)
            self.c.pusha()
        self.c.call(cid)
        if self.track:
            self.pos = None  # the callee's displacement is data-dependent
        if live:
            if park is None:
                park = self.alloc("call-result", ln)
            self.c.popa().movr(park)
            for r in reversed(live):
                self.c.popa().movr(r)
            self.c.mova(park)
        else:
            self.c.popa()
        if park is not None:
            self.release(park)

    # --- statements ---

    def stmt_let(self, name: str, node, ln: int):
        self.eval(node, ln)
        if name not in self.vars:
            self.vars[name] = ("reg", self.alloc(f"var {name}", ln))
        where, idx = self.vars[name]
        if where == "reg":
            self.c.movr(idx)
        else:
            self.store_a_to_slot(idx, ln)

    def merge_label_pos(self, name: str, value):
        """Register a label's static position; an unknown (None) wins so
        dirtiness propagates through merges."""
        if name in self.labels_pos and (self.labels_pos[name] is None
                                        or value is None):
            self.labels_pos[name] = None
        elif name not in self.labels_pos:
            self.labels_pos[name] = None if value is None else value.copy()

    def branch_on_a(self, pos_label: str, nonpos_label: str):
        """expr > 0 goes to pos_label; zero ties exit to nonpos_label."""
        if self.track:
            arm_pos = (None if self.pos is None
                       else self.pos + self.dir_vec("NOP", 1.0))
            self.merge_label_pos(pos_label, arm_pos)
            self.merge_label_pos(nonpos_label, arm_pos)
        self.c.branch(
            arm("NOP", 1.0, guard=(-1, 0, 0), to=nonpos_label),
            arm("NOP", 1.0, guard=(1, 0, 0), to=pos_label),
        )

    def close_cycle_to(self, top: str, end: str, ln: int):
        """Pad the loop body so one full cycle has zero net displacement —
        position becomes trip-count-independent, which spilling requires.
        A is dead at statement boundaries, so raw movers are safe."""
        if not self.track:
            return
        top_pos = self.labels_pos.get(top)
        if self.pos is None or top_pos is None:
            self.merge_label_pos(end, None)
            return
        self.route_to(top_pos - self.dir_vec("NOP", 1.0), ln)

    def close_arm_to(self, arm_label: str, end: str, ln: int):
        """Route the current if-arm back to the arms' shared entry point so
        both sides of the branch converge at the same static position."""
        if not self.track:
            return
        arm_entry = self.labels_pos.get(arm_label)
        if self.pos is None or arm_entry is None:
            self.merge_label_pos(end, None)
            return
        self.route_to(arm_entry, ln)
        self.merge_label_pos(end, arm_entry + self.dir_vec("NOP", 1.0))

    def run(self, stmts, *, fn_exit: str | None = None):
        stack: list[tuple] = []
        for stmt in stmts:
            kind = stmt[0]
            if kind == "let":
                self.stmt_let(stmt[1], stmt[2], stmt[3])
            elif kind == "print":
                self.eval(stmt[1], stmt[2])
                self.c.out()
            elif kind == "send":
                self.emit_send(stmt[1], stmt[2], stmt[3])
            elif kind == "return":
                self.eval(stmt[1], stmt[2])
                self.c.pusha()
                self.c.op("NOP", 1.0, to=fn_exit)
                # unreachable continuation vertex for any following code
                self.c.at(self.fresh("dead"))
            elif kind == "repeat":
                node, ln = stmt[1], stmt[2]
                self.spill_all_reg_vars(ln)
                self.eval(node, ln)
                counter = self.alloc("repeat counter", ln)
                self.c.movr(counter)
                top, body, end = (self.fresh("rt"), self.fresh("rb"),
                                  self.fresh("re"))
                self.c.label(top)
                self.c.mova(counter)
                self.branch_on_a(body, end)
                self.c.at(body)
                stack.append(("repeat", counter, top, end, ln))
            elif kind == "while":
                node, ln = stmt[1], stmt[2]
                self.spill_all_reg_vars(ln)
                top, body, end = (self.fresh("wt"), self.fresh("wb"),
                                  self.fresh("we"))
                self.c.label(top)
                self.eval(node, ln)
                self.branch_on_a(body, end)
                self.c.at(body)
                stack.append(("while", top, end, ln))
            elif kind == "if":
                node, ln = stmt[1], stmt[2]
                self.spill_all_reg_vars(ln)
                then, other, end = (self.fresh("it"), self.fresh("ie"),
                                    self.fresh("ix"))
                self.eval(node, ln)
                self.branch_on_a(then, other)
                self.c.at(then)
                stack.append(("if", other, end, False, ln))
            elif kind == "else":
                if not stack or stack[-1][0] != "if":
                    raise _err(stmt[1], "'} else {' without a matching if")
                _, other, end, seen, ln0 = stack.pop()
                if seen:
                    raise _err(stmt[1], "duplicate else")
                self.close_arm_to(other, end, stmt[1])
                self.c.op("NOP", 1.0, to=end)
                self.c.at(other)
                stack.append(("if", other, end, True, ln0))
            elif kind == "close":
                if not stack:
                    raise _err(stmt[1], "unmatched '}'")
                block = stack.pop()
                if block[0] == "repeat":
                    _, counter, top, end, ln0 = block
                    self.c.mova(counter).sub(0).movr(counter)
                    self.close_cycle_to(top, end, ln0)
                    self.c.op("NOP", 1.0, to=top)
                    self.c.at(end)
                    self.release(counter)
                elif block[0] == "while":
                    _, top, end, ln0 = block
                    self.close_cycle_to(top, end, ln0)
                    self.c.op("NOP", 1.0, to=top)
                    self.c.at(end)
                else:  # if
                    _, other, end, seen, ln0 = block
                    self.close_arm_to(other, end, ln0)
                    self.c.op("NOP", 1.0, to=end)
                    if not seen:
                        self.c.at(other)
                        self.c.op("NOP", 1.0, to=end)
                    self.c.at(end)
            else:  # pragma: no cover — never silently drop a statement
                raise _err(stmt[-1], f"internal: unknown statement {kind!r}")
        if stack:
            raise CompileError("unclosed '{' at end of file")


def _main_var_count(stmts) -> int:
    return len({s[1] for s in stmts if s[0] == "let"})


def _compile_fns(b: ProgramBuilder, fns: dict, fn_ids: dict, decoder: str):
    """Compile every fn body to its own chain (unchanged codegen: fns never
    spill, so no origin/spill_base needed — track stays False)."""
    for name, (params, body, decl_ln) in fns.items():
        chain = b.chain(f"fn {name}")
        fc = _ChainCompiler(chain, fn_ids, decoder=decoder)
        exit_label = "fnexit"
        # parameters arrive on the data stack, last argument on top
        for p in reversed(params):
            r = fc.alloc(f"param {p}", decl_ln)
            fc.vars[p] = ("reg", r)
            fc.c.popa().movr(r)
        fc.run(body, fn_exit=exit_label)
        if not body or body[-1][0] != "return":
            fc.zero_a(decl_ln)  # fell off the end: return 0
            fc.c.pusha()
            fc.c.op("NOP", 1.0, to=exit_label)
        fc.c.at(exit_label)
        fc.c.ret()


def _compile_concurrent(fns: dict, chans: list[str],
                         machines: list[tuple]) -> ProgramBuilder:
    """Compile `machine` blocks: chain i (i < n_machines) is machine i's
    main, fn chains follow at offset n_machines. Channel declarations are
    checked for SPSC (one sender, one receiver); each surviving channel is
    handed to every machine's compiler as an index into the shared channel
    arena, where send/recv codegen lays down its flag and data cells."""
    n_machines = len(machines)
    if n_machines > MAX_MACHINES:
        raise CompileError(
            f"too many machines ({n_machines}); limit is {MAX_MACHINES}")
    if len(chans) > MAX_CHANNELS:
        raise CompileError(
            f"too many channels ({len(chans)}); limit is {MAX_CHANNELS}")

    for fn_name, (_params, body, _decl_ln) in fns.items():
        if _stmts_use_channel(body):
            raise CompileError(
                f"function {fn_name!r} uses send/recv — channels belong to "
                "machines, not shared functions (a fn can be called from "
                "multiple machines, so channel ownership would be "
                "undefined under SPSC)")

    chan_set = set(chans)
    # sets of machine *names*, not one entry per send/recv statement — a
    # machine sending on a channel twice is still exactly one sender.
    senders: dict[str, set[str]] = {c: set() for c in chans}
    receivers: dict[str, set[str]] = {c: set() for c in chans}
    for name, stmts, _decl_ln in machines:
        for role, chan_name, ln in _channel_roles(stmts):
            if chan_name not in chan_set:
                raise _err(ln, f"undeclared channel {chan_name!r}")
            (senders if role == "sender" else receivers)[chan_name].add(name)

    for c in chans:
        if len(senders[c]) > 1:
            raise CompileError(
                f"channel {c!r} has multiple senders: {sorted(senders[c])}")
        if len(receivers[c]) > 1:
            raise CompileError(
                f"channel {c!r} has multiple receivers: "
                f"{sorted(receivers[c])}")

    warnings = []
    for c in chans:
        if senders[c] and not receivers[c]:
            warnings.append(f"channel {c!r} has a sender but no receiver")
        elif receivers[c] and not senders[c]:
            warnings.append(f"channel {c!r} has a receiver but no sender")

    decoder = "icosa32"
    b = ProgramBuilder("vhl", decoder=decoder)
    b.extra_warnings = warnings
    fn_ids = {name: (n_machines + j, len(params))
              for j, (name, (params, _b, _ln)) in enumerate(fns.items())}

    chan_ids = {name: i for i, name in enumerate(chans)}

    for i, (name, stmts, _decl_ln) in enumerate(machines):
        origin = np.array([0.0, MACHINE_DY * i, 0.0])
        spill_base = SPILL_BASE + np.array([0.0, -SPILL_MACHINE_DY * i, 0.0])
        chain = _TrackedChain(i, name, b._dirs)
        b.chains.append(chain)
        mc = _ChainCompiler(chain, fn_ids, decoder=decoder, track=True,
                             origin=origin, spill_base=spill_base,
                             chans=chan_ids)
        mc.c.loadi(1).movr(0)  # R0 = unit, reserved (shared by all chains)
        mc.run(stmts)
        mc.c.halt()
        b.machines.append(MachineSpec(name=name, chain=i, P0=list(origin)))

    _compile_fns(b, fns, fn_ids, decoder)
    return b


def compile_vhl(src: str) -> ProgramBuilder:
    main_stmts, fns, chans, machines = _parse_units(src)

    if machines:
        return _compile_concurrent(fns, chans, machines)

    if chans:
        raise CompileError("chan declared with no machine blocks")
    if _stmts_use_channel(main_stmts) or any(
            _stmts_use_channel(body) for _, body, _ in fns.values()):
        raise CompileError(
            "send/recv require a machine block (concurrent mode)")

    will_spill = _main_var_count(main_stmts) > 3
    extended = (will_spill or bool(fns) or _stmts_use_extended(main_stmts)
                or any(_stmts_use_extended(body) for _, body, _ in fns.values()))
    decoder = "icosa32" if extended else "cubic26"
    b = ProgramBuilder("vhl", decoder=decoder)

    if will_spill:
        main_chain = _TrackedChain(0, "main", b._dirs)
        b.chains.append(main_chain)
    else:
        main_chain = b.chain("main")
    fn_ids = {name: (1 + i, len(params))
              for i, (name, (params, _b, _ln)) in enumerate(fns.items())}

    mc = _ChainCompiler(main_chain, fn_ids, decoder=decoder, track=will_spill)
    mc.c.loadi(1).movr(0)  # R0 = unit, reserved (shared by all chains)
    mc.run(main_stmts)
    mc.c.halt()

    _compile_fns(b, fns, fn_ids, decoder)
    return b


def compile_path(path: str) -> ProgramBuilder:
    with open(path) as f:
        return compile_vhl(f.read())
