# The Mathematics of Versor

*A geometric account of a language whose programs are paths.*

**Version 0.5 · August 2026 · companion to [`versor-design.md`](../versor-design.md)
and the reference implementation in [`versor/`](../versor)**

Every numeric claim in this paper is reproduced by
[`docs/calcs.py`](calcs.py); every behavioral claim is pinned by the test
suite. Where the implementation had to resolve an ambiguity in the spec, the
mathematics that forced the resolution is given here.

---

## Contents

1. [The machine is a moving frame](#1-the-machine-is-a-moving-frame)
2. [Quaternions and the rotation action](#2-quaternions-and-the-rotation-action)
3. [Decoding is a partition of the sphere](#3-decoding-is-a-partition-of-the-sphere)
4. [Semantics: the step map and frame covariance](#4-semantics-the-step-map-and-frame-covariance)
5. [Functions: a displacement calculus](#5-functions-a-displacement-calculus)
6. [Memory: the integer lattice quotient](#6-memory-the-integer-lattice-quotient)
7. [Loops are screw motions](#7-loops-are-screw-motions)
8. [Program space and interpolation](#8-program-space-and-interpolation)
9. [Computability sketch](#9-computability-sketch)
10. [Numerical design](#10-numerical-design)
11. [Implementation correspondence](#11-implementation-correspondence)
12. [Compiling to Versor](#12-compiling-to-versor)
    - [12.1 Orientation-specialized chain cloning](#121-orientation-specialized-chain-cloning)
    - [12.2 Register allocation as path planning](#122-register-allocation-as-path-planning)
    - [12.3 The calling convention as displacement calculus](#123-the-calling-convention-as-displacement-calculus)
13. [Concurrent machines](#13-concurrent-machines)
    - [13.1 The world is a sequential machine](#131-the-world-is-a-sequential-machine)
    - [13.2 Communication requires travel](#132-communication-requires-travel)
    - [13.3 Waiting is orbiting](#133-waiting-is-orbiting)
    - [13.4 The sender race](#134-the-sender-race)
    - [13.5 The channel protocol](#135-the-channel-protocol)
14. [Open problems](#14-open-problems)

---

## 1. The machine is a moving frame

The core of the Versor machine is a **pose**: a position $P \in \mathbb{R}^3$
together with an orientation, represented by a unit quaternion
$F \in S^3 \subset \mathbb{H}$. Up to the sign ambiguity of §2 this is an
element of the special Euclidean group

$$ (P, F) \;\longleftrightarrow\; g \in SE(3) = \mathbb{R}^3 \rtimes SO(3), $$

i.e. the machine is a rigid body. The remaining state — accumulator
$A \in \mathbb{R}^3$, registers $R_0..R_3 \in \mathbb{R}^3$, sparse memory
$M : \mathbb{Z}^3 \to \mathbb{R}^3$, control position, call stack, output
buffer — rides along on this pose. Three design commitments follow from
taking the pose seriously:

- **Instructions are decoded in body coordinates.** A raw segment
  $v \in \mathbb{R}^3$ means whatever it means *relative to* $F$ (§3–4).
- **Every instruction translates the pose along itself**: $P \mathrel{+}= v$.
  Movement is not an effect some opcodes have; it is the substrate all
  opcodes share (§5 exploits this).
- **The pose is the interface.** A function receives the caller's $F$ as its
  argument and returns a displacement of $P$ (§5).

## 2. Quaternions and the rotation action

$\mathbb{H}$ is the real algebra spanned by $1, i, j, k$ with
$i^2 = j^2 = k^2 = ijk = -1$; the Hamilton product is bilinear and
associative but not commutative. Writing $q = (w, \mathbf{u})$ with scalar
part $w$ and vector part $\mathbf{u} \in \mathbb{R}^3$:

$$ q_1 q_2 = \big(w_1 w_2 - \mathbf{u}_1 \cdot \mathbf{u}_2,\;
   w_1\mathbf{u}_2 + w_2\mathbf{u}_1 + \mathbf{u}_1 \times \mathbf{u}_2\big). $$

Unit quaternions form the 3-sphere $S^3$, a Lie group. It acts on
$\mathbb{R}^3$ (identified with the pure imaginaries) by conjugation:

$$ \rho_q(v) = q\,v\,q^{-1} = q\,v\,\bar q \quad (|q| = 1), $$

and $\rho : S^3 \to SO(3)$ is a surjective 2-to-1 homomorphism with kernel
$\{\pm 1\}$: $q$ and $-q$ enact the same rotation (the implementation's
`Quat.approx` compares rotations, not representatives, for exactly this
reason). The rotation by angle $\theta$ about unit axis $\hat n$ is
$q = (\cos\tfrac\theta2,\ \hat n \sin\tfrac\theta2)$.

**Evaluation.** `quat.py` rotates by the expanded form

$$ \rho_q(v) = v + w\,t + \mathbf{u} \times t, \qquad t = 2\,\mathbf{u} \times v, $$

which is the conjugation product with the scalar-part cancellations already
performed — two cross products and one scale instead of two full Hamilton
products, and no conversion to a matrix.

**Intrinsic composition.** Versor's frame rotations `ROTF/ROTG/ROTH` are
*intrinsic*: they rotate about the frame's own current axes. In quaternion
terms this is **right** multiplication.

> **Lemma 1.** Let $F' = F q_{\hat e,\theta}$ where $\hat e$ is a coordinate
> axis. Then the world-space axis about which the frame turned is
> $\rho_F(\hat e)$ — the frame's *local* $\hat e$ — whereas $F' = q F$ would
> have turned it about the fixed world axis $\hat e$.
>
> *Proof.* $\rho_{F'} = \rho_F \circ \rho_q$, so the new decode of a world
> vector $v$ is $\rho_q^{-1}(\rho_F^{-1}(v))$: the extra rotation is applied
> in body coordinates. ∎

Because $SO(3)$ is non-abelian, $F q_1 q_2 \ne F q_2 q_1$ in general:
reordering two frame rotations changes the meaning of *every* downstream
instruction. This non-commutativity is not an implementation hazard — it is
the language's expressive core, and `test_isa.py::test_rot_non_commutative`
pins it.

## 3. Decoding is a partition of the sphere

A nonzero instruction vector factors uniquely (polar decomposition) as

$$ v = n\,\hat v, \qquad n = \lVert v \rVert \in \mathbb{R}_{>0}, \quad \hat v \in S^2 . $$

The magnitude $n$ is the operand — rotation-invariant, so it can be read
before decoding. The direction is first pulled into body coordinates,
$\hat v_{\text{local}} = \rho_F^{-1}(\hat v)$, then quantized by a **decoder**

$$ Q : S^2 \longrightarrow K \cup \{\bot\}, $$

where $K$ is the opcode key set (sign triples) and $\bot$ is a fault. A
decoder is exactly a partition of $S^2$ into labeled cells plus a forbidden
set; the implementation treats it as a plugin with two methods: the
partition map `decode` and a section `directions` $: K \to S^2$ choosing a
safe interior point of each cell (the *cone center*, which the builder and
assembler use as the authoring target).

Operands are further stratified by the register ops: the index is
$\lfloor n \rfloor \bmod 4$, so the magnitude channel carries both a real
operand and two bits of register selector. Note $n > 0$ always — there are
no negative immediates; sign is reached through `SUB`, a consequence of
using the polar factorization rather than a signed encoding.

### 3.1 Cubic-26

$Q_{c}(\hat v)$ thresholds each component at $t = 0.35$ into
$\{-1, 0, +1\}$, faulting inside the **dead zone**
$\big|\,|\hat v_i| - t\,\big| < 0.05$ for any $i$. The cells are the
intersections of $S^2$ with slabs bounded by the twelve small circles
$\hat v_i = \pm t$; the dead zone is a shell around those circles. Since the
largest component of a unit vector is at least $1/\sqrt3 > 0.35 + 0.05$, the
all-zero triple is unreachable and every non-fault decode is well defined.

Monte Carlo measure of the partition (2,000,000 uniform samples,
`docs/calcs.py`):

| region | cells | fraction of $S^2$ | per cell |
|---|---|---|---|
| face $(\pm1,0,0)\ldots$ | 6 | 17.8 % | 2.96 % |
| edge $(\pm1,\pm1,0)\ldots$ | 12 | 42.1 % | 3.51 % |
| corner $(\pm1,\pm1,\pm1)$ | 8 | 12.4 % | 1.55 % |
| **dead zone** | — | **27.8 %** | — |

Two honest observations. The cells are far from equal-area (edge cells are
2.3× corner cells), and the dead zone consumes over a quarter of the sphere.
That is the price of a decode rule that is trivially computable and — more
importantly — **stable**:

> **Lemma 2 (robustness).** If $Q_c(\hat v) = k \ne \bot$, then every
> $\hat v'$ with $\lVert \hat v' - \hat v \rVert_\infty < 0.05$ satisfies
> $Q_c(\hat v') \in \{k, \bot\}$: a perturbation smaller than the dead-zone
> half-width can *fault* a program but can never *silently retarget* it to a
> different opcode.
>
> *Proof.* Success at $\hat v$ means every component is at distance
> $\ge 0.05$ from $\pm t$, so no component's sign class changes under the
> perturbation. ∎

This is the whole function of the dead zone: it converts the
measure-zero decode discontinuity into a measure-positive, *detected*
failure — a stability margin for both floating-point noise and the program
interpolation of §8.

### 3.2 Icosa-32 and the impossibility of icosahedral 26

The spec's stretch goal asks for an "icosahedral decoder." Taken literally
it cannot exist:

> **Proposition 3.** No set of 26 directions in $S^2$ is invariant under the
> icosahedral rotation group $I$.
>
> *Proof.* An invariant direction set is a union of $I$-orbits. The orbit of
> a point on $S^2$ under $I$ (order 60) has size $60/|\mathrm{Stab}|$, and
> the point stabilizers of the icosahedral action are cyclic of order 5, 3,
> 2, or 1 — giving orbit sizes 12 (vertices), 20 (face centers), 30 (edge
> midpoints), or 60 (generic). No sum of elements of $\{12, 20, 30, 60\}$
> equals 26. ∎

The implemented `icosa32` therefore uses the smallest icosahedral direction
set that can host the ISA: the $12 + 20 = 32$ directions given by the
icosahedron's vertices and face normals, decoded by nearest neighbor
(equivalently, the spherical Voronoi partition), with 26 cones carrying the
existing opcodes and 6 originally left reserved — since v0.4 those six
carry the **extended Versor-32 opcodes** (string-keyed: the antipodal pairs
INP/SWAP, PUSHA/POPA, MULR/LOADP), so all 32 cones decode. The assignment uses golden-ratio arithmetic,
$\varphi = \tfrac{1+\sqrt5}{2}$, $\varphi^2 = \varphi + 1$:

- **Corners, exact.** The face normals of the icosahedron are the vertices
  of the dodecahedron, which include all eight $(\pm1,\pm1,\pm1)/\sqrt3$ —
  the cubic corner directions are icosahedral *verbatim*.
- **Edges, 13.28°.** Each cubic edge direction, e.g. $(1,1,0)/\sqrt2$, maps
  to the unique icosahedron vertex with the same sign pattern,
  $(1,\varphi,0)/\sqrt{1+\varphi^2}$, at
  $\cos\theta = \frac{1+\varphi}{\sqrt2\sqrt{1+\varphi^2}} = 0.9732$.
- **Faces, 20.91°.** Using $\varphi^2 + \varphi^{-2} = 3$ (from
  $\varphi^2 = \varphi + 1$ and hence $\varphi^{-2} = (\varphi-1)^2 = 2 - \varphi$),
  the axis-heavy dodecahedron vertices such as
  $(\varphi, \varphi^{-1}, 0)$ have norm exactly $\sqrt3$, and
  $\cos\theta = \varphi/\sqrt3 = 0.9342$ against $+\hat x$. Each axis has
  *two* such candidates, $(\varphi, \pm\varphi^{-1}, 0)$; one is assigned
  (minor-component sign matching the major), its mirror carries an
  extended opcode (v0.4).

A caution that cost this project a bug: the 20 dodecahedral directions must
be the face normals *of the icosahedron orientation actually used* — the
cyclic family $(0, \varphi, \varphi^{-1})$, since e.g. the face
$\{(1,\varphi,0), (-1,\varphi,0), (0,1,\varphi)\}$ has centroid
$\propto (0, \varphi^2, 1) = \varphi\,(0, \varphi, \varphi^{-1})$. The
mirrored standard family $(0, \varphi^{-1}, \varphi)$ is the dual of a
*rotated* icosahedron; mixing the two orientations produces near-coincident
direction pairs and silently collapses the set's minimum pairwise
separation from 37.38° to 10.81°
(`test_m6.py::test_direction_set_is_a_true_dual_pair` pins the correct
geometry).

> **Proposition 4.** The six cubic face directions lie on exact Voronoi
> boundaries of `icosa32` and are therefore ambiguous under it.
>
> *Proof.* $\hat x \cdot (\varphi,\pm\varphi^{-1},0)/\sqrt3 = \varphi/\sqrt3$
> for both signs: an exact two-way tie, i.e. a boundary point of the
> partition, inside any positive dead margin. ∎

So `cubic26` and `icosa32` are *dialects*: corner- and edge-authored
programs are portable (pinned by
`test_m6.py::test_corner_and_edge_cubic_directions_agree_across_decoders`),
face-authored ones must be re-aimed — which the builder does automatically
from the decoder's `directions` section. The ambiguity rule is a relative
margin on cosine similarity: fault when the best and second-best dot
products are within 0.01. Near a wall between directions separated by
$\theta$ the gap grows at rate $2\sin(\theta/2)$ per radian of motion, so
with the set's minimum separation of 37.38° (the uniform
vertex-to-adjacent-face angle,
$\arccos(\varphi^2 / (\sqrt3\sqrt{1+\varphi^2}))$) the fault shell is about
0.9° on each side of every wall. Measured partition: 91.3 % of the sphere
decodes (8.7 % dead) — less than a third of cubic-26's forbidden area,
with, since v0.4, no unusable cones at all.

## 4. Semantics: the step map and frame covariance

A program is a finite family of directed graphs (chains); each edge carries
a raw segment $v$ and, at branch vertices, a frame-local unit guard $g$. The
machine state is

$$ \sigma = (P, F, A, R, M, \kappa), $$

with $\kappa$ the control data (current chain and vertex, call stack, skip
flag). One step: select the outgoing edge (by guard if branching), decode
$(k, n) = \big(Q(\rho_F^{-1}(\hat v)),\ \lVert v\rVert\big)$, advance
$P \mathrel{+}= v$, then apply the opcode's handler
$h_k(\cdot\,; n) : \Sigma \to \Sigma$. Branch selection maximizes
$\rho_F(g) \cdot \hat A$ over the outgoing edges, first-listed winning ties,
with $\hat A := 0$ when $\lVert A \rVert < \varepsilon$ (so the zero
accumulator degenerates to "take the first edge" — countdown's exit
convention).

The central symmetry of the language:

> **Theorem 5 (frame covariance).** Let $q$ be a unit quaternion,
> $R = \rho_q$. Given program $\mathcal P$, let $R\mathcal P$ be the program
> with every segment rotated ($v \mapsto Rv$) and guards unchanged (guards
> are stored frame-locally). Run $\mathcal P$ from
> $(P_0, F_0) = (\mathbf 0, 1)$ and $R\mathcal P$ from $(\mathbf 0, q)$.
> If no `STORE`/`LOAD` executes, then at every step the two executions
> satisfy
> $$ P' = RP, \quad F' = qF, \quad A' = RA, \quad R_i' = R R_i, $$
> take identical branches, execute identical opcode sequences, and produce
> **identical output**; the final displacement is rotated by $R$.
>
> *Proof.* Induction over steps. Decode: with $F' = qF$ and $v' = Rv$,
> $\rho_{F'}^{-1}(v') = \rho_F^{-1}\rho_q^{-1}\rho_q(v) = \rho_F^{-1}(v)$ —
> same key, same magnitude. Branch: $\rho_{F'}(g)\cdot \hat{A'} =
> R\rho_F(g) \cdot R\hat A = \rho_F(g)\cdot\hat A$ by orthogonality of $R$.
> Handlers: `LOADI` sets $A' = \rho_{F'}(n,0,0) = R\,\rho_F(n,0,0)$;
> `ADD/SUB/SCALE/CROSS/NORM/PROJ/REJ` are equivariant vector algebra
> ($R(a \times b) = Ra \times Rb$ for $R \in SO(3)$, dot products invariant);
> `ROT*` right-multiplies, $(qF)q_e = q(Fq_e)$; `OUT`/`JMPP`/`DOT` read or
> write the frame-local slot $\rho_{F}^{-1}(A)_x$, which the induction
> hypothesis makes equal on both sides; `CALL/RET` push and restore
> covariant pairs, and returned displacements rotate with $R$. Every case
> preserves the invariant, and all observable scalars coincide. ∎

Two corollaries worth making explicit:

- **The theorem forced an implementation decision.** If `OUT` read the
  *world* $A_x$ instead of the frame-local slot, the proof breaks at the
  `OUT` case and milestone M1's covariance test fails. Frame-local scalar
  I/O is not a style choice; it is what makes rotation a symmetry of the
  language. (Design decision 1 in the README.)
- **Memory breaks full covariance, deliberately.** `cell(P) = \lfloor P/c \rfloor`
  is defined on a fixed lattice $\mathbb{Z}^3$ that only a finite subgroup
  of $SO(3)$ respects. For $R$ in the orientation-preserving hyperoctahedral
  group (the 24 rotations of the cube), $\mathrm{cell}(RP) = \pi(\mathrm{cell}(P))$
  for a bijection $\pi$ of $\mathbb{Z}^3$ (away from the measure-zero set of
  cell boundaries), and the theorem extends with $M' = M \circ \pi^{-1}$.
  For generic $R$ it does not: space itself — the memory — is the one
  world-anchored structure in the language.

## 5. Functions: a displacement calculus

Every opcode advances $P$ by its raw segment, *including* skipped segments,
`CALL`, and `RET`. This uniformity yields the language's cleanest algebraic
fact:

> **Proposition 6.** Along any fixed control path $e_1 e_2 \cdots e_m$, the
> net displacement is $\sum_i v_{e_i}$ — independent of the frame, the data
> state, and the opcodes the segments decode to. Consequently the frame
> influences a run's displacement **only** by changing which edges are
> taken (guard outcomes, skip flags, fault/halt timing).
>
> *Proof.* $P$ is modified exclusively by the uniform pre-handler update
> $P \mathrel{+}= v$; no handler writes $P$. (`POPF` restores the frame
> only — the one spec ambiguity resolved specifically to keep this
> proposition true.) ∎

A call executes the callee's edges under the caller's live $F$ and returns
$d = P_{\text{ret}} - P_{\text{call}}$, with move-then-execute ordering
arranged so $d$ is *exactly* the callee's swept segments. A callee is thus a
map

$$ d : SO(3) \longrightarrow \mathbb{R}^3, \qquad F \mapsto \sum_{e \in \pi(F)} v_e, $$

where $\pi(F)$ is the control path the frame selects. Proposition 6 says
this map is **piecewise constant**: a branch-free callee is a constant
function (its displacement cannot depend on its argument), and
orientation-as-argument (milestone M3) requires at least one guard. The
`add_two` example is the minimal witness: one branch whose two arms sweep
$0.6\hat x$ versus $2.5\hat x$, selected by whether the caller's frame has
been turned through $\pi$. Extensional equality of programs — "equal net
displacement" in the spec — is equality of these maps.

`RET` restores the caller's $F$ (frame changes are callee-local; the frame
is an argument, not a channel) but never restores $P$: the callee's movement
*is* its return value, and undoing it would make Proposition 6 vacuous.

## 6. Memory: the integer lattice quotient

Addressing is the quotient map

$$ \mathrm{cell} : \mathbb{R}^3 \to \mathbb{Z}^3, \qquad
   \mathrm{cell}(P) = \big(\lfloor P_x/c \rfloor, \lfloor P_y/c \rfloor, \lfloor P_z/c \rfloor\big), \quad c = 1. $$

`STORE`/`LOAD` act at the cell of the *arrival* point of their own segment.
Because $\mathrm{cell}$ depends only on the endpoint, addressing is
**path-independent**: any route that lands in $[6,7) \times [0,1) \times [0,1)$
reads the same cell — milestone M4's store/walk-away/return-differently test
is exactly this quotient property. Walking is pointer arithmetic in the
literal sense: the reachable address set is the image of the walk.

The quotient's fibers have boundaries (a measure-zero grid of planes), and
floating point makes "on the boundary" a real state; the examples are
authored to land in cell *interiors* (e.g. `memory.vsr` targets
$(6.5, 0.5, 0)$), and §10 records this as a numerical design rule rather
than a semantic one.

## 7. Loops are screw motions

A loop is a cycle in the chain graph — there is no loop construct. What does
iteration look like *in space*?

> **Proposition 7 (staircases and helices).** Let $C$ be a graph cycle whose
> traversal leaves the frame unchanged (no net frame rotation) and let
> $\delta = \sum_{e \in C} v_e$. Then $k$ traversals translate the pose by
> $k\,\delta$: the executed path is the loop-body shape repeated at the
> points of an arithmetic progression — a discrete *staircase* (a
> zero-pitch screw). If instead each iteration repeats the same
> **frame-local** motion $h = (R_h, \delta_h) \in SE(3)$ with $R_h \neq \mathrm{id}$
> (rotations that accumulate), the pose evolves by right multiplication,
> $g_k = g_0 h^k$, and by Chasles' theorem $h$ is a screw motion: the
> iterates lie on a discrete **circular helix** about $h$'s screw axis
> (a circle when the pitch is zero).
>
> *Proof.* First claim: with $F$ restored after each traversal, decode and
> guards repeat verbatim, so each lap executes the same edges and adds the
> same $\delta$ (Prop. 6). Second: right multiplication composes body-frame
> motions; $g_k = g_0 h^k$ by induction, and the orbit of a point under the
> cyclic group $\langle h \rangle \le SE(3)$ generated by a proper screw is
> a helix with rotation angle $\theta_h$ per step and translation
> $\mathrm{pitch}(h)$ along the axis. ∎

Both regimes are visible in the repository's renders: `countdown.vsr` is
the staircase case (identical loop-body copies marching along $\delta$),
and `helix.vsr` is the proper screw — the same three frame-local
instructions repeated under an accumulating $\pi/4$ turn, closing one full
revolution in eight laps. The animated GIFs show the frame triad realizing
$R_h$ lap by lap.

## 8. Program space and interpolation

Fix a program topology: a chain graph with $m$ segment slots (guards and
targets frozen). The geometry of such programs is a point of
$\mathbb{R}^{3m}$, and behavior is a function on that space. Decoding makes
it piecewise constant: pulled back through
$v \mapsto Q(\rho_F^{-1}(\hat v))$, each segment slot partitions its
$\mathbb{R}^3$ factor into open opcode cones, fault shells, and (for the
register ops) magnitude shells at integer radii. On the open cells of the
product partition, the entire opcode sequence — hence, for terminating
programs, the entire behavior — is locally constant.

Straight-line interpolation probes this cell structure along one line:
$h(t) = (1-t)\,a + t\,b$ for topology-equal programs $a, b$. The repository
instance interpolates two extensionally equal countdowns whose only
direction-changing slot lerps the loop filler from
$\mathrm{NOP} = (-1,-1,1)/\sqrt3$ to $\mathrm{PUSHF} = (-1,1,1)/\sqrt3$.
Writing $s = 2t - 1$, the lerped direction has normalized $y$-component

$$ \hat y(s) = \frac{s}{\sqrt{2 + s^2}}, $$

which crosses the cubic dead band $|\hat y| \in (0.30, 0.40)$ for
$|s| \in (0.4447, 0.6172)$. Solving back to $t$ **predicts** fault bands

$$ t \in (0.1914,\ 0.2776) \cup (0.7224,\ 0.8086), $$

a viable fraction of $0.8275$ — against the measured $0.825$ over 401
interpolants (`examples/interpolate.py`; the strip chart in the README is
this computation). Between the bands, $|\hat y| < 0.30$: the segment has
left NOP's cone entirely and decodes as $\mathrm{PROJ} = (-1,0,1)/\sqrt2$ —
a *different program with identical behavior*, since projecting the
already-axis-aligned accumulator onto $R_0 = \hat x$ is the identity there.
The interpolation thus exhibits, in one dimension, all three phenomena the
cell structure allows: behavior-preserving cells, detected fault walls
(Lemma 2 guarantees walls, never silent retargeting), and neighboring cells
that happen to compute the same function — the germ of the spec's open
question 5, where extensional equivalence classes would be studied as
unions of cells and homotopy classes of paths between them.

### 8.1 Robustness maps and evolutionary search

`versor/synth.py` operationalizes the cell picture. **Per-segment
tolerance** — the largest perturbation radius of one segment that preserves
output in every sampled direction — empirically measures the distance to
the nearest behavior wall, and on `countdown` it cleanly separates two
kinds of geometry: *structure-carrying* segments (branch arms, OUT, the
register-indexed ops) tolerate 0.15–0.31 before anything changes, while
*value-carrying* segments (the LOADI whose magnitudes are the output
values) have tolerance zero — the magnitude channel is continuous, so its
exact-output cells are measure-zero slices. A Versor program is thus a
mixed discrete/continuous object, and the tolerance map is its local
decomposition.

The same structure supports **synthesis by continuous search**: a
(1+λ) evolution strategy over all segment vectors with a behavioral
fitness (output distance, shaped so that producing more of the target
sequence always dominates value error, with fault and non-halting
penalties) repairs a countdown whose every segment was scrambled by
Gaussian noise — from wrong output back to printing 3 2 1 *exactly* (to
the 10⁻⁴ behavioral tolerance) in 75 generations of 16 children
(`examples/synthesize.py`). Discrete cell hops and continuous value polish
alternate: sigma adapts by a 1/5-style rule and re-expands on stall,
because value polish shrinks the mutation scale below what a cell hop
needs. Program space being ℝ^{3m} is what makes this trivially available —
no AST mutation operators, no grammar; just noise on geometry.

**Multi-objective: compute Y while drawing X.** Because a run's trace is
itself geometry, an *aesthetic* objective — distance between the executed
polyline and a target shape, after arc-length resampling and
translation/scale normalization — is a function on the same ℝ^{3m}, and a
single ES optimizes a lexicographic combination (behavior weighted to
dominate). Two structural facts govern what is reachable. First, naive
isotropic mutation stalls immediately: value-carrying magnitudes have
zero tolerance (§ above), so any useful mutation scale breaks behavior.
The fix is to let the **robustness map drive the mutation operator**:
segments below a tolerance threshold are renormalized to their seed
magnitudes after mutation — their operands never change, their directions
stay free. Second, reachable shapes are **direction-quantized**: each
segment is confined to an opcode cone (±20–30°), so a target must be
compatible with the program's instruction vocabulary — countdown's
anatomy (a long rightward value stroke plus an aimable loop march) folds
into a swoosh but cannot fold into a steep V. Under those two rules,
`examples/shapewrite.py` bends countdown's trace from its native
staircase (shape distance 1.18) into a swoosh (0.31) while every output
stays bit-exact, the loop's five laps forming the up-stroke's sawtooth.

## 9. Computability sketch

Two-counter Minsky machines are Turing complete, and Versor hosts them
directly (spec open question 1). The construction below is **mechanized**:
`versor/minsky.py` compiles arbitrary `Inc`/`DecJz` programs to chains, and
`tests/test_minsky.py` runs transfer, doubling, and multiplication machines
end to end. Keep $R_0 = (1,0,0)$ as the unit, and counters as
$R_1 = (c_1, 0, 0)$, $R_2 = (c_2, 0, 0)$.

- **INC($c_j$):** `MOVA j; ADD 0; MOVR j` — four segments of straight-line
  chain, then an unconditional edge (`-> label`) to the next gadget.
- **DECJZ($c_j$, zero-target):** `MOVA j`, then a branch whose *first* arm
  has guard $-\hat x$ and routes to the zero-target, and whose second arm
  has guard $+\hat x$ and continues into `SUB 0; MOVR j`. For $c_j \ge 1$
  the dot products are $-1$ and $+1$: the decrement arm wins. For $c_j = 0$
  the accumulator is zero, all guard dots vanish, and the tie rule selects
  the first-listed (zero) arm — the same convention countdown's exit uses.
- **Control flow** is the chain graph itself; **HALT** is `HALT`.

Counters live in vector magnitudes, so the mathematical machine is
unbounded; the interpreter bounds runs only by its configurable step budget
and floating point (integers are exact in binary floating point up to
$2^{53}$, far beyond any budget-respecting run). Positions drift
unboundedly during a long computation — harmless, since the gadgets above
never touch `STORE`/`LOAD` and Proposition 6 makes drift behaviorally
inert.

## 10. Numerical design

The implementation's numerical rules, in terms of the structures above:

- **Stay on $S^3$.** Every `ROT*` renormalizes $F$ after the Hamilton
  product; drift off the unit sphere would make $\rho_F$ a rotation-plus-
  scale and silently corrupt every decode. Norm preservation of $\rho_F$
  also guarantees the operand $n = \lVert v\rVert$ equals
  $\lVert v_{\text{local}}\rVert$ to rounding.
- **Margins, not exactness.** All decode boundaries carry finite margins
  (component band $0.05$; cosine gap $0.01$), so decode is stable under
  perturbations smaller than the margin (Lemma 2) — this absorbs both
  floating-point noise and authoring imprecision, and it is why the
  builder targets cone *centers*.
- **Zero tests** use $\varepsilon = 10^{-6}$ ($\lVert A\rVert < \varepsilon$
  for `JMPZ` and branch degeneracy). `JMPP` tests the frame-local slot
  against $+\varepsilon$ rather than $0$ so that an exactly-cancelled
  accumulator carrying $10^{-16}$ of rounding residue does not skip.
- **Author to cell interiors.** The lattice quotient's boundaries are
  measure-zero but floating-point-reachable; example programs land at
  half-integer coordinates. Exact binary fractions ($0.5, 0.75, 1.75$)
  are used so that walk arithmetic cancels without residue.
- **Char output** rounds the frame-local scalar, tolerating the rotation
  round-trip's $\sim 10^{-15}$ relative error before `chr`.

## 11. Implementation correspondence

| Mathematics | Implementation |
|---|---|
| $S^3$, Hamilton product, $\rho_q$, axis-angle | `versor/quat.py` |
| Sphere partitions $Q$, cone-center sections, margins | `versor/decode.py` (`Cubic26`, `Icosa32`) |
| Opcode handlers $h_k$, frame-local scalar slot | `versor/isa.py` |
| Step map, branch rule, covariance-critical orderings | `versor/machine.py` |
| Chain graphs, $\mathbb{Z}^3$ memory model, serialization | `versor/loader.py` |
| Authoring section $K \to S^2$ composed with tracked $\tilde F$ | `versor/builder.py`, `versor/asm.py` |
| Runs as discrete curves in $\mathbb{R}^3$; screw orbits | `versor/trace.py`, `versor/viz.py` |
| $\mathbb{R}^{3m}$ program space, line probes | `versor/interp.py`, `examples/interpolate.py` |
| Wall distances & evolutionary search (§8.1) | `versor/synth.py`, `examples/synthesize.py` |
| Minsky embedding (§9), mechanized | `versor/minsky.py`, `tests/test_minsky.py` |
| Orientation-specialized cloning (§12.1) | `versor/clone.py` |
| Harmless-mover routing, spill slots (§12.2) | `versor/route.py`, `versor/vhl.py` |
| Round-robin world, product-state determinism (§13) | `versor/world.py` |
| Channels: flag+data cells, orbit waits (§13) | `versor/vhl.py` (`emit_send`/`emit_recv`) |
| Antipodal line packing (open problem 6) | `tools/optimize_sphere26.py` → `Sphere26` |
| JS semantics parity (golden files) | `docs/playground/`, `tools/make_golden.py` |
| Theorem 5 / Prop. 4 / Prop. 6 / §8 numbers as tests | `tests/` (M1, M3, M6 suites) |
| Every number in this paper | `docs/calcs.py` |

## 12. Compiling to Versor

Sections 1–11 describe the language. This section describes what a compiler
must do to hit it, and the three transforms below are each forced by a
geometric fact rather than chosen for convenience: an instruction means
different things under different orientations (§12.1), a machine must
physically stand in an address to use it (§12.2), and a function's return
value is a displacement (§12.3). All three ship — `versor/clone.py`,
`versor/route.py`, and the VHL compiler in `versor/vhl.py`.

### 12.1 Orientation-specialized chain cloning

Theorem 5 says rotating an *entire* program is a symmetry. The compiler's
problem is the opposite one: rotating the caller while leaving the callee's
stored segments alone is not.

A chain's edges carry raw world-space vectors decoded through the live
frame, $Q(\rho_F^{-1}(\hat v))$ (§3). A chain authored under the identity
frame — which is what the builder and assembler emit — therefore means what
it says only at call sites whose live frame is the identity. Entered under
$F$, every segment is pulled back through $\rho_F^{-1}$ and *reinterprets*:
the same stored geometry decodes to a different opcode sequence. A chain is
reusable exactly across call sites that share an orientation class. This is
why v0.3b's scaled self-similar recursion works straight off (`zoom.vsr`
never turns) while a fractal with turns does not.

Guards are exempt. They are stored frame-locally and rotated forward by the
live frame at branch time (§4), so they are the language's *intended* frame
dependence. Only the accidental kind — opcode reinterpretation of raw
segments — has to be compiled away.

**The transform.** For each reachable pair (chain $c$, entry frame $F$)
emit a clone $c_F$ in which every segment is conjugated,

$$ v \;\longmapsto\; F v F^{-1} = \rho_F(v), $$

guards are copied verbatim, and every internal `CALL` is retargeted to the
callee's clone for the *composed* entry frame. Entry frames compose down
the call tree: inside $c_F$, a call site at relative frame $G$ — the
rotation $c$ has accumulated from its own entry to that vertex, computed
under identity entry — requires the callee's clone for $FG$. The root chain
keeps $F = 1$.

> **Proposition 8 (specialization is decode-preserving).** Run $c_F$ from a
> call site whose live frame is $F$. At the vertex whose relative frame is
> $G$ the live frame is $FG$, and the rewritten segment decodes to
> $$ \rho_{FG}^{-1}\big(\rho_F(v)\big) \;=\;
>    \rho_G^{-1}\rho_F^{-1}\rho_F(v) \;=\; \rho_G^{-1}(v), $$
> which is exactly what the original segment decodes to at that vertex
> under identity entry — same key, same cell.
>
> *Proof.* $\rho$ is a homomorphism, so $\rho_{FG}^{-1} = \rho_G^{-1}\rho_F^{-1}$;
> the middle pair cancels. Magnitudes are untouched because
> $\rho_F \in SO(3)$ is an isometry, so the operand channel survives with
> them — including the register index $\lfloor n \rfloor \bmod 4$ and
> `CALL`'s fractional scale (§3, open problem 1). ∎

So $c_F$ executes the authored opcode sequence, and by Proposition 6 its
displacement is $\sum_e \rho_F(v_e) = \rho_F\big(\sum_e v_e\big)$: the
displacement authored along the path taken, rotated by $\rho_F$ — precisely
what a call site rotated by $F$ wants. Proposition 6 is the right tool here
and Theorem 5 is not: the clone inherits the caller's accumulator and
registers *unrotated*, and may touch memory, so the theorem's hypotheses
fail at a real call site — but Proposition 6 needs none of them, holding
along whatever path the clone actually takes.

That guards are *not* rewritten is what keeps this a compiler transform
rather than a semantic change: `add_two`'s two call sites still select
different arms after specialization, so orientation-as-argument (§5)
survives intact — and the path taken, hence the displacement, may genuinely
differ between clones. What changes is that each arm now executes as
authored, so the second call contributes $+2.5$ in the caller's frame
instead of the $-2.5$ that raw reinterpretation produced.

**Termination.** The clone set is a subset of chains $\times$ entry frames,
and the second factor need not be finite.

> **Proposition 9 (finiteness).** Let $E \subseteq SO(3)$ be the set of
> entry frames generated from the root's identity by the composition rule.
> Specialization terminates iff $E$ is finite, and then emits at most $|E|$
> clones per chain. In particular it terminates whenever the group $G$
> generated by the program's frame rotations is finite, with $|E| \le |G|$;
> and it fails to terminate whenever some cycle of the call graph
> accumulates a rotation of infinite order.
>
> *Proof.* Each entry frame is a product of frame rotations occurring in
> the program, so $E$ lies in the submonoid they generate; when $G$ is
> finite that submonoid is $G$ itself, giving $|E| \le |G|$, and the clone
> set injects into chains $\times E$. Conversely let a call-graph cycle
> carry accumulated rotation $g$ with $g^k \ne 1$ for every $k \ge 1$.
> Traversing it $k$ times produces entry frames $F_0\,g^k$, pairwise
> distinct since $F_0 g^j = F_0 g^k \Rightarrow g^{j-k} = 1$; so $E$ is
> infinite. ∎

Because the infinite case is a decision problem about rotation angles, the
implementation does not attempt it: it interns frames up to the sign
ambiguity of §2 and stops at a clone budget, reporting that the program's
rotation angles likely generate an infinite group. The three restrictions
it checks are exactly the conditions making the relative frame $G$ at a
vertex well defined — no `POPF` (which makes the frame path-dependent), no
disagreement between converging paths, and no rotation directly behind a
`JMPZ`/`JMPP` (a skippable rotation makes the frame runtime-dependent).

**Worked number: the Lévy C curve.** `levy(d)` authors $d + 1$ chains
naively — an entry chain plus one per level, each level assuming identity
entry and performing *turn $\pi/4$, recurse at scale $1/\sqrt2$, turn
$3\pi/2$, recurse, turn $\pi/4$*. Run directly it faults. Its only frame
operations are rotations about $\hat z$ by multiples of $\pi/4$, so $G$ is
cyclic of order 8 and Proposition 9 bounds the clone set by $8(d+1)$. The
realized count is smaller, because each level hands its callee only two
relative frames ($\pi/4$ and $7\pi/4$) and their compositions alternate in
parity: level 1 is entered at $\{0\}$, level 2 at $\{\pi/4, 7\pi/4\}$,
level 3 at $\{0, \pi/2, 3\pi/2\}$, and from level 4 on the entry set
saturates at four, swinging between the odd and the even multiples of
$\pi/4$. Hence

$$ \underbrace{1}_{\text{entry}} + 1 + 2 + 3 + 4\,(d-3) \;=\; 4d - 5
   \qquad (d \ge 3). $$

The shipped `examples/levy.vsr` is `specialize(levy(9))`: **10 naive chains
become 31 clones**, against a group bound of 80.
`test_clone.py::test_clone_count_exact_and_matches_shipped_example` pins
the 31 and checks it against the file on disk.

### 12.2 Register allocation as path planning

Storage is four registers plus position-addressed memory (§6), and every
instruction moves (§5). Those two facts do not compose the way they do on a
register machine: `STORE` and `LOAD` act at the cell their own segment
arrives in, so *to use an address you must stand in it*. Spilling is
therefore not "emit a store" — it embeds a routing problem in
$\mathbb{R}^3$, and the register allocator is a path planner.

**Harmless movers.** The compiler needs instructions whose displacement it
chooses and whose effect it can throw away. Park the accumulator on the
v0.4 data stack (`PUSHA` … `POPA`) and $A$ is dead; then

$$ \texttt{LOADI},\ \texttt{SCALE},\ \texttt{ADD},\ \texttt{SUB},\
   \texttt{DOT},\ \texttt{CROSS} $$

are pure movement at *any* magnitude, and `REJ` joins them below magnitude
1. That restriction is §3's register-index channel doing double duty:
$\lfloor n \rfloor \bmod 4 = 0$ for $n < 1$ selects $R_0$, which VHL's
prelude holds at the unit vector, and `REJ` faults only on a *zero*
register. Register reads cannot fault and $A$ is dead, so whatever junk the
movers compute is irrelevant — only their geometry counts. Larger `REJ`
displacements are chunked into sub-unit pieces to hold the index at 0.

> **Proposition 10 (routability).** In every shipped decoder the seven
> harmless movers positively span $\mathbb{R}^3$: for any target $\delta$
> some 3-subset of them admits nonnegative coefficients realizing $\delta$
> exactly.
>
> *Proof.* The ISA lays the movers out antipodally — the key triples of
> `ADD`/`DOT`, `SUB`/`SCALE` and `CROSS`/`REJ` are exact negations,
> $(1,1,0)/(-1,-1,0)$, $(1,-1,0)/(-1,1,0)$, $(1,0,1)/(-1,0,-1)$ — and
> every shipped decoder's direction section is antipodal, so their cone
> centers are three pairs $\pm a, \pm b, \pm c$. The three lines are
> independent in each decoder ($|\det(a,b,c)| = 0.7071$ for `cubic26`,
> $0.4702$ for `icosa32`, $0.6178$ for `sphere26`, $0.7698$ for
> `sphere32`), so $(a, b, c)$ is a basis: write
> $\delta = \alpha a + \beta b + \gamma c$ and replace each generator by
> its antipode wherever the coefficient is negative. The $2^3$ sign
> orthants are eight simplicial cones covering $\mathbb{R}^3$, each spanned
> by a 3-subset of the movers. ∎

The router does not use the proof's cone. It solves all $\binom{7}{3} = 35$
systems (16 nondegenerate under `cubic26` and `icosa32`, 20 under the
packed decoders), keeps the nonnegative solutions, and takes the one of
least total magnitude — the shortest route, since magnitude is path length.
Residuals sit at floating point ($< 10^{-9}$), several orders inside the
$\pm 0.5$ that a unit cell affords when §6's rule of aiming at cell
interiors is followed.

**Soundness rules.** Position is now compiler-tracked state, and three
rules follow, each with a one-line geometric reason:

- **A variable's home must be invariant at join points.** A spill is
  compiled once but executed every time control passes it, so a
  victimization inside a loop body would on the second lap store a stale
  register into the live slot. VHL therefore spills *wholesale* at loop
  tops and branch entries, making the home map identical along every
  incoming edge.
- **Loop bodies are padded displacement-closed.** By Proposition 6 one
  traversal adds $\delta = \sum_{e \in C} v_e$; if $\delta \ne 0$ the
  position at the loop top depends on the trip count, which is data. The
  compiler routes the body's tail back to the top's position so
  $\delta = 0$ — §7's staircase deliberately flattened into a closed cycle,
  trading the screw for a statically known address. Branch arms get the
  same treatment and converge at a single static point.
- **Register homes are re-read after any sub-evaluation.** Evaluating one
  operand can itself trigger a spill, so a variable that was
  register-resident when an expression was planned may live in memory by
  the time its opcode is emitted; the emitter re-checks rather than trusts
  the plan.

Spill slots sit at $x$-stride 2 from $(300, -300, 0)$: far from where
programs compute, and with an empty cell between consecutive slots so that
no routing residue can land in a neighbour. The failure mode is honest —
a `CALL`'s displacement is data-dependent (the callee branches), so
position becomes statically unknown afterwards and any spill downstream is
a `CompileError` rather than a store to a guessed address.

### 12.3 The calling convention as displacement calculus

§5 supplies the raw mechanism: a call executes the callee's edges under the
caller's live frame and returns the displacement it swept, and `RET`
restores $F$ but never $P$. VHL builds an ordinary value-returning
convention on top of that, using the v0.4 data stack:

1. the caller `PUSHA`s its live registers, then evaluates and `PUSHA`s the
   arguments left to right;
2. `CALL`;
3. the callee `POPA`s its parameters right to left into its own registers —
   the stack discipline reverses the order for free — and `PUSHA`s its
   result; falling off the end of a body pushes $0$, so every function
   returns a value;
4. the caller `POPA`s the result, parks it, `POPA`s its saved registers in
   reverse, and moves the parked result back into $A$.

The inversion relative to §5 is the point. There, displacement *is* the
return value; here it is the side effect the compiler must account for
(§12.2), while the value travels by data stack — and Proposition 6, which
makes the swept sum frame- and data-independent along a fixed path, is
exactly what lets step 4's position bookkeeping be static at all.

The pressure point is step 4. Restoring the saved registers needs the
result held somewhere that is not $A$: one free register. With $R_0$
reserved as the router's unit vector only three general registers remain,
so a call made with enough locals live has nowhere to park. VHL reserves
the parking register *before* emitting the call, since allocating it
afterwards could demand a spill and the call has already made the position
unknown; when none is available it reports a `CompileError`. This is the
one place where the geometry defeats the standard remedy — the usual answer
to register pressure is to spill, and spilling is precisely what an unknown
position forbids.

## 13. Concurrent machines

v0.5 puts $n$ machines in one space — as many as the program declares, with
VHL capping its own `machine` blocks at 16. They share the lattice memory of §6
and nothing else: each carries its own pose $(P_i, F_i, s_i)$, accumulator,
registers and stacks, and each enters the one program at its own chain. The
scheduling model is the smallest one that exists — a fixed lockstep
round-robin — so the interesting content below is not the concurrency model
but what the *geometry* does to it. Two facts already established do all the
work: memory is position, so a machine cannot read a mailbox without standing
in it (§12.2), and a loop is a closed cycle in space (§7), so a machine that
is waiting is a machine going in circles.

### 13.1 The world is a sequential machine

Write the world state as the product

$$ \Sigma \;=\; \Big(M,\ (\sigma_i)_{i<n}\Big), \qquad
   \sigma_i \;=\; (P_i, F_i, s_i, A_i, R_i, \mathrm{CS}_i, \ldots, h_i), $$

where $M$ is the single shared lattice of §6 and $h_i$ is machine $i$'s halted
flag. A **round** advances every non-halted machine by exactly one `step()`,
in increasing machine id; the world runs rounds until every machine has
halted.

> **Proposition 11 (lockstep determinism).** Fix a program and the machines'
> input buffers. Then the sequence of world states $\Sigma_0, \Sigma_1, \ldots$
> is uniquely determined, and every machine's output is a pure function of
> (program, inputs). No hypothesis about what the machines do to memory is
> needed.
>
> *Proof.* Machine $i$'s transition is §4's step map with its `LOAD`/`STORE`
> directed at the shared $M$; as a map $T_i : \Sigma \to \Sigma$ it reads and
> writes $\sigma_i$ and $M$ only, and it is a *function* because the step map
> is one — decode is deterministic and branch ties go to the first-listed arm
> (§4). Let $T_i$ act as the identity when $h_i$ holds. A round is the
> composition $T = T_{n-1} \circ \cdots \circ T_0$, a function; hence
> $\Sigma_{r+1} = T(\Sigma_r)$ and induction from the fixed $\Sigma_0$ gives
> the claim. Faults are not an exception: a `VersorFault` sets $h_i$ and is
> absorbed by the world, which is just another transition — one machine's
> fault isolates rather than stopping the world. ∎

The proposition is stated about `step()`, and the distinction is load-bearing:
**`step()`, not "one instruction", is the world's atomic unit.** A step is one
instruction *unless* that instruction is `LOAD` with $n \ge 2$ — `EXEC` — which
executes the arrival cell's stored vector, movement included, inside the same
step, and nested `EXEC`s are permitted to depth 64. A single step can therefore
run up to 65 instructions with no other machine observing any intermediate
state. VHL never emits `EXEC` (every `LOAD` it generates carries $n = 0.5$), so
for a VHL-compiled machine one step is exactly one instruction and rounds count
instructions; a hand-written `.vasm` machine can use a chain of `EXEC`s as an
atomic block, which is the only critical-section primitive the language has.

> **Corollary 12 (visibility).** A write by machine $i$ in round $r$ is visible
> to reads by machines $j > i$ in round $r$, and to every machine from round
> $r+1$ on. It is *not* visible to $j < i$ in round $r$.
>
> *Proof.* $M$ is one map and the round applies $T_0, \ldots, T_{n-1}$ in that
> order. ∎

This is a memory model with no reordering, no cache and no fences, and it costs
nothing to implement because the world is not actually parallel. What it buys
is that a concurrency bug is a *reproducible* bug: run the world twice and the
interleaving is identical down to the round, so a deadlock or a lost message
is a fixed artifact of the program rather than a thing that happens on
Tuesdays. `versor/world.py` is the whole implementation, and it fits on one
screen.

### 13.2 Communication requires travel

Two machines that want to talk must agree on a cell, and by §12.2 using a cell
means standing in it. Message passing is therefore not a primitive but a
*journey*, and the compiler's memory layout stops being an allocation table and
becomes a floorplan. VHL's is three slabs:

| Region | Cells | Shared? |
|---|---|---|
| machine $i$'s home | around $(0,\ 10 i,\ 0)$ | private |
| machine $i$'s spill arena | $(300 + 2k,\ -300 - 10 i,\ 0)$, $k = 0, 1, \ldots$ | private |
| channel $c$ | flag $(-300 + 2c,\ 300,\ 0)$, data $(-300 + 2c,\ 300,\ 1)$ | shared |

At VHL's limits of 16 machines and 64 channels the private arenas occupy the band
$-450 \le y \le -300,\ x \ge 300$, and the shared channel arena the band
$-300 \le x \le -174,\ y = 300,\ z \in \{0, 1\}$: disjoint, and each
strided by 2 so that an empty column absorbs any routing residue (§12.2). A
spill slot is per-machine private — offset in $y$ by the machine id — while a
channel cell is at one absolute address for everyone. Channels are the only
place in a Versor world where two machines deliberately alias.

The distance from machine 0's home to channel 0's flag cell is $424.26$ units.
A machine whose entire program is one `send` walks $1089$ units before it
halts; one whose entire program is one `recv` walks $1100$. Those numbers do
*not* set the latency, and the reason is §3's operand
channel: magnitude is the immediate, so a single harmless mover crosses 424
units as readily as it crosses one. Distance is paid in **space**, not in time.
What is paid in time is the fixed bookkeeping of the trip — an unblocked `send`
compiles to 23 instructions and an unblocked `recv` to 24, most of them movers
whose only purpose is to be somewhere — plus the polling orbit of §13.3, at 8
instructions per look. A one-message handoff between two otherwise empty
machines settles in 44 rounds; a ping-pong over two channels (send 21, receive,
double, send back, print) takes 91; `examples/relay.vhl`, which trades a
counter back and forth until a sentinel arrives, takes 476.

The floorplan still matters, just not for latency. Routing residue grows with
route length — $6.4 \times 10^{-16}$ for a unit target, $1.5 \times 10^{-10}$
for a target 1000 units out — and the $\pm 0.5$ of a unit cell is the budget it
is spent against (§6, §10). A layout that spreads the arenas further apart buys
isolation and pays in numerical margin.

### 13.3 Waiting is orbiting

`send` and `recv` block, and nothing in this world can stop a machine while it
blocks — a round advances every non-halted machine by one step, unconditionally.
A blocked machine therefore *runs a loop*: reload the flag cell, test it, and
on failure come back. By §12.2's closure rule the body is padded to zero net
displacement, and by Proposition 7 a cycle with $\delta = 0$ and no frame
rotation is the degenerate screw: no pitch, no turn, a single closed orbit.
Blocking, in this language, is a machine circling its mailbox.

In the shipped codegen that orbit is exactly **8 instructions** — `LOAD`, the
branch arm's `NOP`, five movers closing the cycle, and the back edge's `NOP` —
and it returns to its start within $3 \times 10^{-16}$, some fifteen orders of
magnitude inside the half-cell it must stay in.

Closure matters more here than anywhere in §12.2. There a loop's trip count was
data; here it is *another machine's* data — how long we wait is decided by a
program we cannot see and did not compile against. A drifting orbit would make
every address downstream of a `recv` depend on the other machine's timing, and
spilling after a receive would be unsound. Displacement closure is precisely
what lets the compiler carry a statically known position across an unbounded
wait.

Deadlock inherits the picture. Two machines each waiting on the other are two
closed orbits that never break, and a rendered trace shows them as such: the
trace of a deadlocked world is not empty, it is *periodic*. It also terminates
— the machines keep spending steps, so each exhausts its budget and halts with
`StepBudgetExhausted` rather than hanging
(`tests/test_vhl4.py::test_deadlock_two_receivers_of_nothing`). A deadlock
detector for this world is a cycle detector on paths.

### 13.4 The sender race

Suppose two machines send on one channel. Each begins by reading the flag, each
sees empty, and each proceeds to write. Proposition 11's total serialization
does not save them, because the test and the write are different *steps*: in
the shipped codegen 6 rounds separate a sender's successful flag test from its
data write and 13 rounds separate it from its flag write. Corollary 12 orders
machine 1's read before machine 2's within the round, but at that instant
neither has written anything, so both read $0$:

| round | machine 1 (sender) | machine 2 (sender) | flag | data |
|---|---|---|---|---|
| $r$ | `LOAD` flag $\to 0$ | | $0$ | — |
| $r$ | | `LOAD` flag $\to 0$ | $0$ | — |
| $r+6$ | `STORE` data $= a$ | | $0$ | $a$ |
| $r+6$ | | `STORE` data $= b$ | $0$ | $b$ — *$a$ is lost* |
| $r+13$ | `STORE` flag $= 1$ | | $1$ | $b$ |
| $r+13$ | | `STORE` flag $= 1$ | $1$ | $b$ |

Two sends, one delivery. Symmetrically two receivers can both observe *full*
and both take the datum, delivering one message twice. The window is not an
instant but thirteen rounds wide, which makes it easy to hit and impossible to
close by care alone.

The classical fix is an atomic test-and-set, and the ISA has none: `STORE`
writes, `LOAD` reads, and no instruction does both. `EXEC` is atomic across a
whole nested chain (§13.1), so a hand-written `.vasm` program could in
principle build a critical section from it; VHL takes the static route instead
and refuses the shape. A channel may have at most one sending machine and at
most one receiving machine, checked when the machine blocks are compiled — which
makes each of the two cells single-writer in each phase of the handshake. The
check counts *machines*, not statements: two `send`s in one body are ordered by
that machine's own program order and are not a race.

### 13.5 The channel protocol

A channel is two adjacent cells: a **flag** ($0$ = empty, the $+x$ unit = full)
and a **data** word one cell up in $z$. Cells never written read as zero, so a
channel is empty without initialization. Each side is a wait followed by two
memory operations, and the whole of its correctness is two ordering
constraints:

- **(S)** the sender writes data strictly before the flag — wait for
  flag $= 0$; `STORE` data; `STORE` flag $= 1$;
- **(R)** the receiver reads data strictly before clearing the flag — wait for
  flag $\ne 0$; `LOAD` data; `STORE` flag $= 0$.

> **Proposition 13 (one-slot SPSC correctness).** Under Proposition 11's
> serialization, with one sending and one receiving machine, (S) and (R) make
> the pair a faithful one-slot buffer: the $k$-th value the receiver takes is
> the $k$-th value the sender sent, taken exactly once, and no deposited value
> is overwritten before it is read. Hence if the receiver performs at least as
> many receives as the sender performs sends, delivery is exactly-once and
> FIFO.
>
> *Proof.* The flag is written $0 \to 1$ only by the sender and $1 \to 0$ only
> by the receiver, so the two writers never contend, and its value alternates
> from an initial $0$ — the cell was never written, and unwritten cells read as
> zero. Index the alternations: the sender's $k$-th flag write is the $k$-th
> $0 \to 1$ transition and the receiver's $k$-th clear the $k$-th $1 \to 0$.
> *No torn read:* the receiver's $k$-th data read is in a round strictly after
> the one in which it observed flag $\ne 0$ for the $k$-th time; that
> observation is at or after the sender's $k$-th flag write (Corollary 12),
> which by (S) is strictly after the sender's $k$-th data write — and strictly
> before the sender's $(k{+}1)$-th data write, which is still waiting on a
> clear that has not happened. So the datum read is the $k$-th one
> deposited. *No lost
> write:* the sender's $(k{+}1)$-th data write follows its $(k{+}1)$-th
> observation of flag $= 0$, and after the initial state the flag is $0$ only
> by the receiver's $k$-th clear, which by (R) is strictly after the receiver
> read the $k$-th datum — a slot is refilled only once emptied. Order on each
> side follows from its own statements running in program order. ∎

The hypothesis in the last sentence is not decoration. `send` returns as soon
as it has set the flag, so the channel carries one message of slack: a sender
whose partner receives fewer times can halt leaving an undelivered value in
the slot, and both machines halt cleanly with nothing to report. (Two sends
against one receive does exactly that — the second value is deposited, the
flag is left set, and the world ends.) In the other direction an
over-receiving machine does not lose anything; it orbits until its step budget
runs out. Matching the counts is the program's job, not the channel's, and
nothing in the language checks it. A subtle hazard: VHL's binary subtraction
and multiplication operators evaluate their right operand first, so an
expression like `recv(c) - recv(d)` receives from `d` before `c`, which
deadlocks against a sender that fills `c` before `d` — receive order and source
order differ. See the fuller treatment in §14 (reference.md's evaluation order
note).

Note what the proof does not use: no atomicity beyond a single step, no fence,
no happens-before relation other than round order. That is Proposition 11
earning its keep — the memory model is strong enough that two cells and two
orderings suffice, with no hardware primitive underneath.

One geometric hypothesis hides in "the flag reads as the $+x$ unit". A flag is
a *vector*, and the receiver reads it through its own live frame; the branch
that tests it uses frame-local guards $(\pm 1, 0, 0)$ (§4). Were the two
machines holding different frames, the sender's $+x$ would arrive rotated and
the guard would be deciding by an angle rather than by a value. VHL's codegen
emits no rotation at all, so every VHL machine runs the identity frame from its
first instruction to `HALT` and the convention is exact. In general, two
machines exchanging a *direction* must first agree on a frame — the concurrent
echo of §12.1's observation that a chain means what it says only under the
orientation it was authored in.

## 14. Open problems

1. ~~Scale as an argument channel~~ (spec Q2) — shipped in v0.3b. The pose
   group is now $\mathrm{Sim}(3)$: a scalar $s$ multiplies *movement*
   ($P \mathrel{+}= s\,v$) but not operands, sidestepping the register-index
   obstruction ($\lfloor s\,n \rfloor \bmod 4$ would retarget registers,
   which is why operand scaling was rejected). Scale rides `CALL`'s
   fractional magnitude, $s' = s\cdot 2^{\,2\,\mathrm{frac}(n)-1}$, with the
   builder's `idx + 0.5` convention giving factor exactly 1; `RET`/`POPF`
   restore it. One consequence discovered in implementation deserves
   emphasis: **frame-covariant recursion is impossible with plain chains.**
   A callee's raw vectors decode under the caller's live frame, so a chain
   behaves identically only across call sites sharing an orientation —
   scaled self-similar recursion works straight off (`zoom.vsr`), but
   fractals with *turns* (Koch, Lévy) require orientation-specialized chain
   clones, one per call-site frame class. ~~That cloning transform remains
   open~~ — it is now a shipped compiler pass, `versor/clone.py`; see
   §12.1 for the transform, its correctness, and when it terminates.
2. **Executable memory** (spec Q4): stored vectors as code would make the
   step map depend on $M$ along the path, breaking the piecewise-constant
   structure of §8 in interesting ways (program space becomes
   self-referential).
3. **Effect regions and homotopy** (spec Q5): define I/O and memory regions
   as subsets of $\mathbb{R}^3$ and ask when two paths are equivalent
   through path homotopy in the complement — §8's cell decomposition is the
   finite shadow of that question.
4. ~~Mechanize §9~~ — done: `versor/minsky.py` compiles Minsky programs to
   chains, tested end to end. The remaining formal gap is a machine-checked
   proof that the gadget semantics match (e.g. in Lean), plus lifting the
   interpreter's finite step budget into the statement.
5. ~~The six reserved cones~~ — filled in v0.4 ("Versor-32"): the three
   antipodal pairs carry INP/SWAP, PUSHA/POPA, and MULR/LOADP (input,
   accumulator-register swap, a data stack, register-scalar multiply, and
   read-only position introspection — LOADP's teleport dual stays rejected
   because writing $P$ would break Proposition 6). Opcode keys became
   `triple | string` to accommodate them, and `sphere32` extends the
   optimized-packing decoder to the full 32-key ISA. Amusingly, the
   16-line optimizer converges to a 37.38° minimum separation — the
   icosahedral configuration itself appears to be the optimal antipodal
   16-line packing, so `icosa32` was already extremal.
6. ~~Equal-area decoding~~ — shipped as `sphere26`: an antipodal 13-line
   packing found by annealed Riesz repulsion (`tools/optimize_sphere26.py`;
   the cubic seed and every random restart converge to the same 38.17°
   minimum separation, so it is plausibly the optimal antipodal packing).
   All 26 opcodes, no reserved cones, near-uniform margins: 92.5 % of the
   sphere decodes, versus 72.2 % for cubic-26 and 73.7 % for icosa32. What
   remains open is a *proof* of packing optimality and a decoder whose cell
   *areas* (not just margins) are equalized.
7. **Channel placement as facility location.** §13.2's floorplan is chosen,
   not optimized: the channel arena sits near $x = -300$ because that is far
   from where programs compute, and the strides are 2 because 1 would let a
   routing overshoot land in a neighbouring cell. Proposition 10 says the
   router reaches any target in at most three movers, so placement does not
   change latency to first order — but it does change *residue*, which grows
   with route length ($6.4 \times 10^{-16}$ at unit distance,
   $1.5 \times 10^{-10}$ at 1000 units) and is spent against the $\pm 0.5$ a
   unit cell affords. Ask for the placement of $k$ shared channels and $n$
   private arenas minimizing worst-case routing residue subject to
   non-aliasing: a facility-location problem in $\mathbb{Z}^3$ with a
   floating-point objective, whose answer would also say how large a lattice
   may get before it is too large to route across.
