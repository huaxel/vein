"""Composable typed Blood program generator with an executable reference model.

`generate(seed, tag)` invents types, then functions over them, then a body, while
tracking which places are moved, viewed or pinned so that the program is valid
under Blood's ownership rules. Every statement carries both its Blood text and
its meaning in Python, so `Program.expected()` is computed without a compiler.

While generating, the points where one extra statement would break a specific
ownership rule are recorded as holes. `Program.arm(hole)` turns a valid program
into one the checker must refuse, for a known reason.
"""

from __future__ import annotations

import copy
import random
import zlib
from dataclasses import dataclass, field
from typing import Callable

MOD = 1000003
INPUTS = 4  # each program runs once per input so that branches go both ways

# Hole kind -> diagnostics that count as refusing it for the right reason.
HOLE_RULES = {
    "use_after_move": ("use_after_move",),
    "maybe_moved": ("use_after_move",),
    "write_under_view": ("live_view",),
    "view_escapes": ("view_escapes",),
    "move_from_index": ("move_from_index",),
    "move_read_param": ("moved_read_param",),
    "alias_call": ("aliased_call_arguments", "call_aliases", "live_view"),
    "mut_left_empty": ("mut_place_empty", "use_after_move"),
    "mut_empty_on_fail": ("mut_place_empty",),
    "linear_leak_on_fail": ("linear_not_consumed",),
    "arena_escape": ("region_escape_return", "view_escapes"),
    "write_through_cut": ("cannot_mutate_immutable_borrow",),
    "rebind_under_view": ("live_view",),
}


# --- types -----------------------------------------------------------------


@dataclass(frozen=True)
class Ty:
    kind: str  # int str atom tok vec arr opt struct enum slice view
    name: str  # Blood spelling
    args: tuple = ()  # vec/opt/slice: (T,); arr: T once per element; struct: fields; enum: variants (tuples of fields)

    @property
    def head(self) -> str:
        """The name without type arguments, as literals and patterns spell it."""
        return self.name.partition("<")[0]

    @property
    def key(self) -> str:
        """The type's name as part of an identifier, which Blood limits to 128 bytes."""
        key = "".join(ch if ch.isalnum() else "_" for ch in self.name)
        return key if len(key) <= 90 else f"{key[:80]}_{zlib.crc32(self.name.encode()):08x}"

    def any(self, kind: str) -> bool:
        if self.kind == kind:
            return True
        parts = [t for v in self.args for t in v] if self.kind == "enum" else self.args
        return any(t.any(kind) for t in parts)

    @property
    def inline_atom(self) -> bool:
        """Holds an atomic without a heap block in between."""
        if self.kind in ("atom", "vec", "slice", "view"):
            return self.kind == "atom"
        parts = [t for v in self.args for t in v] if self.kind == "enum" else self.args
        return any(t.inline_atom for t in parts)

    @property
    def cloneable(self) -> bool:
        return not self.any("atom") and not self.any("tok")


INT = Ty("int", "i64")
STR = Ty("str", "str")
ATOM = Ty("atom", "Atomic<u64>")
TOK = Ty("tok", "Tok")  # linear


def vec(t: Ty) -> Ty:
    return Ty("vec", f"Vec<{t.name}>", (t,))


def arr(t: Ty, n: int) -> Ty:
    return Ty("arr", f"[{t.name}; {n}]", (t,) * n)


def slice_of(t: Ty) -> Ty:
    return Ty("slice", f"[{t.name}]", (t,))


def opt(t: Ty) -> Ty:
    return Ty("opt", f"Option<{t.name}>", (t,))


def mix(h: int, x: int) -> int:
    return (h * 31 + x) % MOD


def hash_value(t: Ty, v) -> int:
    if t.kind in ("int", "atom", "tok"):
        return v
    if t.kind == "str":
        h = 11
        for b in v.encode():
            h = mix(h, b)
        return h
    if t.kind in ("vec", "arr", "slice"):
        h = 7
        for x in v:
            h = mix(h, hash_value(t.args[0], x))
        return h
    if t.kind == "view":
        return hash_value(t.args[0], v.get())
    if t.kind == "opt":
        return 5 if v is None else mix(3, hash_value(t.args[0], v[0]))
    if t.kind == "struct":
        h = 13
        for ft, x in zip(t.args, v):
            h = mix(h, hash_value(ft, x))
        return h
    h = 17 + v[0]
    for ft, x in zip(t.args[v[0]], v[1]):
        h = mix(h, hash_value(ft, x))
    return h


# --- program tree ----------------------------------------------------------


class Invalid(Exception):
    """The program has no meaning (shrinking removed something it needed)."""


class Return(Exception):
    pass


class NoSource(Exception):
    """No existing place can be viewed without outliving it."""


class Fail(Exception):
    """A Blood failure in flight; args[0] is its `n`."""


MOVED = object()


class Ref:
    """A place: a slot inside a Python container."""

    def __init__(self, box, key):
        self.box, self.key = box, key

    def get(self):
        v = self.box[self.key]
        if v is MOVED:
            raise Invalid("read of a moved place")
        return v

    def set(self, v):
        self.box[self.key] = v


class Span:
    """A slice: shares its elements with the storage it was cut from."""

    def __init__(self, base: list, start: int, n: int):
        self.base, self.start, self.n = base, start, n

    def __iter__(self):
        return iter(self.base[self.start : self.start + self.n])

    def __setitem__(self, i: int, v) -> None:
        self.base[self.start + i] = v

    def cut(self, a: int, b: int) -> "Span":
        return Span(self.base, self.start + a, b - a)


@dataclass
class Stmt:
    text: Callable[[str], list[str]]
    run: Callable[[dict], None]
    blocks: list["Block"] = field(default_factory=list)
    hole: str | None = None
    armed: bool = False
    deferred: str = ""  # "defer" or "errdefer"


@dataclass
class Block:
    stmts: list[Stmt] = field(default_factory=list)

    def text(self, ind: str) -> list[str]:
        out: list[str] = []
        for s in self.stmts:
            if s.hole is None or s.armed:
                out += s.text(ind)
        return out

    def run(self, env: dict) -> None:
        defers: list[Stmt] = []
        failed = False
        try:
            for s in self.stmts:
                if s.hole is not None:
                    continue
                if s.deferred:
                    defers.append(s)
                else:
                    s.run(env)
        except Fail:
            failed = True
            raise
        finally:
            for s in reversed(defers):
                if failed or s.deferred == "defer":
                    s.run(env)


@dataclass
class Fn:
    name: str
    params: list[tuple[str, str, Ty]]  # (mode, name, type); mode: read mut move
    body: Block
    fails: str = ""  # error type
    closures: bool = False  # it, or something it calls, passes a closure

    def text(self) -> list[str]:
        ps = "".join(
            f", {'' if m == 'read' else m + ' '}{n}: {t.name}" for m, n, t in self.params
        )
        return [
            f"fn {self.name}(c: i64{ps}) -> i64 {f'fails {{ {self.fails} }} ' if self.fails else ''}{{",
            "    let acc = c + 1i64",
            *self.body.text("    "),
            "    acc",
            "}",
        ]

    def call(self, c: int, args: list[Ref]) -> int:
        env: dict = {"c": Ref([c], 0), "acc": Ref([c + 1], 0)}
        for (_, n, _), a in zip(self.params, args):
            env[n] = a
        try:
            self.body.run(env)
        except Return as r:
            return r.args[0]  # a Fail goes on to the caller
        return env["acc"].get()


@dataclass
class Program:
    tag: str
    decls: list[str]
    fns: list[Fn]  # the last one is the entry point

    def blocks(self) -> list[Block]:
        out: list[Block] = []
        todo = [f.body for f in self.fns]
        while todo:
            b = todo.pop()
            out.append(b)
            for s in b.stmts:
                todo += s.blocks
        return out

    def holes(self) -> list[Stmt]:
        return [s for b in self.blocks() for s in b.stmts if s.hole]

    def helpers(self) -> str:
        return "\n".join(self.decls + [ln for f in self.fns for ln in f.text()])

    def body(self) -> str:
        entry = self.fns[-1].name
        lines = ["    let __res: i64 = 0i64"]
        lines += [
            f"    __res = (__res * 31i64 + {entry}({c}i64)) % {MOD}i64" for c in range(INPUTS)
        ]
        return "\n".join(lines)

    def expected(self) -> int:
        res = 0
        try:
            for c in range(INPUTS):
                res = mix(res, self.fns[-1].call(c, []))
        except (KeyError, IndexError, TypeError) as exc:
            raise Invalid(str(exc)) from exc
        return res

    def shrink(self, reproduces: Callable[["Program"], bool], max_probes: int = 150) -> None:
        """Delete statements and functions in place while `reproduces` holds."""
        probes = 0

        def attempt(seq: list, start: int, size: int) -> bool:
            nonlocal probes
            saved = seq[start : start + size]
            if any(isinstance(s, Stmt) and s.armed for s in saved):
                return False
            del seq[start : start + size]
            try:
                self.expected()
                probes += 1
                ok = reproduces(self)
            except Invalid:
                ok = False
            if not ok:
                seq[start:start] = saved
            return ok

        changed = True
        while changed and probes < max_probes:
            changed = False
            for f in list(self.fns[:-1]):
                if probes < max_probes and f in self.fns:
                    changed |= attempt(self.fns, self.fns.index(f), 1)
            for b in self.blocks():
                size = max(1, len(b.stmts))
                while size and probes < max_probes:
                    i = 0
                    while i < len(b.stmts) and probes < max_probes:
                        if attempt(b.stmts, i, size):
                            changed = True
                        else:
                            i += size
                    size //= 2


# --- generator -------------------------------------------------------------


@dataclass
class Var:
    ty: Ty
    kind: str  # own mut read view arena cut (a read-only sub-slice)
    size: int = 0  # arena slices: element count
    moved: bool = False
    ever: bool = False  # moved at some point since the enclosing `try` began

    def __setattr__(self, name: str, value) -> None:
        object.__setattr__(self, name, value)
        if name == "moved" and value:
            object.__setattr__(self, "ever", True)


@dataclass
class Expr:
    text: str
    run: Callable[[dict], object]


def overlaps(a: str, b: str) -> bool:
    return a == b or a.startswith(b + ".") or b.startswith(a + ".")


class Gen:
    def __init__(self, seed: int, tag: str, known_bugs: bool = False):
        self.known_bugs = known_bugs
        self.r = random.Random(f"typed:{seed}")
        self.tag = tag
        self.atomics = self.r.random() < 0.5
        self.n = 0
        self.decls: list[str] = []
        self.fns: list[Fn] = []
        self.types: list[Ty] = [INT, STR, vec(INT), vec(STR), opt(STR), opt(vec(INT))]
        self.linear: list[Ty] = []
        self.holders: list[Ty] = []
        self.helped: set[str] = set()
        self.reset()

    def reset(self) -> None:
        self.vars: dict[str, Var] = {}
        self.locks: list[str] = []  # places with a live view
        self.from_view: set[str] = set()  # names bound by matching on a named view
        self.pins: list[str] = []  # variables a pending defer still uses
        self.can_return = True
        self.fail_to = ""  # where a failure goes: "" (not allowed), "caller", "catch"
        self.closures = False
        # When set, the only variables a holder may view (see `s_holder`).
        self.only: set[str] | None = None
        # Variables treated as moved because a failure might have left them so. They must not
        # be used, but using one is not certain to be a violation either.
        self.unsure: set[str] = set()

    def fresh(self, p: str) -> str:
        self.n += 1
        return f"{p}{self.n}"

    # types and per-type helper functions

    def make_types(self) -> None:
        self.tok = Ty("tok", f"Tok_{self.tag}")
        self.decls += [
            f"linear struct {self.tok.name} {{ n: i64 }}",
            f"fn cb_{self.tag}(f: () -> i64) -> i64 {{ f() + f() }}",
            f"struct Bad_{self.tag} {{ n: i64 }}",
            f"fn cbf_{self.tag}(f: () -> i64 fails E) -> i64 fails E {{ let a = f()?; a + f()? }}",
        ]
        g = self.tag
        self.decls += [
            f"struct Pair_{g}<A, B> {{ f0: A, f1: B }}",
            f"enum Either_{g}<A, B> {{ V0 {{ f0: A }}, V1 {{ f0: B, f1: A }}, V2 }}",
            f"fn flip_{g}<A, B>(move p: Pair_{g}<A, B>) -> Pair_{g}<B, A> {{ let Pair_{g} {{ f0, f1 }} = move p; Pair_{g} {{ f0: move f1, f1: move f0 }} }}",
            f"fn pick_{g}<T>(c: i64, move x: T, move y: T) -> T {{ if c > 1i64 {{ move x }} else {{ move y }} }}",
            f"fn put_{g}<T>(mut v: Vec<T>, move x: T) -> i64 {{ v.push(move x); v.len().to_i64() }}",
            f"fn dup_{g}<T: std.Clone>(x: T) -> Vec<T> {{ [x.clone(), x.clone()] }}",
            f"fn gate_{g}<T>(c: i64, k: i64, move x: T) -> T fails {{ Bad_{g} }} {{ if c == k {{ fail Bad_{g} {{ n: k }} }}; move x }}",
            f"fn fill_{g}<T: std.Clone>(mut s: [T], x: T) -> i64 {{ let i = 0u64; while i < s.len() {{ s[i] = x.clone(); i = i + 1u64 }}; s.len().to_i64() }}",
        ]
        self.types += [arr(self.owned_type(), self.r.randint(1, 3)) for _ in range(2)]
        for i in range(self.r.randint(2, 4)):
            fields = tuple(self.r.choice(self.types) for _ in range(self.r.randint(2, 4)))
            if self.atomics and self.r.random() < 0.4:
                fields += (ATOM,)
            t = Ty("struct", f"S{i}_{self.tag}", fields)
            fs = ", ".join(f"f{j}: {ft.name}" for j, ft in enumerate(fields))
            self.decls.append(f"struct {t.name} {{ {fs} }}")
            self.types += [t, vec(t) if t.inline_atom else self.r.choice([vec, opt])(t)]
        self.types.append(arr(self.r.choice([t for t in self.borrowable() if t.kind == "struct"] or [STR]), 2))
        for i in range(self.r.randint(1, 3)):
            self.types.append(self.make_enum(f"E{i}_{self.tag}", self.borrowable()))
        for _ in range(2):
            a, b = self.r.choice(self.borrowable()), self.r.choice(self.borrowable())
            self.types += [self.pair(a, b), self.pair(b, a)]
            self.types.append(Ty("enum", f"Either_{g}<{a.name}, {b.name}>", ((a,), (b, a), ())))
        # Matched only by move: a linear payload has to be consumed, and Blood refuses a
        # borrowed match on an enum with an inline atomic.
        self.linear = [
            self.make_enum(f"L0_{self.tag}", self.types, self.tok),
            self.make_enum(f"L1_{self.tag}", self.types, ATOM if self.atomics else self.tok),
        ]
        for t in self.types + self.linear + [self.tok] + [ATOM] * self.atomics:
            self.help(t)
            if t.kind == "arr":
                self.help(slice_of(t.args[0]))
                self.help(vec(t.args[0]))  # a slice field may bind a new vector
        self.make_holders()

    def make_holders(self) -> None:
        """Structs and an enum whose fields are views and slices of other values."""
        g = self.tag

        def fields() -> tuple:
            out = []
            for _ in range(self.r.randint(1, 3)):
                t = self.r.choice([t for t in self.types if t.kind != "int"])
                elem = slice_of(t.args[0]) if t.kind in ("vec", "arr") else None
                out.append(elem if elem and self.r.random() < 0.5 else Ty("view", f"view {t.name}", (t,)))
            out.insert(self.r.randint(0, len(out)), INT)
            return tuple(out)

        def spell(fs: tuple) -> str:
            return ", ".join(f"f{j}: {ft.name}" for j, ft in enumerate(fs))

        for i in range(2):
            t = Ty("struct", f"H{i}_{g}", fields())
            self.holders.append(t)
            self.decls.append(f"struct {t.name} {{ {spell(t.args)} }}")
            refs = [j for j, ft in enumerate(t.args) if ft.kind != "int"]
            ps = ", ".join(
                f"a{j}: {(ft.args[0] if ft.kind == 'view' else ft).name}" for j, ft in enumerate(t.args)
            )
            self.decls.append(
                f"fn mk_{t.key}({ps}) -> {t.name} from {{ {', '.join(f'a{j}' for j in refs)} }} "
                f"{{ {t.name} {{ {', '.join(f'f{j}: a{j}' for j in range(len(t.args)))} }} }}"
            )
            for j in refs:
                if t.args[j].kind == "view":
                    base = t.args[j].args[0].name
                    self.decls += [
                        f"fn get{j}_{t.key}(x: {t.name}) -> view {base} from {{ x }} {{ x.f{j} }}",
                        f"fn put{j}_{t.key}(mut x: {t.name}, v: {base}) {{ x.f{j} = v }}",
                    ]
        t = Ty("enum", f"K0_{g}", (fields(), (INT,), fields()))
        self.holders.append(t)
        self.decls.append(f"enum {t.name} {{ {', '.join(f'V{i} {{ {spell(fs)} }}' for i, fs in enumerate(t.args))} }}")
        for t in self.holders:
            self.help(t)
            self.decls += [
                f"fn whole_{t.key}(x: {t.name}) -> view {t.name} from {{ x }} {{ x }}",
                f"struct Out_{t.key} {{ f0: view {t.name}, f1: i64 }}",
                f"fn stash_{t.key}(mut out: Out_{t.key}, x: {t.name}) {{ out.f0 = x }}",
            ]

    def pair(self, a: Ty, b: Ty) -> Ty:
        return Ty("struct", f"Pair_{self.tag}<{a.name}, {b.name}>", (a, b))

    def borrowable(self) -> list[Ty]:
        return [t for t in self.types if not t.inline_atom]

    def make_enum(self, name: str, pool: list[Ty], must: Ty | None = None) -> Ty:
        variants = []
        for v in range(self.r.randint(2, 4)):
            fields = [self.r.choice(pool) for _ in range(self.r.randint(0, 3))]
            if must and (v == 0 or self.r.random() < 0.5):
                fields.insert(self.r.randint(0, len(fields)), must)
            variants.append(tuple(fields))
        t = Ty("enum", name, tuple(variants))
        body = ", ".join(
            f"V{i} {{ " + ", ".join(f"f{j}: {ft.name}" for j, ft in enumerate(fs)) + " }"
            if fs
            else f"V{i}"
            for i, fs in enumerate(variants)
        )
        self.decls.append(f"enum {name} {{ {body} }}")
        return t

    def hname(self, t: Ty) -> str:
        return f"h_{(t.args[0] if t.kind == 'view' else t).key}_{self.tag}"

    def help(self, t: Ty) -> None:
        """Emit the hash (borrowing) and eat (consuming) functions for `t`."""
        if t.kind == "view":
            return self.help(t.args[0])
        if t.name in self.helped:
            return
        self.helped.add(t.name)
        for part in [x for v in t.args for x in v] if t.kind == "enum" else t.args:
            self.help(part)
        h, m = self.hname(t), f"% {MOD}i64"
        if t.kind == "tok":
            self.decls.append(f"fn eat_{t.key}_{self.tag}(move x: {t.name}) -> i64 {{ let {t.name} {{ n }} = move x; n }}")
            return
        if t.any("tok") or (t.kind in ("enum", "opt") and t.inline_atom):
            return
        if t.kind == "int":
            b = "x"
        elif t.kind == "atom":
            b = "x.load(std.sync.Ordering.Relaxed).to_i64()"
        elif t.kind in ("str", "vec", "arr", "slice"):
            start = 11 if t.kind == "str" else 7
            item = "x.byte(i).to_i64()" if t.kind == "str" else f"{self.hname(t.args[0])}(x[i])"
            b = f"let h = {start}i64; let i = 0u64; while i < x.len() {{ h = (h * 31i64 + {item}) {m}; i = i + 1u64 }}; h"
        elif t.kind == "opt":
            b = f"match x {{ .Some(v) => (93i64 + {self.hname(t.args[0])}(v)) {m}, .None => 5i64 }}"
        elif t.kind == "struct":
            steps = "".join(f"h = (h * 31i64 + {self.hname(ft)}(x.f{j})) {m}; " for j, ft in enumerate(t.args))
            b = f"let h = 13i64; {steps}h"
        else:
            arms = []
            for i, fs in enumerate(t.args):
                pat = f".V{i} {{ " + ", ".join(f"f{j}" for j in range(len(fs))) + " }" if fs else f".V{i}"
                steps = "".join(f"h = (h * 31i64 + {self.hname(ft)}(f{j})) {m}; " for j, ft in enumerate(fs))
                arms.append(f"{pat} => {{ let h = {17 + i}i64; {steps}h }}")
            b = f"match x {{ {', '.join(arms)} }}"
        self.decls.append(f"fn {h}(x: {t.name}) -> i64 {{ {b} }}")
        if t.kind == "slice" or t.any("view") or t.any("slice"):
            return
        self.decls.append(f"fn eat_{t.key}_{self.tag}(move x: {t.name}) -> i64 {{ {h}(x) }}")
        self.decls.append(f"fn two_{t.key}_{self.tag}(mut a: {t.name}, b: {t.name}) -> i64 {{ {h}(a) + {h}(b) }}")

    # places

    def places(self, mode: str, want: Callable[[Ty], bool]) -> list[tuple[str, Ty]]:
        out: list[tuple[str, Ty]] = []

        def walk(path: str, t: Ty, depth: int) -> None:
            if want(t):
                out.append((path, t))
            if t.kind == "struct" and depth < 2 and mode != "move":
                for j, ft in enumerate(t.args):
                    walk(f"{path}.f{j}", ft, depth + 1)

        for n, v in self.vars.items():
            if v.moved or (mode != "read" and v.kind not in ("own", "mut")):
                continue
            if mode == "move" and n in self.pins:
                continue
            walk(n, v.ty, 0)
        if mode != "read":
            out = [p for p in out if not any(overlaps(p[0], k) for k in self.locks)]
        return out

    def pick(self, mode: str, want: Callable[[Ty], bool] = lambda t: True):
        ps = self.places(mode, want)
        return self.r.choice(ps) if ps else None

    @staticmethod
    def ref(path: str) -> Callable[[dict], Ref]:
        root, *fields = path.split(".")

        def go(env: dict) -> Ref:
            ref = env[root]
            for f in fields:
                ref = Ref(ref.get(), int(f[1:]))
            return ref

        return go

    # expressions; each evaluates to a value its receiver owns

    def expr(self, t: Ty, depth: int = 0, pure: bool = False) -> Expr:
        """An owned `t`. With `pure`, never moves a variable (safe under a condition)."""
        roll = self.r.random()
        if not pure and t.kind != "int" and roll < 0.3:
            p = self.pick("move", lambda u: u == t)
            if p:
                self.vars[p[0]].moved = True
                return self.moved_out(p[0])
        if t.cloneable and roll < 0.5:
            p = self.pick("read", lambda u: u == t)
            if p:
                get = self.ref(p[0])
                own = "to_owned" if p[0].startswith("w") and "." not in p[0] else "clone"
                text = p[0] if t.kind == "int" else f"{p[0]}.{own}()"
                return Expr(text, lambda env: copy.deepcopy(get(env).get()))
        if depth == 0 and roll > 0.88:
            a, b, k = self.expr(t, 1, True), self.expr(t, 1, True), self.r.randrange(INPUTS)
            return Expr(
                f"if c > {k}i64 {{ {a.text} }} else {{ {b.text} }}",
                lambda env: (a if env["c"].get() > k else b).run(env),
            )
        return self.literal(t, depth, pure)

    def moved_out(self, name: str) -> Expr:
        def run(env: dict):
            v = env[name].get()
            env[name].set(MOVED)
            return v

        return Expr(f"move {name}", run)

    def literal(self, t: Ty, depth: int, pure: bool) -> Expr:
        k = self.r.randint(0, 99)
        if t.kind == "int":
            return Expr(f"{k}i64", lambda env: k)
        if t.kind == "atom":
            return Expr(f"Atomic.new<u64>({k}u64)", lambda env: k)
        if t.kind == "tok":
            return Expr(f"{t.name} {{ n: {k}i64 }}", lambda env: k)
        if t.kind == "str":
            s = "".join(self.r.choice("abcxyz") for _ in range(self.r.choice([0, 1, 5, 30])))
            if self.r.random() < 0.5:
                return Expr(f'"{s}"', lambda env: s)
            return Expr(f'std.text.concat("{s}", "q")', lambda env: s + "q")
        d = depth + 1
        if t.kind == "vec":
            xs = [self.expr(t.args[0], d, pure) for _ in range(self.r.randint(0, 3 if d < 3 else 1))]
            return Expr(f"[{', '.join(x.text for x in xs)}]", lambda env: [x.run(env) for x in xs])
        if t.kind == "arr":
            xs = [self.expr(ft, d, pure) for ft in t.args]
            return Expr(f"[{', '.join(x.text for x in xs)}]", lambda env: [x.run(env) for x in xs])
        if t.kind == "opt":
            if self.r.random() < 0.3:
                return Expr(".None", lambda env: None)
            x = self.expr(t.args[0], d, pure)
            return Expr(f".Some({x.text})", lambda env: [x.run(env)])
        i = self.r.randrange(len(t.args)) if t.kind == "enum" else 0
        xs = [self.expr(ft, d, pure) for ft in (t.args[i] if t.kind == "enum" else t.args)]
        inner = ", ".join(f"f{j}: {x.text}" for j, x in enumerate(xs))
        if t.kind == "struct":
            return Expr(f"{t.head} {{ {inner} }}", lambda env: [x.run(env) for x in xs])
        text = f"{t.head}.V{i} {{ {inner} }}" if xs else f"{t.head}.V{i}"
        return Expr(text, lambda env: (i, [x.run(env) for x in xs]))

    # statements

    def line(self, text: str, run: Callable[[dict], None], hole: str | None = None) -> Stmt:
        return Stmt(lambda ind: [ind + text], run, hole=hole)

    def hole(self, kind: str, *text: str) -> Stmt:
        return Stmt(lambda ind: [ind + t for t in text], lambda env: None, hole=kind)

    def feed_text(self, value: str) -> str:
        return f"acc = (acc * 31i64 + {value}) % {MOD}i64"

    def feed(self, path: str, t: Ty) -> Stmt:
        get = self.ref(path)
        return self.line(
            self.feed_text(f"{self.hname(t)}({path})"),
            lambda env: env["acc"].set(mix(env["acc"].get(), hash_value(t, get(env).get()))),
        )

    def bind(self, t: Ty, e: Expr, prefix: str = "x") -> tuple[str, Stmt]:
        name = self.fresh(prefix)
        self.vars[name] = Var(t, "own")
        return name, self.line(
            f"let {name}: {t.name} = {e.text}", lambda env: env.__setitem__(name, Ref([e.run(env)], 0))
        )

    def assign(self, path: str, t: Ty) -> Stmt:
        # The value may not move the variable being assigned into.
        self.pins.append(path.split(".")[0])
        e = self.expr(t)
        self.pins.pop()
        if "." not in path:
            self.vars[path].moved = False
        root, _, rest = path.partition(".")
        get = self.ref(path)

        def run(env: dict) -> None:
            v = e.run(env)
            (get(env) if rest else env[root]).set(v)

        return self.line(f"{path} = {e.text}", run)

    def eat(self, name: str) -> list[Stmt]:
        t = self.vars[name].ty
        self.vars[name].moved = True
        out = self.moved_out(name)
        return [
            self.line(
                self.feed_text(f"eat_{t.key}_{self.tag}(move {name})"),
                lambda env: env["acc"].set(mix(env["acc"].get(), hash_value(t, out.run(env)))),
            ),
            self.hole("use_after_move", self.feed_text(f"{self.hname(t)}({name})")),
        ]

    def named_view(self, path: str) -> bool:
        """Whether `path` is read through a `let` of view type (anomalyco/blood#1610)."""
        root = path.split(".")[0].split("[")[0]
        return root.startswith("w") or root in self.from_view

    def scoped(self, make: Callable[[], list[Stmt]]) -> Block:
        """Generate a nested block: its locals, locks and pins end with it."""
        outer, locks, pins = set(self.vars), list(self.locks), list(self.pins)
        b = Block(make())
        self.vars = {n: v for n, v in self.vars.items() if n in outer}
        self.locks, self.pins = locks, pins
        return b

    def moved_set(self) -> set[str]:
        return {n for n, v in self.vars.items() if v.moved}

    def branches(self, makes: list[Callable[[], list[Stmt]]]) -> tuple[list[Block], list[Stmt]]:
        before = self.moved_set()
        after: list[set[str]] = []
        blocks = []
        for make in makes:
            for n, v in self.vars.items():
                v.moved = n in before
            blocks.append(self.scoped(make))
            after.append(self.moved_set())
        union = set().union(*after)
        for n, v in self.vars.items():
            v.moved = n in union
        partial = sorted(n for n in union - before - self.unsure if not all(n in a for a in after))
        holes = [
            self.hole("maybe_moved", self.feed_text(f"{self.hname(self.vars[n].ty)}({n})"))
            for n in partial[:1]
        ]
        return blocks, holes

    def stmts(self, n: int, depth: int) -> list[Stmt]:
        out: list[Stmt] = []
        for _ in range(n):
            out += self.stmt(depth)
        return out

    def stmt(self, depth: int) -> list[Stmt]:
        flat = [self.s_let, self.s_let, self.s_feed, self.s_eat, self.s_assign, self.s_push, self.s_swap,
                self.s_replace, self.s_field_cycle, self.s_revive, self.s_element, self.s_closure,
                self.s_call, self.s_call, self.s_destructure, self.s_fail,
                self.s_generic, self.s_generic, self.s_slice_write]
        nested = [self.s_if, self.s_loop, self.s_view, self.s_inline, self.s_inline, self.s_match_move, self.s_match_move,
                  self.s_match_view, self.s_linear, self.s_linear, self.s_defer, self.s_defer, self.s_return, self.s_escape,
                  self.s_try, self.s_try, self.s_mut_closure, self.s_mut_closure, self.s_arena, self.s_arena,
                  self.s_holder, self.s_holder, self.s_holder]
        for _ in range(8):
            got = self.r.choice(flat + (nested if depth < 3 else []))(depth)
            if got:
                return got
        return []

    def owned_type(self) -> Ty:
        return self.r.choice([t for t in self.types if t.kind != "int"])

    def s_let(self, depth: int) -> list[Stmt]:
        t = self.owned_type()
        return [self.bind(t, self.expr(t))[1]]

    def s_feed(self, depth: int) -> list[Stmt]:
        p = self.pick("read")
        return [self.feed(*p)] if p else []

    def s_eat(self, depth: int) -> list[Stmt]:
        p = self.pick("move", lambda t: t.kind != "int")
        return self.eat(p[0]) if p else []

    def s_assign(self, depth: int) -> list[Stmt]:
        p = self.pick("write")
        return [self.assign(*p)] if p else []

    def s_revive(self, depth: int) -> list[Stmt]:
        dead = [n for n, v in self.vars.items() if v.moved and v.kind in ("own", "mut") and n not in self.pins]
        if not dead:
            return []
        n = self.r.choice(dead)
        return [self.assign(n, self.vars[n].ty)]

    def s_push(self, depth: int) -> list[Stmt]:
        p = self.pick("write", lambda t: t.kind == "vec")
        if not p:
            return []
        path, t = p
        self.pins.append(path.split(".")[0])
        e = self.expr(t.args[0], 1)
        self.pins.pop()
        get = self.ref(path)

        def run(env: dict) -> None:
            v = e.run(env)
            get(env).get().append(v)

        return [self.line(f"{path}.push({e.text})", run)]

    def s_swap(self, depth: int) -> list[Stmt]:
        a = self.pick("write", lambda t: t.kind != "int")
        if not a:
            return []
        others = [p for p in self.places("write", lambda t: t == a[1]) if not overlaps(p[0], a[0])]
        if not others:
            return []
        b = self.r.choice(others)
        ga, gb = self.ref(a[0]), self.ref(b[0])

        def run(env: dict) -> None:
            ra, rb = ga(env), gb(env)
            va, vb = ra.get(), rb.get()
            ra.set(vb)
            rb.set(va)

        return [self.line(f"std.mem.swap(mut {a[0]}, mut {b[0]})", run)]

    def s_replace(self, depth: int) -> list[Stmt]:
        p = self.pick("write", lambda t: t.kind != "int")
        if not p:
            return []
        path, t = p
        self.pins.append(path.split(".")[0])
        e = self.expr(t, 1)
        self.pins.pop()
        get = self.ref(path)

        def swap_in(env: dict):
            v = e.run(env)
            ref = get(env)
            old = ref.get()
            ref.set(v)
            return old

        return [self.bind(t, Expr(f"std.mem.replace(mut {path}, {e.text})", swap_in))[1]]

    def s_field_cycle(self, depth: int) -> list[Stmt]:
        """Move a field out, change it, and put it back."""
        ps = [p for p in self.places("write", lambda t: t.kind == "vec") if "." in p[0]]
        ps = [p for p in ps if p[0].split(".")[0] not in self.pins]
        if not ps:
            return []
        path, t = self.r.choice(ps)
        e = self.expr(t.args[0], 1, pure=True)
        get, tmp = self.ref(path), self.fresh("t")

        def run(env: dict) -> None:
            v = e.run(env)
            get(env).get().append(v)

        root = path.split(".")[0]
        lines = [f"let {tmp}: {t.name} = move {path}", f"{tmp}.push({e.text})", f"{path} = move {tmp}"]
        if e.text.startswith(root):  # the pushed value would read the hole left by the move
            lines = [f"{path}.push({e.text})"]
        elif root in e.text:
            lines = [f"{path}.push({e.text})"]
        return [Stmt(lambda ind: [ind + x for x in lines], run)]

    def s_element(self, depth: int) -> list[Stmt]:
        """Write through and read back one vector or array element."""
        p = self.pick("write", lambda t: t.kind in ("vec", "arr") and t.args[0].kind != "int")
        if not p:
            return []
        path, t = p
        et = t.args[0]
        e = self.expr(et, 1, pure=True)
        k, ix, get = self.r.randint(0, 9), self.fresh("ix"), self.ref(path)

        def run(env: dict) -> None:
            xs = get(env).get()
            if xs:
                v = e.run(env)
                xs[k % len(xs)] = v
                env["acc"].set(mix(env["acc"].get(), hash_value(et, v)))

        inner = Block([self.hole("move_from_index", self.feed_text(f"eat_{et.key}_{self.tag}(move {path}[{ix}])"))])

        def text(ind: str) -> list[str]:
            i2 = ind + "    "
            return [
                f"{ind}if {path}.len() > 0u64 {{",
                f"{i2}let {ix} = {k}u64 % {path}.len()",
                f"{i2}{path}[{ix}] = {e.text}",
                i2 + self.feed_text(f"{self.hname(et)}({path}[{ix}])"),
                *inner.text(i2),
                f"{ind}}}",
            ]

        return [Stmt(text, run, [inner])]

    def s_closure(self, depth: int) -> list[Stmt]:
        p = self.pick("read")
        if not p:
            return []
        path, t = p
        self.closures = True
        get = self.ref(path)
        return [
            self.line(
                self.feed_text(f"cb_{self.tag}({{ => {self.hname(t)}({path}) }})"),
                lambda env: env["acc"].set(mix(env["acc"].get(), 2 * hash_value(t, get(env).get()))),
            )
        ]

    def s_call(self, depth: int) -> list[Stmt]:
        return self.call(self.r.choice(self.fns)) if self.fns else []

    def call(self, f: Fn) -> list[Stmt]:
        args: list[tuple[str, Callable[[dict], Ref]]] = []
        pre: list[Stmt] = []
        used: list[str] = []
        for mode, _, t in f.params:
            want = "write" if mode == "mut" else mode
            ps = [p for p in self.places(want, lambda u: u == t) if not any(overlaps(p[0], u) for u in used)]
            if f.closures and not self.known_bugs:
                # Blood refuses a named view passed to a function whose closure reads that
                # parameter (upstream/issues/08-ownership-false-refusals.md).
                ps = [p for p in ps if not p[0].startswith("w")]
            if ps:
                path = self.r.choice(ps)[0]
            else:
                path, s = self.bind(t, self.expr(t, 1, pure=True), "g")
                pre.append(s)
            used.append(path)
            if mode == "move":
                out = self.moved_out(path)
                args.append((f"move {path}", lambda env, out=out: Ref([out.run(env)], 0)))
            else:
                args.append((("mut " if mode == "mut" else "") + path, self.ref(path)))
        for (mode, _, _), path in zip(f.params, used):
            if mode == "move":
                self.vars[path].moved = True

        self.closures |= f.closures
        text = f"{f.name}({', '.join(['c'] + [a for a, _ in args])})"
        how, k = "", self.r.randint(0, 99)
        if f.fails:
            how = self.r.choice(["?", "?", "??", "catch"] if self.may_fail() else ["??", "catch"])
            text = {
                "?": f"{text}?",
                "??": f"({text} ?? {k}i64)",
                "catch": f"({text} catch {{ {f.fails} {{ n }} => n + {k}i64 }})",
            }[how]

        def run(env: dict) -> None:
            try:
                got = f.call(env["c"].get(), [a(env) for _, a in args])
            except Fail as e:
                if how == "?":
                    raise
                got = k if how == "??" else e.args[0] + k
            env["acc"].set(mix(env["acc"].get(), got))

        out = pre + [self.line(self.feed_text(text), run)]
        for (mode, _, t), path in zip(f.params, used):
            if mode == "mut":
                out.append(self.hole("alias_call", self.feed_text(f"two_{t.key}_{self.tag}(mut {path}, {path})")))
        return out

    def s_destructure(self, depth: int) -> list[Stmt]:
        p = self.pick("move", lambda t: t.kind == "struct")
        if not p:
            return []
        name, t = p
        names, pat = self.pattern(t.args)
        self.vars[name].moved = True
        out = self.moved_out(name)

        def run(env: dict) -> None:
            for n, x in zip(names, out.run(env)):
                if n:
                    env[n] = Ref([x], 0)

        for n, ft in zip(names, t.args):
            if n:
                self.vars[n] = Var(ft, "own")
        return [self.line(f"let {t.head} {{ {pat} }} = move {name}", run)]

    def pattern(self, fields: tuple) -> tuple[list[str | None], str]:
        """Names for each field; None for an ignored one. Linear fields are never ignored."""
        names = [
            self.fresh("b") if ft.kind == "tok" or self.r.random() < 0.7 else None for ft in fields
        ]
        return names, ", ".join(f"f{j}: {n or '_'}" for j, n in enumerate(names))

    def s_if(self, depth: int) -> list[Stmt]:
        k = self.r.randrange(INPUTS)
        n = self.r.randint(1, 3)
        (a, b), holes = self.branches([lambda: self.stmts(n, depth + 1), lambda: self.stmts(n - 1, depth + 1)])

        def text(ind: str) -> list[str]:
            return [f"{ind}if c > {k}i64 {{", *a.text(ind + "    "), f"{ind}}} else {{", *b.text(ind + "    "), f"{ind}}}"]

        return [Stmt(text, lambda env: (a if env["c"].get() > k else b).run(env), [a, b]), *holes]

    def s_loop(self, depth: int) -> list[Stmt]:
        i, k = self.fresh("i"), self.r.randint(0, 3)
        before = self.moved_set()

        def body() -> list[Stmt]:
            out = self.stmts(self.r.randint(1, 3), depth + 1)
            # The next iteration needs everything this one moved.
            for n in sorted(self.moved_set() - before):
                if n in outer:
                    out.append(self.assign_fresh(n))
            return out

        outer = set(self.vars)
        b = self.scoped(body)
        for n in before:
            self.vars[n].moved = True

        def text(ind: str) -> list[str]:
            i2 = ind + "    "
            return [f"{ind}let {i} = 0i64", f"{ind}while {i} < {k}i64 {{", f"{i2}{i} = {i} + 1i64", *b.text(i2), f"{ind}}}"]

        def run(env: dict) -> None:
            for _ in range(k):
                b.run(env)

        return [Stmt(text, run, [b])]

    def assign_fresh(self, name: str) -> Stmt:
        """Refill a moved variable without moving another one."""
        t = self.vars[name].ty
        e = self.expr(t, 1, pure=True)
        self.vars[name].moved = False
        return self.line(f"{name} = {e.text}", lambda env: env[name].set(e.run(env)))

    def s_view(self, depth: int) -> list[Stmt]:
        p = self.pick("read", lambda t: t.kind not in ("int", "slice"))
        if not p:
            return []
        path, t = p
        root = self.vars[path.split(".")[0]]
        writable = root.kind in ("own", "mut") and t.cloneable
        w, get = self.fresh("w"), self.ref(path)

        def make() -> list[Stmt]:
            self.vars[w] = Var(t, "view")
            self.locks.append(path)
            out = [self.line(f"let {w}: view {t.name} = {path}", lambda env: env.__setitem__(w, get(env)))]
            out += self.stmts(self.r.randint(1, 3), depth + 1)
            if writable:
                out.append(self.hole("write_under_view", f"{path} = {self.literal(t, 2, True).text}"))
            return out + [self.feed(w, t)]

        return [self.block(self.scoped(make))]

    def s_inline(self, depth: int) -> list[Stmt]:
        """A view or slice into the inline storage of an array."""
        p = self.pick("read", lambda t: t.kind == "arr")
        if not p:
            return []
        path, t = p
        root, et, get = path.split(".")[0], t.args[0], self.ref(path)
        whole = self.vars[root]
        w, tmp, k = self.fresh("w"), self.fresh("x"), self.r.randrange(len(t.args))
        a = self.r.randint(0, k)
        cut = self.r.random() < 0.5
        vt = slice_of(et) if cut else et
        at = f"[{a}..{k + 1}]" if cut else f"[{k}]"

        def let(env: dict) -> None:
            xs = get(env).get()
            env[w] = Ref([Span(xs, a, k + 1 - a)], 0) if cut else Ref(xs, k)

        def make() -> list[Stmt]:
            self.vars[w] = Var(vt, "cut" if cut else "view", size=k + 1 - a)
            self.locks.append(path)
            out = [self.line(f"let {w}: {vt.name if cut else 'view ' + vt.name} = {path}{at}", let)]
            out += self.stmts(self.r.randint(0, 2), depth + 1)
            if whole.kind in ("own", "mut") and whole.ty.cloneable:
                out.append(self.hole("rebind_under_view", f"{root} = {self.literal(whole.ty, 2, True).text}"))
            if whole.kind in ("own", "mut") and et.cloneable:
                out.append(self.hole("write_under_view", f"{path}[{k}] = {self.literal(et, 2, True).text}"))
            lit = self.literal(t, 1, True).text
            out.append(self.hole("view_escapes", "{", f"    let {tmp}: {t.name} = {lit}", f"    {w} = {tmp}{at}", "}"))
            return out + [self.feed(w, vt)]

        return [self.block(self.scoped(make))]

    def block(self, b: Block) -> Stmt:
        return Stmt(lambda ind: [ind + "{", *b.text(ind + "    "), ind + "}"], b.run, [b])

    def s_escape(self, depth: int) -> list[Stmt]:
        """An outer view that is re-pointed; the hole points it at a local that ends first."""
        p = self.pick("read", lambda t: t.kind in ("str", "vec", "arr"))
        if not p:
            return []
        path, t = p
        w, tmp, get = self.fresh("w"), self.fresh("x"), self.ref(path)
        e = self.literal(t, 1, True)

        def make() -> list[Stmt]:
            self.vars[w] = Var(t, "view")
            self.locks.append(path)
            return [
                self.line(f"let {w}: view {t.name} = {path}", lambda env: env.__setitem__(w, get(env))),
                self.hole("view_escapes", "{", f"    let {tmp}: {t.name} = {e.text}", f"    {w} = {tmp}", "}"),
                self.feed(w, t),
            ]

        return [self.block(self.scoped(make))]

    def match(self, t: Ty, head: str, take: Callable[[dict], object], kind: str, depth: int,
              lock: str | None = None) -> list[Stmt]:
        """`match` over an enum or option; bindings are owned or views per `kind`."""
        variants = t.args if t.kind == "enum" else (t.args, ())
        names: list[list[str | None]] = []
        pats: list[str] = []
        for i, fs in enumerate(variants):
            ns, pat = self.pattern(fs)
            names.append(ns)
            if t.kind == "opt":
                pats.append(f".Some({ns[0] or '_'})" if fs else ".None")
            else:
                pats.append(f".V{i} {{ {pat} }}" if fs else f".V{i}")

        def arm(i: int) -> list[Stmt]:
            out: list[Stmt] = []
            if lock:
                self.locks.append(lock)
            for n, ft in zip(names[i], variants[i]):
                if n and ft.kind == "tok":
                    out.append(self.line(
                        self.feed_text(f"eat_{ft.key}_{self.tag}(move {n})"),
                        lambda env, n=n: env["acc"].set(mix(env["acc"].get(), env[n].get())),
                    ))
                elif n:
                    self.vars[n] = Var(ft, kind)
                    if kind == "view" and self.named_view(head):
                        self.from_view.add(n)
            out += self.stmts(self.r.randint(0, 2), depth + 1)
            for n, ft in zip(names[i], variants[i]):
                if n and n in self.vars and not self.vars[n].moved:
                    out.append(self.feed(n, ft))
            return out + [self.line(self.feed_text(f"{i}i64"), lambda env: env["acc"].set(mix(env["acc"].get(), i)))]

        blocks, holes = self.branches([lambda i=i: arm(i) for i in range(len(variants))])

        def run(env: dict) -> None:
            v = take(env)
            i, xs = v if t.kind == "enum" else ((1, []) if v is None else (0, v))
            for j, n in enumerate(names[i]):
                if n:
                    env[n] = Ref(xs, j)
            blocks[i].run(env)

        def text(ind: str) -> list[str]:
            out = [f"{ind}match {head} {{"]
            for pat, b in zip(pats, blocks):
                out += [f"{ind}    {pat} => {{", *b.text(ind + "        "), f"{ind}    }}"]
            return out + [f"{ind}}}"]

        return [Stmt(text, run, blocks), *holes]

    def s_match_move(self, depth: int) -> list[Stmt]:
        p = self.pick("move", lambda t: t.kind in ("enum", "opt"))
        if not p:
            return []
        self.vars[p[0]].moved = True
        return self.match(p[1], f"move {p[0]}", self.moved_out(p[0]).run, "own", depth)

    def s_match_view(self, depth: int) -> list[Stmt]:
        p = self.pick("read", lambda t: t.kind in ("enum", "opt"))
        # Blood refuses the last match on an owned local while a view of it is live, although
        # both only read (docs/research-experiments.md, R02). Skip it so it can't mask others.
        if not p or (not self.known_bugs and any(overlaps(p[0], k) for k in self.locks)):
            return []
        get = self.ref(p[0])
        return self.match(p[1], p[0], lambda env: get(env).get(), "view", depth, lock=p[0])

    def s_linear(self, depth: int) -> list[Stmt]:
        """Build a value that must be consumed, moving locals into it, and consume it."""
        t = self.r.choice(self.linear)
        name = self.fresh("l")
        e = self.expr(t, 0)
        let = self.line(f"let {name}: {t.name} = {e.text}", lambda env: env.__setitem__(name, Ref([e.run(env)], 0)))
        return [let, *self.match(t, f"move {name}", self.moved_out(name).run, "own", depth)]

    def s_defer(self, depth: int) -> list[Stmt]:
        k = self.r.randint(1, 99)
        word, word2, word3 = (
            self.r.choice(["defer", "errdefer"]) if self.fail_to else "defer" for _ in range(3)
        )

        def make() -> list[Stmt]:
            p = self.pick("write", lambda t: t == vec(INT))
            def bump(word: str, k: int) -> Stmt:
                s = self.line(
                    f"{word} {{ {self.feed_text(f'{k}i64')} }}",
                    lambda env: env["acc"].set(mix(env["acc"].get(), k)),
                )
                s.deferred = word
                return s

            out = [bump(word, k), bump(word3, k + 1)]  # both feed acc, so their order shows
            if p and p[0].split(".")[0] in outer:
                self.pins.append(p[0].split(".")[0])
                get = self.ref(p[0])
                out.append(Stmt(lambda ind: [f"{ind}{word2} {{ {p[0]}.push({k}i64) }}"],
                                lambda env: get(env).get().append(k), deferred=word2))
            out += self.stmts(self.r.randint(1, 3), depth + 1)
            return out + (self.s_fail(depth) if self.r.random() < 0.5 else [])

        outer = set(self.vars)
        return [self.block(self.scoped(make))]

    def s_return(self, depth: int) -> list[Stmt]:
        if depth == 0 or not self.can_return or self.empty_mut():
            return []
        k = self.r.randrange(INPUTS)

        def run(env: dict) -> None:
            if env["c"].get() == k:
                raise Return(env["acc"].get())

        return [self.line(f"if c == {k}i64 {{ return acc }}", run)]

    # generics

    def s_generic(self, depth: int) -> list[Stmt]:
        return self.r.choice([self.g_flip, self.g_pick, self.g_put, self.g_dup, self.g_gate])()

    def g_flip(self) -> list[Stmt]:
        p = self.pick("move", lambda t: t.head == f"Pair_{self.tag}")
        if not p:
            return []
        name, t = p
        self.vars[name].moved = True
        out = self.moved_out(name)
        e = Expr(f"flip_{self.tag}(move {name})", lambda env: out.run(env)[::-1])
        return [self.bind(self.pair(t.args[1], t.args[0]), e)[1]]

    def g_pick(self) -> list[Stmt]:
        t = self.owned_type()
        a, b = self.expr(t, 1), self.expr(t, 1)

        def run(env: dict):
            x, y = a.run(env), b.run(env)
            return x if env["c"].get() > 1 else y

        return [self.bind(t, Expr(f"pick_{self.tag}<{t.name}>(c, {a.text}, {b.text})", run))[1]]

    def g_put(self) -> list[Stmt]:
        p = self.pick("write", lambda t: t.kind == "vec")
        if not p:
            return []
        path, t = p
        e = self.literal(t.args[0], 1, True) if self.r.random() < 0.5 else None
        if e is None:  # move a whole variable in
            q = [x for x in self.places("move", lambda u: u == t.args[0]) if not overlaps(x[0], path)]
            if not q:
                return []
            name = self.r.choice(q)[0]
            self.vars[name].moved = True
            e = self.moved_out(name)
        get = self.ref(path)

        def run(env: dict) -> None:
            v = e.run(env)
            xs = get(env).get()
            xs.append(v)
            env["acc"].set(mix(env["acc"].get(), len(xs)))

        return [self.line(self.feed_text(f"put_{self.tag}<{t.args[0].name}>(mut {path}, {e.text})"), run)]

    def g_dup(self) -> list[Stmt]:
        ok = [t.args[0] for t in self.types if t.kind == "vec" and t.cloneable]
        p = self.pick("read", lambda t: t in ok)
        # anomalyco/blood#1610: a named view can't be passed to a function that clones it.
        if not p or (self.named_view(p[0]) and not self.known_bugs):
            return []
        get = self.ref(p[0])
        e = Expr(f"dup_{self.tag}<{p[1].name}>({p[0]})", lambda env: [copy.deepcopy(get(env).get()) for _ in range(2)])
        return [self.bind(vec(p[1]), e)[1]]

    def g_gate(self) -> list[Stmt]:
        """Hand an owned value to a generic function that may fail while holding it."""
        t, k = self.owned_type(), self.r.randrange(INPUTS)
        raises = self.may_fail() and self.r.random() < 0.6
        e = self.expr(t, 1)
        raises = raises and self.may_fail()  # the argument may have emptied a `mut` parameter
        other = None if raises else self.literal(t, 1, True)
        call = f"gate_{self.tag}<{t.name}>(c, {k}i64, {e.text})"

        def run(env: dict):
            v = e.run(env)
            if env["c"].get() != k:
                return v
            if raises:
                raise Fail(k)
            return other.run(env)

        return [self.bind(t, Expr(f"{call}?" if raises else f"{call} ?? {other.text}", run))[1]]

    # arenas

    def free_slices(self) -> list[str]:
        return [
            n for n, v in self.vars.items()
            if v.kind in ("arena", "cut") and not any(overlaps(n, k) for k in self.locks)
        ]

    def s_slice_write(self, depth: int) -> list[Stmt]:
        names = [n for n in self.free_slices() if self.vars[n].size and self.vars[n].kind == "arena"]
        if not names:
            return []
        name = self.r.choice(names)
        v, et = self.vars[name], self.vars[name].ty.args[0]
        if self.r.random() < 0.3:
            e = self.literal(et, 1, True)

            def fill(env: dict) -> None:
                for i in range(v.size):
                    env[name].get()[i] = e.run(env)
                env["acc"].set(mix(env["acc"].get(), v.size))

            return [self.line(self.feed_text(f"fill_{self.tag}<{et.name}>(mut {name}, {e.text})"), fill)]
        k, e = self.r.randrange(v.size), self.expr(et, 1)

        def run(env: dict) -> None:
            x = e.run(env)
            env[name].get()[k] = x

        return [self.line(f"{name}[{k}] = {e.text}", run)]

    def s_arena(self, depth: int) -> list[Stmt]:
        """A slice in its own arena; its elements may own memory the arena has to release."""
        et = self.r.choice([t for t in self.types if t.cloneable])
        st = Ty("slice", f"[{et.name}]", (et,))
        self.help(st)
        name, n = self.fresh("s"), self.r.randint(0, 4)
        e, esc = self.expr(et, 1, pure=True), self.fresh("s")
        new = f"std.slice.new<{et.name}>"

        def let(env: dict) -> None:
            v = e.run(env)
            env[name] = Ref([Span([copy.deepcopy(v) for _ in range(n)], 0, n)], 0)

        def make() -> list[Stmt]:
            self.vars[name] = Var(st, "arena", size=n)
            out = [self.line(f"let {name}: {st.name} = {new}({n}u64, {e.text})", let)]
            if self.r.random() < 0.5:  # read the slice during cleanup, just before it is released
                last = self.feed(name, st)
                word = self.r.choice(["defer", "errdefer"]) if self.fail_to else "defer"
                out.append(Stmt(lambda ind: [f"{ind}{word} {{ {last.text('')[0]} }}"], last.run, deferred=word))
            for _ in range(self.r.randint(1, 3)):
                part = self.r.choice([self.s_slice_write, self.s_cut, lambda d: self.stmts(1, d + 1)])
                out += part(depth)
            if self.r.random() < 0.4:
                out += self.s_fail(depth)
            return out + [self.feed(name, st)]

        lit = self.literal(et, 2, True).text  # before the block, where the hole goes
        b = self.scoped(make)
        leak = self.hole(
            "arena_escape",
            f"let {esc}: {st.name} = provide {{ std.mem.Arena }} {{ {new}(2u64, {lit}) }}",
            self.feed_text(f"{self.hname(st)}({esc})"),
        )
        block = Stmt(lambda ind: [f"{ind}provide {{ std.mem.Arena }} {{", *b.text(ind + "    "), ind + "}"], b.run, [b])
        return [leak, block]

    def s_cut(self, depth: int) -> list[Stmt]:
        """A sub-slice, which locks the slice it came from while it is live."""
        names = self.free_slices()
        if not names:
            return []
        name = self.r.choice(names)
        v, cut = self.vars[name], self.fresh("s")
        a = self.r.randint(0, v.size)
        b = self.r.randint(a, v.size)

        def make() -> list[Stmt]:
            self.vars[cut] = Var(v.ty, "cut", size=b - a)
            self.locks.append(name)
            out = [self.line(
                f"let {cut}: {v.ty.name} = {name}[{a}..{b}]",
                lambda env: env.__setitem__(cut, Ref([env[name].get().cut(a, b)], 0)),
            )]
            out += self.stmts(self.r.randint(0, 2), depth + 1)
            if b > a:
                lit = self.literal(v.ty.args[0], 2, True).text
                out.append(self.hole("write_through_cut", f"{cut}[0] = {lit}"))
            if v.size and v.kind == "arena":
                lit = self.literal(v.ty.args[0], 2, True).text
                out.append(self.hole("write_under_view", f"{name}[{self.r.randrange(v.size)}] = {lit}"))
            return out + [self.feed(cut, v.ty)]

        return [self.block(self.scoped(make))]

    # holders: values that keep views of other values

    def source(self, ft: Ty, pre: list[Stmt], fresh: bool) -> tuple[str, str, Callable[[dict], object]]:
        """(place, text, value) for a view or slice field; may bind a new owner in `pre`."""
        owner = ft.args[0] if ft.kind == "view" else vec(ft.args[0])
        base = ft.args[0]
        ps = [] if fresh else self.places(
            "read", lambda t: t in (owner, ft) or (t.kind == "arr" and t.args[0] == base)
        )
        if self.only is not None and not fresh:
            ps = [p for p in ps if p[0].split(".")[0] in self.only]
            if not ps:
                raise NoSource
        path, found = self.r.choice(ps) if ps else (None, owner)
        if path is None:
            path, s = self.bind(owner, self.literal(owner, 1, True))
            pre.append(s)
        get = self.ref(path)
        if ft.kind == "view" and found != owner:
            k = self.r.randrange(len(found.args))
            return path, f"{path}[{k}]", lambda env: Ref(get(env).get(), k)
        if ft.kind == "view":
            return path, path, get
        return path, f"{path}[..]", lambda env: get(env).get()

    def holder_value(self, t: Ty, pre: list[Stmt], fresh: bool = False):
        """A value of holder type `t` and, per field, the place it keeps a view of."""
        i = self.r.randrange(len(t.args)) if t.kind == "enum" else 0
        fs = t.args[i] if t.kind == "enum" else t.args
        texts, gets, held = [], [], {}
        for j, ft in enumerate(fs):
            if ft.kind == "int":
                e = self.literal(INT, 1, True)
                texts.append(e.text)
                gets.append(e.run)
            else:
                path, text, get = self.source(ft, pre, fresh)
                held[j] = [path]
                texts.append(text)
                gets.append(get)
        inner = ", ".join(f"f{j}: {x}" for j, x in enumerate(texts))
        if t.kind == "enum":
            return Expr(f"{t.name}.V{i} {{ {inner} }}", lambda env: (i, [g(env) for g in gets])), held
        named_view = any(self.named_view(x) for x in texts)  # anomalyco/blood#1610
        made = self.r.random() < 0.4 and not named_view
        text = f"mk_{t.key}({', '.join(texts)})" if made else f"{t.name} {{ {inner} }}"
        return Expr(text, lambda env: [g(env) for g in gets]), held

    def s_holder(self, depth: int) -> list[Stmt]:
        t, k = self.r.choice(self.holders), self.fresh("k")
        held: dict[int, list[str]] = {}
        last = ""
        # Locals declared after a `defer` are gone when it runs, so once one reads the holder,
        # the holder may only view what was declared before it.
        early: set[str] | None = None
        # Blood wrongly refuses a direct field write when the holder ever views something
        # declared after it. Once a `mut` call stored a `mut` parameter, it also refuses a second
        # such call, and rebinding under a getter's view. See upstream/issues/08-ownership-false-refusals.md.
        direct, stored = self.r.random() < 0.5, False

        def limited(make: Callable[[], object]):
            outer, self.only = self.only, early
            try:
                return make()
            except NoSource:
                return None
            finally:
                self.only = outer

        def keep(new: dict[int, list[str]], replace: bool) -> None:
            if replace:
                held.clear()
            for j, ps in new.items():
                held[j] = held.get(j, []) + ps
                self.locks.extend(ps)

        def rebind() -> list[Stmt]:
            nonlocal last
            pre: list[Stmt] = []
            got = limited(lambda: self.holder_value(t, pre))
            if got is None:
                return []
            e, new = got
            last = e.text
            cond, c = self.r.random() < 0.4, self.r.randrange(INPUTS)
            keep(new, not cond)

            def run(env: dict) -> None:
                if not cond or env["c"].get() > c:
                    env[k] = Ref([e.run(env)], 0)

            text = f"{k} = {e.text}"
            return [*pre, self.line(f"if c > {c}i64 {{ {text} }}" if cond else text, run)]

        def whole() -> list[Stmt]:
            """A view of the holder itself: the holder can't be rebound while it is live."""
            w = self.fresh("w")
            text = f"whole_{t.key}({k})" if self.r.random() < 0.5 else k
            return [self.block(Block([
                self.line(f"let {w}: view {t.name} = {text}", lambda env: env.__setitem__(w, env[k])),
                *self.scoped(lambda: self.stmts(self.r.randint(0, 2), depth + 1)).stmts,
                self.hole("rebind_under_view", f"{k} = {last}"),
                self.feed(w, t),
            ]))]

        def stash() -> list[Stmt]:
            """A view of the holder kept in another struct, usually by a `mut` call."""
            return [self.block(self.scoped(stashed))]

        def stashed() -> list[Stmt]:
            call, out = self.r.random() < 0.7, []
            # Blood wrongly keeps the owners locked after such a call, so a call gets a holder
            # and owners of its own that end with this block and that nothing else uses. See
            # upstream/issues/08-ownership-false-refusals.md.
            fresh = call and not self.known_bugs
            before = set(self.vars)

            def holder() -> tuple[str, Expr] | None:
                got = limited(lambda: self.holder_value(t, out, fresh))
                if got is None:
                    return None
                name, (e, new) = self.fresh("k"), got
                self.locks.extend(p for ps in new.values() for p in ps)
                out.append(self.line(
                    f"let {name}: {t.name} = {e.text}", lambda env: env.__setitem__(name, Ref([e.run(env)], 0))
                ))
                return name, e

            first = holder()
            kept = holder() if fresh else (k, Expr(last, lambda env: None))
            if first is None or kept is None:
                return []
            held_by, again = kept[0], kept[1].text
            o, tmp, n = self.fresh("o"), self.fresh("k"), self.r.randint(0, 99)

            def put(x: str) -> str:
                return f"stash_{t.key}(mut {o}, {x})" if call else f"{o}.f0 = {x}"

            owners = {n: v for n, v in self.vars.items() if n not in before} if fresh else {}
            self.vars = {n: v for n, v in self.vars.items() if n not in owners}
            inner = self.scoped(lambda: self.stmts(self.r.randint(0, 2), depth + 1)).stmts
            self.vars.update(owners)
            return [
                *out,
                self.line(
                    f"let {o}: Out_{t.key} = Out_{t.key} {{ f0: {first[0]}, f1: {n}i64 }}",
                    lambda env: env.__setitem__(o, Ref([[env[first[0]], n]], 0)),
                ),
                self.line(put(held_by), lambda env: env[o].get().__setitem__(0, env[held_by])),
                *inner,
                self.hole("rebind_under_view", f"{held_by} = {again}"),
                self.hole("view_escapes", "{", f"    let {tmp}: {t.name} = {again}", f"    {put(tmp)}", "}"),
                self.line(
                    self.feed_text(f"{self.hname(t)}({o}.f0)"),
                    lambda env: env["acc"].set(mix(env["acc"].get(), hash_value(t, env[o].get()[0].get()))),
                ),
            ]

        def views() -> list[int]:
            return [j for j, ft in enumerate(t.args) if ft.kind == "view"] if t.kind == "struct" else []

        def take() -> list[Stmt]:
            """Copy a view out of the holder; it outlives rebinding the holder."""
            if not views():
                return []
            j, w = self.r.choice(views()), self.fresh("w")
            base = t.args[j].args[0]
            getter = self.r.random() < 0.5 and (self.known_bugs or not stored)
            text = f"get{j}_{t.key}({k})" if getter else f"{k}.f{j}"
            out = [self.line(
                f"let {w}: view {base.name} = {text}", lambda env: env.__setitem__(w, env[k].get()[j])
            )]
            self.vars[w] = Var(base, "view")
            return [*out, *rebind(), self.feed(w, base)]

        def put() -> list[Stmt]:
            """Point one field somewhere else, directly or through a `mut` call."""
            nonlocal stored
            if not views():
                return []
            j, pre = self.r.choice(views()), []
            got = limited(lambda: self.source(t.args[j], pre, False))
            if got is None:
                return []
            path, text, get = got
            call = not direct or self.r.random() < 0.5
            if call and (self.named_view(path) or stored) and not self.known_bugs:
                return []
            held[j] = [path]
            self.locks.append(path)
            stored = stored or call
            line = f"put{j}_{t.key}(mut {k}, {text})" if call else f"{k}.f{j} = {text}"
            return [*pre, self.line(line, lambda env: env[k].get().__setitem__(j, get(env)))]

        def make() -> list[Stmt]:
            nonlocal last, early
            outer, self.only = self.only, None
            try:
                return fill()
            finally:
                self.only = outer

        def fill() -> list[Stmt]:
            nonlocal last, early
            out: list[Stmt] = []
            word = ""
            e, new = self.holder_value(t, out)
            last = e.text
            keep(new, True)
            if direct and not self.known_bugs:
                early = set(self.vars)
            out.append(self.line(
                f"let {k}: {t.name} = {e.text}", lambda env: env.__setitem__(k, Ref([e.run(env)], 0))
            ))
            if self.r.random() < 0.3:
                use = self.feed(k, t)
                word = self.r.choice(["defer", "errdefer"]) if self.fail_to else "defer"
                out.append(Stmt(lambda ind: [f"{ind}{word} {{ {use.text('')[0]} }}"], use.run, deferred=word))
                early = early or set(self.vars)
            for _ in range(self.r.randint(1, 4)):
                out += self.r.choice([
                    rebind, rebind, whole, stash, stash, take, put, lambda: [self.feed(k, t)],
                    lambda: self.stmts(1, depth + 1),
                ])()
            writable = [
                (p, u) for ps in held.values() for p in ps for q, u in self.places("read", lambda u: u.cloneable)
                if p == q and self.vars[p.split(".")[0]].kind in ("own", "mut")
            ]
            if writable:
                p, u = self.r.choice(writable)
                out.append(self.hole("write_under_view", f"{p} = {self.literal(u, 2, True).text}"))
            short: list[Stmt] = []
            e2, new2 = self.holder_value(t, short, fresh=True)
            if new2:
                lines = [ln for s in short for ln in s.text("    ")]
                out.append(self.hole("view_escapes", "{", *lines, f"    {k} = {e2.text}", "}"))
                if word == "defer":
                    out.append(self.hole("view_escapes", *(ln.strip() for ln in lines), f"{k} = {e2.text}"))
            return out + [self.feed(k, t)]

        return [self.block(self.scoped(make))]

    # failures

    def empty_mut(self) -> bool:
        return any(v.moved and v.kind == "mut" for v in self.vars.values())

    def may_fail(self) -> bool:
        return self.fail_to == "catch" or (self.fail_to == "caller" and not self.empty_mut())

    def fail_text(self, k: int) -> str:
        return f"if c == {k}i64 {{ fail Bad_{self.tag} {{ n: acc }} }}"

    def s_fail(self, depth: int) -> list[Stmt]:
        k = self.r.randrange(INPUTS)
        if not self.fail_to:
            return []
        if not self.may_fail():
            sure = any(v.moved and v.kind == "mut" and n not in self.unsure for n, v in self.vars.items())
            return [self.hole("mut_empty_on_fail", self.fail_text(k))] if sure else []

        def run(env: dict) -> None:
            if env["c"].get() == k:
                raise Fail(env["acc"].get())

        tok, name = self.tok, self.fresh("l")
        leak = self.hole(
            "linear_leak_on_fail",
            f"let {name}: {tok.name} = {tok.name} {{ n: 1i64 }}",
            self.fail_text(k),
            self.feed_text(f"eat_{tok.key}_{self.tag}(move {name})"),
        )
        return [leak, self.line(self.fail_text(k), run)]

    def s_try(self, depth: int) -> list[Stmt]:
        before, ever = self.moved_set(), {n for n, v in self.vars.items() if v.ever}
        for v in self.vars.values():
            v.ever = v.moved
        outer_fail, self.fail_to = self.fail_to, "catch"

        def body() -> list[Stmt]:
            return [
                *self.stmts(self.r.randint(1, 3), depth + 1),
                *self.s_fail(depth),
                *self.stmts(self.r.randint(0, 2), depth + 1),
            ]

        b = self.scoped(body)
        self.fail_to = outer_fail
        done = self.moved_set()
        # A failure can arrive from anywhere in the body, so assume the worst.
        risky = {n for n, v in self.vars.items() if v.ever}
        self.unsure |= risky
        for n in risky:
            self.vars[n].moved = True
        n_ = self.fresh("n")

        def handler() -> list[Stmt]:
            got = self.line(
                self.feed_text(n_), lambda env: env["acc"].set(mix(env["acc"].get(), env[n_].get()))
            )
            return [got, *self.stmts(self.r.randint(0, 2), depth + 1)]

        h = self.scoped(handler)
        caught = self.moved_set()
        for n, v in self.vars.items():
            v.moved = n in done | caught
            v.ever = v.ever or n in ever
        holes = [
            self.hole("maybe_moved", self.feed_text(f"{self.hname(self.vars[n].ty)}({n})"))
            for n in sorted(caught - before - done - self.unsure)[:1]
        ]

        def run(env: dict) -> None:
            try:
                b.run(env)
            except Fail as e:
                env[n_] = Ref([e.args[0]], 0)
                h.run(env)

        def text(ind: str) -> list[str]:
            i2 = ind + "    "
            return [
                f"{ind}try {{", *b.text(i2), f"{ind}}} catch {{",
                f"{i2}Bad_{self.tag} {{ n: {n_} }} => {{", *h.text(i2 + "    "), f"{i2}}}", f"{ind}}}",
            ]

        return [Stmt(text, run, [b, h]), *holes]

    def s_mut_closure(self, depth: int) -> list[Stmt]:
        """A closure, called twice, that changes what it captures; it may also fail."""
        self.closures = True
        fallible = self.may_fail() and self.r.random() < 0.6
        saved = self.fail_to, self.can_return
        self.fail_to, self.can_return = "catch" if fallible else "", False

        def body() -> list[Stmt]:
            self.pins += list(self.vars)  # a closure cannot move what it captures
            # Writing one field from a closure conflicts with a view of any other field.
            self.locks += [k.split(".")[0] for k in self.locks]
            out = self.stmts(self.r.randint(1, 3), depth + 1)
            if fallible:
                out = self.s_fail(depth) + out if self.r.random() < 0.5 else out + self.s_fail(depth)
            return out

        b = self.scoped(body)
        self.fail_to, self.can_return = saved
        x = self.fresh("r")

        def run(env: dict) -> None:
            total = 0
            for _ in range(2):
                b.run(env)
                total += env["acc"].get()
            env["acc"].set(mix(env["acc"].get(), total))

        def text(ind: str) -> list[str]:
            i2 = ind + "    "
            head, tail = (f"cbf_{self.tag}", "?") if fallible else (f"cb_{self.tag}", "")
            return [f"{ind}let {x} = {head}({{ =>", *b.text(i2), f"{i2}acc", f"{ind}}}){tail}", ind + self.feed_text(x)]

        return [Stmt(text, run, [b])]

    # whole program

    def make_fn(self, i: int) -> None:
        self.reset()
        params = []
        for _ in range(self.r.randint(1, 3)):
            mode, t, n = self.r.choice(["read", "mut", "mut", "move"]), self.owned_type(), self.fresh("p")
            params.append((mode, n, t))
            self.vars[n] = Var(t, {"read": "read", "mut": "mut", "move": "own"}[mode])
        fails = f"Bad_{self.tag}" if self.r.random() < 0.6 else ""
        self.fail_to = "caller" if fails else ""
        body = self.stmts(self.r.randint(1, 3), 1) + self.s_fail(1) + self.stmts(self.r.randint(1, 3), 1)
        for mode, n, t in params:
            if mode == "read":
                body.append(self.hole("move_read_param", self.feed_text(f"eat_{t.key}_{self.tag}(move {n})")))
            elif mode == "mut":
                if self.vars[n].moved:
                    body.append(self.assign_fresh(n))
                body.append(self.hole("mut_left_empty", self.feed_text(f"eat_{t.key}_{self.tag}(move {n})")))
        self.fns.append(Fn(f"f{i}_{self.tag}", params, Block(body), fails, self.closures))

    def make(self) -> Program:
        self.make_types()
        for i in range(self.r.randint(1, 3)):
            self.make_fn(i)
        self.reset()
        body = [s for _ in range(3) for s in self.s_let(0)]
        body += self.stmts(self.r.randint(6, 14), 0)
        for f in self.fns:  # Blood only checks functions that a test reaches
            body += self.call(f)
        body += [self.feed(n, v.ty) for n, v in self.vars.items() if not v.moved]
        self.fns.append(Fn(f"main_{self.tag}", [], Block(body)))
        return Program(self.tag, self.decls, self.fns)


def generate(seed: int, tag: str, known_bugs: bool = False) -> Program:
    """`known_bugs` also emits shapes that Blood is known to refuse wrongly."""
    return Gen(seed, tag, known_bugs).make()
