#!/usr/bin/env python3
"""R02 GPU lanes: differential fuzzing of Blood compute kernels.

tools/blood_fuzz.py compares Blood's VM, -O0, -O3 and ASan on host programs.
This module adds the GPU backends: it generates small, valid, terminating
compute kernels inside the subset the GPU targets support, computes the
expected output with an independent Python model, and compares the device
output bit for bit.

Subset: i32/u32/i64/u64 arithmetic with @overflow(wrap), shifts by masked
amounts, bitwise ops, signed/unsigned comparisons, casts, bounded while loops,
if/else branches, and in-bounds buffer reads with each work item writing only
its own output slot. No floats yet (integer results are exact, so a mismatch is
a real disagreement rather than a rounding question), no division or remainder
(their behaviour on negative operands is the kind of thing Blood may leave
undefined), and no shift amount that reaches the operand width (poison in LLVM).

The model implements the semantics Blood itself shows on the CPU for these
operations: wrapping add/sub/mul/neg, widening casts that extend by the
source's signedness, truncating i64->i32 and u64->u32 casts, bitcast same-width casts,
arithmetic >> on signed types and logical >> on unsigned ones, signed <, <=, >,
>= on i32/i64 and unsigned on u32/u64. `--ops` re-checks every one of those
claims against a real device before a campaign trusts it.

Lanes (both opt-in; nothing here runs unless asked):

  spv  SPIR-V on a Vulkan device, Mesa lavapipe first (CPU, no GPU lock).
  hip  AMDGCN on a HIP device (gfx1151 here), inside the GPU lock.

A missing device, ICD, compiler or runner is reported as SKIPPED, never as a
pass. `--self-test` proves each lane can fail: a wrong expected value, an
unwritten output slot, a write past the end of the output and each seeded
miscompile in FAULTS must all be caught before a campaign counts anything.

Loop bounds, conditions and most operands depend on loaded data and every
top-level local is folded into the stored word. Without that the optimizer
deletes the code under test and every kernel passes; a campaign therefore also
reports how many compiled kernels still contain a loop and a branch.

Device ABI, shared with tools/spv_kernel_run.c and tools/hip_kernel_run.cpp:

    @kernel("k_fuzz_N") pub fn k_fuzz_N(a: u64, out: u64, n: i32)

    a       input i32 words, read at a masked in-bounds index
    out     output i32 words, the work item at gid writes out[gid] and nothing else
    n       the word count, also the dispatch's live-work-item bound

Every buffer carries a guard band and the output payload starts as 0x7fc0dead,
so an unwritten slot and a write past the end are both visible.
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

POISON = 0x7FC0DEAD
GUARD_WORDS = 64
LOCAL_SIZE = 64
WORD_SIZES = (32, 64, 128)
BLOOD_DEFAULT = os.path.expanduser("~/.blood/bin/blood")
GPU_LOCK_DEFAULT = "/tmp/vein-gpu.lock"

WIDTH = {"i32": 32, "u32": 32, "i64": 64, "u64": 64}
MASK = {32: 0xFFFFFFFF, 64: 0xFFFFFFFFFFFFFFFF}
SIGNED = ("i32", "i64")
INTS = ("i32", "u32", "i64", "u64")

EDGE_BITS = {
    "i32": (0, 1, 2, 3, 7, 0xFFFFFFFF, 0x7FFFFFFF, 0x80000000, 0x80000001, 0x55555555),
    "u32": (0, 1, 2, 3, 7, 0xFFFFFFFF, 0x7FFFFFFF, 0x80000000, 0xAAAAAAAA, 0x55555555),
    "i64": (0, 1, 2, 3, 7, 0xFFFFFFFFFFFFFFFF, 0x7FFFFFFFFFFFFFFF, 0x8000000000000000,
            0x5555555555555555),
    "u64": (0, 1, 2, 3, 7, 0xFFFFFFFFFFFFFFFF, 0x7FFFFFFFFFFFFFFF, 0x8000000000000000,
            0xAAAAAAAAAAAAAAAA, 0x5555555555555555),
}

BIN_TEXT = {
    "add": "+", "sub": "-", "mul": "*", "and": "&", "or": "|", "xor": "^",
    "shl": "<<", "shr": ">>", "lt": "<", "le": "<=", "gt": ">", "ge": ">=",
    "eq": "==", "ne": "!=",
}
ARITH_OPS = ("add", "sub", "mul")
BITWISE_OPS = ("and", "or", "xor")
SHIFT_OPS = ("shl", "shr")
CMP_OPS = ("lt", "le", "gt", "ge", "eq", "ne")


def signed_bits(bits: int, width: int) -> int:
    """The signed value a two's-complement bit pattern denotes."""
    mask = MASK[width]
    bits &= mask
    return bits - (1 << width) if bits >= (1 << (width - 1)) else bits


def literal(ty: str, bits: int) -> str:
    """A Blood literal for a canonical bit pattern of type `ty`."""
    width = WIDTH[ty]
    mask = MASK[width]
    bits &= mask
    if ty in SIGNED:
        value = signed_bits(bits, width)
        if value == -(1 << (width - 1)):
            # -2147483648i32 does not parse, so the minimum is a bitcast of the
            # unsigned literal of the same width. Spelling it any other way would
            # let the emitted source disagree with the model.
            return f"({1 << (width - 1)}u{width}).to_{ty}()"
        if value < 0:
            return f"(-{-value}{ty})"  # never let `a - -1i32` reach the parser
        return f"{value}{ty}"
    return f"{bits}{ty}"


class Node:
    """A typed expression that can emit Blood source and evaluate itself."""

    ty: str
    inline = True

    def blood(self) -> str:  # pragma: no cover - overridden
        raise NotImplementedError

    def value(self, env: "Env") -> int:  # pragma: no cover - overridden
        raise NotImplementedError


# env holds the model's view of the kernel's locals: "a" is the input word
# list, "gid" the work item index, and every `let` bound name after that.
Env = dict


@dataclass(frozen=True)
class Const(Node):
    ty: str
    bits: int

    def blood(self) -> str:
        return literal(self.ty, self.bits)

    def value(self, env: Env) -> int:
        return self.bits & MASK[WIDTH[self.ty]]


@dataclass(frozen=True)
class Ref(Node):
    """A reference to a bound local, e.g. a loaded value or a loop counter."""

    name: str
    ty: str

    def blood(self) -> str:
        return self.name

    def value(self, env: Env) -> int:
        return env[self.name] & MASK[WIDTH[self.ty]]


@dataclass(frozen=True)
class Load(Node):
    """std.gpu.ld_i32(a, index); the index must be in bounds by construction."""

    index: Node
    ty: str = "i32"

    def blood(self) -> str:
        return f"std.gpu.ld_i32(a, {self.index.blood()})"

    def value(self, env: Env) -> int:
        words = env["a"]
        index = self.index.value(env)
        if not 0 <= index < len(words):
            raise AssertionError(f"model read a[{index}] outside 0..{len(words)}")
        return words[index] & 0xFFFFFFFF


@dataclass(frozen=True)
class Un(Node):
    """neg emits (0 - x); not emits x ^ all-ones, so both wrap by construction."""

    op: str
    inner: Node
    ty: str

    def blood(self) -> str:
        if self.op == "neg":
            return f"(0{self.ty} - {self.inner.blood()})"
        return f"({self.inner.blood()} ^ {literal(self.ty, MASK[WIDTH[self.ty]])})"

    def value(self, env: Env) -> int:
        width = WIDTH[self.ty]
        mask = MASK[width]
        x = self.inner.value(env)
        if self.op == "neg":
            return (-x) & mask
        return (x ^ mask) & mask


@dataclass(frozen=True)
class Bin(Node):
    op: str
    left: Node
    right: Node
    ty: str

    def blood(self) -> str:
        right = self.right.blood()
        if self.op in ("shl", "shr"):
            # A shift amount at or past the operand width is poison in LLVM, so
            # the source masks it exactly the way the model does.
            width = WIDTH[self.left.ty]
            right = f"({right} & {literal(self.right.ty, width - 1)})"
        return f"({self.left.blood()} {BIN_TEXT[self.op]} {right})"

    def value(self, env: Env) -> int:
        a = self.left.value(env)
        b = self.right.value(env)
        width = WIDTH[self.left.ty]
        mask = MASK[width]
        signed = self.left.ty in SIGNED
        if self.op == "add":
            return (a + b) & mask
        if self.op == "sub":
            return (a - b) & mask
        if self.op == "mul":
            return (a * b) & mask
        if self.op == "and":
            return a & b
        if self.op == "or":
            return a | b
        if self.op == "xor":
            return a ^ b
        if self.op == "shl":
            return (a << (b & (width - 1))) & mask
        if self.op == "shr":
            amount = b & (width - 1)
            if signed:
                return (signed_bits(a, width) >> amount) & mask
            return a >> amount
        if self.op == "eq":
            return 1 if a == b else 0
        if self.op == "ne":
            return 1 if a != b else 0
        sa, sb = (signed_bits(a, width), signed_bits(b, width)) if signed else (a, b)
        if self.op == "lt":
            return 1 if sa < sb else 0
        if self.op == "le":
            return 1 if sa <= sb else 0
        if self.op == "gt":
            return 1 if sa > sb else 0
        if self.op == "ge":
            return 1 if sa >= sb else 0
        raise AssertionError(f"unknown binop {self.op}")


@dataclass(frozen=True)
class Cast(Node):
    """Widen with sign/zero extension, narrow by truncation, same width bitcast."""

    ty: str
    inner: Node

    def blood(self) -> str:
        if self.ty == self.inner.ty:
            return self.inner.blood()  # Blood refuses `.to_i32()` on an i32
        return f"({self.inner.blood()}).to_{self.ty}()"

    def value(self, env: Env) -> int:
        src_width = WIDTH[self.inner.ty]
        dst_width = WIDTH[self.ty]
        bits = self.inner.value(env)
        if dst_width > src_width:
            if self.inner.ty in SIGNED:
                return signed_bits(bits, src_width) & MASK[dst_width]
            return bits & MASK[dst_width]
        if dst_width < src_width:
            return bits & MASK[dst_width]
        return bits & MASK[dst_width]


@dataclass(frozen=True)
class IfExpr(Node):
    """if/else as a value. Only valid as a statement's right-hand side."""

    ty: str
    cond: Node
    then: Node
    other: Node
    inline = False

    def blood(self) -> str:
        return (f"if {self.cond.blood()} {{ {self.then.blood()} }} "
                f"else {{ {self.other.blood()} }}")

    def value(self, env: Env) -> int:
        return self.then.value(env) if self.cond.value(env) else self.other.value(env)


class Stmt:
    """A statement that emits Blood lines and runs in the model."""

    def emit(self) -> list[str]:  # pragma: no cover - overridden
        raise NotImplementedError

    def run(self, env: Env) -> None:  # pragma: no cover - overridden
        raise NotImplementedError


@dataclass
class Let(Stmt):
    name: str
    ty: str
    expr: Node

    def emit(self) -> list[str]:
        return [f"let {self.name}: {self.ty} = {self.expr.blood()}"]

    def run(self, env: Env) -> None:
        env[self.name] = self.expr.value(env)


@dataclass
class Assign(Stmt):
    name: str
    expr: Node

    def emit(self) -> list[str]:
        return [f"{self.name} = {self.expr.blood()}"]

    def run(self, env: Env) -> None:
        env[self.name] = self.expr.value(env)


@dataclass
class If(Stmt):
    """if cond { then } else { other }, over locals declared before it."""

    cond: Node
    then: list[Stmt]
    other: list[Stmt]

    def emit(self) -> list[str]:
        lines = [f"if {self.cond.blood()} {{"]
        for stmt in self.then:
            lines.extend("    " + line for line in stmt.emit())
        lines.append("} else {")
        for stmt in self.other:
            lines.extend("    " + line for line in stmt.emit())
        lines.append("}")
        return lines

    def run(self, env: Env) -> None:
        for stmt in self.then if self.cond.value(env) else self.other:
            stmt.run(env)


MAX_TRIPS = 8


@dataclass
class Loop(Stmt):
    """A while loop over the accumulator `name`, run `bound` times.

    `bound` is read once, before the loop. The generator builds it from loaded
    data as (x & 7) + 1, so the loop terminates but cannot be fully unrolled.
    """

    name: str
    ty: str
    init: Node
    bound: Node
    counter: str
    body: list[Stmt]

    def emit(self) -> list[str]:
        lines = [f"let {self.name}: {self.ty} = {self.init.blood()}",
                 f"let {self.counter}_n: i32 = {self.bound.blood()}",
                 f"let {self.counter}: i32 = 0i32",
                 f"while {self.counter} < {self.counter}_n {{"]
        for stmt in self.body:
            lines.extend("    " + line for line in stmt.emit())
        lines.append(f"    {self.counter} = {self.counter} + 1i32")
        lines.append("}")
        return lines

    def run(self, env: Env) -> None:
        env[self.name] = self.init.value(env)
        trips = self.bound.value(env)
        if trips > MAX_TRIPS:
            raise AssertionError(f"loop bound {trips} exceeds {MAX_TRIPS}")
        for trip in range(trips):
            env[self.counter] = trip
            for stmt in self.body:
                stmt.run(env)
        env[self.counter] = trips


@dataclass
class Program:
    """One kernel body: statements plus the i32 the work item stores."""

    words: int
    stmts: list[Stmt]
    result: Node
    sabotage: str | None = None
    fault: str | None = None  # a FAULTS entry compiled in, unknown to the model

    def body(self) -> list[str]:
        lines: list[str] = []
        for stmt in self.stmts:
            lines.extend(stmt.emit())
        return lines

    def evaluate(self, words: Sequence[int], gid: int) -> int:
        env: Env = {"a": list(words), "gid": gid, "n": len(words)}
        for stmt in self.stmts:
            stmt.run(env)
        return self.result.value(env) & MASK[32]

    def expected(self, words: Sequence[int]) -> list[int]:
        return [self.evaluate(words, gid) for gid in range(len(words))]


def mask_index(rng: random.Random, words: int, gid: Node) -> Node:
    """A u64 element index that is in bounds by construction: something & (words-1)."""
    bits = Const("u64", words - 1)
    shape = rng.random()
    base: Node
    if shape < 0.25:
        base = gid
    elif shape < 0.5:
        base = Bin("mul", gid, Const("u64", rng.choice((3, 5, 7, 11, 17, 31))), "u64")
    elif shape < 0.75:
        base = Bin("xor", gid, Const("u64", rng.choice((1, 3, 5, 9, 0xFFFF, 0x10000))), "u64")
    else:
        base = Bin("add", gid, Const("u64", rng.choice((1, 2, 7, 64, 0xFFFFFF))), "u64")
    index = Bin("and", base, bits, "u64")
    if rng.random() < 0.2:
        index = Bin("and", Bin("xor", index, Const("u64", 1), "u64"), bits, "u64")
    return index


def leaf(rng: random.Random, ty: str, pool: Sequence[Node], const_ok: bool) -> Node:
    if const_ok and rng.random() < 0.4:
        if rng.random() < 0.5:
            return Const(ty, rng.choice(EDGE_BITS[ty]))
        return Const(ty, rng.getrandbits(WIDTH[ty]))
    typed = [node for node in pool if node.ty == ty]
    if typed and rng.random() < 0.8:
        return rng.choice(typed)
    node = rng.choice(pool)
    return node if node.ty == ty else Cast(ty, node)


def expr(rng: random.Random, ty: str, depth: int, pool: Sequence[Node],
         const_ok: bool = False) -> Node:
    """A random expression of type `ty` over `pool` leaves.

    Only a right operand may be constant, so every expression depends on loaded
    data or the work item and the compiler cannot fold it away.
    """
    if depth <= 0 or rng.random() < 0.15:
        return leaf(rng, ty, pool, const_ok)
    roll = rng.random()
    if roll < 0.12:
        return Un(rng.choice(("neg", "not")), expr(rng, ty, depth - 1, pool), ty)
    if roll < 0.3:
        other = rng.choice([t for t in INTS if t != ty])
        return Cast(ty, expr(rng, other, depth - 1, pool))
    if roll < 0.5:
        op = rng.choice(SHIFT_OPS)
    elif roll < 0.65:
        op = rng.choice(BITWISE_OPS)
    else:
        op = rng.choice(ARITH_OPS)
    left = expr(rng, ty, depth - 1, pool)
    right = expr(rng, ty, depth - 1, pool, const_ok=True)
    if left == right:  # x - x and x ^ x fold to a constant
        right = Const(ty, rng.getrandbits(WIDTH[ty]) | 1)
    return Bin(op, left, right, ty)


def condition(rng: random.Random, pool: Sequence[Node]) -> Node:
    """A data-dependent comparison.

    Half compare values in -2..1 (wrapped for unsigned types), so equality is
    common and signs often differ: `<` against `<=` and signed against unsigned
    order both matter. The other half compare full-width values.
    """
    ty = rng.choice(INTS)
    left = expr(rng, ty, 1, pool)
    right = expr(rng, ty, 1, pool, const_ok=True)
    if rng.random() < 0.5:
        def near_zero(node: Node) -> Node:
            return Bin("sub", Bin("and", node, Const(ty, 3), ty), Const(ty, 2), ty)

        left = near_zero(left)
        right = (Const(ty, rng.randrange(-2, 2) & MASK[WIDTH[ty]]) if rng.random() < 0.5
                 else near_zero(right))
    return Bin(rng.choice(CMP_OPS), left, right, "bool")


# ---------------------------------------------------------------------------
# Program construction
# ---------------------------------------------------------------------------


class Builder:
    """Draws one kernel body, naming locals uniquely."""

    def __init__(self, rng: random.Random, words: int) -> None:
        self.rng = rng
        self.words = words
        self.count = 0

    def fresh(self, prefix: str) -> str:
        self.count += 1
        return f"{prefix}{self.count}"

    def load(self, pool: list[Node], data_dependent: bool = False) -> Stmt:
        """Bind a new local to a[...] and add it to `pool`."""
        if data_dependent:
            index: Node = Bin("and", Cast("u64", expr(self.rng, "i32", 1, pool)),
                              Const("u64", self.words - 1), "u64")
        else:
            index = mask_index(self.rng, self.words, Ref("gid", "u64"))
        name = self.fresh("v")
        pool.append(Ref(name, "i32"))
        return Let(name, "i32", Load(index))

    def update(self, target: Ref, pool: list[Node]) -> Stmt:
        """target = target * odd <op> expr, so earlier values stay visible."""
        odd = Const(target.ty, self.rng.getrandbits(WIDTH[target.ty]) | 1)
        return Assign(target.name, Bin(self.rng.choice(("add", "sub", "xor")),
                                       Bin("mul", target, odd, target.ty),
                                       expr(self.rng, target.ty, 2, pool), target.ty))

    def block(self, target: Ref, pool: Sequence[Node], depth: int) -> list[Stmt]:
        """Statements for a loop body or branch arm; they update `target`."""
        scope = list(pool)
        stmts: list[Stmt] = []
        if self.rng.random() < 0.6:
            stmts.append(self.load(scope, data_dependent=True))
        if depth > 0 and self.rng.random() < 0.4:
            make = self.branch if self.rng.random() < 0.5 else self.loop
            stmts.extend(make(scope, depth - 1))
        stmts.append(self.update(target, scope))
        return stmts

    def loop(self, pool: list[Node], depth: int) -> list[Stmt]:
        ty = self.rng.choice(INTS)
        acc, counter = Ref(self.fresh("acc"), ty), Ref(self.fresh("i"), "i32")
        init = expr(self.rng, ty, 1, pool)
        bound = Bin("add", Bin("and", expr(self.rng, "i32", 1, pool),
                               Const("i32", MAX_TRIPS - 1), "i32"), Const("i32", 1), "i32")
        body = self.block(acc, [*pool, acc, counter], depth)
        pool.append(acc)
        return [Loop(acc.name, ty, init, bound, counter.name, body)]

    def branch(self, pool: list[Node], depth: int) -> list[Stmt]:
        ty = self.rng.choice(INTS)
        out = Ref(self.fresh("b"), ty)
        start = Let(out.name, ty, expr(self.rng, ty, 1, pool))
        cond = condition(self.rng, pool)
        scope = [*pool, out]
        then, other = (self.block(out, scope, depth) for _ in range(2))
        pool.append(out)
        return [start, If(cond, then, other)]

    def digest(self, pool: Sequence[Node]) -> tuple[list[Stmt], Node]:
        """Fold every top-level local, all 64 bits of it, into one i32.

        Each step is invertible in the running hash, so a single wrong local
        always changes the stored word.
        """
        stmts: list[Stmt] = []
        running: Node = Const("i32", 0x5BD1E995)
        for node in pool:
            part = low_word(node)
            name = self.fresh("h")
            mixed = Bin("mul", Bin("xor", running, part, "i32"),
                        Const("i32", 0x01000193), "i32")
            stmts.append(Let(name, "i32", mixed))
            running = Ref(name, "i32")
        return stmts, running


def low_word(node: Node) -> Node:
    """`node` as an i32, with a 64-bit value's high half folded in."""
    if WIDTH[node.ty] == 64:
        wide = Cast("u64", node)
        node = Bin("xor", wide, Bin("shr", wide, Const("u64", 32), "u64"), "u64")
    return node if node.ty == "i32" else Cast("i32", node)


def build_program(rng: random.Random, words: int, sabotage: str | None = None) -> Program:
    """Loads, a wide local, then loops, branches and straight-line code."""
    build = Builder(rng, words)
    pool: list[Node] = []
    stmts: list[Stmt] = [build.load(pool) for _ in range(rng.randint(1, 3))]
    wide = rng.choice(("i64", "u64"))
    name = build.fresh("w")
    stmts.append(Let(name, wide, expr(rng, wide, 2, pool)))
    pool.append(Ref(name, wide))

    kinds = [kind for kind in ("loop", "branch", "let") if rng.random() < 0.75]
    rng.shuffle(kinds)
    for kind in kinds:
        if kind == "loop":
            stmts.extend(build.loop(pool, 1))
        elif kind == "branch":
            stmts.extend(build.branch(pool, 1))
        else:
            ty = rng.choice(INTS)
            name = build.fresh("x")
            stmts.append(Let(name, ty, expr(rng, ty, 3, pool)))
            pool.append(Ref(name, ty))
    folded, result = build.digest(pool)
    return Program(words=words, stmts=stmts + folded, result=result, sabotage=sabotage)


# ---------------------------------------------------------------------------
# Seeded miscompiles
# ---------------------------------------------------------------------------

UNSIGNED = {"i32": "u32", "i64": "u64"}

# Each entry is a plausible lowering mistake. It is applied to the source that
# gets compiled and not to the model, so the lane must report a mismatch.
FAULTS = ("shr-logical", "cmp-unsigned", "cmp-boundary", "sext-zext", "mul-narrow",
          "loop-short", "branch-swap")


def children(item: Node | Stmt) -> dict[str, object]:
    """The fields of an AST item that hold nodes, or lists of statements."""
    values = {f.name: getattr(item, f.name) for f in dataclasses.fields(item)}
    return {k: v for k, v in values.items() if isinstance(v, (Node, list))}


def rewrite(item, change):
    """Rebuild an AST bottom-up, passing every node and statement to `change`."""
    if isinstance(item, list):
        return [rewrite(entry, change) for entry in item]
    return change(dataclasses.replace(
        item, **{k: rewrite(v, change) for k, v in children(item).items()}))


def faulty(item: Node | Stmt, fault: str) -> Node | Stmt:
    if isinstance(item, Bin):
        ty = item.left.ty
        unsigned = UNSIGNED.get(ty)
        if fault == "shr-logical" and item.op == "shr" and unsigned:
            return Cast(ty, Bin("shr", Cast(unsigned, item.left),
                                Cast(unsigned, item.right), unsigned))
        if fault == "cmp-unsigned" and item.op in ("lt", "le", "gt", "ge") and unsigned:
            return Bin(item.op, Cast(unsigned, item.left), Cast(unsigned, item.right), "bool")
        if fault == "cmp-boundary" and item.op in ("le", "ge"):
            return dataclasses.replace(item, op={"le": "lt", "ge": "gt"}[item.op])
        if fault == "mul-narrow" and item.op == "mul" and WIDTH[item.ty] == 64:
            return Cast(item.ty, Bin("mul", Cast("u32", item.left),
                                     Cast("u32", item.right), "u32"))
    if (fault == "sext-zext" and isinstance(item, Cast) and item.inner.ty == "i32"
            and WIDTH[item.ty] == 64):
        return Cast(item.ty, Cast("u32", item.inner))
    if fault == "loop-short" and isinstance(item, Loop):
        return dataclasses.replace(item, bound=Bin("sub", item.bound, Const("i32", 1), "i32"))
    if fault == "branch-swap" and isinstance(item, If):
        return dataclasses.replace(item, then=item.other, other=item.then)
    return item


def compiled(program: Program) -> Program:
    """The program as it is handed to the compiler, with its fault applied."""
    if program.fault is None:
        return program
    return dataclasses.replace(
        program, fault=None,
        stmts=rewrite(program.stmts, lambda item: faulty(item, program.fault)),
        result=rewrite(program.result, lambda item: faulty(item, program.fault)))


def faulty_case(fault: str, seed: int = 425000) -> Case:
    """The first case from `seed` whose output the fault changes."""
    for offset in range(200):
        case = generate_case(seed + offset, "k_fuzz_0")
        program = dataclasses.replace(case.program, fault=fault)
        if compiled(program).expected(case.input_words) != case.expected:
            return dataclasses.replace(case, program=program)
    raise AssertionError(f"no generated case is sensitive to {fault}")


def store_line(program: Program) -> str:
    """The single write a work item performs, or a deliberate mutation of it."""
    value = program.result.blood()
    if program.sabotage == "unwritten":
        return f"if gid != {program.words // 3}u64 {{ std.gpu.st_i32(out, gid, {value}) }}"
    if program.sabotage == "oob":
        return f"std.gpu.st_i32(out, gid + n.to_u64(), {value})"
    return f"std.gpu.st_i32(out, gid, {value})"


def module_blood(programs: Sequence[tuple[str, Program]]) -> str:
    """One Blood package holding every kernel of a batch."""
    lines = ["namespace fuzz;", ""]
    for kernel, program in programs:
        program = compiled(program)
        lines.append("@overflow(wrap)")
        lines.append(f'@kernel("{kernel}")')
        lines.append(f"pub fn {kernel}(a: u64, out: u64, n: i32) {{")
        lines.append(f"    std.gpu.launch_bounds({LOCAL_SIZE}, 1)")
        lines.append("    let t = std.gpu.tid().to_u64()")
        lines.append(f"    let gid = std.gpu.bid_x().to_u64() * {LOCAL_SIZE}u64 + t")
        lines.append("    if gid < n.to_u64() {")
        for line in program.body():
            lines.append("        " + line)
        lines.append("        " + store_line(program))
        lines.append("    }")
        lines.append("}")
        lines.append("")
    lines.append("pub fn main() {}")
    return "\n".join(lines) + "\n"


PACKAGE_BLOOD = """Package {
    name: "fuzz"
    version: "0.1.0"
    entry: "fuzz.main"
    ffi: Ffi { symbols: ["__blood_gpu_*"] }
}
"""


def make_input(rng: random.Random, words: int) -> list[int]:
    """Mostly random words with an edge-value tail, so interesting paths run."""
    edges = (0, 1, 2, 3, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF, 0x55555555, 0xAAAAAAAA)
    return [rng.choice(edges) if rng.random() < 0.35 else rng.getrandbits(32)
            for _ in range(words)]


@dataclass
class Case:
    seed: int
    kernel: str
    program: Program
    input_words: list[int]
    expected: list[int]

    @property
    def words(self) -> int:
        return self.program.words

    @property
    def grid_x(self) -> int:
        return max(1, self.words // LOCAL_SIZE)

    def input_bytes(self) -> bytes:
        return struct.pack(f"<{self.words}I", *self.input_words)


def generate_case(seed: int, kernel: str, words: int | None = None,
                  sabotage: str | None = None) -> Case:
    """A case is a function of its seed alone (plus the optional overrides)."""
    rng = random.Random(seed)
    chosen = words if words is not None else rng.choice(WORD_SIZES)
    program = build_program(rng, chosen, sabotage)
    for attempt in range(8):
        input_words = make_input(random.Random(seed * 7919 + 13 + attempt), chosen)
        expected = program.expected(input_words)
        # A result equal to the poison word would make "unwritten" ambiguous.
        if POISON not in expected:
            return Case(seed=seed, kernel=kernel, program=program,
                        input_words=input_words, expected=expected)
    raise AssertionError(f"seed {seed}: every draw produced a poison-valued result")


# ---------------------------------------------------------------------------
# Toolchain discovery
# ---------------------------------------------------------------------------

NIX_ATTRS = (
    ("llvm", "nixpkgs#llvmPackages_22.llvm^out"),
    ("spirv", "nixpkgs#spirv-tools^out"),
    ("rocm", "nixpkgs#rocmPackages.rocm-toolchain^out"),
    ("headers", "nixpkgs#vulkan-headers^out"),
    ("loader", "nixpkgs#vulkan-loader^out"),
    ("mesa", "nixpkgs#mesa^out"),
    ("clr", "nixpkgs#rocmPackages.clr^out"),
    ("runtime", "nixpkgs#rocmPackages.rocm-runtime^out"),
    ("devlibs", "nixpkgs#rocmPackages.rocm-device-libs^out"),
)

LAVAPIPE_ICD_SUFFIX = "share/vulkan/icd.d/lvp_icd.x86_64.json"


@dataclass
class Toolchain:
    blood: str
    roots: dict[str, Path] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def path(self, key: str, *parts: str) -> Path | None:
        root = self.roots.get(key)
        if root is None:
            return None
        candidate = root.joinpath(*parts)
        return candidate if candidate.exists() else None

    @property
    def lavapipe_icd(self) -> Path | None:
        override = os.environ.get("LAVAPIPE_ICD")
        if override:
            return Path(override) if Path(override).exists() else None
        return self.path("mesa", *LAVAPIPE_ICD_SUFFIX.split("/"))

    @property
    def hipcc(self) -> Path | None:
        return self.path("clr", "bin", "hipcc")

    def blood_env(self) -> dict[str, str]:
        env = os.environ.copy()
        env["PATH"] = os.pathsep.join(
            [os.path.expanduser("~/.blood/bin"), env.get("PATH", "")])
        return env


def discover_toolchain(blood: str, verbose: bool = False) -> Toolchain:
    """Resolve the compiler and the Nix-provided GPU toolchains once."""
    tc = Toolchain(blood=blood)
    if not Path(blood).exists():
        tc.notes.append(f"blood compiler not found: {blood}")
        return tc
    nix = shutil.which("nix")
    if nix is None:
        tc.notes.append("nix not on PATH: no SPIR-V or ROCm toolchain")
        return tc
    attrs = [attr for _, attr in NIX_ATTRS]
    try:
        proc = subprocess.run([nix, "build", "--no-link", "--print-out-paths", *attrs],
                              capture_output=True, text=True, timeout=1800)
    except (OSError, subprocess.SubprocessError) as exc:
        tc.notes.append(f"nix build failed: {exc}")
        return tc
    outs = [line.strip() for line in proc.stdout.splitlines() if line.strip().startswith("/nix/store")]
    if proc.returncode != 0 or len(outs) != len(attrs):
        detail = (proc.stderr or proc.stdout).strip().splitlines()
        tc.notes.append(f"nix build returned {len(outs)}/{len(attrs)} paths: "
                        f"{detail[-1] if detail else 'no output'}")
        return tc
    for (key, _), out in zip(NIX_ATTRS, outs):
        tc.roots[key] = Path(out)
    if verbose:
        for key, root in tc.roots.items():
            print(f"  {key:8s} {root}")
    return tc


# ---------------------------------------------------------------------------
# Runners
# ---------------------------------------------------------------------------


@dataclass
class Lane:
    """A GPU backend plus the process invocation that runs one dispatch."""

    name: str
    target: str            # blood --target value
    runner: Path | None = None
    skip: str | None = None
    device: str = ""

    @property
    def usable(self) -> bool:
        return self.runner is not None and self.skip is None


def build_spirv_runner(tc: Toolchain, work: Path, cc: str) -> tuple[Path | None, str | None]:
    headers = tc.path("headers", "include")
    loader = tc.path("loader", "lib")
    if headers is None or loader is None:
        return None, "vulkan headers or loader missing from the Nix toolchain"
    out = work / "spv_kernel_run"
    source = Path(__file__).resolve().parent / "spv_kernel_run.c"
    cmd = [cc, "-O2", "-ffp-contract=off", f"-I{headers}", str(source),
           f"-L{loader}", "-lvulkan", "-Wl,-rpath," + str(loader), "-o", str(out)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        return None, "spv_kernel_run.c failed to build: " + (proc.stderr or proc.stdout).strip()[-400:]
    return out, None


def build_hip_runner(tc: Toolchain, work: Path) -> tuple[Path | None, str | None]:
    hipcc = tc.hipcc
    if hipcc is None:
        return None, "hipcc not found in the Nix ROCm toolchain"
    source = Path(__file__).resolve().parent / "hip_kernel_run.cpp"
    out = work / "hip_kernel_run"
    env = hip_env(tc)
    proc = subprocess.run([str(hipcc), "-O2", "-ffp-contract=off", str(source), "-o", str(out)],
                          capture_output=True, text=True, timeout=1800, env=env)
    if proc.returncode != 0:
        return None, "hip_kernel_run.cpp failed to build: " + (proc.stderr or proc.stdout).strip()[-400:]
    return out, None


def hip_env(tc: Toolchain) -> dict[str, str]:
    env = os.environ.copy()
    clr = tc.roots.get("clr")
    runtime = tc.path("runtime", "lib")
    devlibs = tc.path("devlibs", "amdgcn", "bitcode")
    if clr is not None:
        env["HIP_PATH"] = str(clr)
        env["ROCM_PATH"] = str(clr)
    if devlibs is not None:
        env["HIP_DEVICE_LIB_PATH"] = str(devlibs)
    libs = [str(x) for x in (Path(clr) / "lib" if clr else None, runtime) if x]
    env["LD_LIBRARY_PATH"] = os.pathsep.join(libs + [env.get("LD_LIBRARY_PATH", "")]).strip(os.pathsep)
    return env


def spirv_env(tc: Toolchain) -> dict[str, str]:
    env = tc.blood_env()
    env.pop("BLOOD_CC", None)
    llvm = tc.path("llvm", "bin")
    spirv = tc.path("spirv", "bin")
    env["PATH"] = os.pathsep.join(
        [str(p) for p in (llvm, spirv) if p] + [env.get("PATH", "")])
    loader = tc.path("loader", "lib")
    if loader is not None:
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            [str(loader), env.get("LD_LIBRARY_PATH", "")]).strip(os.pathsep)
    return env


def amdgcn_env(tc: Toolchain) -> dict[str, str]:
    env = tc.blood_env()
    clang = tc.path("rocm", "bin", "clang")
    if clang is not None:
        env["BLOOD_CC"] = str(clang)
    return env


@dataclass
class Built:
    """The artifacts one batch of kernels compiled to."""

    src_dir: Path
    spirv: Path | None = None
    hsaco: Path | None = None
    spirv_error: str | None = None
    amdgcn_error: str | None = None


def compile_batch(tc: Toolchain, work: Path, index: int,
                  programs: Sequence[tuple[str, Program]], lanes: Sequence[str],
                  timeout: int) -> Built:
    src = work / f"batch{index:03d}"
    src.mkdir(parents=True, exist_ok=True)
    (src / "app.blood").write_text(module_blood(programs))
    (src / "package.blood").write_text(PACKAGE_BLOOD)
    built = Built(src_dir=src)
    for lane in lanes:
        if lane == "spv":
            out = src / "fuzz.spv"
            proc = subprocess.run([tc.blood, "build", "--target", "spirv-vulkan",
                                   "--release", "fuzz.main", "-o", str(out)],
                                  cwd=src, env=spirv_env(tc), capture_output=True,
                                  text=True, timeout=timeout)
            if proc.returncode != 0 or not out.exists():
                built.spirv_error = tail(proc)
            else:
                built.spirv = out
                val = tc.path("spirv", "bin", "spirv-val")
                if val is not None:
                    check = subprocess.run([str(val), "--target-env", "vulkan1.3", str(out)],
                                           capture_output=True, text=True, timeout=timeout)
                    if check.returncode != 0:
                        built.spirv_error = "spirv-val rejected the module: " + tail(check)
                        built.spirv = None
        elif lane == "hip":
            out = src / "fuzz.hsaco"
            proc = subprocess.run([tc.blood, "build", "--target", "amdgcn-amd-amdhsa",
                                   "--cpu", "gfx1151", "--release", "fuzz.main", "-o", str(out)],
                                  cwd=src, env=amdgcn_env(tc), capture_output=True,
                                  text=True, timeout=timeout)
            if proc.returncode != 0 or not out.exists():
                built.amdgcn_error = tail(proc)
            else:
                built.hsaco = out
    return built


def tail(proc: subprocess.CompletedProcess, limit: int = 400) -> str:
    text = ((proc.stdout or "") + (proc.stderr or "")).strip()
    lines = [line for line in text.splitlines() if line.strip()]
    return " | ".join(lines[-4:])[-limit:]


class Outcome:
    PASS = "pass"
    MISMATCH = "mismatch"
    UNWRITTEN = "unwritten"
    OOB = "oob"
    SKIP = "skip"
    ERROR = "error"


@dataclass
class Verdict:
    outcome: str
    detail: str = ""
    index: int | None = None

    @property
    def ok(self) -> bool:
        return self.outcome == Outcome.PASS

    @property
    def failed(self) -> bool:
        return self.outcome in (Outcome.MISMATCH, Outcome.UNWRITTEN, Outcome.OOB, Outcome.ERROR)


def judge(expected: Sequence[int], got: bytes | None, guard: int) -> Verdict:
    """Compare one dispatch's output with the model, exactly."""
    if got is None:
        return Verdict(Outcome.ERROR, "no output buffer")
    words = len(expected)
    if len(got) != words * 4:
        return Verdict(Outcome.ERROR, f"output is {len(got)} bytes, want {words * 4}")
    values = struct.unpack(f"<{words}I", got)
    if guard:
        return Verdict(Outcome.OOB, f"{guard} guard word(s) past the payload were written",
                       next(i for i, v in enumerate(values) if v != expected[i])
                       if any(v != expected[i] for i, v in enumerate(values)) else None)
    for i, (want, have) in enumerate(zip(expected, values)):
        if have == want:
            continue
        if have == POISON:
            return Verdict(Outcome.UNWRITTEN, f"slot {i} still holds the poison word", i)
        return Verdict(Outcome.MISMATCH,
                       f"slot {i}: expected 0x{want:08x} got 0x{have:08x}", i)
    return Verdict(Outcome.PASS)


@dataclass
class RunResult:
    verdict: Verdict
    stdout: str = ""
    stderr: str = ""


def run_dispatch(tc: Toolchain, lane: Lane, module: Path, case: Case, work: Path,
                 timeout: int, gpu_lock: str) -> RunResult:
    assert lane.runner is not None
    in_path = work / "in.bin"
    out_path = work / "out.bin"
    in_path.write_bytes(case.input_bytes())
    out_path.write_bytes(b"")
    argv = [str(lane.runner), str(module), case.kernel, str(case.grid_x), "1",
            str(LOCAL_SIZE), str(case.words), str(in_path), str(out_path)]
    env = os.environ.copy()
    prefix: list[str] = []
    if lane.name == "spv":
        icd = tc.lavapipe_icd
        if icd is None:
            return RunResult(Verdict(Outcome.SKIP, "no lavapipe ICD"))
        env["VK_ICD_FILENAMES"] = str(icd)
        loader = tc.path("loader", "lib")
        if loader is not None:
            env["LD_LIBRARY_PATH"] = os.pathsep.join(
                [str(loader), env.get("LD_LIBRARY_PATH", "")]).strip(os.pathsep)
    else:
        env = hip_env(tc)
        prefix = ["flock", "-x", gpu_lock, "timeout", str(timeout)]
    try:
        proc = subprocess.run(prefix + argv, capture_output=True, text=True,
                              timeout=timeout + 60, env=env)
    except subprocess.TimeoutExpired:
        return RunResult(Verdict(Outcome.ERROR, f"dispatch did not return within {timeout}s"))
    stdout = proc.stdout.strip()
    if proc.returncode == 3:
        return RunResult(Verdict(Outcome.SKIP, stdout or "no usable device"), stdout)
    if proc.returncode == 124:
        return RunResult(Verdict(Outcome.ERROR, f"dispatch timed out after {timeout}s"), stdout)
    guard = 0
    for token in stdout.split():
        if token.startswith("guard="):
            guard = int(token.split("=", 1)[1] or 0)
    match = re.search(r'device="([^"]*)"', stdout)
    if match:
        lane.device = match.group(1)
    got = out_path.read_bytes() if out_path.exists() and out_path.stat().st_size else None
    if proc.returncode not in (0, 1):
        return RunResult(Verdict(Outcome.ERROR,
                                 f"runner exit {proc.returncode}: "
                                 f"{(proc.stderr or stdout).strip()[-200:]}"), stdout)
    return RunResult(judge(case.expected, got, guard), stdout, proc.stderr.strip())


# ---------------------------------------------------------------------------
# Semantics probe: does the device agree with the model on each operation?
# ---------------------------------------------------------------------------

PROBE_WORDS = 32
PROBE_DATA_CYCLE = (0xFFFFFFFF, 0x80000000, 0x7FFFFFFF, 0, 1, 2, 3, 0x55555555,
                    0xAAAAAAAA, 0xFFFFFFFE, 0x00010000, 0x0000FFFF)


def probe_input() -> list[int]:
    return [PROBE_DATA_CYCLE[i % len(PROBE_DATA_CYCLE)] for i in range(PROBE_WORDS)]


def _probe_load() -> Let:
    index = Bin("and", Ref("gid", "u64"), Const("u64", PROBE_WORDS - 1), "u64")
    return Let("v0", "i32", Load(index))


def _probe_value(node: Node) -> tuple[list[Stmt], Node]:
    """Store `node` as an i32, routing a boolean through an if/else."""
    if node.ty == "bool":
        binding = Let("r", "i32", IfExpr("i32", node, Const("i32", 1), Const("i32", 0)))
        return [binding], Ref("r", "i32")
    return [], low_word(node)


def probe_cases() -> list[Case]:
    """One kernel per operation and type over a dense edge-case input."""
    data = probe_input()
    cases: list[Case] = []
    # Constants that exercise the literal spellings too: zero, one, the signed
    # minimum and maximum, all ones, and an alternating pattern.
    consts = {ty: (0, 1, 1 << (WIDTH[ty] - 1), (1 << (WIDTH[ty] - 1)) - 1,
                   MASK[WIDTH[ty]], 0x55555555 & MASK[WIDTH[ty]]) for ty in INTS}
    for ty in INTS:
        base = Cast(ty, Ref("v0", "i32"))
        for op in ARITH_OPS + BITWISE_OPS + SHIFT_OPS:
            for bits in consts[ty]:
                node = Bin(op, base, Const(ty, bits), ty)
                stmts, result = _probe_value(node)
                program = Program(PROBE_WORDS, [_probe_load()] + stmts, result)
                cases.append(Case(seed=-1, kernel="unused", program=program,
                                  input_words=data, expected=program.expected(data)))
        for op in ("neg", "not"):
            stmts, result = _probe_value(Un(op, base, ty))
            program = Program(PROBE_WORDS, [_probe_load()] + stmts, result)
            cases.append(Case(seed=-1, kernel="unused", program=program,
                              input_words=data, expected=program.expected(data)))
        for other in INTS:
            if other == ty:
                continue
            stmts, result = _probe_value(Cast(ty, Cast(other, Ref("v0", "i32"))))
            program = Program(PROBE_WORDS, [_probe_load()] + stmts, result)
            cases.append(Case(seed=-1, kernel="unused", program=program,
                              input_words=data, expected=program.expected(data)))
        for op in CMP_OPS:
            for bits in consts[ty][:3]:
                node = Bin(op, base, Const(ty, bits), "bool")
                stmts, result = _probe_value(node)
                program = Program(PROBE_WORDS, [_probe_load()] + stmts, result)
                cases.append(Case(seed=-1, kernel="unused", program=program,
                                  input_words=data, expected=program.expected(data)))
    return cases


def name_kernels(cases: Sequence[Case]) -> list[Case]:
    """Give each case in a batch its own entry-point name."""
    return [Case(seed=c.seed, kernel=f"k_fuzz_{i}", program=c.program,
                 input_words=c.input_words, expected=c.expected)
            for i, c in enumerate(cases)]


# ---------------------------------------------------------------------------
# Running, shrinking and reporting
# ---------------------------------------------------------------------------


@dataclass
class Observation:
    case: Case
    lane: str
    verdict: Verdict


def lowered_shape(tc: Toolchain, lane: str, module: Path) -> dict[str, tuple[bool, bool]]:
    """Per kernel: does the compiled code keep a loop, and a generated branch?

    Source that the optimizer folds away tests nothing, so this reads the module
    the device runs. Every kernel has one branch of its own, the `gid < n` guard.
    """
    if lane == "spv":
        tool = tc.path("spirv", "bin", "spirv-dis")
        args = ["--no-color"]
        header = r"^\s*%(k_fuzz_\d+) = OpFunction .*$"
    else:
        tool = tc.path("rocm", "bin", "llvm-objdump")
        args = ["-d", "--mcpu=gfx1151"]
        header = r"^[0-9a-f]+ <(k_fuzz_\d+)>:$"
    if tool is None:
        return {}
    text = subprocess.run([str(tool), *args, str(module)], capture_output=True, text=True,
                          timeout=120).stdout
    parts = re.split(header, text, flags=re.M)
    shapes = {}
    for kernel, body in zip(parts[1::2], parts[2::2]):
        if lane == "spv":
            body = body.split("OpFunctionEnd")[0]
            shapes[kernel] = ("OpLoopMerge" in body, body.count("OpSelectionMerge") > 1)
            continue
        body = re.split(r"^[0-9a-f]+ <", body, flags=re.M)[0]
        base = re.search(r"// ([0-9A-F]+):", body)
        loop = False
        for line in re.findall(r"^\s*s_c?branch.*$", body, flags=re.M):
            at = re.search(r"// ([0-9A-F]+):.*<" + kernel + r"(?:\+0x([0-9a-f]+))?>", line)
            if at and base:
                loop |= int(base[1], 16) + int(at[2] or "0", 16) <= int(at[1], 16)
        shapes[kernel] = (loop, len(re.findall(r"s_\w*saveexec|s_cbranch_[sv]cc", body)) > 1)
    return shapes


@dataclass
class BatchRunner:
    tc: Toolchain
    lanes: list[Lane]
    work: Path
    timeout: int
    gpu_lock: str
    batch_size: int = 8
    counter: int = 0
    # lane -> one (kept a loop, kept a branch) pair per compiled kernel
    shapes: dict[str, list[tuple[bool, bool]]] = field(default_factory=dict)

    def lane_by_name(self, name: str) -> Lane:
        for lane in self.lanes:
            if lane.name == name:
                return lane
        raise KeyError(name)

    def run_cases(self, cases: Sequence[Case], label: str,
                  lanes: Sequence[Lane] | None = None) -> list[Observation]:
        """Compile the cases in batches and judge every lane's output."""
        active = [lane for lane in (lanes if lanes is not None else self.lanes)
                  if lane.usable]
        observations: list[Observation] = []
        if not active:
            return observations
        for start in range(0, len(cases), self.batch_size):
            chunk = name_kernels(cases[start:start + self.batch_size])
            self.counter += 1
            built = compile_batch(self.tc, self.work, self.counter,
                                  [(c.kernel, c.program) for c in chunk],
                                  [lane.name for lane in active], self.timeout)
            if label != "shrink":
                print(f"  {label}: batch {self.counter} "
                      f"({start + len(chunk)}/{len(cases)} kernels)", flush=True)
            for lane in active:
                if lane.name == "spv":
                    module, error = built.spirv, built.spirv_error
                else:
                    module, error = built.hsaco, built.amdgcn_error
                if module is None and len(chunk) > 1:
                    # One refused kernel fails its whole module; find which.
                    for case in chunk:
                        observations += self.run_cases([case], label, [lane])
                    continue
                if module is not None and label != "shrink":
                    self.shapes.setdefault(lane.name, []).extend(
                        lowered_shape(self.tc, lane.name, module).values())
                for case in chunk:
                    if module is None:
                        observations.append(Observation(
                            case, lane.name,
                            Verdict(Outcome.ERROR, f"{label}: compile failed: {error}")))
                        continue
                    result = run_dispatch(self.tc, lane, module, case, self.work,
                                          self.timeout, self.gpu_lock)
                    observations.append(Observation(case, lane.name, result.verdict))
        return observations


def size(item) -> int:
    """AST weight; every reduction below lowers it, so shrinking terminates."""
    if isinstance(item, Program):
        return size(item.stmts) + size(item.result)
    if isinstance(item, list):
        return sum(size(entry) for entry in item)
    if isinstance(item, Const):
        return 1
    if isinstance(item, Ref):
        return 2
    return 3 + sum(size(child) for child in children(item).values())


def smaller_nodes(node: Node):
    if isinstance(node, Const):
        return
    if node.ty != "bool":
        yield Const(node.ty, 1)
    if isinstance(node, Load):
        # Any other index could leave the buffer.
        if not isinstance(node.index, (Ref, Const)):
            yield Load(Ref("gid", "u64"))
        return
    for name, child in children(node).items():
        if child.ty == node.ty:
            yield child
        for option in smaller_nodes(child):
            yield dataclasses.replace(node, **{name: option})


def smaller_blocks(stmts: list[Stmt]):
    for i, stmt in enumerate(stmts):
        before, after = stmts[:i], stmts[i + 1:]
        yield before + after
        if isinstance(stmt, If):
            yield before + stmt.then + after
            yield before + stmt.other + after
        if isinstance(stmt, Loop):
            yield before + [Let(stmt.name, stmt.ty, stmt.init)] + after
        for name, child in children(stmt).items():
            if name == "bound":  # other bounds could run away
                options = [] if isinstance(child, Const) else [Const("i32", 2)]
            elif isinstance(child, list):
                options = smaller_blocks(child)
            else:
                options = smaller_nodes(child)
            for option in options:
                yield before + [dataclasses.replace(stmt, **{name: option})] + after


def in_scope(stmts: Sequence[Stmt], scope: set[str]) -> bool:
    """True if every local is declared before use; adds declarations to `scope`."""
    def known(item) -> bool:
        if isinstance(item, Ref):
            return item.name in scope
        return all(known(child) for child in children(item).values())

    for stmt in stmts:
        if isinstance(stmt, If):
            if not (known(stmt.cond) and in_scope(stmt.then, set(scope))
                    and in_scope(stmt.other, set(scope))):
                return False
        elif isinstance(stmt, Loop):
            if not (known(stmt.init) and known(stmt.bound)):
                return False
            if not in_scope(stmt.body, scope | {stmt.name, stmt.counter}):
                return False
            scope |= {stmt.name, stmt.counter}
        else:
            if not known(stmt.expr) or (isinstance(stmt, Assign) and stmt.name not in scope):
                return False
            scope.add(stmt.name)
    return True


def inlined(program: Program):
    """Replace one top-level local by its definition."""
    for i, stmt in enumerate(program.stmts):
        if isinstance(stmt, Let) and not isinstance(stmt.expr, IfExpr):
            def put(item, stmt=stmt):
                return stmt.expr if isinstance(item, Ref) and item.name == stmt.name else item
            yield dataclasses.replace(
                program, result=rewrite(program.result, put),
                stmts=program.stmts[:i] + rewrite(program.stmts[i + 1:], put))


def reductions(case: Case) -> list[Case]:
    """Every valid one-step simplification of a case, smallest first."""
    program = case.program
    options = [dataclasses.replace(program, stmts=stmts)
               for stmts in smaller_blocks(program.stmts)]
    options += [dataclasses.replace(program, result=node)
                for node in smaller_nodes(program.result)]
    options += [option for option in inlined(program) if size(option) < size(program)]
    cases = []
    for option in sorted(options, key=size):
        if not in_scope([*option.stmts, Let("result", "i32", option.result)], {"gid"}):
            continue
        expected = option.expected(case.input_words)
        if POISON not in expected:
            cases.append(dataclasses.replace(case, program=option, expected=expected))
    return cases


def same_failure(a: Verdict, b: Verdict) -> bool:
    """The same kind of failure, so shrinking cannot drift to another bug."""
    return a.failed and a.outcome == b.outcome and \
        ("compile failed" in a.detail) == ("compile failed" in b.detail)


def shrink(runner: BatchRunner, lane: Lane, case: Case, verdict: Verdict,
           max_batches: int = 150) -> tuple[Case, Verdict, str]:
    """Greedily simplify a failing case while the lane still fails the same way."""
    start, batches, settled = size(case.program), 0, False
    while not settled and batches < max_batches:
        settled = True
        options = reductions(case)
        for at in range(0, len(options), runner.batch_size):
            if batches >= max_batches:
                settled = False
                break
            batches += 1
            found = [o for o in runner.run_cases(options[at:at + runner.batch_size],
                                                 "shrink", [lane])
                     if same_failure(o.verdict, verdict)]
            if found:
                case = dataclasses.replace(found[0].case, kernel=case.kernel)
                verdict, settled = found[0].verdict, False
                break
    end = "minimal" if settled else "stopped at the batch limit"
    return case, verdict, f"size {start} -> {size(case.program)}, {batches} batches, {end}"


def save_reproducer(directory: Path, case: Case, observation: Observation,
                    notes: Sequence[str]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "app.blood").write_text(module_blood([(case.kernel, case.program)]))
    (directory / "package.blood").write_text(PACKAGE_BLOOD)
    (directory / "in.bin").write_bytes(case.input_bytes())
    (directory / "expected.txt").write_text(
        "".join(f"{word:08x}\n" for word in case.expected))
    entry = case.kernel
    args = f"{entry} {case.grid_x} 1 {LOCAL_SIZE} {case.words} in.bin out.bin"
    text = ["# Reproducer", ""]
    text.extend(notes)
    text.append("")
    text.append(f"lane: {observation.lane}")
    text.append(f"outcome: {observation.verdict.outcome}")
    text.append(f"detail: {observation.verdict.detail}")
    text.append(f"entry: {entry}, words: {case.words}, grid: {case.grid_x} x 1, "
                f"local: {LOCAL_SIZE}")
    text.append("")
    text.append("## Rebuild and rerun from this directory")
    text.append("")
    text.append("```sh")
    text.append("# SPIR-V lane (Mesa lavapipe; set VK_ICD_FILENAMES to lvp_icd.x86_64.json)")
    text.append("blood build --target spirv-vulkan --release fuzz.main -o fuzz.spv")
    text.append(f"spv_kernel_run fuzz.spv {args}")
    text.append("# AMDGCN lane, inside the GPU lock")
    text.append("BLOOD_CC=<rocm>/bin/clang blood build --target amdgcn-amd-amdhsa \\")
    text.append("  --cpu gfx1151 --release fuzz.main -o fuzz.hsaco")
    text.append(f"flock -x /tmp/vein-gpu.lock hip_kernel_run fuzz.hsaco {args}")
    text.append("```")
    text.append("")
    text.append("Both runners are built from tools/spv_kernel_run.c and "
                "tools/hip_kernel_run.cpp; expected.txt holds the model's words.")
    text.append("")
    (directory / "NOTES.md").write_text("\n".join(text) + "\n")
    return directory


def summarise(observations: Sequence[Observation]) -> dict[str, dict[str, int]]:
    table: dict[str, dict[str, int]] = {}
    for observation in observations:
        row = table.setdefault(observation.lane, {})
        row[observation.verdict.outcome] = row.get(observation.verdict.outcome, 0) + 1
    return table


def print_summary(observations: Sequence[Observation]) -> None:
    for lane, row in summarise(observations).items():
        parts = ", ".join(f"{count} {outcome}" for outcome, count in sorted(row.items()))
        print(f"  {lane:4s} {parts}", flush=True)


COMPARED_OUTCOMES = (Outcome.PASS, Outcome.MISMATCH, Outcome.UNWRITTEN, Outcome.OOB)


@dataclass
class Coverage:
    """What one lane actually compared, against what was asked of it.

    Only a comparison counts. A kernel that was skipped - because the lane could
    not be set up, or because the device disappeared at dispatch time - leaves
    that kernel unverified, so a run can never report a pass over nothing.
    """

    lane: str
    expected: int = 0
    compared: int = 0
    skipped: int = 0
    failed: int = 0
    errors: int = 0
    note: str = ""

    @property
    def state(self) -> str:
        if self.failed or self.errors:
            return "failed"
        if self.expected <= 0:
            return "empty"
        if self.compared == 0:
            return "skipped"
        if self.skipped or self.compared < self.expected:
            return "partial"
        return "verified"

    @property
    def verified(self) -> bool:
        return self.state == "verified"

    def describe(self) -> str:
        duty = f"{self.compared}/{self.expected}"
        if self.state == "verified":
            return f"{self.lane} verified {duty}"
        if self.state == "failed":
            return (f"{self.lane} FAILED ({self.failed} wrong, {self.errors} error(s), "
                    f"{duty} compared)")
        if self.state == "empty":
            return f"{self.lane} was asked for no kernels"
        reason = self.note or f"{self.skipped} kernel(s) skipped"
        if self.compared:
            return f"{self.lane} compared only {duty} ({reason})"
        return f"{self.lane} proved nothing ({reason})"


def coverage(observations: Sequence[Observation], lanes: Sequence[Lane],
             expected: int) -> list[Coverage]:
    """Per-lane counts, including lanes that never ran a single kernel."""
    table = {
        lane.name: Coverage(lane=lane.name, expected=expected,
                            note="" if lane.usable else (lane.skip or "unusable"))
        for lane in lanes
    }
    for observation in observations:
        row = table.get(observation.lane)
        if row is None:
            continue
        outcome = observation.verdict.outcome
        if outcome == Outcome.SKIP:
            row.skipped += 1
        elif outcome == Outcome.ERROR:
            row.errors += 1
        elif outcome in COMPARED_OUTCOMES:
            row.compared += 1
            if outcome != Outcome.PASS:
                row.failed += 1
    return [table[lane.name] for lane in lanes]


def print_coverage(coverages: Sequence[Coverage]) -> None:
    for row in coverages:
        print(f"  {row.describe()}", flush=True)


def run_verified(coverages: Sequence[Coverage], lanes: Sequence[Lane]) -> bool:
    """True only if every lane that could be set up compared every kernel.

    A lane that could not be set up at all keeps the run honest by naming itself
    as unproven. A lane that was set up and then skipped or missed kernels is a
    failure: the tool believed it could verify and did not.
    """
    if not any(row.verified for row in coverages):
        return False
    usable = {lane.name for lane in lanes if lane.usable}
    return all(row.verified for row in coverages if row.lane in usable)


@dataclass
class ModeResult:
    ok: bool
    coverages: list[Coverage] = field(default_factory=list)


def classify(observations: Sequence[Observation], lanes_run: int) -> list[str]:
    """Separate backend-specific divergence from model or generator mistakes."""
    notes: list[str] = []
    failures: dict[int, list[Observation]] = {}
    for observation in observations:
        if observation.verdict.failed:
            failures.setdefault(id(observation.case), []).append(observation)
    for case_id, group in failures.items():
        lanes = sorted({o.lane for o in group})
        outcomes = {o.lane: o.verdict.outcome for o in group}
        seed = group[0].case.seed
        if len(lanes) > 1 and len(set(outcomes.values())) == 1:
            notes.append(
                f"seed {seed}: every lane ({', '.join(lanes)}) disagrees the same way "
                f"({group[0].verdict.outcome}) - suspect the model or the generator "
                "before the backends")
        elif len(lanes) == 1 and lanes_run == 1:
            notes.append(
                f"seed {seed}: {lanes[0]} disagrees ({group[0].verdict.outcome}) and no "
                "other lane ran - re-run this seed on the other lane before blaming the "
                "backend")
        elif len(lanes) == 1:
            notes.append(
                f"seed {seed}: only {lanes[0]} disagrees ({group[0].verdict.outcome}) - "
                "backend-specific, keep the reproducer")
        else:
            notes.append(f"seed {seed}: lanes disagree differently {outcomes}")
    return notes


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------


def prepare_lanes(tc: Toolchain, work: Path, wanted: Sequence[str],
                  cc: str) -> list[Lane]:
    lanes: list[Lane] = []
    for name in wanted:
        if name == "spv":
            lane = Lane(name="spv", target="spirv-vulkan")
            runner, skip = build_spirv_runner(tc, work, cc)
            lane.runner, lane.skip = runner, skip
            if lane.skip is None and tc.lavapipe_icd is None:
                lane.skip = "no lavapipe ICD (set LAVAPIPE_ICD)"
            if lane.skip is None and tc.path("llvm", "bin") is None:
                lane.skip = "no LLVM 22 from Nix for the SPIR-V build"
        elif name == "hip":
            lane = Lane(name="hip", target="amdgcn-amd-amdhsa")
            runner, skip = build_hip_runner(tc, work)
            lane.runner, lane.skip = runner, skip
            if lane.skip is None and tc.path("rocm", "bin", "clang") is None:
                lane.skip = "no ROCm clang from Nix for the AMDGCN build"
        else:
            raise SystemExit(f"unknown lane {name!r}")
        lanes.append(lane)
    return lanes


def report_lanes(lanes: Sequence[Lane]) -> None:
    for lane in lanes:
        if lane.usable:
            device = f" on {lane.device}" if lane.device else ""
            print(f"  lane {lane.name}: ready ({lane.runner}){device}")
        else:
            print(f"  lane {lane.name}: SKIPPED ({lane.skip})")


def self_test(tc: Toolchain, runner: BatchRunner, work: Path) -> ModeResult:
    """Every lane must pass a correct case and catch each deliberate fault."""
    checks: list[tuple[str, Case, str]] = [
        ("correct result", generate_case(424242, "k_fuzz_0"), Outcome.PASS),
        ("wrong expected value", generate_case(424243, "k_fuzz_0"), Outcome.MISMATCH),
        ("unwritten output slot",
         generate_case(424244, "k_fuzz_0", sabotage="unwritten"), Outcome.UNWRITTEN),
        ("write past the output",
         generate_case(424245, "k_fuzz_0", sabotage="oob"), Outcome.OOB),
    ]
    checks += [(f"seeded miscompile {fault}", faulty_case(fault), Outcome.MISMATCH)
               for fault in FAULTS]
    # The "wrong expected value" control perturbs the model, not the kernel.
    wrong = checks[1][1]
    perturbed = list(wrong.expected)
    slot = len(perturbed) // 2
    perturbed[slot] = (perturbed[slot] + 1) & 0xFFFFFFFF
    checks[1] = ("wrong expected value",
                 dataclasses.replace(wrong, expected=perturbed), Outcome.MISMATCH)

    active = [lane for lane in runner.lanes if lane.usable]
    if not active:
        print("self-test: every lane is skipped, nothing was proven")
        coverages = coverage([], runner.lanes, len(checks))
        print_coverage(coverages)
        return ModeResult(False, coverages)
    ok = True
    # A control passes when the lane produces the outcome it must, so coverage
    # counts caught controls, not clean ones: all but the first are meant to fail.
    caught: dict[str, list[bool]] = {lane.name: [] for lane in runner.lanes}
    missed: dict[str, int] = {lane.name: 0 for lane in runner.lanes}
    for lane in active:
        print(f"self-test lane {lane.name}:")
        cases = [case for _, case, _ in checks]
        observations = [o for o in runner.run_cases(cases, "self-test", [lane])
                        if o.lane == lane.name]
        for index, (label, _case, want) in enumerate(checks):
            found = observations[index].verdict if index < len(observations) else None
            if found is None or found.outcome == Outcome.SKIP:
                missed[lane.name] += 1
                ok = False
                detail = f" - {found.detail}" if found is not None and found.detail else ""
                got = "nothing" if found is None else found.outcome
                print(f"  {label}: want {want}, got {got}  <-- MISSED{detail}")
                continue
            hit = found.outcome == want
            caught[lane.name].append(hit)
            ok = ok and hit
            detail = f" - {found.detail}" if found.detail else ""
            print(f"  {label}: want {want}, got {found.outcome}"
                  f"{'' if hit else '  <-- MISSED'}{detail}")
        if lane.device:
            print(f"  device: {lane.device}")
        # The shrinker must reduce a seeded miscompile and keep it failing.
        target = len(checks) - len(FAULTS)
        if len(observations) > target and observations[target].verdict.failed:
            before = checks[target][1]
            after, verdict, steps = shrink(runner, lane, before, observations[target].verdict)
            kept = verdict.failed and size(after.program) < size(before.program)
            ok = ok and kept
            print(f"  shrinker: {steps}, still {verdict.outcome}"
                  f"{'' if kept else '  <-- DID NOT REDUCE'}")
            print("    " + "\n    ".join([*compiled(after.program).body(),
                                         store_line(compiled(after.program))]))
    coverages = []
    for lane in runner.lanes:
        row = Coverage(lane=lane.name, expected=len(checks),
                       note="" if lane.usable else (lane.skip or "unusable"))
        hits = caught[lane.name]
        row.compared = len(hits)
        row.skipped = missed[lane.name]
        row.failed = sum(1 for hit in hits if not hit)
        coverages.append(row)
    print_coverage(coverages)
    return ModeResult(ok and run_verified(coverages, runner.lanes), coverages)


def ops_mode(tc: Toolchain, runner: BatchRunner) -> ModeResult:
    """Check the model's claimed semantics against each lane, one op at a time."""
    cases = probe_cases()
    print(f"ops probe: {len(cases)} single-operation kernels")
    active = [lane for lane in runner.lanes if lane.usable]
    if not active:
        print("ops probe: every lane is skipped, nothing was checked")
        coverages = coverage([], runner.lanes, len(cases))
        print_coverage(coverages)
        return ModeResult(False, coverages)
    observations = runner.run_cases(cases, "ops")
    print_summary(observations)
    coverages = coverage(observations, runner.lanes, len(cases))
    print_coverage(coverages)
    failures = [o for o in observations if o.verdict.failed]
    for observation in failures[:20]:
        print(f"  {observation.lane} seed {observation.case.seed} "
              f"{observation.verdict.outcome}: {observation.verdict.detail}")
        print(f"    {observation.case.program.result.blood()}")
    ok = run_verified(coverages, runner.lanes)
    if failures:
        print("ops probe: the model's semantics disagree with a device; fix or narrow "
              "the generator before trusting a campaign")
    elif not ok:
        print("ops probe: not every kernel was compared on every lane; see the "
              "coverage lines above")
    else:
        print("ops probe: every operation agrees with the model on every lane")
    return ModeResult(ok, coverages)


MAX_SHRINKS = 4


def campaign(tc: Toolchain, runner: BatchRunner, count: int, seed: int,
             repro_dir: Path | None) -> ModeResult:
    cases = [generate_case(seed + i, "k_fuzz_0") for i in range(count)]
    started = time.time()
    observations = runner.run_cases(cases, "campaign")
    elapsed = time.time() - started
    print(f"campaign: {count} kernels from seed {seed} in {elapsed:.1f}s")
    print_summary(observations)
    coverages = coverage(observations, runner.lanes, count)
    print_coverage(coverages)
    for lane in runner.lanes:
        if lane.usable and lane.device:
            print(f"  {lane.name} device: {lane.device}")
    hollow = False
    for name, shapes in runner.shapes.items():
        loops, branches = (sum(shape[i] for shape in shapes) for i in range(2))
        print(f"  {name} compiled code: {loops}/{len(shapes)} kernels keep a loop, "
              f"{branches}/{len(shapes)} a generated branch")
        hollow |= count >= 20 and not (loops and branches)
    ok = run_verified(coverages, runner.lanes)
    failures = [o for o in observations if o.verdict.failed]
    if hollow and not failures:
        print("campaign: the optimizer removed every loop or every branch, so this run "
              "does not test control flow")
        return ModeResult(False, coverages)
    if not failures and ok:
        print("campaign: every kernel was compared on every lane and none disagreed")
        return ModeResult(True, coverages)
    if not failures:
        print("campaign: not every kernel was compared on every lane, so nothing is "
              "claimed about the kernels that were skipped")
        return ModeResult(False, coverages)
    notes = classify(observations, sum(1 for lane in runner.lanes if lane.usable))
    for note in notes:
        print("  " + note)
    if repro_dir is not None:
        seen = set()
        for observation in failures:
            key = (observation.case.seed, observation.verdict.outcome)
            if key in seen:
                continue
            seen.add(key)
            lane = runner.lane_by_name(observation.lane)
            if len(seen) <= MAX_SHRINKS:
                shrunken, verdict, steps = shrink(runner, lane, observation.case,
                                                  observation.verdict)
            else:
                shrunken, verdict = observation.case, observation.verdict
                steps = f"no, only the first {MAX_SHRINKS} failures are"
            target = repro_dir / f"seed{observation.case.seed}-{observation.lane}"
            save_reproducer(target, shrunken, Observation(shrunken, observation.lane, verdict),
                            [f"original: {observation.verdict.outcome} "
                             f"{observation.verdict.detail}",
                             f"shrunk: {steps}",
                             "rebuild both lanes with the same sources; the kernel in "
                             "app.blood is the shrunk one"])
            print(f"  saved reproducer {target}")
    return ModeResult(False, coverages)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Differential fuzzing of Blood GPU kernels against a Python model.")
    parser.add_argument("--self-test", action="store_true",
                        help="prove each lane can pass a good case and fail three bad ones")
    parser.add_argument("--ops", action="store_true",
                        help="check every operation's model semantics on each lane")
    parser.add_argument("--campaign", type=int, default=0, metavar="N",
                        help="run N generated kernels on every lane")
    parser.add_argument("--lane", action="append", choices=("spv", "hip"),
                        help="lane to use (repeatable; default both)")
    parser.add_argument("--seed", type=int, default=900000, help="campaign seed")
    parser.add_argument("--batch", type=int, default=8,
                        help="kernels per compiled module")
    parser.add_argument("--timeout", type=int, default=120,
                        help="seconds allowed per compile and per dispatch")
    parser.add_argument("--work", type=Path, default=None,
                        help="scratch directory (default: mktemp -d)")
    parser.add_argument("--keep", action="store_true", help="keep the scratch directory")
    parser.add_argument("--repro-dir", type=Path, default=None,
                        help="where to write reproducers (default: blood_gpu/fuzz-repro)")
    parser.add_argument("--gpu-lock", default=GPU_LOCK_DEFAULT,
                        help="lock file every HIP dispatch holds")
    parser.add_argument("--blood", default=os.environ.get("BLOOD_FUZZ_BLOOD", BLOOD_DEFAULT),
                        help="Blood compiler")
    parser.add_argument("--cc", default=os.environ.get("CC", "cc"),
                        help="C compiler for the Vulkan runner")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    if not (args.self_test or args.ops or args.campaign):
        parser.error("choose --self-test, --ops or --campaign N")

    work = args.work or Path(tempfile.mkdtemp(prefix="blood-fuzz-gpu-"))
    work.mkdir(parents=True, exist_ok=True)
    wanted = args.lane or ["spv", "hip"]

    print(f"blood: {args.blood}")
    tc = discover_toolchain(args.blood)
    for note in tc.notes:
        print(f"  toolchain: {note}")
    version = subprocess.run([args.blood, "--version"], capture_output=True, text=True,
                             env=tc.blood_env()) if Path(args.blood).exists() else None
    if version is not None and version.returncode == 0:
        print(f"compiler: {version.stdout.strip()}")
    lanes = prepare_lanes(tc, work, wanted, args.cc)
    report_lanes(lanes)
    runner = BatchRunner(tc=tc, lanes=lanes, work=work, timeout=args.timeout,
                         gpu_lock=args.gpu_lock, batch_size=max(1, args.batch))

    results: list[ModeResult] = []
    try:
        if args.self_test:
            results.append(self_test(tc, runner, work))
        if args.ops:
            results.append(ops_mode(tc, runner))
        if args.campaign:
            repro = args.repro_dir or Path(__file__).resolve().parent.parent / "blood_gpu" / "fuzz-repro"
            results.append(campaign(tc, runner, args.campaign, args.seed, repro))
    finally:
        if args.keep:
            print(f"scratch kept in {work}")
        else:
            shutil.rmtree(work, ignore_errors=True)
    ok = bool(results) and all(result.ok for result in results)
    proven: list[str] = []
    for result in results:
        for row in result.coverages:
            note = row.describe()
            if note not in proven:
                proven.append(note)
    verdict = "pass" if ok else "fail"
    if proven:
        verdict += " (" + "; ".join(proven) + ")"
    print("result: " + verdict)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
