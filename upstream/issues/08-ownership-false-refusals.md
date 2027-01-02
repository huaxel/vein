# [compiler] Nine valid programs refused by the ownership checker

Status (2027-01-01):

- 1: posted as a comment, https://github.com/anomalyco/blood/issues/9016#issuecomment-8268337317.
  anomalyco/blood#1112 already reports this exact case; the comment now links it.
- 2: not posted. anomalyco/blood#1610 already has many reproductions and a proposed fix in
  `jtwebman/blood`; test this case against that fix first.
- 3: filed as https://github.com/anomalyco/blood/issues/14097
  It duplicates the second example of anomalyco/blood#12095, filed earlier; the issue does not link it yet.
- 4: filed as https://github.com/anomalyco/blood/issues/14392, after a recheck on `v0.0.30` and `dev`
  `5de94c901`.
- 5 to 9: not posted. 8 may share a cause with 4.

1 and 3 were rechecked on `v0.0.29` (`#c8e66b85`) and `dev` `911c8b2ff` before posting. 1 to 4 still
reproduce on `v0.0.30` (`#76630ce8`), as do 5 to 9. All nine still reproduce on `dev`
`c69945215`. Another user confirmed 3 on `v0.0.30`, Linux x86_64.

Found by `tools/blood_fuzz.py --families typed`. 1 to 3 reproduce on `dev`
`7b0ccc4bb` (`0.0.29 #094871af`) and on release `v0.0.28`, macOS arm64; 4 on releases `v0.0.29` and
`v0.0.28`. Each refuses valid code; none
accepts invalid code.

## 1. The last `match` on a local is treated as a move

Duplicate of anomalyco/blood#1112. Possibly the same cause as anomalyco/blood#9016, which reports it
for `t < s`.

```blood
namespace repro

fn total(o: Option<Vec<i64>>) -> i64 {
    match o { .Some(v) => v.len().to_i64(), .None => 0i64 }
}

fn refused() -> i64 {
    let o: Option<Vec<i64>> = .Some([1i64])
    match o {
        .Some(a) => {
            let inner = match o { .Some(b) => b[0], .None => 0i64 }
            inner + a[0]
        }
        .None => 0i64
    }
}

test "nested read-only match" { assert refused() == 2i64 }
```

`blood test` reports `[access] rejected live_view: cannot mutate or move `o` while view `a` borrows
it` at the inner `match o`. Neither match writes or moves `o`.

- Accepted when `o` is read again after the outer match, or when `o` is a parameter.
- Accepted when the inner match is replaced by a call that borrows `o`.
- Also refused with `if o is .Some(b)`, with `.Some(_)`, and with a user enum.

## 2. A named view cannot be passed to a function whose closure reads that parameter

Close to anomalyco/blood#1610 (still refused on `7b0ccc4bb`): a named `view str` passed to a function
is refused while the same place passed directly is accepted. There the function returns an owned
`str`; here it returns a `u64` and the trigger is a closure.

```blood
namespace repro

fn call(f: () -> u64) -> u64 { f() }

fn size(p: str) -> u64 { call({ => p.len() }) }

fn refused(q: str) -> u64 {
    let w: view str = q
    size(w)
}

test "closure over a read parameter" { assert refused("abc") == 3u64 }
```

`blood test` reports `[access] rejected view_escapes: borrowed view` at `size(w)`. The closure is only
passed to a call, and `size` returns a number, so nothing keeps the view.

- Accepted as `size(q)` or `size(w.to_owned())`.
- Accepted when `size` returns `p.len()` without the closure.
- Also refused when the closure reads `p.clone()` held in a local, although that is an owned copy.
  Accepted when it reads `std.text.concat(p, "")`.

No closure is needed when the function is generic. This is refused the same way, at the `dup`:

```blood
fn dup<T: std.Clone>(x: T) -> Vec<T> { [x.clone(), x.clone()] }

fn f() -> u64 {
    let o: Option<str> = .Some("ab")
    let w: view Option<str> = o
    match w {
        .Some(b) => dup<str>(b).len()
        .None => 0u64
    }
}
```

It is accepted as `match o`, or when `b` is read directly or by a function that is not generic.

## 3. A closure that writes one field conflicts with a view of another field

Rule 4 of `docs/features/ownership-spec.md` says a live view locks its place, not the places beside
it. That holds outside a closure but not inside one. This may be a deliberate limit on captures; if
so, the rule should say it.

```blood
namespace repro

struct P { a: str, v: Vec<u64> }

fn call(f: () -> u64) -> u64 { f() }

fn refused(mut p: P) -> u64 {
    let w: view str = p.a
    let n = call({ => p.v.push(2u64); p.v.len() })
    n + w.len()
}

test "closure writes a sibling field" {
    let p = P { a: "xyz", v: [1u64] }
    assert refused(mut p) == 5u64
}
```

`blood test` reports `[access] rejected live_view: cannot mutate or move `p` while view `w` borrows
it`.

- Accepted when `p.v.push(2u64)` runs outside the closure.
- Accepted when the closure only reads `p.v`.

## 4. `swap` of a refilled `move` parameter with the place its old value went to

```blood
namespace repro

fn f(move a: Vec<i64>, mut b: Vec<i64>) {
    a.push(8i64)
    b = move a
    a = [17i64]
    std.mem.swap(mut b, mut a)
}

test "t" {
    let b: Vec<i64> = [1i64, 2i64]
    f([7i64], mut b)
    assert b.len() == 1u64
}
```

`blood test` reports `[access] rejected live_view: cannot mutate or move `a` while a view of it is
still live` at the `swap`, and names the second `swap` argument as the borrow. The program has no view.

Accepted after any one of these changes:

- `a` is a local instead of a `move` parameter.
- The `push` before the move is removed.
- The old value moves into a new local instead of `b`.
- `swap` is written as three moves, or as `std.mem.replace(mut b, move a)`.

## 5. Writing one view field, when the new source was declared after the struct

```blood
namespace repro

struct H { a: view str, b: view str }

fn size(x: H) -> u64 { x.a.len() + x.b.len() }

test "t" {
    let q = "ab"
    let k = H { a: q, b: q }
    let g = "cde"
    k.a = g
    assert size(k) == 5u64
}
```

`blood test` reports `[lower] unsupported ownership: BIR ownership rule LenderKilled`.

Accepted after any one of these changes:

- `g` is declared before `k`.
- The whole struct is replaced: `k = H { a: g, b: q }`.
- The test reads `k.a.len() + k.b.len()` instead of passing `k` to a function.

With `a` as the only field, the write is refused in either order and with a direct read too, so that
may be a separate cause. anomalyco/blood#1863 has the same message for a one-field struct, but its
example also writes to the old source.

## 6. Replacing a struct while a view it returned is live, after a call stored a `mut` parameter in it

```blood
namespace repro

struct H { a: view str }

fn first(x: H) -> view str from { x } { x.a }
fn put(mut x: H, v: str) { x.a = v }

fn f(mut q: str, v: str) -> u64 {
    let k = H { a: q }
    put(mut k, q)
    let w: view str = first(k)
    k = H { a: v }
    w.len() + k.a.len()
}

test "t" {
    let q = "ab"
    assert f(mut q, "c") == 3u64
}
```

`blood test` reports `[access] rejected live_view: cannot mutate or move `k` while view `w` borrows it`.
`w` views `q`, not `k`.

Accepted after any one of these changes:

- `q` is a read parameter (still refused on `v0.0.29`).
- `put(mut k, q)` is written as `k.a = q` (still refused on `v0.0.29`).
- `first(k)` is written as `k.a`.

## 7. Storing the same `mut` parameter through a call twice

```blood
namespace repro

struct H { a: view str }

fn put(mut x: H, v: str) { x.a = v }
fn size(x: H) -> u64 { x.a.len() }

fn f(mut q: str) -> u64 {
    let k = H { a: q }
    put(mut k, q)
    put(mut k, q)
    size(k)
}

test "t" {
    let q = "ab"
    assert f(mut q) == 2u64
}
```

`blood test` reports `[access] rejected aliased_call_arguments` at the second `put`.

Accepted after any one of these changes:

- `q` is a read parameter.
- Either `put` is written as `k.a = q`.

## 8. `swap` of two fields, when one sibling came from a changed `move` parameter

```blood
namespace repro

struct S { a: Vec<i64>, b: Vec<i64> }
struct P { l: S, r: S }

fn f(move p: Vec<i64>) -> u64 {
    p.push(8i64)
    let x = P { l: S { a: move p, b: [] }, r: S { a: [], b: [1i64] } }
    std.mem.swap(mut x.r.a, mut x.r.b)
    let y = std.mem.replace(mut x.r, x.r.clone())
    y.a.len()
}

test "t" {
    assert f([7i64]) == 1u64
}
```

`blood test` reports `[access] rejected aliased_call_arguments` at the `swap`, whose arguments are
different fields.

Accepted after any one of these changes:

- The `push` is removed.
- `p` is a local instead of a `move` parameter.
- `p` is not moved into `x`.
- The later `replace` is written as `x.r = x.r.clone()`.

## 9. A struct's sources stay locked after a call stored a view of it in another struct

```blood
namespace repro

struct H { a: view str }
struct Out { h: view H }

fn stash(mut out: Out, x: H) { out.h = x }

fn f() -> u64 {
    let q = "ab"
    {
        let k = H { a: q }
        let first = H { a: q }
        let o = Out { h: first }
        stash(mut o, k)
    }
    let old = std.mem.replace(mut q, "xyz")
    old.len() + q.len()
}

test "t" {
    assert f() == 5u64
}
```

`blood test` reports `[access] rejected live_view` at the `replace`, although `k`, `first` and `o` ended
with the block. `move q` there is refused too.

Accepted after any one of these changes:

- `stash(mut o, k)` is written as `o.h = k`.
- `k` or `first` views another string.
- `q` is assigned (`q = "xyz"`) instead of passed to `replace`.

The same call is refused with `view_escapes` when the struct's sources end at different times:

```blood
fn f(p: str) -> u64 {
    {
        let q = "cd"
        let k = H2 { a: p, b: q }
        let first = H2 { a: p, b: q }
        let o = Out2 { h: first }
        stash2(mut o, k)
    }
    p.len()
}
```

`H2` has two `view str` fields. It is accepted as `o.h = k`, or when `p` is not read after the block.

Reading a source through a generic call is refused with `view_escapes` as well, at the `dup`:

```blood
fn dup<T: std.Clone>(x: T) -> Vec<T> { [x.clone(), x.clone()] }

fn f() -> u64 {
    let p = "ab"
    let k = H { a: p }
    let q = "cd"
    let m = H { a: q }
    let o = Out { h: k }
    stash(mut o, m)
    let n = dup<str>(p).len()
    n + o.h.a.len()
}
```

It is accepted without the `stash`, or when `p` is read directly or by a function that is not generic.
