# [compiler] Four valid programs refused by the ownership checker

Status (2027-01-01):

- 1: posted as a comment, https://github.com/anomalyco/blood/issues/9016#issuecomment-8268337317.
  anomalyco/blood#1112 already reports this exact case; the comment now links it.
- 2: not posted. anomalyco/blood#1610 already has many reproductions and a proposed fix in
  `jtwebman/blood`; test this case against that fix first.
- 3: filed as https://github.com/anomalyco/blood/issues/14097
- 4: filed as https://github.com/anomalyco/blood/issues/14392, after a recheck on `v0.0.30` and `dev`
  `5de94c901`.

1 and 3 were rechecked on `v0.0.29` (`#c8e66b85`) and `dev` `911c8b2ff` before posting. All four still
reproduce on `v0.0.30` (`#76630ce8`). Another user confirmed 3 on `v0.0.30`, Linux x86_64.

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
