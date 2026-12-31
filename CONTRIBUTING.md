# Contributing to tinymind-rs

Contributions are welcome, from a corrected typo to a new layer. This page says
what fits, which rules are firm, and how to get a change merged.

## Before you start

- **Small changes** (documentation, a test, a clear bug fix): open a pull
  request directly.
- **Larger ones** (a new layer, a new example, a change to the public API): open
  an issue first, so that you don't spend time on something that doesn't fit.
- **Security problems:** follow [SECURITY.md](SECURITY.md), not a public issue.

## Good places to start

- Documentation that is wrong, unclear or missing.
- A test for a case that none covers.
- Timings on a board that [`bench/`](bench/README.md) does not list.
- A model that one of the [importers](tools/) refuses or converts wrongly. A
  small model file that shows the problem is a contribution in itself.
- Issues labelled
  [good first issue](https://github.com/danmcleran/tinymind-rs/labels/good%20first%20issue)
  or [help wanted](https://github.com/danmcleran/tinymind-rs/labels/help%20wanted).

## The rules that may surprise you

- **Results match tinymind (C++) bit for bit.** This crate is a port of
  [tinymind (C++)](https://github.com/danmcleran/tinymind), and every ported path
  is compared with it. A change to what a ported function computes, a fix
  included, normally starts in that repository and is then ported here. If you
  find a wrong result, open an issue here, and we will find out which side it
  belongs to.
- **Expected outputs come from the C++ build, or from the definition** of what is
  computed, not from this crate's own output. The files in `tests/golden/` come
  from the C++ build, except those of the `anomaly` and `float_to_int8` examples, which
  have no C++ counterpart.
- **No `unsafe`** in the library, not even behind a feature. It is
  `#![forbid(unsafe_code)]`.
- **`no_std` and no allocation** in the library. Code that needs `std` goes behind
  the `std` feature.
- **No new dependencies** in `Cargo.toml`, for the library, the examples or the
  tests. The only one is `libm`, which is optional and off by default. If you see
  no way around another one, open an issue before you write the code.
- **Public functions don't panic** and have doc comments. If a value or a size has
  to be within limits, the code checks it, at compile time where possible. A
  comment that states the limit is not enough.
- **Show that a new test can fail.** Break the code on purpose, or run the test on
  the version before the fix, and say in the pull request what you saw.
- **Rust 1.85 must still build it** (`rust-version` in `Cargo.toml`).

## Run the checks

These need only Rust, and cover most changes:

```bash
cargo fmt --check
cargo clippy --all-targets --all-features -- -D warnings
cargo test --all-features          # a few minutes
```

The full comparison with the C++ library also needs `g++`, a checkout of
tinymind (C++) next to this one, and Python with numpy, scikit-learn, XGBoost,
LightGBM and the ONNX and TFLite packages that
[`ci.yml`](.github/workflows/ci.yml) pins:

```bash
git clone https://github.com/danmcleran/tinymind ../tinymind
git -C ../tinymind checkout "$(cat TINYMIND_REF)"
PYTHON=/path/to/venv/bin/python scripts/compare-with-cpp.sh
```

The comparisons are in `scripts/compare/`, one file per group. With group names as arguments,
such as `networks trees`, the script runs only those.

If you changed what an importer in `tools/` writes, `scripts/regenerate-models.sh` (same
`PYTHON`) rewrites the committed modules.

You don't have to run the comparison, the
[Kani](https://github.com/model-checking/kani) proofs or the firmware under QEMU:
CI does, on every pull request. No board is needed either.

## Open the pull request

1. Fork the repository and make your change on a branch.
2. Update the documentation that describes what you changed. A change that users
   notice also gets a line under `[Unreleased]` in [CHANGELOG.md](CHANGELOG.md).
3. Open the pull request against `master`, and say what changes, why, and how you
   checked it.

If it is your first contribution here, CI starts once the maintainer has approved
the run. All required checks must pass. The pull request is then squashed into one
commit.

One person maintains this project, so a review can take a while. If you have heard
nothing after two weeks, a reminder is welcome.

## Code written with AI

It is allowed, and much of this repository was written that way. Say so in the pull
request, and only submit what you understand, have tested yourself and can answer
questions about.

## License

By contributing, you agree that your contribution is licensed under the
[MIT license](LICENSE) of this project. If you include someone else's work, name
the source and its license in the pull request.
