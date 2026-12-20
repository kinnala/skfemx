# Vendored springrep

| | |
|---|---|
| Crate | [`springrep` 2.5.0](https://crates.io/crates/springrep/2.5.0) |
| Upstream | <https://github.com/springcraft-ai/springrep> |
| Licence | MIT OR Apache-2.0 (`LICENSE-MIT`, `LICENSE-APACHE`; skfemx ships it under MIT, `LICENSES/springrep-MIT.txt`) |
| Archive sha256 | `2bd336b555b494e44913ecdaddd6baa9c6f81b3a50f9b816ba9078ebdaf7c83f` (checked against the crates.io index) |
| Vendored on | 2026-12-20 |

Everything here except `patches/` is written by `scripts/vendor_springrep.py`:
edit the kernel only through a patch, so that an upgrade replays the change.
The sources (`src/`, `build.rs`, `README.md`, `CHANGELOG.md`, `clippy.toml`)
are upstream's, verbatim, before the patches. `Cargo.toml` is generated: no
profiles (the workspace root sets them) and only the carried integration tests:
`booleans`, `classify`, `distance`, `history`, `imprint`, `nearest`. Upstream's `rust-toolchain.toml` (it pins Rust 1.99) is not copied: the
crate must build with Pyodide's Rust 1.93.0, which CI checks.

## Patches

* `patches/0001-rust-1.93.patch`: Build with Rust 1.93, the toolchain of Pyodide 314

## Upgrading

```bash
python scripts/vendor_springrep.py NEW_VERSION
```

downloads the release, checks its checksum, replaces the files, applies the
patches (a patch that no longer applies stops it: refresh the patch), and runs
the unit tests, the carried tests and `cargo +1.93.0 check`. Upgrade
deliberately, in a pull request of its own that holds only this directory's
diff; read upstream's `CHANGELOG.md` for changes to the API skfemx uses.
