#!/usr/bin/env python3
"""Vendor the springrep B-rep kernel into crates/springrep.

    python scripts/vendor_springrep.py 2.5.0            # from crates.io
    python scripts/vendor_springrep.py 2.5.0 --crate springrep-2.5.0.crate
    python scripts/vendor_springrep.py 2.5.0 --no-test  # skip the cargo checks
    python scripts/vendor_springrep.py --check          # CI: is the copy upstream + patches?

The crate's sources are copied verbatim: src/ (its unit tests and their
fixtures included), build.rs, README.md (lib.rs includes it as the crate's
documentation), CHANGELOG.md, clippy.toml and both licence files, plus the
integration tests in CARRIED_TESTS. Cargo.toml is written here (no profiles,
which only the workspace root may set, and no tests that are not carried).
Then every patch in crates/springrep/patches/ is applied in name order with
`git apply`, VENDORED.md is rewritten, and, unless --no-test, the unit tests,
the carried tests and a check with Pyodide's Rust toolchain are run.

The download is checked against the checksum in the crates.io index. An
upstream release that adds dependencies is refused: skfemx relies on the
kernel having none.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

try:
    import tomllib
except ImportError:  # Python < 3.11
    tomllib = None

NAME = "springrep"
ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / "crates" / NAME
INDEX_URL = f"https://index.crates.io/sp/ri/{NAME}"
CRATE_URL = "https://static.crates.io/crates/{name}/{name}-{version}.crate"

# Copied from the crate's root, replaced on every run.
FILES = ["build.rs", "README.md", "CHANGELOG.md", "clippy.toml", "LICENSE-MIT", "LICENSE-APACHE"]
# Integration tests carried along: they cover the APIs skfemx uses (booleans,
# point classification, distances, imprinting and face names).
CARRIED_TESTS = ["booleans", "classify", "distance", "history", "imprint", "nearest"]
# The Rust toolchain of the targeted Pyodide (RUST_TOOLCHAIN in Pyodide's
# Makefile.envs); the vendored crate must build with it.
PYODIDE_RUST = "1.93.0"


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "skfemx-vendor-script"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def index_entry(version: str) -> dict:
    for line in fetch(INDEX_URL).decode().splitlines():
        entry = json.loads(line)
        if entry["vers"] == version:
            return entry
    sys.exit(f"{NAME} {version} is not in the crates.io index")


def extract(data: bytes, into: Path) -> Path:
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        for m in tar.getmembers():
            p = Path(m.name)
            if p.is_absolute() or ".." in p.parts or not (m.isfile() or m.isdir()):
                sys.exit(f"refusing archive member {m.name!r}")
        tar.extractall(into)
    (top,) = [p for p in into.iterdir() if p.is_dir()]
    return top


def cargo_toml(src: Path, version: str) -> str:
    if tomllib is None:
        sys.exit("Python 3.11 or later is needed (tomllib)")
    orig = tomllib.loads((src / "Cargo.toml.orig").read_text())
    pkg = orig["package"]
    if pkg["version"] != version:
        sys.exit(f"the archive is version {pkg['version']}, not {version}")
    for table in ("dependencies", "dev-dependencies", "build-dependencies"):
        if orig.get(table):
            sys.exit(f"{NAME} {version} has {table}: {sorted(orig[table])}; skfemx vendors it only without")
    for t in CARRIED_TESTS:
        if not (src / "tests" / f"{t}.rs").is_file():
            sys.exit(f"tests/{t}.rs is not in {NAME} {version}")
    lines = [
        "# Written by scripts/vendor_springrep.py: do not edit; see VENDORED.md.",
        "[package]",
        f'name = "{NAME}"',
        f'version = "{version}"',
        f'edition = "{pkg["edition"]}"',
        f'license = "{pkg["license"]}"',
        f"description = {json.dumps(pkg['description'])}",
        f'repository = "{pkg["repository"]}"',
        "publish = false",
        'build = "build.rs"',
        "autotests = false",
        "autoexamples = false",
        "autobenches = false",
        "",
        "[lib]",
        'path = "src/lib.rs"',
        "",
    ]
    for t in CARRIED_TESTS:
        lines += ["[[test]]", f'name = "{t}"', f'path = "tests/{t}.rs"', ""]
    lines += ["[dependencies]", ""]
    if "lints" in orig:
        sys.exit("upstream added a [lints] table: carry it over in cargo_toml()")
    return "\n".join(lines)


def patch_subject(p: Path) -> str:
    for line in p.read_text().splitlines():
        if line.startswith("Subject:"):
            return line.split(":", 1)[1].strip()
    return "(no Subject: line)"


def vendored_md(version: str, sha: str, patches: list[Path]) -> str:
    today = datetime.date.today().isoformat()
    plist = "\n".join(f"* `patches/{p.name}`: {patch_subject(p)}" for p in patches) or "* none"
    tests = ", ".join(f"`{t}`" for t in CARRIED_TESTS)
    return f"""# Vendored springrep

| | |
|---|---|
| Crate | [`{NAME}` {version}](https://crates.io/crates/{NAME}/{version}) |
| Upstream | <https://github.com/springcraft-ai/springrep> |
| Licence | MIT OR Apache-2.0 (`LICENSE-MIT`, `LICENSE-APACHE`; skfemx ships it under MIT, `LICENSES/springrep-MIT.txt`) |
| Archive sha256 | `{sha}` (checked against the crates.io index) |
| Vendored on | {today} |

Everything here except `patches/` is written by `scripts/vendor_springrep.py`:
edit the kernel only through a patch, so that an upgrade replays the change.
The sources (`src/`, `build.rs`, `README.md`, `CHANGELOG.md`, `clippy.toml`)
are upstream's, verbatim, before the patches. `Cargo.toml` is generated: no
profiles (the workspace root sets them) and only the carried integration tests:
{tests}. Upstream's `rust-toolchain.toml` (it pins Rust 1.99) is not copied: the
crate must build with Pyodide's Rust {PYODIDE_RUST}, which CI checks.

## Patches

{plist}

## Upgrading

```bash
python scripts/vendor_springrep.py NEW_VERSION
```

downloads the release, checks its checksum, replaces the files, applies the
patches (a patch that no longer applies stops it: refresh the patch), and runs
the unit tests, the carried tests and `cargo +{PYODIDE_RUST} check`. Upgrade
deliberately, in a pull request of its own that holds only this directory's
diff; read upstream's `CHANGELOG.md` for changes to the API skfemx uses.
"""


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def vendored_version() -> str | None:
    manifest = DEST / "Cargo.toml"
    if manifest.is_file() and tomllib is not None:
        return tomllib.loads(manifest.read_text())["package"]["version"]
    return None


def apply(dest: Path, patch: Path) -> None:
    """`git apply` the patch (paths relative to the crate) inside `dest`."""
    cmd = ["git", "apply", "--whitespace=nowarn"]
    if dest.is_relative_to(ROOT):
        cmd.append(f"--directory={dest.relative_to(ROOT).as_posix()}")
        cwd = ROOT
    else:
        cwd = dest  # outside the repository git apply works as patch(1) does
    print("+", " ".join(cmd + [patch.name]), flush=True)
    subprocess.run(cmd + [str(patch)], cwd=cwd, check=True)


def vendor(dest: Path, version: str, data: bytes, sha: str, patches: list[Path]) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        src = extract(data, Path(tmp))
        manifest = cargo_toml(src, version)
        dest.mkdir(parents=True, exist_ok=True)
        for p in ["src", "tests", *FILES]:
            q = dest / p
            if q.is_dir():
                shutil.rmtree(q)
            elif q.exists():
                q.unlink()
        shutil.copytree(src / "src", dest / "src")
        for f in FILES:
            shutil.copy2(src / f, dest / f)
        (dest / "tests").mkdir()
        for t in CARRIED_TESTS:
            shutil.copy2(src / "tests" / f"{t}.rs", dest / "tests" / f"{t}.rs")
        (dest / "Cargo.toml").write_text(manifest)
    for p in patches:
        apply(dest, p)
    (dest / "VENDORED.md").write_text(vendored_md(version, sha, patches))


def tree(d: Path) -> dict[str, bytes]:
    out = {}
    for f in sorted(d.rglob("*")):
        if f.is_file():
            data = f.read_bytes()
            if f.name == "VENDORED.md":  # the date may differ
                data = b"\n".join(l for l in data.split(b"\n") if not l.startswith(b"| Vendored on |"))
            out[f.relative_to(d).as_posix()] = data
    return out


def check(version: str, data: bytes, sha: str, patches: list[Path]) -> None:
    """Vendor afresh into a scratch directory and compare with crates/springrep."""
    with tempfile.TemporaryDirectory() as tmp:
        fresh = Path(tmp) / NAME
        (fresh / "patches").mkdir(parents=True)
        for p in patches:
            shutil.copy2(p, fresh / "patches" / p.name)
        vendor(fresh, version, data, sha, sorted((fresh / "patches").glob("*.patch")))
        want, have = tree(fresh), tree(DEST)
    bad = sorted(k for k in want.keys() | have.keys() if want.get(k) != have.get(k))
    for k in bad:
        what = "missing" if k not in have else "not upstream's" if k not in want else "differs"
        print(f"crates/{NAME}/{k}: {what}")
    if bad:
        sys.exit(f"crates/{NAME} is not {NAME} {version} with its patches: edit the kernel only through patches/")
    print(f"crates/{NAME} is {NAME} {version} with {len(patches)} patch(es), file for file")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("version", nargs="?", help="default: the vendored version")
    ap.add_argument("--crate", type=Path, help="a downloaded .crate file instead of fetching it")
    ap.add_argument("--no-test", action="store_true", help="skip the cargo checks")
    ap.add_argument(
        "--check", action="store_true", help="change nothing: check that the vendored copy is the release plus the patches"
    )
    args = ap.parse_args()
    version = args.version or vendored_version()
    if version is None:
        sys.exit("give the version to vendor")

    entry = index_entry(version)
    if entry.get("yanked"):
        print(f"warning: {NAME} {version} is yanked", file=sys.stderr)
    data = args.crate.read_bytes() if args.crate else fetch(CRATE_URL.format(name=NAME, version=version))
    sha = hashlib.sha256(data).hexdigest()
    if sha != entry["cksum"]:
        sys.exit(f"checksum mismatch: archive {sha}, index {entry['cksum']}")
    patches = sorted((DEST / "patches").glob("*.patch"))

    if args.check:
        check(version, data, sha, patches)
        return
    vendor(DEST, version, data, sha, patches)
    print(f"vendored {NAME} {version} into {DEST.relative_to(ROOT)} with {len(patches)} patch(es)")
    if not args.no_test:
        run(["cargo", "test", "-p", NAME, "--lib", "--tests", "-q"])
        run(["cargo", f"+{PYODIDE_RUST}", "check", "-p", NAME, "--lib", "--tests"])


if __name__ == "__main__":
    main()
