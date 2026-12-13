"""Existing meshes give bitwise the same results as before line, quadratic
and manifold meshes were added (hashes in ``tests/data/main_hashes.json``,
computed with skfemx at affd309; see ``tests/bitwise_cases.py``)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from bitwise_cases import HASHES, cases  # noqa: E402


def test_results_bitwise_identical_to_main():
    old = json.loads(HASHES.read_text())
    new = cases()
    assert sorted(new) == sorted(old)
    bad = [k for k in old if new[k] != old[k]]
    assert not bad, f"results changed: {bad}"
