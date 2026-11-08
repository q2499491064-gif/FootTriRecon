"""scripts/b2_compare_locked.py must not report a pass when there is nothing to compare."""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location('b2_compare_locked', ROOT / 'scripts' / 'b2_compare_locked.py')
cmp_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cmp_mod)


def test_empty_directories_are_an_error_not_a_pass(tmp_path, monkeypatch):
    a, b = tmp_path / 'a', tmp_path / 'b'
    a.mkdir()
    b.mkdir()
    out = tmp_path / 'report.md'
    monkeypatch.setattr(sys, 'argv', ['b2_compare_locked.py', '--a', str(a), '--b', str(b), '--out', str(out)])
    with pytest.raises(SystemExit) as err:
        cmp_mod.main()
    assert err.value.code not in (0, None)
    assert '通过' not in out.read_text(encoding='utf-8').splitlines()[-1] or '无法判定' in out.read_text(encoding='utf-8')


def test_board_without_items_is_flagged():
    empty = dict(pooled={}, groups={}, intr={}, extr={})
    _, bad = cmp_mod.compare_board(empty, empty, 'rigid')
    assert bad == ['no comparable item']
