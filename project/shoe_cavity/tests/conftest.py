import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))  # helpers.py


@pytest.fixture(scope="session")
def openrun_path():
    from shoe_cavity.openrun import default_openrun_path

    p = default_openrun_path()
    if p is None:
        pytest.skip("Open Run STL not available (run scripts/fetch_openrun.py)")
    return p


@pytest.fixture(scope="session")
def openrun_last(openrun_path):
    from shoe_cavity.openrun import load_openrun_last

    return load_openrun_last(openrun_path)


@pytest.fixture(scope="session")
def base_lattice():
    """The committed Open Run EU42 lattice (21 stations × 32 control points); no STL needed."""
    from shoe_cavity.last_param import LastLattice

    return LastLattice.load(Path(__file__).parents[1] / "docs" / "openrun42_lattice_S21_M32.npz")


@pytest.fixture(scope="session")
def cfg():
    from shoe_cavity.config import ShoeConfig

    return ShoeConfig()
