#!/usr/bin/env python3
"""Download the Open Run EU 42 last (CC BY-SA 4.0, Open Footwear) into ``data/openrun/`` and verify
its SHA-256. The file is git-ignored; it is also available in the private data repository
FootTriRecon-data under OpenRun/size42/.

    python scripts/fetch_openrun.py [dest_dir]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from shoe_cavity.openrun import OPENRUN_ATTRIBUTION, fetch_openrun  # noqa: E402

if __name__ == "__main__":
    dest = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "data" / "openrun"
    stl = fetch_openrun(dest)
    print(f"OK  {stl}\n    {OPENRUN_ATTRIBUTION}")
