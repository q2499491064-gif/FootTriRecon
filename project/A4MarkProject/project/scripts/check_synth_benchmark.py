"""Self-check of a generated synthetic benchmark: python scripts/check_synth_benchmark.py <OUT> [--max N]."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from synthetic_benchmark.check_sample import main  # noqa: E402

if __name__ == '__main__':
    main()
