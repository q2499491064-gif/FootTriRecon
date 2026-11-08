"""Generate the G-tier synthetic A4 three-view benchmark (see synthetic_benchmark/generate.py for options).

    python scripts/generate_synth_benchmark.py --source foot3d_mv --data <P> --out <OUT> --n-per-foot 3 --seed 0
    python scripts/check_synth_benchmark.py <OUT> --max 42
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from synthetic_benchmark.generate import main  # noqa: E402

if __name__ == '__main__':
    main()
