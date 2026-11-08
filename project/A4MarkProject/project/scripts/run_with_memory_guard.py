"""Run a command and kill it if the machine's free physical memory drops under a floor (Windows).

The local machine is shared with the user's own work, so a background job must never push the free memory
under ~1.5 GB. This wrapper polls ``GlobalMemoryStatusEx`` and terminates the whole process tree when the
available physical memory is under ``--floor-gb`` (default 1.6, a safety margin over the 1.5 GB limit).

    python scripts/run_with_memory_guard.py --log outputs/x.guard.json -- python scripts/some_job.py --arg 1

Exit code: the child's exit code, 99 when the guard killed it, 98 when it refused to start. ``--log`` receives
the lowest machine-wide available memory seen while the child ran (the child's own peak is not measured).
"""
import argparse
import ctypes
import json
import subprocess
import sys
import time
from pathlib import Path


class _MemoryStatus(ctypes.Structure):
    _fields_ = [('dwLength', ctypes.c_ulong), ('dwMemoryLoad', ctypes.c_ulong),
                ('ullTotalPhys', ctypes.c_ulonglong), ('ullAvailPhys', ctypes.c_ulonglong),
                ('ullTotalPageFile', ctypes.c_ulonglong), ('ullAvailPageFile', ctypes.c_ulonglong),
                ('ullTotalVirtual', ctypes.c_ulonglong), ('ullAvailVirtual', ctypes.c_ulonglong),
                ('sullAvailExtendedVirtual', ctypes.c_ulonglong)]


def available_gb():
    status = _MemoryStatus()
    status.dwLength = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError('GlobalMemoryStatusEx failed')
    return status.ullAvailPhys / 2 ** 30


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--floor-gb', type=float, default=1.6)
    parser.add_argument('--interval', type=float, default=1.0)
    parser.add_argument('--log', type=Path, default=None)
    parser.add_argument('--start-min-gb', type=float, default=3.0,
                        help='refuse to start unless this much memory is available')
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command:
        parser.error('no command')
    free0 = available_gb()
    if free0 < args.start_min_gb:
        print(f'not starting: {free0:.2f} GB available < {args.start_min_gb} GB', file=sys.stderr)
        return 98
    child = subprocess.Popen(command)
    lowest, killed, started = free0, False, time.time()
    while child.poll() is None:
        free = available_gb()
        lowest = min(lowest, free)
        if free < args.floor_gb:
            subprocess.run(['taskkill', '/F', '/T', '/PID', str(child.pid)], capture_output=True)
            killed = True
            print(f'KILLED: available memory {free:.2f} GB < {args.floor_gb} GB', file=sys.stderr, flush=True)
            break
        time.sleep(args.interval)
    child.wait()
    info = dict(command=command, start_available_gb=round(free0, 2), min_available_gb=round(lowest, 2),
                floor_gb=args.floor_gb, killed_by_guard=killed, returncode=child.returncode,
                seconds=round(time.time() - started, 1))
    print(json.dumps(info), flush=True)
    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        args.log.write_text(json.dumps(info, indent=1), encoding='utf-8')
    return 99 if killed else child.returncode


if __name__ == '__main__':
    sys.exit(main())
