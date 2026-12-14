"""Run every topic script and report PASS/FAIL per topic.

A topic passes when its script exits with status 0, which each script does
only if all of its numeric self-checks pass.
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent

results = []
for topic in sorted(p for p in ROOT.iterdir() if p.is_dir() and p.name[:2].isdigit()):
    for script in sorted(topic.glob("*.py")):
        t0 = time.perf_counter()
        proc = subprocess.run([sys.executable, script.name], cwd=topic,
                              capture_output=True, text=True)
        dt = time.perf_counter() - t0
        status = "PASS" if proc.returncode == 0 else "FAIL"
        results.append((topic.name, status, dt))
        print(f"{topic.name:38s} {status}  ({dt:5.1f} s)")
        if proc.returncode != 0:
            print(proc.stdout[-2000:], proc.stderr[-2000:], sep="\n")

n_fail = sum(s == "FAIL" for _, s, _ in results)
print(f"\n{len(results) - n_fail}/{len(results)} topics passed")
sys.exit(1 if n_fail else 0)
