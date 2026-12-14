"""Run a test script and force os._exit().

The shim intentionally leaks its oneCCL communicator/KVS to avoid teardown
ordering crashes, which can leave a rank hung in MPI/oneCCL finalization after
all collectives complete. Tests that already wrote their results can bypass
that with this runner.
"""
import os
import runpy
import sys

path = sys.argv[1]
sys.argv = [path] + sys.argv[2:]
code = 0
try:
    runpy.run_path(path, run_name="__main__")
except SystemExit as exc:
    code = int(exc.code or 0)
except BaseException as exc:  # noqa: BLE001
    print(f"runner caught: {type(exc).__name__}: {exc}", flush=True)
    code = 1
sys.stdout.flush()
sys.stderr.flush()
os._exit(code)