"""Run a test script and force os._exit().

Belt-and-suspenders for teardown: the shim registers its own `atexit` MPI_Finalize,
so a normal interpreter exit is clean (verified at 24 ranks, job 12488025). This
runner additionally skips interpreter shutdown entirely by calling os._exit()
once results are flushed — useful for long-lived oneCCL communicators/KVS that
are deliberately leaked by the shim.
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
