"""Timing helpers of the cost measurements (Section VII).

time_calls(fn, warmup, repeats): `warmup` untimed calls of fn, then `repeats` calls, each timed on its own with
time.perf_counter_ns. summary_ms(durations_ns): n, median, 95th percentile (numpy, linear interpolation), mean and
minimum in milliseconds. The paper's protocol is 100 warm-up and 1,000 timed calls (WARMUP, REPEATS) and reports the
median. environment(): machine and library versions, stored with every timing.
"""
import importlib
import os
import platform
import sys
import time

import numpy as np

WARMUP, REPEATS = 100, 1000


def summary_ms(durations_ns):
    t = np.asarray(durations_ns, dtype=float) / 1e6
    return {'n': int(t.size), 'median_ms': float(np.median(t)), 'p95_ms': float(np.percentile(t, 95)),
            'mean_ms': float(t.mean()), 'min_ms': float(t.min())}


def time_calls(fn, warmup=WARMUP, repeats=REPEATS):
    for _ in range(int(warmup)):
        fn()
    ts = np.empty(int(repeats))
    for i in range(int(repeats)):
        t0 = time.perf_counter_ns()
        fn()
        ts[i] = time.perf_counter_ns() - t0
    return summary_ms(ts)


def environment(*modules):
    """Platform, processor, Python and numpy versions, the CPU count and the versions of the named modules."""
    out = {'platform': platform.platform(), 'processor': platform.processor(), 'machine': platform.machine(),
           'cpu_count': os.cpu_count(), 'python': sys.version.split()[0], 'numpy': np.__version__}
    for name in modules:
        out[name] = getattr(importlib.import_module(name), '__version__', None)
    return out
