"""CPU latency of a trained operator (Section VII): single precision, batch size one, one thread.

A saved member (runs/<task>/<model>/draw<d>_init<i>.npz) is rebuilt in float32 (src.models.build in float32, then its
saved weights; the Hadamard and CNOT-ring matrices of the circuit models stay float64 as in training) and answers, on
one CPU thread (torch and BLAS/OpenMP), two calls on one input function u: one query (one branch input with one query
point, batch size one) and one whole function (the n_q query points of u in one batch). Each call is timed 1,000
times after 100 untimed warm-up calls (src.cost.timer); the paper reports the median. Before timing, the float32
function is compared with the float64 prediction of the same member (largest difference relative to the largest
float64 value).

The paper's members: DeepONet and TF-QuanONet of infiltration draw 0 (init 0, input: a standard-normal synthetic
function, numpy default_rng(0)) and the selected GeoQNO of infiltration draw 35 and site amplification draw 30 (init 0,
input: the first validation function of the draw). The input does not change the work of a call.

Usage, from the repository root, on an otherwise idle machine:

    python -m src.cost.latency --task infiltration --model deeponet --draw 0 --input synthetic
    python -m src.cost.latency --task site_amplification --model geoqno --draw 30

The result goes to runs/cost/<task>_<model>_draw<d>_init<i>_latency.json (or --out); an existing file is never
overwritten.
"""
import argparse
import contextlib
import sys
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import experiment as EX  # noqa: E402
from src import models as M  # noqa: E402
from src import preprocessing as PP  # noqa: E402
from src import training as TR  # noqa: E402
from src.cost import timer as TM  # noqa: E402
from src.cost.timer import time_calls  # noqa: E402
from src.geotech.draws import read_draw_split  # noqa: E402
from src.geotech.tasks import query_grid  # noqa: E402

INPUTS = ('val', 'synthetic')


@contextlib.contextmanager
def one_thread():
    """torch and the BLAS/OpenMP libraries on one thread; torch's thread count is restored afterwards."""
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with threadpool_limits(1):
            yield
    finally:
        torch.set_num_threads(before)


def load_float32(path, device='cpu'):
    """(float32 model, float64 model, preprocessing, target statistics, meta) of a saved member. The float32 model is
    built in float32 with the member's hyperparameters and seeds and then receives the saved (restored) weights."""
    m64, prep, stats, meta = EX.load_member(path, device=device)
    with np.load(path) as z:
        state = {k[len('restored.'):]: z[k] for k in z.files if k.startswith('restored.')}
    m32 = M.build(meta['task'], meta['model'], meta['hyperparameters'], [EX.model_seeds(meta['seeds'])],
                  [(stats['smin'], stats['smax'])], encoder=meta.get('encoder'), dtype=torch.float32,
                  device=device).model
    target = m32.state_dict()
    with torch.no_grad():
        for k, v in state.items():
            t = target[k]
            t.copy_(torch.as_tensor(np.asarray(v)).reshape(t.shape).to(dtype=t.dtype, device=t.device))
    m32.eval()
    return m32, m64, prep, stats, meta


class Calls:
    """The two timed calls of a one-member model on the first function of u (n, m): query() is one (branch input,
    query point) pair, function() all n_q query points of the function in one batch."""

    def __init__(self, model, prep, task, u, dtype=torch.float32, device='cpu'):
        self.model, self.prep, self.task = model, prep, task
        self.u = np.asarray(u, dtype=np.float64)[:1]
        self.y01 = PP.trunk_coords(task, query_grid(task)[0])
        x, tr = prep.branch(self.u), prep.trunk(self.y01)
        self.n_q = int(tr.shape[0])

        def t(a):
            return torch.as_tensor(np.ascontiguousarray(a), dtype=dtype, device=device)
        self.xq, self.yq = t(x[:1]), t(tr[:1])
        self.xf, self.yf = t(np.repeat(x[:1], self.n_q, axis=0)), t(tr)

    def query(self):
        with torch.no_grad():
            return self.model(self.xq, self.yq)

    def function(self):
        with torch.no_grad():
            return self.model(self.xf, self.yf)

    def check(self, model64, stats):
        """max |function() in physical units - float64 prediction| / max |float64 prediction|."""
        out = self.function()[0].detach().double().cpu().numpy().reshape(-1)
        phys = out * float(stats['sigma']) + float(stats['mu'])
        ref = TR.predict_physical(model64, self.prep, stats, self.u, self.y01)[0, 0]
        return float(np.abs(phys - ref).max() / np.abs(ref).max())


def input_function(task, how, draw=None, data_root=None):
    """(1, n_in) input: 'synthetic' = numpy default_rng(0) standard normal, 'val' = the first validation function of
    the draw."""
    if how == 'synthetic':
        return np.random.default_rng(0).standard_normal((1, PP.N_IN[task]))
    if how == 'val':
        return np.asarray(read_draw_split(EX.draw_dir(task, draw, data_root), 'val')['u'], dtype=np.float64)[:1]
    raise ValueError(f'input {how!r}: use one of {INPUTS}')


def member_latency(path, u, warmup=TM.WARMUP, repeats=TM.REPEATS):
    """Float32 check and timing summaries (ms) of the query and function calls of the member saved at path."""
    m32, m64, prep, stats, meta = load_float32(path)
    calls = Calls(m32, prep, meta['task'], u)
    rows = []
    with one_thread():
        chk = calls.check(m64, stats)
        for unit, fn, batch in (('query', calls.query, 1), ('function', calls.function, calls.n_q)):
            r = time_calls(fn, warmup, repeats)
            rows.append({'unit': unit, 'batch': batch, 'threads': torch.get_num_threads(), **r})
    return {'task': meta['task'], 'model': meta['model'], 'draw': meta['draw'], 'init': meta['init'],
            'n_q': calls.n_q, 'dtype': 'float32', 'device': 'cpu', 'float32_vs_float64_max_rel': chk, 'rows': rows}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--task', required=True, choices=EX.TASKS)
    ap.add_argument('--model', required=True, choices=('deeponet', 'tf_quanonet', 'geoqno'))
    ap.add_argument('--draw', type=int, required=True)
    ap.add_argument('--init', type=int, default=0)
    ap.add_argument('--input', choices=INPUTS, default='val',
                    help='val: first validation function of the draw (needs the data); synthetic: no data needed')
    ap.add_argument('--runs', default=None, help='folder holding <task>/<model>/ (default runs/)')
    ap.add_argument('--data', default=None, help='folder holding draw<d>/ (default data/<task>)')
    ap.add_argument('--warmup', type=int, default=TM.WARMUP)
    ap.add_argument('--repeats', type=int, default=TM.REPEATS)
    ap.add_argument('--out', default=None)
    a = ap.parse_args(argv)
    name = EX.member_name(a.draw, a.init)
    out = Path(a.out) if a.out else EX.RUNS / 'cost' / f'{a.task}_{a.model}_{name}_latency.json'
    if out.exists():
        raise FileExistsError(f'{out} exists; results are never overwritten')
    path = EX.runs_dir(a.task, a.model, a.runs) / f'{name}.npz'
    res = member_latency(path, input_function(a.task, a.input, a.draw, a.data), a.warmup, a.repeats)
    EX.write_json(out, dict(res, input=a.input, protocol={'warmup': a.warmup, 'repeats': a.repeats, 'threads': 1},
                            environment=TM.environment('torch')))
    for r in res['rows']:
        print(f'{a.task} {a.model} {name} {r["unit"]}: median {r["median_ms"]:.4g} ms')
    print(f'float32 vs float64: {res["float32_vs_float64_max_rel"]:.2e} -> {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
