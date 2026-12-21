"""The paper's comparison tables from the trained and scored members in runs/.

Usage, from the repository root (after training and scoring the members each table needs, see README.md):

    python -m src.tables [--table diagnosis|results|controls|training_changes|all] [--json out.json]

- diagnosis (Section IV): ratios on the test sets of infiltration draws 0-14. The first row compares TF-QuanONet
  with DeepONet with a Bonferroni-adjusted interval over the six comparisons declared for that benchmark; the other
  rows compare neighbouring models of the ladder with uncorrected 95% intervals.
- results (Section VI): GeoQNO against TF-QuanONet and DeepONet; mean errors, ratios with 95% intervals, the draws on
  which GeoQNO is more accurate, the first confirmation (interval below one) and the Holm-adjusted p-values of the
  five comparisons of the second confirmation.
- controls (Section VI): GeoQNO against the same-encoder controls c_don and c_iso on the confirmation draws, Holm
  adjustment over the six comparisons.
- training_changes (Section IV): see src/diagnosis/training_changes.py.
A row whose members are missing is reported as missing; failed runs (none in the paper) take the error of the mean
predictor of their draw.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src import experiment as EX  # noqa: E402
from src import statistics as ST  # noqa: E402
from src.diagnosis import training_changes as TC  # noqa: E402
from src.geotech.draws import parse_draws  # noqa: E402

INF, SA = 'infiltration', 'site_amplification'
BENCHMARK_COMPARISONS = 6      # comparisons declared for the benchmark of TF-QuanONet against DeepONet
DIAGNOSIS = (
    # label, trunk, model A, model B, Bonferroni family size (None: uncorrected 95% interval)
    ('TF-QuanONet/DeepONet', '--', 'tf_quanonet', 'deeponet', BENCHMARK_COMPARISONS),
    ('Circuit branch', 'classical', 'circuit_branch_classical_trunk', 'classical_branch_classical_trunk', None),
    ('Circuit branch', 'circuit', 'tf_quanonet', 'classical_branch_circuit_trunk', None),
    ('Fixed frequencies', 'circuit', 'fixed_frequencies', 'tf_quanonet', None),
    ('Random observable', 'circuit', 'random_observable', 'tf_quanonet', None),
)
DIAGNOSIS_DRAWS, DIAGNOSIS_SPLIT = '0-14', 'test'
RESULTS = (
    # setting, task, split, draws
    ('Infiltration', INF, 'val', '1-14'),
    ('  confirmation', INF, 'test', '35-54'),
    ('Tripled conductivity', INF, 'ood_ks', '0-14'),
    ('  confirmation', INF, 'ood_ks', '35-54'),
    ('Site amplification', SA, 'val', '16-29'),
    ('  confirmation', SA, 'test', '30-49'),
)
FIRST_CONFIRMATION = ((INF, 'test', '35-54', 'deeponet'),)
SECOND_CONFIRMATION = ((INF, 'test', '35-54', 'tf_quanonet'), (INF, 'ood_ks', '35-54', 'deeponet'),
                       (INF, 'ood_ks', '35-54', 'tf_quanonet'), (SA, 'test', '30-49', 'deeponet'),
                       (SA, 'test', '30-49', 'tf_quanonet'))
CONTROLS = (
    # setting, task, split, draws
    ('Infiltration, test sets', INF, 'test', '35-54'),
    ('Tripled conductivity, OOD sets', INF, 'ood_ks', '35-54'),
    ('Site amplification, test sets', SA, 'test', '30-49'),
)
SPLIT_NAMES = {'val': 'validation', 'test': 'test', 'ood_ks': 'OOD set'}


def _cmp(task, a, b, split, draws, runs_root, data_root, n_tests=1):
    """compare() of model a with model b, or {'missing': reason} when members are missing. data_root: the folder
    holding <task>/draw<d>/ (default data/), read only for failed runs."""
    try:
        res = EX.comparison(task, a, b, parse_draws(draws), split, runs_root,
                            Path(data_root) / task if data_root else None)
    except FileNotFoundError as e:
        return {'missing': f'{Path(e.filename).parent.name}/{Path(e.filename).name}' if e.filename else str(e)}
    if n_tests > 1:
        res.update(ST.summarize(res['log_ratio_by_draw'], n_tests=n_tests))
    return res


def diagnosis(runs_root=None, data_root=None, draws=DIAGNOSIS_DRAWS):
    rows = []
    for label, trunk, a, b, k in DIAGNOSIS:
        r = _cmp(INF, a, b, DIAGNOSIS_SPLIT, draws, runs_root, data_root, n_tests=k or 1)
        r.update(contrast=label, trunk=trunk, interval='ci_corrected' if k else 'ci95')
        rows.append(r)
    return rows


def results(runs_root=None, data_root=None, rows=RESULTS, second=SECOND_CONFIRMATION, first=FIRST_CONFIRMATION):
    out = []
    for setting, task, split, draws in rows:
        out.append({'setting': setting, 'task': task, 'split': split, 'draws': draws,
                    'tf_quanonet': _cmp(task, 'geoqno', 'tf_quanonet', split, draws, runs_root, data_root),
                    'deeponet': _cmp(task, 'geoqno', 'deeponet', split, draws, runs_root, data_root)})
    firsts = [dict(_cmp(t, 'geoqno', m, s, d, runs_root, data_root), comparison=f'{t} {s} {d} / {m}')
              for t, s, d, m in first]
    return {'rows': out, 'first_confirmation': firsts,
            'second_confirmation': _family([(t, s, d, m) for t, s, d, m in second], runs_root, data_root)}


def _family(items, runs_root, data_root):
    """Holm-adjusted confirmation of GeoQNO against each comparator of items [(task, split, draws, model)]."""
    lrs, missing = {}, {}
    for task, split, draws, model in items:
        name = f'{task} {split} {draws} / {model}'
        r = _cmp(task, 'geoqno', model, split, draws, runs_root, data_root)
        if 'missing' in r:
            missing[name] = r['missing']
        else:
            lrs[name] = r['log_ratio_by_draw']
    if missing:
        return {'missing': missing}
    return ST.confirm(lrs)


def controls(runs_root=None, data_root=None, rows=CONTROLS):
    out, lrs = [], {}
    for setting, task, split, draws in rows:
        row = {'setting': setting, 'task': task, 'split': split, 'draws': draws}
        for c in EX.CONTROLS:
            r = _cmp(task, 'geoqno', c, split, draws, runs_root, data_root)
            row[c] = r
            if 'missing' not in r:
                lrs[f'{setting} / {c}'] = r['log_ratio_by_draw']
        out.append(row)
    holm = ST.confirm(lrs) if len(lrs) == len(rows) * len(EX.CONTROLS) else {}
    for row in out:
        for c in EX.CONTROLS:
            if f'{row["setting"]} / {c}' in holm:
                h = holm[f'{row["setting"]} / {c}']
                row[c].update(p_holm=h['p_holm'], holm_label=h['label'])
    return out


def training_changes(runs_root=None):
    out_dir = Path(runs_root or EX.RUNS) / 'diagnosis' / 'training_changes'
    try:
        return TC.summary(TC.read_records(out_dir))
    except FileNotFoundError as e:
        return {'missing': str(Path(e.filename).name) if e.filename else str(e)}


# ------------------------------------------------------------------------------------------------ printing
def _ratio(r, key='ci95', draws=True):
    if 'missing' in r:
        return f'missing ({r["missing"]})'
    lo, hi = r[key]
    s = f'{r["ratio"]:.3f} [{lo:.3f}, {hi:.3f}]'
    return s + f' ({r["lower_draws"]})' if draws else s


def print_diagnosis(rows):
    print('Diagnosis of TF-QuanONet on infiltration (test sets of draws 0-14)')
    print(f'  {"Contrast":22s} {"Trunk":10s} Ratio [interval]')
    for r in rows:
        level = 'Bonferroni 99.17%' if r['interval'] == 'ci_corrected' else '95%'
        print(f'  {r["contrast"]:22s} {r["trunk"]:10s} {_ratio(r, r["interval"], draws=False)}'
              + ('' if 'missing' in r else f'  ({level})'))


def print_results(res):
    print('GeoQNO against TF-QuanONet and DeepONet (ratio [95% interval] (draws with lower GeoQNO error))')
    print(f'  {"Setting":22s} {"Split (draws)":22s} {"Mean error % G / T / D":24s} {"to TF-QuanONet":32s} to DeepONet')
    for row in res['rows']:
        t, d = row['tf_quanonet'], row['deeponet']
        n = len(parse_draws(row['draws']))
        split = f'{SPLIT_NAMES[row["split"]]} ({n})'
        if 'missing' in t or 'missing' in d:
            err = '--'
        else:
            err = f'{t["mean_error_percent"][0]:.2f} / {t["mean_error_percent"][1]:.2f} / ' \
                  f'{d["mean_error_percent"][1]:.2f}'
        print(f'  {row["setting"]:22s} {split:22s} {err:24s} {_ratio(t):32s} {_ratio(d)}')
    for r in res['first_confirmation']:
        if 'missing' in r:
            print(f'  First confirmation {r["comparison"]}: missing ({r["missing"]})')
        else:
            print(f'  First confirmation {r["comparison"]}: 95% interval {_ratio(r, draws=False)} -> '
                  f'{"confirmed" if r["ci95"][1] < 1 else "not confirmed"}')
    sec = res['second_confirmation']
    if 'missing' in sec:
        print(f'  Second confirmation: missing {sec["missing"]}')
    else:
        print('  Second confirmation (Holm over five):')
        for name, r in sec.items():
            print(f'    {name:45s} ratio {r["ratio"]:.3f}  Holm p {r["p_holm"]:.2e}  {r["label"]}')


def print_controls(rows):
    print('GeoQNO against the same-encoder controls (Holm over six)')
    for row in rows:
        g = next((row[c] for c in EX.CONTROLS if 'missing' not in row[c]), None)
        gerr = f'{g["mean_error_percent"][0]:.2f}%' if g else '--'
        print(f'  {row["setting"]}, GeoQNO {gerr}')
        for c in EX.CONTROLS:
            r = row[c]
            if 'missing' in r:
                print(f'    {c:6s} missing ({r["missing"]})')
                continue
            label = r.get('holm_label', '(Holm needs all six)')
            print(f'    {c:6s} error {r["mean_error_percent"][1]:.2f}%  ratio {_ratio(r)}  {label}')


def print_training_changes(res):
    print('Training changes of TF-QuanONet (validation, infiltration draw 0; ratio to the control)')
    if 'missing' in res:
        print(f'  missing ({res["missing"]})')
        return
    for change, s in res.items():
        print(f'  {change:30s} {s["ratio"]:.3f}')


def _plain(v):
    if isinstance(v, (np.generic, np.ndarray)):
        return v.tolist()
    raise TypeError(type(v).__name__)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--table', default='all', choices=('diagnosis', 'results', 'controls', 'training_changes', 'all'))
    ap.add_argument('--runs', type=Path, help='root of the runs (default: runs/)')
    ap.add_argument('--data', type=Path, help='root of the draws (default: data/); needed only for failed runs')
    ap.add_argument('--json', type=Path, help='also write the numbers to this file (refused if it exists)')
    a = ap.parse_args(argv)
    out = {}
    if a.table in ('diagnosis', 'all'):
        out['diagnosis'] = diagnosis(a.runs, a.data)
        print_diagnosis(out['diagnosis'])
    if a.table in ('results', 'all'):
        out['results'] = results(a.runs, a.data)
        print_results(out['results'])
    if a.table in ('controls', 'all'):
        out['controls'] = controls(a.runs, a.data)
        print_controls(out['controls'])
    if a.table in ('training_changes', 'all'):
        out['training_changes'] = training_changes(a.runs)
        print_training_changes(out['training_changes'])
    if a.json:
        with open(a.json, 'x', encoding='utf-8', newline='\n') as f:
            f.write(json.dumps(out, indent=1, default=_plain) + '\n')


if __name__ == '__main__':
    main()
