"""Training time per member (Section VII), read from the run records of src.experiment.train_members.

A record's wall_seconds_per_member is the wall time of its ensemble's training (90,000 steps with the validation
evaluations) divided by the number of members that trained together, so it depends on the device and on the ensemble
size (ensemble_size in the record). The paper reports, on a workstation GPU, 93 s per member for GeoQNO and 10 s for
DeepONet in the first infiltration confirmation runs (40 members per run, draws 35-54), and 156 s for TF-QuanONet on
infiltration with 30 members per run on an idle GPU.

Usage, from the repository root:

    python -m src.cost.training_time --task infiltration --model geoqno --draws 35-54

The summary is printed and, with --out, also written to a JSON file (never overwritten).
"""
import argparse
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import experiment as EX  # noqa: E402
from src.geotech.draws import parse_draws  # noqa: E402


def summary(task, model, draws, inits=(0, 1), runs_root=None):
    """Median and mean wall seconds per member over the members (draw, init) of a model; a missing record raises
    FileNotFoundError."""
    runs = EX.runs_dir(task, model, runs_root)
    recs = [EX.read_json(runs / f'{EX.member_name(d, i)}.json') for d in draws for i in inits]
    walls = [float(r['wall_seconds_per_member']) for r in recs]
    return {'task': task, 'model': model, 'draws': [int(d) for d in draws], 'inits': list(inits),
            'members': len(recs), 'median_seconds_per_member': statistics.median(walls),
            'mean_seconds_per_member': statistics.fmean(walls), 'min_seconds_per_member': min(walls),
            'max_seconds_per_member': max(walls),
            'ensemble_sizes': sorted({int(r['ensemble_size']) for r in recs}),
            'devices': sorted({str(r['device']) for r in recs}), 'steps': sorted({int(r['steps']) for r in recs})}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--task', required=True, choices=EX.TASKS)
    ap.add_argument('--model', required=True, choices=EX.MODELS + EX.DIAGNOSIS)
    ap.add_argument('--draws', required=True, help='draw numbers and ranges, e.g. 35-54')
    ap.add_argument('--inits', default='0,1', help='initializations (default %(default)s)')
    ap.add_argument('--runs', type=Path, help='root of the runs (default: runs/)')
    ap.add_argument('--out', type=Path, help='also write the summary to this JSON file')
    a = ap.parse_args(argv)
    res = summary(a.task, a.model, parse_draws(a.draws), [int(i) for i in a.inits.split(',')], a.runs)
    print(f'{a.task} {a.model}: {res["members"]} members, median {res["median_seconds_per_member"]:.1f} s per member '
          f'(mean {res["mean_seconds_per_member"]:.1f} s; ensembles of {res["ensemble_sizes"]}, {res["devices"]})')
    if a.out:
        EX.write_json(a.out, res)


if __name__ == '__main__':
    main()
