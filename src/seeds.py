"""Seed keys of the paper.

Every random number of the paper comes from a 63-bit seed derived from a text key: the SHA-256 of the UTF-8 key, its
first 8 bytes read as a big-endian integer, shifted right by one bit (key_seed). The keys below are the ones that made
the paper's datasets and runs, historical prefixes and task names included. They are part of the results: changing a
key changes every draw made from it.
"""
import hashlib
import operator


def key_seed(key):
    """63-bit seed of a text key."""
    return int.from_bytes(hashlib.sha256(key.encode('utf-8')).digest()[:8], 'big') >> 1


# ------------------------------------------------------------------------------------------------ datasets
# Task names of this repository -> task names in the data seed keys.
DATA_TASK_KEYS = {'infiltration': 'N2', 'site_amplification': 'SiteAmp'}


def split_seed(task, draw, split):
    """Seed of one split ('train', 'val', 'test', 'ood_*') of one draw (an integer) of a task: key
    'P1|<task key>|<draw>|<split>'. The Appendix A checks use the splits 'verify' and 'verify_ponding' of draw 0."""
    return key_seed(f'P1|{DATA_TASK_KEYS[task]}|{operator.index(draw)}|{split}')


# ------------------------------------------------------------------------------------------------ model runs
# A run member is named by (task, model, draw, init): init is 0 or 1 for the two initializations of a trained member
# and 'tune<k>' for trial k of the 32-point tuning design. Its key is
#   '<prefix>|<model key>|<task key>|B2|1000|<draw>|<init>|<stream>'
# with B2 the parameter budget of 2,401 +- 5 % and 1000 the number of training functions. The prefix and the model key
# are those of the runs that made the paper's numbers; the streams seed the initial parameters ('init'), the pair
# sampler ('batch'), the Fourier-feature matrix ('fourier'), the DeepONet head of C-DON ('head') and the random
# diagonal observable ('aux').
MODELS = ('deeponet', 'tf_quanonet', 'geoqno', 'c_don', 'c_iso')
DIAGNOSIS_KEYS = {'classical_branch_classical_trunk': 'L3', 'classical_branch_circuit_trunk': 'L4',
                  'circuit_branch_classical_trunk': 'L5r', 'fixed_frequencies': 'FF', 'random_observable': 'RD'}
TUNING_INITS = tuple(f'tune{k}' for k in range(32))
FIRST_LATER_DRAW = 15            # infiltration draws from 15 on were generated after the benchmark (paper: 35-54)
_STREAMS = {('P3', 'deeponet'): ('init', 'batch', 'fourier'), ('P3', 'qno'): ('init', 'batch'),
            ('P4d', 'requon'): ('init', 'batch'), ('P4f', 'requon'): ('init', 'batch'),
            ('P4i', 'c_iso'): ('init', 'batch'), ('P4i', 'c_don'): ('init', 'head', 'fourier', 'batch')}
_LADDER_STREAMS = ('init', 'batch', 'fourier', 'aux')


def _run_key(task, model, draw):
    """(prefix, model key) of the runs of a model on a draw of a task."""
    if task not in DATA_TASK_KEYS:
        raise ValueError(f'task {task!r}: use one of {tuple(DATA_TASK_KEYS)}')
    if model in DIAGNOSIS_KEYS:
        if task != 'infiltration':
            raise ValueError('the diagnosis models were trained on the infiltration task only')
        return 'P4b', DIAGNOSIS_KEYS[model]
    if model == 'geoqno':
        return ('P4d' if task == 'infiltration' else 'P4f'), 'requon'
    if model in ('c_don', 'c_iso'):
        return 'P4i', model
    if model in ('deeponet', 'tf_quanonet'):
        if task == 'infiltration' and draw >= FIRST_LATER_DRAW:      # confirmation runs, keyed like the diagnosis
            return 'P4b', 'L0' if model == 'deeponet' else 'L6'
        return 'P3', 'deeponet' if model == 'deeponet' else 'qno'
    raise ValueError(f'model {model!r}: use one of {MODELS + tuple(DIAGNOSIS_KEYS)}')


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def member_seeds(task, model, draw, init):
    """{stream: seed} of one member of the paper's runs. draw: a non-negative integer; init: 0 or 1 for a trained
    member, 'tune0' ... 'tune31' for a tuning trial (on the task's tuning draw)."""
    if not (_is_int(draw) and draw >= 0):
        raise ValueError(f'draw {draw!r}: use a non-negative integer')
    if not ((_is_int(init) and init in (0, 1)) or (isinstance(init, str) and init in TUNING_INITS)):
        raise ValueError(f'init {init!r}: use 0 or 1 (trained members) or tune0 ... tune31 (tuning trials)')
    prefix, model_key = _run_key(task, model, draw)
    streams = _LADDER_STREAMS if prefix == 'P4b' else _STREAMS[(prefix, model_key)]
    base = f'{prefix}|{model_key}|{DATA_TASK_KEYS[task]}|B2|1000|{draw}|{init}'
    return {s: key_seed(f'{base}|{s}') for s in streams}


def training_change_seeds(pair, selected_point):
    """Seeds {init, batch, aux, trunk_tf_w} of seed pair 0-3 of the training-change check (Section IV-A): TF-QuanONet
    with its selected infiltration configuration on the tuning draw. Pair 0 reuses the selected tuning trial's own
    init and batch seeds (selected_point = its index in the tuning design); pairs 1-3 have keys of their own. Every
    arm uses the same pairs, so the comparison between arms is paired. 'trunk_tf_w' seeds the redraw of the trunk
    frequencies of the log-uniform arm; its key is built from the aux seed."""
    if not (_is_int(pair) and 0 <= pair <= 3):
        raise ValueError(f'pair {pair!r}: use 0, 1, 2 or 3')
    if pair == 0:
        own = member_seeds('infiltration', 'tf_quanonet', 0, f'tune{operator.index(selected_point)}')
    else:
        own = {s: key_seed(f'P4a|C|N2|B2|{pair}|{s}') for s in ('init', 'batch')}
    aux = key_seed(f'P4a|C|N2|B2|aux|{pair}')
    return {'init': own['init'], 'batch': own['batch'], 'aux': aux,
            'trunk_tf_w': key_seed(f'P4a|{aux}|tf_w_trunk_loguniform')}
