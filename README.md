# GeoQNO: Data Re-Uploading Quantum Neural Operator for Geotechnical Surrogate Modeling of Rainfall Infiltration and Seismic Site Response

The data generators and code for the paper of the same title. Besides the generators, the repository holds the models,
their training settings and the scripts behind the tables of Sections III to VII and Appendices A and D.

## Digital twin

![An excavator digs along the toe of a slope. On the left it digs every segment and a slide buries its bucket. On the
right it stops where GeoQNO predicts a low factor of safety.](assets/geoqno_vortex_demo.gif)

An excavator digs along the toe of a slope after 24 h of rain, simulated in Vortex Studio (CM Labs). The slope is divided
into 30 segments, each with its own conductivity profile. On the left, the excavator digs every segment. On the right,
GeoQNO predicts the pressure head of each segment, from which the factor of safety follows, and the excavator stops if
the predicted factor of safety is at most 1.07. Over the whole shift, digging every segment causes six slides that bury
the bucket. With GeoQNO no slide occurs, but the excavator also stops at four safe segments (false alarms). In the same
shift, DeepONet and TF-QuanONet with their own calibrated thresholds avoid all six slides as well, with one and two
false alarms.

The video replays parts of two logged shifts with graphics, both from segment 8 on. A slide is triggered when the
excavator digs a segment for which the reference solution of the infiltration problem gives a factor of safety below 1.
Vortex computes the motion of the machine and the soil, not the pore water. Stopped segments are skipped and await
reinforcement, so the longer distance covered on the right is not a gain in productivity. The same video in full HD:
[MP4](assets/geoqno_vortex_demo.mp4).

## Datasets

The datasets are not stored here. Two generators recreate every draw of the paper from its number; every split of a
draw has its own random seed (`src/seeds.py`).

- [Rainfall infiltration](data/infiltration_generation.py): a 1 m loam column under steady rain, solved with the
  one-dimensional Richards equation (finite volumes, 200 cells). Input: the log saturated conductivity, a Gaussian
  random field, at 100 depths. Output: the pressure head after 24 h at 100 depths. Shifted set `ood_ks`: the reference
  conductivity tripled.
- [Seismic site amplification](data/site_amplification_generation.py): 30 soil layers on a damped elastic half-space,
  vertically propagating shear waves. Input: the log shear-wave velocity of the 30 layers, a Gaussian random field.
  Output: the amplification at 64 frequencies from 0.5 to 20 Hz.
- [Solver verification](data/solver_verification.py): the checks of Appendix A (grid refinement, method of lines,
  ponding, closed forms of the site response).

Each draw has 3,000 training, 500 validation and 1,000 test functions and 500 functions in each shifted set; every
model trains on the first 1,000 training functions. The paper uses these draws:

| Task | Tuning | Exploratory comparison | Confirmation |
|---|---|---|---|
| Infiltration | 0 | 0-14 (validation splits of 1-14) | 35-54 |
| Site amplification | 15 | 16-29 | 30-49 |

```
python data/infiltration_generation.py --draws 0-14,35-54 --workers 8
python data/site_amplification_generation.py --draws 15-49
python data/solver_verification.py --data data/infiltration
```

An infiltration draw takes about 6,600 column solves of 0.1 to 0.3 s each; `--workers` spreads them over processes
without changing the data. A site-amplification draw takes a few seconds. Each draw is written to
`data/<task>/draw<d>/` with a `meta.json` that lists the SHA-256 of every array. With the versions of
`requirements.txt` (pip wheels on Windows x86-64) and one BLAS thread, the generators reproduce the arrays of the paper
bit for bit (checked on validation splits of both tasks against the stored hashes).

## Code

Python 3.11 and the packages of `requirements.txt` (`pip install -r requirements.txt`). For GPU training, install the
CUDA build of the same PyTorch version from pytorch.org (the paper used 2.11.0 with CUDA 12.8). Run every command from
the repository root.

| Folder or file | Content |
|---|---|
| `configs/paper.json` | Protocol: draws, split sizes, parameter budget, tuning design, training settings |
| `configs/<task>/<model>.json`, `configs/diagnosis/` | Selected setting of every model, with its tuning design point and validation error |
| `src/geotech/` | Random fields, Richards solver, site response, task definitions, draw files |
| `src/layers.py`, `circuits.py`, `deeponet.py`, `tf_quanonet.py`, `geoqno.py`, `controls.py`, `ladder.py` | The models |
| `src/budget.py`, `src/models.py` | Architecture rules for the budget of 2,401 parameters (within 5%) and the model builder |
| `src/preprocessing.py` | Input representations (raw, PCA-16, PCA-32), target standardization, query coordinates |
| `src/training.py` | Ensemble training and float64 evaluation |
| `src/tuning.py` | The 32-point tuning designs and the selection rule |
| `src/seeds.py`, `src/statistics.py` | Seeds of every draw, split and run; comparison statistics |
| `src/infiltration/`, `src/site_amplification/` | `tuning.py`, `training.py`, `evaluation.py` of each task |
| `src/site_amplification/resonance.py` | Errors of the resonance frequency and the peak amplification (Section VI) |
| `src/diagnosis/training_changes.py` | The seven training changes of Section IV |
| `src/cost/` | Measurements of Section VII |
| `src/tables.py` | The diagnosis, results, resonance, controls and equal-depth tables from the runs |

Model names in the code:

| Paper | Code |
|---|---|
| DeepONet, TF-QuanONet, GeoQNO | `deeponet`, `tf_quanonet`, `geoqno` |
| C-DON, C-ISO (same-encoder controls) | `c_don`, `c_iso` |
| Diagnosis: classical branch with classical or circuit trunk | `classical_branch_classical_trunk`, `classical_branch_circuit_trunk` |
| Diagnosis: circuit branch with classical trunk | `circuit_branch_classical_trunk` |
| Diagnosis: fixed frequencies, random observable | `fixed_frequencies`, `random_observable` |

### Protocol

- Every model has 2,401 parameters within 5%, except the retrained models of Appendix D, which have 2,153 to 2,649.
  TF-QuanONet and the fixed-frequency and random-observable models are five-qubit circuits of 60 blocks.
- Tuning: 32 settings per model from a scrambled Sobol sequence (seed 0) over the space of the model, with the
  learning rate log-uniform on [1e-4, 3e-2] and the weight decay log-uniform on [1e-6, 1e-2]. Each setting trains one
  member on the tuning draw, and the lowest float64 validation error selects the setting. The selected settings are
  in `configs/`; `fixed_frequencies` ignores the phase initialization of its setting (all phases start at zero), and
  `random_observable` uses the setting of TF-QuanONet.
- Training: 90,000 AdamW steps (betas 0.9 and 0.999, eps 1e-8) on batches of 1,024 (function, query) pairs, in
  float32. The learning rate rises linearly over the first 2% of the steps and then follows a cosine to 1% of its
  peak. Weight decay acts on the weight matrices of dense layers, the Fourier-feature matrix and the encoding weights
  of the circuits, never on biases, angles, generators or the output constant. The validation error is computed every
  1,500 steps; each member returns to its best checkpoint, and every reported error is computed in float64.
- Every model trains with two initializations per draw. A comparison of two models uses the per-draw log ratio of
  their errors (each averaged over the two initializations); the ratio is the geometric mean over draws with a
  t-interval.

### Reproducing the tables

1. Generate the draws (see Datasets).
2. Tuning is optional, since `configs/` holds the selected settings:
   `python -m src.infiltration.tuning --model geoqno` (writes `runs/infiltration/geoqno/tuning/selected.json`; pass
   it to the training scripts with `--config`).
3. Train two initializations per draw:
   `python -m src.infiltration.training --model geoqno --draws 0-14,35-54`.
4. Score the trained members on a split: `python -m src.infiltration.evaluation --model geoqno --draws 35-54 --split
   test`. Each member is first reloaded and its validation error recomputed and compared with its run record.
   `python -m src.site_amplification.resonance --model geoqno --draws 30-49` does the same for the resonance errors.
5. Print the tables: `python -m src.tables`.

The runs each table needs:

| Table | Train | Score |
|---|---|---|
| Diagnosis (Section IV) | infiltration, draws 0-14: `deeponet`, `tf_quanonet` and the five diagnosis models | `test` on 0-14 |
| Training changes (Section IV) | `python -m src.diagnosis.training_changes` (draw 0) | none |
| Results (Section VI) | `deeponet`, `tf_quanonet`, `geoqno`: infiltration 0-14 and 35-54, site amplification 16-29 and 30-49 | infiltration `ood_ks` on 0-14, `test` and `ood_ks` on 35-54; site amplification `test` on 30-49 |
| Resonance (Section VI) | as for the results | `python -m src.site_amplification.resonance` for `deeponet`, `tf_quanonet`, `geoqno`: `test` on 30-49 |
| Controls (Section VI) | `c_don`, `c_iso`: infiltration 35-54, site amplification 30-49 | infiltration `test` and `ood_ks` on 35-54; site amplification `test` on 30-49 |
| Equal trunk depth (Appendix D) | infiltration 35-54: `c_iso --trunk-blocks 8`, `geoqno --trunk-blocks 14`; site amplification 30-49: `c_iso --trunk-blocks 20`, `geoqno --trunk-blocks 24`; and `geoqno`, `c_iso` as above | the same splits as for the controls, with the same `--trunk-blocks` |

`--trunk-blocks` sets the number of trunk blocks of `geoqno` or `c_iso` and leaves everything else as selected; its runs
go to `runs/<task>/<model>_trunk<N>/`. `src/tables.py` recomputes the ratios, intervals, draw counts and mean errors of
these tables and the Holm-adjusted p-values of the confirmation stages, of the resonance errors and of the comparison at
equal trunk depth. The Holm-adjusted p-values quoted for the exploratory stages were computed over larger families of
comparisons fixed in advance and are not recomputed here.

### Section VII

The measurements of the cost section, on an otherwise idle machine (results go to `runs/cost/`):

```
python -m src.cost.solver_timing --task infiltration
python -m src.cost.solver_timing --task site_amplification
python -m src.cost.training_time --task infiltration --model geoqno --draws 35-54
python -m src.cost.latency --task infiltration --model deeponet --draw 0 --input synthetic
python -m src.cost.latency --task infiltration --model tf_quanonet --draw 0 --input synthetic
python -m src.cost.latency --task infiltration --model geoqno --draw 35
python -m src.cost.latency --task site_amplification --model geoqno --draw 30
python -m src.cost.quantum_resources circuits --task infiltration --model tf_quanonet --draw 0
python -m src.cost.quantum_resources counts --circuits runs/cost/infiltration_tf_quanonet_draw0_circuits.json
python -m src.cost.quantum_resources shots --task infiltration --model tf_quanonet --draws 0-2 \
    --circuits runs/cost/infiltration_tf_quanonet_draw0_circuits.json
python -m src.cost.quantum_resources shots --task infiltration --model geoqno --draws 35-54 \
    --circuits runs/cost/infiltration_tf_quanonet_draw0_circuits.json
python -m src.cost.quantum_resources shots --task site_amplification --model geoqno --draws 30-49 \
    --circuits runs/cost/infiltration_tf_quanonet_draw0_circuits.json
python -m src.cost.noise --task infiltration --model tf_quanonet --draw 0
```

Training times are read from the run records (`wall_seconds_per_member`, the wall time of an ensemble divided by its
members), so they depend on the device and the number of members per run. The circuits are transpiled with Qiskit for
the fake backend of the IBM Heron r2 processor ibm_kingston (`qiskit-ibm-runtime`); device times are conversions from
its calibration snapshot, not measurements, and the GeoQNO circuits are scaled from the transpiled TF-QuanONet circuit
by their number of blocks. The noise study runs in density-matrix simulation with Qiskit Aer.

### Notes

- Runs never overwrite a file: training writes `runs/<task>/<model>/draw<d>_init<i>.npz` (weights, preprocessing,
  target statistics) and `.json` (seeds, setting, architecture, parameter counts, validation errors, wall time), and
  scoring writes `.<split>.json`.
- The seeds of every member follow from (task, model, draw, initialization), so a rerun draws the paper's initial
  parameters (single-precision draws can differ in the last bit between CPU types) and the same batches. The paper
  trained on one GPU in float32 with all members of a model
  and stage in one batched run; bit-identical results need the same device, library versions, grouping of members
  and batch sizes. On a CPU with one thread (`--threads 1`) the code is deterministic. Short float64 training runs on
  a CPU of every model and of the training changes were checked to give the same weights and validation errors, bit
  for bit, as the code that produced the paper's numbers.
- `--steps`, `--batch` and `--eval-every` lower the training effort for quick checks of the scripts only.
- The code of the digital-twin study of Section VIII, which runs in the commercial simulator Vortex Studio, of the
  comparison with the official QuanONet in Appendix B, and of the further operators and models of Appendix C is not part
  of this repository.

## Question

To get help on how to use the data or code, simply open an issue in the GitHub "Issues" section.

## License

Apache License 2.0, see [LICENSE](LICENSE).
