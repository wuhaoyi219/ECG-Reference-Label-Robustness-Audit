# Reproducing the synthetic benchmark

## What to reproduce

There are six candidate counts (20, 50, 100, 250, 500, 1000), three score profiles, 20 replicates per profile and two reversal margins (strictly positive and at least 0.005). Each synthetic cohort contains $4K$ records. All four comparison methods receive the same generated cohort. The generating seed sequence, frozen budget, mixing coefficients, tie rules and timing conventions are in the [synthetic protocol](../benchmarks/protocol.json).

| File under `benchmarks/results/` | Unit and purpose |
| --- | --- |
| `benchmark_raw.csv` | 2,880 original case–margin–method rows in their archived order. Raw SHA-256: `bc718f7020df59693823ac54738d012c1a335cf0260258ae036eeaa3483dc172`. |
| `specialized_720.csv` | All 720 specialized solver rows selected from the raw table, preserving fields, values and order. |
| `verification_720.csv` | One independent verification record per case–margin. Includes the checked cardinality range, any unconfirmed sizes and witness counts across the four methods. |
| `ground_truth_K20.csv` | 120 case–margin rows for 60 cohorts. Both margins use the same $2^{20}$ subsets in each cohort. |

The six-record CSV uses invented identifiers. A witness in the benchmark contains zero-based row positions in an array created by the generator. The benchmark measures computation on generated scores.

## Environment

From a local checkout use `python -m pip install ".[benchmark]"`. Core auditing and certificate replay require NumPy. The timing comparators, K=20 oracle and full property tests also use SciPy, scikit-learn or psutil. The command-line scripts are installed alongside the interpreter. Alternatively use `python -m ecg_reference_audit.cli` or `python -m ecg_reference_audit.benchmarks.cli`. The portable source distribution contains the tests and this guide. The wheel contains the two commands, example and all four result tables.

The environment file pins a Python 3.12 configuration. From the source root use `conda env create -f environment.yml`. To reproduce the historical numerical environment more closely, use Python 3.14.2, NumPy 2.5.1, SciPy 1.18.0 and scikit-learn 1.9.0. The packaged timing wrapper samples resident memory with psutil. Wall-clock limits, resident memory and numerical optimizer messages depend on machine, system load, solver build and thread settings. [Computational protocol](../benchmarks/protocol.json)

## Commands

Run in an authorized local directory. Outputs require a fresh path whose parent already exists. An interrupted regeneration can leave a partial output file. Choose a new name for a repeat. Use ordinary Python with assertions enabled for proof replay.

~~~console
ecg-reference-benchmark summary
ecg-reference-benchmark verify --workers 3
ecg-reference-benchmark manifest --output synthetic_grid.csv
ecg-reference-benchmark generate --case 20 0 0 --output generated_scores.csv
ecg-reference-benchmark replay --case 20 0 0 --workers 1 --output trial.csv
ecg-reference-benchmark replay --workers 8 --output fresh_timed_runs.csv
ecg-reference-benchmark oracle --case 0 0 --output one_exhaustive_cohort.csv
ecg-reference-benchmark oracle --output fresh_K20_truth.csv
python -m unittest discover -s tests -v
~~~

`summary` verifies all four byte hashes, the Cartesian product of cases and methods, provenance of the 720-row projection, and agreement with the archived K=20 oracle. `verify` reconstructs all 360 cohorts, independently rescores every saved witness with rational arithmetic, and reproves every reported exclusion. It retains archival timeouts even if a later search could resolve them. A checker timeout or discrepancy yields a nonzero exit. `oracle` recomputes all $2^{20}$ decisions per requested cohort using integer comparisons and compares feasible counts and minima with the frozen K=20 table.

`replay` runs the four historical competitors, the specialized branch search, the numerical HiGHS MILP, greedy search and random-prefix search. The historical budget was two seconds per warmed call, with eight worker lanes and one compute thread per lane. Input generation, exact witness verification and interpreter startup happen outside each timed call. The case-specific single-worker command tests the code path under a different scheduling condition.

## Reading one row

`K,profile,rep,margin,method` are the composite key. `baseline_positives` counts generated initial positives. `tied_fraction_A/B` and `candidate_spearman` describe scores. `runtime_s` is censored at the time cap. Memory columns are sampled in MiB. `nodes` and `prefixes` are method-specific work counters. Empty cells convey unavailable measurements.

The specialized `lower` excludes all smaller cardinalities and `upper` is the size of a verified feasible witness where present. An `impossible` row can have blank numeric endpoints. `integer_gap` is upper minus lower when both are present. Timeout rows have no feasible witness and retain a trivial lower bound of one when the initial ordering differs. `witness_rows` is the candidate row list. `exact_oriented_witness_gap` stores a fraction, and `verified_witness` records its check.

`numeric_optimum` and `numeric_infeasible` are floating-point MILP statuses. `HiGHS_numeric_lower` is its reported numerical lower bound. A rationally verified incumbent proves feasibility even if the optimizer hit a limit. `heuristic_witness` proves feasibility after rescoring. `unresolved` and `timeout` leave the decision open. All data rows and these distinctions are retained in the archive.

## What the public package can reproduce

It reproduces the teaching example, the computational benchmark, and the finite-cohort calculation on scores that a user is authorized to supply. Clinical waveform processing, model fitting, individual clinical scores, correspondence tables and patient identifiers are outside the distribution. Reproducing a manuscript clinical cohort requires separate access to its inputs, eligibility policy and original score provenance.
