# ECG-Reference-Audit

## Project Overview

How many reference labels must be added before the comparison between two fixed ECG scoring methods reverses? This package computes the smallest such addition set when it can prove the answer. It also reports bounds and unresolved searches. The public-release candidate includes a fictitious six-record example and the complete synthetic benchmark from the manuscript *How many diagnostic reference labels must change to reverse an ECG score comparison?*

## Scientific Motivation

Two ECG methods can rank the same cohort differently when evaluated against alternative definitions of a diagnostic reference label. A finite-cohort sensitivity analysis makes that dependence measurable. The investigator specifies which original reference zeros are eligible for addition and why. A feasible addition set identifies a way to reverse a comparison. Clinical adjudication would be needed to conclude that a particular diagnosis was missed.

## Mathematical Framework

Let $P$ be the original positive reference and $E$ the disjoint set of eligible records. Both score vectors remain fixed. Orient the paired difference $D$ against its initial sign. Search the subsets $S\subseteq E$ in order of cardinality for $D(P\cup S)>0$, or for $D(P\cup S)\geq\delta$ when the requested margin $\delta$ is positive. AP uses precision at distinct score thresholds. All members of a tie enter together. The difference of the two AP numerators is quadratic in the addition indicators. Integer enclosures and branch search can exclude entire cardinalities. A rational rescore checks each returned witness. [Derivation and certificate rules](docs/mathematics.md)

## Installation

Use Python 3.12, 3.13 or 3.14 and a local checkout of this version. From its root, run the following commands. The first creates a virtual environment. Activate it using the usual command for your shell before installing.

~~~console
python -m venv .venv
python -m pip install ".[benchmark]"
~~~

PowerShell activation is `.\.venv\Scripts\Activate.ps1`. On macOS or Linux use `source .venv/bin/activate`. For core-only use, install with `python -m pip install .`. [Installation and supported environments](docs/reproducibility.md)

## Quick Start

~~~console
ecg-reference-audit --example --exhaustive
ecg-reference-audit --example --bounds
ecg-reference-audit --example --margin 0.1 --exhaustive
ecg-reference-audit --example --margin 0.2 --exhaustive
ecg-reference-benchmark summary
~~~

The example begins at AP(A) = 1/6 and AP(B) = 1/2. Adding row `c` reverses the order with an oriented AP gap of 1/12. Margin 0.1 requires two additions, `b` and `c`, with gap 1/6. Margin 0.2 is unattainable across all eight subsets. [The six input rows](examples/six_records.csv)

For a pool of at most 16 candidates, `--bounds` reports the **attainable minimum and maximum** of AP(A) minus AP(B) at every addition count, with a subset attaining each extreme. The branch search uses less expensive outward bounds on larger pools. Those bounds can be conservative. The separate K=20 benchmark oracle uses integer enumeration.

~~~python
from ecg_reference_audit import audit, exact_ap

a = [1, 3, 4, 6, 2, 5]
b = [5, 6, 1, 4, 2, 3]
y = [1, 0, 0, 0, 0, 0]
eligible = [0, 1, 1, 1, 0, 0]
print(exact_ap(a, y))  # 1/6
print(audit(a, b, y, eligible)["upper"])  # 1
~~~

## Input Data Format

Use `ecg-reference-audit --input scores.csv --margin 0.005`. One row is one perturbation unit. Keep both scores and the reference on exactly the same rows.

| Field | Meaning |
| --- | --- |
| `score_a`, `score_b` | Finite scores. Larger values indicate stronger evidence. The CSV reader preserves decimal ordering and exact ties. |
| `positive` | Original binary reference indicator, 0 or 1. Missing references require an explicit study decision before analysis. |
| `eligible` | Frozen binary eligibility for a positive addition. Original positives cannot be eligible. |
| `weight` | Optional nonnegative integer multiplicity, default 1. Weight zero removes a row from the comparison. |
| `record_id` | Optional unique identifier returned for a witness. Omitting the column uses zero-based row positions. Supply de-identified inputs in an environment authorized for those data. |

Every selected row changes all its weighted copies and costs one addition. Several recordings from one patient remain separate units if supplied as separate rows. Actual patient linkage, groupwise treatment changes and clinical eligibility decisions must be handled in the study design.

## Output Interpretation

| Status | Interpretation |
| --- | --- |
| `exact` | A feasible witness of size $u$ and an exclusion of every smaller size establish the minimum. |
| `impossible` | Every admissible size is excluded for these inputs and this margin. |
| `bounded` | A feasible witness gives the upper bound. All sizes below the lower bound are excluded. The intervening sizes remain open. |
| `unresolved`, `initial_precision_ambiguous` | The search budget or grid precision leaves the decision open. |
| `initial_tie`, `no_base`, `no_eligible` | Respectively, no initial order to reverse, undefined original AP, or an empty pool of positive-weight candidates. |
| `timeout` in the archive | The historical wall-clock limit expired. The candidate's feasibility remains unresolved by that run. |

An exact rational witness verifies feasibility. Minimality also needs evidence for every smaller size. The `HiGHS_numeric_lower` field reports numerical solver output and the heuristic methods provide feasible upper bounds when their witnesses pass rescoring. [All fields and status conventions](docs/reproducibility.md)

## Reproducibility

~~~console
python -m unittest discover -s tests -v
ecg-reference-benchmark verify --workers 3
ecg-reference-benchmark generate --case 20 0 0 --output example_generated.csv
ecg-reference-benchmark replay --case 20 0 0 --workers 1 --output rerun.csv
~~~

The frozen **synthetic benchmark** has 360 generated cohorts, two margins and four methods. Of 720 specialized outcomes, 484 are exact minima, 63 are impossibility proofs, 10 have bounds only and 163 timed out. The raw CSV retains all 2,880 method runs, including failures. Row positions in its witness lists index the generated cohorts. A fresh timed run can finish differently on another machine. [Raw table](benchmarks/results/benchmark_raw.csv) · [720 specialized outcomes](benchmarks/results/specialized_720.csv) · [Reproduction instructions](docs/reproducibility.md)

## Limitations

Every proof applies to the specified score vectors, original reference, eligible records, multiplicities and margin. Changing the cohort or candidate definition creates a new question. An addition witness does not establish a diagnostic error, estimate the prevalence of missing diagnoses, or establish clinical validity. Deletions, score retraining and patient-level constraints across multiple rows are outside this implementation. The quadratic pair matrices and bounded search can exhaust memory or the search budget on large pools.

## Citation

Haoyi Wu. *ECG-Reference-Audit*, version 1.0.0-rc.1, research software accompanying *How many diagnostic reference labels must change to reverse an ECG score comparison?* The candidate has no assigned release DOI. Use the version-specific archived DOI once one has been issued. [Citation metadata](CITATION.cff) · [Release rights under review](LICENSE_RECOMMENDATION.md)
