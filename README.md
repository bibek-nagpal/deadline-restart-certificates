# Finite-sample certificates for deadline restart decisions

Private research release accompanying an **unpublished** journal-neutral manuscript. Licenses are unassigned; public release is blocked pending the sole author's ownership/license decision and separate approval. Individual author details remain explicit placeholders. See [release decisions](docs/RELEASE_CHECKLIST.md).

The research question is when pilot runtimes can certify that restarting improves the probability of completing a fresh randomized run before a deadline, after charging restart overhead and pilot work.

The strongest contribution is a focused analysis of deadline restart certification: early censoring can prevent identification; on a rare-fast family DKW needs a quadratic pilot scale while established KL/exact-binomial procedures have a linear scale; a general lower bound establishes the linear necessity. Matched simulations and independent solver executions quantify finite-sample power and the reuse required to recover pilot costs. The confidence bands and deadline-restart objective are established tools, not claimed inventions.

## Contents

- `paper/`: complete LaTeX, bibliography, four figures and four tables, source summaries, compiled manuscript.
- `src/restart_certification/`: statistical and experiment implementations; `src/solver/`: auditable C++17 solver.
- `experiments/`: portable entry point, fixed configurations, independent reference checks, asset and input tools.
- `results/`: frozen numerical reference outputs, pilot counts, calibration samples and actual solver observations.
- `data/`: input attribution and checksum-verified download instructions; SATLIB itself is not bundled.
- `tests/`: 25 mathematical, probability, cost, calibration and implementation tests.
- `docs/`: reproduction instructions, validation, attribution, AI disclosure and release decisions.

## Requirements and installation

Use Python 3.12 and a C++17 `g++` compiler for full solver reproduction. Tectonic or a current TeX distribution with `pdflatex` and `bibtex` is needed only to rebuild the PDF. About 1 GB free disk is a comfortable allowance for dependencies, temporary outputs and builds; runtime and memory observations are in the [reproducibility guide](docs/REPRODUCIBILITY.md).

From the repository root, create an environment with `python -m venv .venv`. Activate it with `.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on macOS/Linux, then:

```text
python -m pip install -r requirements-validation.txt
python -m pip install --no-deps --no-build-isolation -e .
python experiments/run.py smoke
python experiments/run.py test
```

All commands also work directly from this source checkout without the optional editable installation. Compiler discovery uses `g++` on PATH or `CXX`; TeX discovery uses `tectonic` on PATH or `TECTONIC`, then `pdflatex`/`bibtex`. No local machine path is embedded in the scripts.

## Reproduce and verify

```text
python experiments/run.py fetch-data
python experiments/run.py verify
python experiments/run.py reproduce
python experiments/run.py assets
python experiments/run.py paper
python experiments/run.py check-paper
python experiments/run.py check-manifest
```

`reproduce` executes every principal numerical stage from fresh observations in `build/reproduction`, including **1,820,000 actual solver runs**, and compares all reference CSV values and NPZ arrays. Timing columns are excluded from numerical equality. It refuses a nonempty output directory; use `--output build/another-run` for another run. Frozen `results/` are preserved. `assets` regenerates the manuscript figures and tables from frozen summaries. PDF metadata and rendering-tool versions can change binary PDF hashes; see the guide before checking an intentionally rebuilt release manifest.

## Scope and interpretation

The declared certificate method must be fixed in advance: choosing whichever of several methods reports the strongest certificate needs additional error control. The positive solver noise setting was selected after an exploratory screen, then evaluated with independent streams. It is one instance, not evidence of cross-instance transfer or a universal restart advantage. Pilot expenditure often requires substantial repeated deployment to recover. Detailed statistical conventions and data fields are in [methods and provenance](docs/METHODS_AND_PROVENANCE.md).

## Citation and publication

Use `CITATION.cff` for provisional collective-project metadata. Replace its collective entry with the sole author's actual citation name before public distribution; do not list AI as an author. The manuscript is not accepted or published, and no DOI or repository URL is invented. See [bibliographic scope](docs/BIBLIOGRAPHY.md), [AI assistance](docs/AI_ASSISTANCE.md), and [licensing](docs/LICENSING.md).

Suggested repository name: `deadline-restart-certificates`.

Description: Reproducible finite-sample deadline restart certificates: identifiability, power, pilot costs, and independent solver evaluation.

Topics: `applied-mathematics`, `stochastic-processes`, `restart-strategies`, `finite-sample-inference`, `reproducible-research`, `randomized-algorithms`, `confidence-bands`.

For initial upload use a **private** GitHub repository. No remote has been initialized and nothing has been pushed or published. Upload this folder's release contents; local ignored `build/`, caches and virtual environments are not release files. The validated `FILE_MANIFEST.json` is the authoritative inventory.
