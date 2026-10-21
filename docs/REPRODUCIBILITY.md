# Reproducibility

Run all commands from the repository root. Python 3.12 is the tested interpreter. Install `requirements-validation.txt`; `requirements.txt` contains only the three scientific runtime dependencies. The extra validation dependencies support PDF inspection and citation schema validation. The source-checkout entry point does not depend on an editable package install.

## Quick workflow, no third-party data or compiler required

```text
python -m pip install -r requirements-validation.txt
python experiments/run.py check-manifest
python experiments/run.py smoke
python experiments/run.py test
```

The smoke test runs all four certificate methods on small fresh pilot samples. The test suite checks boundary completion, residual budgets, exact probabilities, independent binomial interval APIs, exhaustive stopping costs, calibration tolerance ranks and discrete distributions.

## Complete verification and numerical reproduction

```text
python experiments/run.py fetch-data
python experiments/run.py verify
python experiments/run.py reproduce --output build/reproduction
```

The download verifies both archive and instance SHA-256. Alternatively set `DRC_INSTANCE` to a verified local copy; the verification/reproduction commands check its checksum. Install `g++` with C++17 support on PATH, or set `CXX` to the compiler executable using normal shell environment syntax. Compiler binaries are not bundled. Full runs require outbound internet only for the initial dataset and dependency download; subsequent numerical work is offline.

Reproduction regenerates fresh paired analytic/random-walk pilots, analytic independent deployments, exact-binomial decisions and costs, global-band calibration and its validation, six exploratory noise screens, the negative solver setting, all five matched methods, exact finite powers, the independently evaluated positive setting, and negative global-band decisions. It recreates the 96 negative and 38 positive direct-deployment policies after freezing selections. All seed namespaces are fixed in configurations or in the documented negative-case implementation.

Every included CSV is compared row-by-row through a canonical SHA-256 excluding `wall_nanoseconds` and `wall_seconds`. Every NPZ member is compared as an array, including NaN placement. Calibration metadata are compared exactly. `build/reproduction/REPRODUCTION.json` records stage times and comparisons. Reference files are not overwritten. Use a fresh `--output` path for each rerun.

`verify` independently replays selected solver trajectories in a separate Python implementation, checks all 1,820,000 study run seeds for disjointness and budget constraints, replays 1,000 noise-1/2 runs against the fixed implementation, reconstructs positive certified selections, checks calibration rank probabilities, and checks held-out/reference interval consistency. Its temporary replay runs are verification work, not new study observations.

## Figures, tables and article

```text
python experiments/run.py assets
python experiments/run.py paper
python experiments/run.py check-paper
```

The first command draws all four figures from included CSV summaries and regenerates all four LaTeX tables and their source CSV copies. It writes `paper/NUMERICAL_CONSISTENCY.json`. The second uses `tectonic` (or `TECTONIC`) if present, otherwise runs `pdflatex`, `bibtex`, and two further `pdflatex` passes in `paper/`. A TeX installation may download standard packages on its first build. `paper/main.bbl` is included. No journal template has been imposed.

To generate assets from the isolated reproduced results, set `DRC_OUTPUT_ROOT` to `build/reproduction` before the `assets` command. With identical versions, figure PNGs and table text are compared during release validation; PDF timestamps can change file hashes despite identical content. `check-manifest` validates the delivered snapshot, not a deliberately rebuilt PDF. After authorized release edits/rebuilds, `python experiments/run.py manifest` refreshes the inventory and `check-manifest` checks it.

## Resources and tested commands

The release validation report gives measured times on the tested Windows system. No unmeasured Linux/macOS compatibility or memory benchmark is claimed. Portable path handling and standard subprocess arguments are used throughout. The largest frozen file is about 20 MB; no Git LFS dependency or compiler executable is required. Allow roughly 1 GB free disk for a working environment and duplicate outputs. This is a planning allowance, not a measured peak-memory claim.

## Numerical conventions

Logical solver cost is initialization plus flips, not elapsed seconds. Failed runs consume the deadline; overhead is charged only when another attempt starts. Completion on the boundary succeeds. The final attempt receives the residual budget when it cannot support another attempt plus overhead. Timing differences across machines are expected. Exact equality is tested on the release environment; a changed numerical stack may produce small floating-point differences that require inspection rather than altered reference results.

## Observed release runtimes

On the tested 8-logical-processor Windows system, the successful full numerical rerun took 18.55 minutes (1113.090 seconds). The fresh-environment smoke test took 23.471 seconds, 25 tests took 7.285 seconds including imports, and independent verification took 76.750 seconds. First-run imports/font caches affect these timings. Detailed stage times are in RELEASE_VALIDATION.json. Plan for roughly 15–25 minutes for full computation on a similar machine; this is a conservative allowance, not another measured benchmark.
