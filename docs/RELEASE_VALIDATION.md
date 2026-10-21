# Release validation — 21 October 2026

**Engineering: ready for an initial private repository. Public release: blocked by the requested unassigned licensing status and separate public-release approval.**

The sole author has not supplied a citation name or personal submission metadata. The manuscript retains explicit placeholders and CFF uses provisional collective project attribution. No acceptance or publication is claimed.

## Executed checks

| Check | Outcome | Measured elapsed time |
|---|---|---:|
| Fresh-environment smoke | Passed | 23.471 s |
| 25 mathematical tests | Passed | 7.285 s |
| Independent full-data verification | Passed | 76.750 s |
| Four figures and four tables | Passed | 4.963 s |
| 17-page LaTeX build | Passed | 2.971 s |
| Portable manuscript/source checker | Passed | 1.834 s |
| All principal numerical stages from scratch | Passed | 1113.090 s (18.55 min) |

The full rerun executed 1,820,000 actual study solver runs, reproduced **164 CSV files** with identical canonical numerical hashes, and reproduced **3468 NPZ arrays** exactly, including calibration draws and decisions. Calibration metadata also match exactly. Hardware-dependent `wall_nanoseconds` and `wall_seconds` were excluded. The 1,000 additional trajectory-replay runs are verification work, not extra study observations.

Fresh isolated dependency installation, optional editable installation, and dependency conflict checking succeeded. Important and transitive validation dependencies are pinned. The authoritative SATLIB archive and selected instance passed SHA-256 verification; neither is included in the release. See TESTED_ENVIRONMENT.json for the actual Python, package, platform, processor and compiler versions. No peak memory or non-Windows benchmark is claimed.

## Stage runtimes

| Stage | Seconds |
|---|---:|
| fresh matched pilots | 76.806 |
| analytic deployment validation | 13.564 |
| exact grid and costs | 35.537 |
| global band calibration | 72.043 |
| exploratory noise screen | 29.632 |
| negative solver | 270.937 |
| global matched comparison | 64.270 |
| finite power | 0.469 |
| positive solver | 478.336 |
| negative global band | 3.074 |

## Scientific and manuscript consistency

The statistical core, runtime models and both C++ solvers are byte-identical to the validated scientific sources. All four regenerated table files and all four figure PNGs match the validated originals byte-for-byte. The final PDF was rebuilt from the included LaTeX; it has 17 pages, 28 embedded fonts, 17 resolved bibliography keys and 52 unique reference labels. TeX warning checks, text bounds and rendered-page inspection passed. The only manuscript-text change in packaging corrects data availability to describe the SATLIB download instead of redistribution. No new research methods, settings or experiments were introduced. All 416 files in the original frozen scientific manifest remain unchanged.

The paper preserves the explicit exploratory selection of the positive solver noise setting, independent evaluation streams, shared-policy uncertainty calculations, pilot-cost interpretation and limits of single-instance evidence. No substantive mathematical or numerical inconsistency was found in these checks.

## Bibliographic and release limitations

Wolter’s complete author version had already been compared and its prior treatment is credited. A bounded fresh official-source check for Cayci et al. (2025) again encountered browser verification. Full-text originality clearance is therefore not claimed. The manuscript limits that comparison to abstract-supported scope and makes no theorem-level priority claim over the unavailable text. See BIBLIOGRAPHY.md.

Licenses remain unassigned by explicit instruction. The recommendation is MIT for original code plus CC BY 4.0 for original paper/figures/generated data, subject to ownership authorization; no permission is granted by that recommendation. SATLIB redistribution rights were not established, so only its attributed fetch procedure is supplied. Author identity/declarations, journal choice, license authorization and future public release remain the author’s decisions.

## Inventory and hygiene

FILE_MANIFEST.json records SHA-256 and byte size for every release file and is verified after final cleanup. Build outputs, downloaded inputs, dependency installations, compiler executables, caches, editable-install metadata and TeX intermediates are excluded from the delivered folder/archive. The folder was checked for personal machine paths, known secret patterns, accidental large binaries and internal development documents. No remote was initialized; nothing was submitted, pushed or published.

The machine-readable RELEASE_VALIDATION.json records command outcomes and measured times. 
