# krein/ — "What a Krein String Sees in Its Weights" (v1.1)

Paper: `paper/krein_v1_1.tex` / `.pdf` (DOI 10.5281/zenodo.23038257). Applies the calculus of `satz1/`
(concept DOI 10.5281/zenodo.22847188) to the drift of Krein strings built from the Riemann zeros.

| Folder | Content |
|---|---|
| `paper/` | tex, pdf, figure script and figure data (JSON hashed in the manifest); fig2_worlds is a repository figure |
| `certify/` | `krein_prop_A_exact.py` — exact certificates of every PROVED statement, with negative probes; `reference/` independent checks; `logs/` |
| `worlds/` | builders of the weight fields on windows III (#1001–#1500) and IV (#1531–#2030) and of the control worlds; `out/` the world files |
| `drift/` | expansion scripts (`--sample3` = full sample polynomial); `krein_sample3_run.py` runs it in resumable chunks |
| `casestudy/` | reference statistics, frozen prediction curves (sha256 37ea571f…151b), reconstructions of the second-spectrum truncation comparison (§ 4.4) and of the local-field regression slope (§ 4.1) |
| `prereg/` | the sealed preregistration (sha256 b08b49c2…317e60; renamed, content byte-identical) |
| `data/` | zero cache #1–#2055 (511a7c14…), ζ′ cache #1–#2030 (75d957e8…), cache #1–#1525 for window III |
| `checks/` | manifest, gate `verify_krein.py`, anchor and notation registers |

Repository releases: v1.0.0 = `satz1/` (research note v1.0); v2.0.0 = adds `krein/` (this paper, v1.0);
v2.1.0 = both papers in version 1.1 (prior work corrected; `run_all.sh` names the new paper file;
no other script, no data file and no number of this folder is changed).

## Requirements and use

Python 3.10 or later (tested with 3.12). The exact certificates in `certify/` need `sympy`, `mpmath` and `numpy`;
the world builders, the expansion scripts and the case study need `numpy`, `scipy` and `mpmath`; the figures need
`matplotlib`. Tested with numpy 2.4.4, scipy 1.17.1, mpmath 1.3.0, sympy 1.14.0 and matplotlib 3.10.8.

```bash
pip install sympy mpmath numpy scipy matplotlib
./run_all.sh              # every number of the paper, about 1.5 h on one core
./run_all.sh --full       # plus control worlds, blind predictions and calibration runs, about 5 h more
./run_all.sh --full-only  # only the --full part (after a complete main run)
```

On systems with glibc older than 2.28 (e.g. CentOS 7), install with
`pip install --only-binary=:all: sympy mpmath numpy scipy matplotlib`; current numpy and scipy wheels require a
newer glibc, and without the flag pip attempts a source build.

The first command of `run_all.sh` is the pre-push guard on the paper and this file; `SHA256SUMS` seals every file
of this folder; all run outputs go to `run_output/`. For the exact certificates the standard is that every
reported difference is exactly zero in rational arithmetic; figures assembled in double precision may vary in the
last digit with the numpy/BLAS build. `checks/krein_checks_MANIFEST.md` maps every script to the statement or
number it certifies, with parameters and logs.

## Scope and license

No claim concerning the Riemann Hypothesis is made or implied.
License: the scripts in this folder are MIT (see `../LICENSE`); the paper, the data, the world files, the
prediction curves and the preregistration are CC BY 4.0.
