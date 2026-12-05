# Problem 13 (`quantum-backflow-bound-v2`): Certified Quantum Backflow Upper Bound $c_{\mathrm{BM}} \le 0.038589314$

- **Benchmark Task:** `quantum-backflow-bound-v2` (Problem 13, `OpenPhysics-Bench`)
- **Certified Upper Bound:** `0.038589314` (`determinant-and-bounded-variation`, `parity-arb-continuum-1.0.0`, `records_version = 27a86091b007`, Milestone `L3`, Score `66.909363`)
- **Comparison to Frozen Published Record:** Improves upon the frozen published comparator `0.0725` (Trillo, Le, and Navascués, *npj Quantum Information* 9, 69 (2023), DOI `10.1038/s41534-023-00739-z`; strict improvement cutoff `0.072448`) by `46.8%` (`0.033910686` absolute reduction).
- **Historical Benchmark Target & Scope Qualification:** The `0.03860` figure is a historical benchmark target from the task's `target_history` (introduced on `2026-11-26` and superseded by the `0.03850` L4 target on `2026-11-27`), not a published literature record. Furthermore, this submission is **not** claimed as an overall best or state-of-the-art bound: the benchmark's own `target_history` (`2026-11-27`) notes earlier parity probes near `0.038588`, and Maeda's post-freeze preprint v1.0 (DOI `10.5281/zenodo.24528980`) reports a tighter same-scope upper bound. This repository presents a reproducible `L3` certificate relative to the frozen `0.0725` comparator.
- **Certificate Artifact:** [`submission/certificate.json`](submission/certificate.json) (`2,702` bytes, SHA-256 `7fe166cd72ef8acdadc6b5f9840e64c8fbcac4e6e07fe3ea44f9c18d1c505b88`, `39` active regions, `gamma = 0.0357572855`, `exact_budget = 55.527063693300 <= 256`)
- **Human–AI Collaboration:** Formulated, optimized, and interval-certified by Demetrio Belenky (`radiatus-generis`) with AI research assistance (Gemini).

---

## Reproducible Code & Dependencies

All optimizer and bank-generation modules use workspace-relative paths with pinned dependencies in [`requirements.txt`](requirements.txt):

- `numpy==2.2.6`
- `scipy==1.18.1`
- `python-flint==0.9.0`

| File | Role | SHA-256 |
|---|---|---|
| [`requirements.txt`](requirements.txt) | Pinned Python dependencies | `4e6161403666856bd08539167958ff7d8ae9b1680c2282f0addd59d1636227b9` |
| [`fiber_solver.py`](fiber_solver.py) | Pinned dilation-fiber solver (`dilation-contour-1.0.0`, from task `tests/files/fiber_solver.py`) | `17fa3bc9fd6bf45c11640bd280563e6849ab71db699afc5c9e736b4a17311bbc` |
| [`refine_minimax.py`](refine_minimax.py) | Minimax eigenvalue-loss evaluation (`eval_all`) | `5ab17a68ef75090d3b15f116500e479dbf356a4d6045ca33df59ba2ca8646ffd` |
| [`build_bank_256.py`](build_bank_256.py) | 256-knot starting fiber bank generator (`fiber_bank_256.npz`) | `e06b5709b17008313925d8553a5bc6907137a5b9144cc30367ac8b228455721d` |
| [`optimize_hybrid.py`](optimize_hybrid.py) | Initial 256-knot hybrid-grid cutting-plane LP | `6d7afd52cec8f808b2750e2aa4a89beeaafbc03069b4dae9e26fb3c763c7e6bf4` *(repo workspace-relative; backup `p13-backup/optimize_hybrid.py` `034cceb0b083a15b2750e2aa4a89beeaafbc03069b4dae9e26fb3c763c7e6bf4`)* |
| [`optimize_l4.py`](optimize_l4.py) | Tail-aware cutting-plane LP (`solve_tail_aware_lp`, `off_negative_coeff`, `off_positive_coeff`) | `ffeb92d9bc1ecf527b2fee085e28857a19788e55ab2beeddf8d74c8dbdf6fa9a` *(cleaned workspace-relative; backup `8539df2174713076733b9e9a465c773feaca21a79eb73e764316fce41d422e8f`)* |
| [`optimize_l4_64.py`](optimize_l4_64.py) | 512-knot tail-aware LP + 64-knot active-set polish | `6367bd2d2e3ba428f9b47af3156990e4ae4e85d83ed66d6e93e6285b680dc26c` *(cleaned workspace-relative; backup `d232dc42bca5c6605d1edddd9e090686bc3f990ded7a1bddff361faa499cd501`)* |
| [`submission/certificate.json`](submission/certificate.json) | Pinned 39-region `regions_parity` certificate | `7fe166cd72ef8acdadc6b5f9840e64c8fbcac4e6e07fe3ea44f9c18d1c505b88` |

---

## Starting-Bank Generation, Optimization Grid, Cuts, and Reconciliation

### 1. Starting-Bank Generation (`build_bank_256.py` & `optimize_l4_64.py`)
- **256-knot starting bank (`build_bank_256.py`):**
  $$k_{256} = \{0.0\} \cup \mathrm{geomspace}(10^{-6}, 0.02, 56) \cup \mathrm{geomspace}(0.02, 1.5, 151) \cup \mathrm{linspace}(1.5, 4.0, 50)$$
  (256 unique knots after deduplicating shared endpoints `0.02` and `1.5`), evaluated on the inner frequency grid `eta in [-128, 128]` with `step = 0.04` (`6,401` points) via `fiber_solver.region_values(k, 128, 0.04, power_for(128, 0.04) + 1, 96)`.
- **512-knot extended bank (`optimize_l4_64.py`):**
  Adds 256 knots from `geomspace(1.2e-6, 0.05, 130) ∪ geomspace(0.05, 0.25, 40) ∪ linspace(0.255, 4.0, 90)` (deduplicated against `k_256`), evaluated on both the inner grid and the outer grid below.

### 2. Optimization Frequency/Quadrature Grid and Cuts (`0.038585909`)
- **Inner grid (`6,401` points):** `eta in [-128, 128]` at `step = 0.04`, computed with `region_values(k, 128, 0.04, 20, 96)` (`alpha = 1/128`, `T_max = 40`, Gauss-Legendre `order = 96`).
- **Outer grid (`3,199` points):** `[-16376, -2056]` at `step = 16.0` (via `-np.arange(2056.0, 16384.5, 16.0)`, sampling down to `-16376`), `[-2046, -514]` at `step = 2.0`, `[-512, -128.5]` at `step = 0.5`, and `[128.5, 512]` at `step = 0.5`, computed with `region_values(k, 16384, 0.5, 17, 64)`.
- **Asymptotic endpoints (`2` points):** `eta -> -inf` (`a=0, D=0, Z=0`) and `eta -> +inf` (`a=1, D=1, Z=0`), giving `9,602` total evaluation rows.
- **Cutting-plane LP (`solve_tail_aware_lp`):**
  - Exact linear constraint for `negative_tail` at `M = 16384` (using `off_negative_coeff`, minimized over `delta in {0.01, ..., 0.99}`), always retained as row 0.
  - At each iteration, adds tangent linearizations of `-lambda_min(M(eta))` at the top 10 grid points and both asymptotic endpoints, plus a tangent linearization of `positive_tail`, subject to `sum |b_i| <= 240.0` (sliding window capped at `2,500` cuts).

### 3. Withdrawal of Duality Gap Claim & Verified Primal Objective
The earlier duality-gap claim (`1.17e-07` / LP lower bound `0.038585791`) is **explicitly withdrawn**: the saved certificate and backup artifacts do not retain the unrounded primal vectors, HiGHS dual marginals, or dual feasibility checks required to substantiate a dual lower bound.

The **exact verified primal objective** of the pinned [`submission/certificate.json`](submission/certificate.json) is:
- **Optimizer 9,602-row grid (`eval_candidate_on_eta`):**
  - `max_f = 0.038585908684` (**rounded `binary64` grid maximum**, unvalidated floating-point grid evaluation prior to Arb certification; rounded `0.038585909`, attained at `eta = -1.2400`)
  - `neg_tail = 0.038585772464`
  - `pos_tail = 0.026680864042`
  - `T = -0.025377810100`, `exact_budget = 55.527063693300`
- **Official 128-bit Arb `parity` verifier (`verify_uniform.py` + `finalize.py`):**
  - `grid_upper = [0.038587034005636756238579211577333347039 +/- 7.86e-41]` at `worst_eta = -113.24` (`1,638,401` finite nodes on `[-16384, 16384]` at `eta_step = 0.02`):
    - **Full Arb enclosure interval:** `[0.0385870340056367562385792115773333470389214, 0.0385870340056367562385792115773333470390786]`
    - **Outward grid upper endpoint (`midpoint + radius`):** `0.0385870340056367562385792115773333470390786` (rounded `0.038587034`)
  - `negative_tail = [0.03858577246365823521847101130326161998 +/- 2.08e-39]`
  - `positive_tail = [0.0266808640415490345416256516434419377 +/- 5.68e-38]`
  - `interpolation = [0.00010562325426623431249916462233715250109 +/- 4.23e-42]`
  - `uniform_upper = [0.038692657259902990551078376199670499540 +/- 3.97e-40]`
  - `local_upper = [0.038657836821525090256962822127515617332 +/- 7.40e-41]`
  - `outer_upper = [0.038589313806299288786536009727459066160588198404 +/- 4.34e-49]`
  - `central_determinant_floor = [3.3782671535901193652382666698709231011828969911e-8 +/- 2.13e-55]`
  - **Certified upper bound:** `0.038589314` (`determinant-and-bounded-variation`)

### 4. Reconciliation of `0.038585909` vs. Verifier Loss at `-113.24` (`0.038587034`)
Under the optimizer's `extent = 128` inner grid (`alpha = 1/128`, `T_max = 40`), `fiber_solver.region_values` gives `loss(-113.24) = 0.038585848388` and `loss(-1.24) = 0.038585908684`. However, at `eta = -113.24`, the contour shift `exp(-eta * alpha) = exp(113.24 / 128) ≈ 2.422` amplifies the horizontal truncation/quadrature error of `fiber_solver.py` near the `[-128, 128]` boundary (`~1.19e-6`): simply increasing `extent` to `256` (`alpha = 1/256`) in `fiber_solver.region_values` already raises `loss(-113.24)` to `0.038586384585` (`max = 0.038586385322`). The official 128-bit Arb verifier (`verify_uniform.py`, using `EXTENT = 16384`, `ALPHA = 1/1024`, `T = 48`, `N = 2^23`, 24th-order Euler–Maclaurin remainders, and degree-100 vertical moments) computes the rigorous enclosure `[0.038587034005636756238579211577333347039 +/- 7.86e-41]` at `worst_eta = -113.24`, and `finalize.py` adds the `determinant-and-bounded-variation` interval margin to certify `U = 0.038589314`.

### 5. Official Verifier Receipts (`pc-intake:revision-3`)
- **Verifier Script Path & Revision:** `tasks/quantum-backflow-bound-v2/tests/check.py` (SHA-256 `edacde8c149db39390a21895c24430bd4010ace5970585114ad0be61d19e0d0f`) from `OpenPhysics-Bench/openphysics-bench` (HuggingFace revision `b6ab8142b8027270e68e599361aab7b64d3cb048`, `last_modified: 2026-12-03T19:55:19Z`; `OpenRSI-Foundation/OpenPhysics-Bench` commit `9874732f3a16e76baab16fe3891df479f0cc9353` is the benchmark metadata repository).
- **Exact CLI Command:**
  ```bash
  python3 tests/check.py submission/certificate.json
  ```
- **Certificate SHA-256:** `7fe166cd72ef8acdadc6b5f9840e64c8fbcac4e6e07fe3ea44f9c18d1c505b88` (`submission/certificate.json`, `2,702` bytes)
- **Python & Package Versions (pinned in `requirements.txt`):**
  - `python3`: `3.12.3`
  - `numpy`: `2.2.6`
  - `scipy`: `1.18.1`
  - `python-flint`: `0.9.0`
- **Exact Final Checker JSON:**
  ```json
  {"valid": true, "certified": true, "level": "B", "milestone": "L3", "score": 66.909363, "upper_bound": "0.038589314", "method": "determinant-and-bounded-variation", "protocol_version": "parity-arb-continuum-1.0.0", "records_version": "27a86091b007", "message": "independently recomputed; embedded record fallback"}
  ```
- **Effective Timeout & Solver Settings (`optimize_hybrid.py`) and `2,930.75s` Runtime:**
  - `optimize_hybrid.py` uses `bundle_solve(..., max_iters=200, budget=240.0, l1_pen=1e-7)` with early-stopping `gap < 2e-7 and it > 5`, calling `scipy.optimize.linprog(..., method="highs")` with **no** `maxiter`, `maxfun`, or `time_limit` options and **no** stage wall-clock limits.
  - The reported `2,930.75` seconds is the **total wall-clock runtime** of the standalone 128-bit Arb `parity` replay (`tests/check.py`) on a shared 2-core host (not the LP optimizer runtime), recorded as part of the **retrospective reconstruction** (no dated run log was saved in `p13-backup` or `/tmp/p13*`).

---

## Dated Provenance Record (UTC)

- **Original Task Copy & Inputs (Dec 3, 2026):** `OpenRSI-Foundation/openphysics-bench` (task `quantum-backflow-bound`, commit `9874732f3a16e76baab16fe3891df479f0cc9353`) with 256-knot and 512-knot fiber banks (`build_bank_256.py`, `optimize_l4_64.py`), `[-128, 128]` inner grid (`step = 0.04`), and `[-16376, 512]` outer grid, used to generate the original [`submission/certificate.json`](submission/certificate.json).
- **Standalone Replay Task Copy (Dec 4, 2026):** `radiatus-generis/physics-commons-problem-13` + `OpenPhysics-Bench/openphysics-bench` (`tasks/quantum-backflow-bound-v2/`, HuggingFace revision `b6ab8142b8027270e68e599361aab7b64d3cb048`, `last_modified: 2026-12-03T19:55:19Z`), `solution/` and `answer_keys/` excluded.
  - `instruction.md` SHA-256: `4c2700dffaa68062a5abc385b78fb6089f75ef7ab88b10faaabe4a926977c875`
  - `tests/check.py` SHA-256: `edacde8c149db39390a21895c24430bd4010ace5970585114ad0be61d19e0d0f`
  - `tests/files/fiber_solver.py` SHA-256: `17fa3bc9fd6bf45c11640bd280563e6849ab71db699afc5c9e736b4a17311bbc`
- **Literature & Benchmark Roles by Stage:**
  - *Baseline L1/L2 reference bounds:* Bracken & Melloy (1994), Eveson, Fewster & Verch (2005), Penz et al. (2006), and Trillo, Le & Navascués (2023, frozen comparator `0.0725`).
  - *Independent numerical search (Dec 3, 2026):* HiGHS cutting-plane LP over 256-knot and 512-knot fiber banks.
  - *Arb interval certification (Dec 4, 2026):* 128-bit Arb `parity` replay (`vertical_moments.py`, `verify_uniform.py`, `validate.py`, `finalize.py`) certifying `U = 0.038589314`.
  - *Post-freeze scope qualification:* `target_history` (`0.03860` on `2026-11-26`, `0.03850` on `2026-11-27`) and Maeda's post-freeze preprint v1.0 (DOI `10.5281/zenodo.24528980`).
- **Run Sequence (Retrospective Reconstruction):**
  No dated run log was saved in `p13-backup` or `/tmp/p13*`. The stage-by-stage timeline below is a **retrospective reconstruction** from `p13-backup` filesystem `mtime`s. **Directly verifiable:** exact SHA-256 hashes of pinned scripts, `submission/certificate.json`, and deterministic Arb replay outputs. **Reconstructed:** execution order and timestamps inferred from `p13-backup` `mtime`s:
  1. `2026-12-03T00:05:15Z` — `p13-backup/optimize_hybrid.py` (`034cceb0b083a15b2750e2aa4a89beeaafbc03069b4dae9e26fb3c763c7e6bf4`): initial 256-knot hybrid LP.
  2. `2026-12-03T00:31:01Z` — `p13-backup/optimize_l4.py` (`8539df2174713076733b9e9a465c773feaca21a79eb73e764316fce41d422e8f`) → `candidate_l4.json` (`3cbb054baa4464e669c37ba9503c212484d6942e54a6bc207c48ca044d41a789`).
  3. `2026-12-03T00:47:14Z` — `certificate_l3_038589447.json` (`3cbb054baa4464e669c37ba9503c212484d6942e54a6bc207c48ca044d41a789`).
  4. `2026-12-03T01:04:10Z` — `p13-backup/optimize_l4_64.py` (`d232dc42bca5c6605d1edddd9e090686bc3f990ded7a1bddff361faa499cd501`) → `submission/certificate.json` (`7fe166cd72ef8acdadc6b5f9840e64c8fbcac4e6e07fe3ea44f9c18d1c505b88`, `2,702` bytes).
  5. `2026-12-04T03:53:52Z` — Independent 128-bit Arb `parity` replay (`vertical_moments.py`, `verify_uniform.py`, `validate.py`, `finalize.py`, `2930.75s` on shared 2-core host) certifying `U = 0.038589314` (`determinant-and-bounded-variation`).

---

## Literature References

1. **A. J. Bracken and G. F. Melloy**, *Probability backflow and a new dimensionless quantum number*, *J. Phys. A: Math. Gen.* **27**, 2197–2211 (1994). DOI: [`10.1088/0305-4470/27/6/040`](https://doi.org/10.1088/0305-4470/27/6/040)
2. **S. P. Eveson, C. J. Fewster, and R. Verch**, *Quantum inequalities in quantum mechanics*, *Ann. Henri Poincaré* **6**, 1–30 (2005). DOI: [`10.1007/s00023-005-0197-9`](https://doi.org/10.1007/s00023-005-0197-9)
3. **M. Penz, G. Grübl, S. Kreidl, and P. Hofmann**, *A new approach to quantum backflow*, *J. Phys. A: Math. Gen.* **39**, 423–433 (2006). DOI: [`10.1088/0305-4470/39/2/029`](https://doi.org/10.1088/0305-4470/39/2/029)
4. **D. Trillo, T. P. Le, and M. Navascués**, *Quantum advantages for transportation tasks — projectiles, rockets and quantum backflow*, *npj Quantum Inf.* **9**, 69 (2023). DOI: [`10.1038/s41534-023-00739-z`](https://doi.org/10.1038/s41534-023-00739-z)
5. **Maeda**, Post-freeze preprint v1.0 (tighter same-scope upper bound). DOI: [`10.5281/zenodo.24528980`](https://doi.org/10.5281/zenodo.24528980)
