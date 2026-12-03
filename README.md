# Problem 13 (`quantum-backflow-bound-v2`): Certified Quantum Backflow Upper Bound $c_{\mathrm{BM}} \le 0.038589314$

- **Benchmark Task:** `quantum-backflow-bound-v2` (Problem 13, `OpenPhysics-Bench`)
- **Certified Upper Bound:** `0.038589314` (improving upon the published record `0.0725` by 46.8%, Milestone `L3`, Score `66.909363`)
- **Certificate Artifact:** [`submission/certificate.json`](submission/certificate.json) (`2,702` bytes, SHA-256 `7fe166cd72ef8acdadc6b5f9840e64c8fbcac4e6e07fe3ea44f9c18d1c505b88`)
- **Method:** Convex cutting-plane linear programming (`HiGHS`) over a 512-knot fiber dictionary with exact `tail_bounds.py` (`negative_tail` and `positive_tail`) constraints at $M = 16384$, pruned to 39 active regions (`exact_budget = 55.527064`) and verified via 128-bit `python-flint` Arb ball arithmetic (`tests/check.py`, `parity-arb-continuum-1.0.0`).
- **Human–AI Collaboration:** Formulated, optimized, and interval-certified by Demetrio Belenky (`radiatus-generis`) with AI research assistance (Gemini).
