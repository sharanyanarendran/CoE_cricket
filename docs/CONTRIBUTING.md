# CricLens Contributing Guide

Welcome to CricLens! To support parallel development between Team A (Perception & Labeling) and Team B (Assessment, API, Web) with minimal merge conflicts, adhere strictly to these rules.

---

## 1. Team Ownership & Branch Prefixes

- **Team A**: `a/<short-description>` (e.g., `a/mediapipe-refinement`, `a/sg-smoothing`)
  - Owns: `packages/perception/`, `apps/labeling/`, `configs/perception/`
- **Team B**: `b/<short-description>` (e.g., `b/xgboost-evaluator`, `b/web-timeline-sync`)
  - Owns: `packages/assessment/`, `apps/api/`, `apps/web/`, `configs/assessment/`
- **Shared**: `shared/<short-description>`
  - Owns: `contracts/`, `specs/`, `fixtures/`, `infra/`, root configs

All pull requests must be merged using **Squash and Merge** into `main` with a conventional commit message.

---

## 2. Contract-First Governance (`contracts/` and `specs/`)

Any modification to `contracts/` (Pydantic models, Protocols) or `specs/` (error IDs, thresholds):
1. **Requires Dual Sign-off**: Both `@team-a` and `@team-b` must review and approve the PR (enforced by `.github/CODEOWNERS`).
2. **Semantic Versioning**: If a contract model changes in a breaking way, bump the schema version in `contracts/src/criclens_contracts/version.py`.
3. **CI Gate**: CI runs `python -m criclens_contracts.schema_check` which will fail if Pydantic JSON schemas change without an explicit version increment.
4. **No Direct Inter-Package Imports**:
   - `packages/perception` CANNOT import `packages/assessment` or `apps/api`.
   - `packages/assessment` CANNOT import `packages/perception`.
   - All inter-package communication happens exclusively via `criclens_contracts`.

---

## 3. Dependency Management Rules

1. All Python dependencies are managed through `uv`.
2. Do not introduce heavy C-dependencies without verifying Apple Silicon (arm64) and Linux x86_64 pre-built wheels.
3. Keep dependencies pinned in `pyproject.toml`.
4. Any new top-level dependency requires unanimous team review.

---

## 4. Local Development Workflow

```bash
# Initial environment setup
make setup

# Run all checks across the codebase
make lint
make test

# Run team-specific suites
make test-a   # Runs perception and labeling tests
make test-b   # Runs assessment, api, and web tests

# Run full end-to-end synthetic demo
make demo
```
