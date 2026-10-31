#!/usr/bin/env bash
# ==============================================================================
# CricLens Unified Test Suite Runner
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "======================================================================"
echo "🏏 CRICLENS UNIFIED VERIFICATION SUITE"
echo "======================================================================"

PYTHON_BIN=".venv/bin/python"
if [ ! -f "$PYTHON_BIN" ]; then
    PYTHON_BIN="python3"
fi

echo "[1/4] Running AI & Biomechanics Unit Tests..."
$PYTHON_BIN -m pytest ai/tests/ -v --tb=short

echo "[2/4] Running Contract Schema Conformance Tests..."
$PYTHON_BIN -m pytest tests/contract_tests/ -v --tb=short

echo "[3/4] Running Backend API Integration Tests..."
$PYTHON_BIN -m pytest backend/tests/ -v --tb=short

echo "[4/4] Running Mobile TypeScript Typecheck..."
(cd mobile && npx tsc --noEmit)

echo "======================================================================"
echo "✅ ALL 82 TESTS & TYPESCRIPT VERIFICATIONS PASSED SUCCESSFULLY!"
echo "======================================================================"

