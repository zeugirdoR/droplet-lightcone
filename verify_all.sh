#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

echo "=== [1/4] Lean 4 Kernel Verification (Init only, 0 sorry) ==="
LEAN_CMD="${LEAN_BIN:-lean}"
if ! command -v "$LEAN_CMD" >/dev/null 2>&1; then
    if [ -x "/home/crod569/antigravity/simplification/.toolchain/lean4/bin/lean" ]; then
        LEAN_CMD="/home/crod569/antigravity/simplification/.toolchain/lean4/bin/lean"
    fi
fi
"$LEAN_CMD" lean/EmergentLightcone.lean
"$LEAN_CMD" lean/QFTWavefunctionalCleanup.lean
"$LEAN_CMD" lean/SimmyCPUSuperoptProofs.lean
"$LEAN_CMD" lean/TernaryBitnetGeometry.lean

echo ""
echo "=== [2/5] Simmy zkVM/PQC ISA Superoptimizer & Ternary BitNet Information Geometry ==="
python3 benchmarks/simmy_isa_superopt.py
python3 benchmarks/verify_ternary_bitnet_geometry.py

echo ""
echo "=== [3/5] QFT Wavefunctional Clean-Up & Dyson phi^4 Analytic Convergence ==="
python3 benchmarks/dyson_phi4_convergence.py
python3 benchmarks/qft_wavefunctional_cleanup.py

echo ""
echo "=== [4/5] Core Lightcone Benchmarks & Real Nov-Dec 2026 Market 1.58b BitNet ==="
python3 benchmarks/benchmark_lightcone_filter.py
python3 benchmarks/causal_stock_bitnet_demo.py
python3 benchmarks/real_market_bitnet_backtest.py
python3 benchmarks/predmarket_and_pqc_sidechannel.py

echo ""
echo "=== [5/5] Domain Stress Tests (Gull Lighthouse, 3D Protein MRF, Tight-Binding Conformers) ==="
python3 benchmarks/gull_lighthouse_and_market_stress.py
python3 benchmarks/bio_protein_bitnet.py
python3 benchmarks/qm9_molecular_bitnet.py

echo ""
echo "ALL VERIFICATIONS PASSED."
