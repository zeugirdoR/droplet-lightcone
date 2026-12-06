# Ready-to-Post Ethereum Foundation Outreach Package ("The `x = 2,130,706,271` Honey Pot")

## 1. Short Internal Forward (For Your Son to Drop into EF `leanEthereum` / `zkEVM` / `cryptography` Telegram or Signal)

> Hey — sharing a wild result my dad (Carlos Rodríguez, mathematician at SUNY Albany) just proved & benchmarked on **Plonky3's width-16 Poseidon2 (`BabyBear` & `KoalaBear`)**:
> Using a non-Boltzmann ISA superoptimizer (`Simmy`) gated by **zero-axiom Lean 4.36.0 proofs**, he cut **full 8-wide AVX2 `Poseidon2-BabyBear-16` latency by 17.3% (`1.21x`, `531 -> 439` cyc/perm, `200/200` trials)** and **`Poseidon2-KoalaBear-16` by 11.8% (`1.13x`, `422 -> 372` cyc/perm)** (`-23.5%` / `1.35x` on the `BabyBear` `x^7` S-box) with zero circuit changes.
> Even cooler for **Lean Ethereum**: part of the speedup deletes 50% of intermediate Montgomery canonicalizations in `BabyBear` (`max u64 = 1.735e19 < 2^64`, proven zero-axiom in Lean 4), AND Lean 4 caught that copy-pasting the exact same trick onto `KoalaBear` passes 99.9999% of random tests yet **silently wraps `2^64` at canonical field element `x = 2,130,706,271`** (`1.868e19 > 2^64`)!
> 2-page PDF attached + 1-command C/AVX2 & Lean 4 reproducer: https://github.com/zeugirdoR/droplet-lightcone

---

## 2. Ready-to-Publish `ethresear.ch` Post (Category: `zk-s[nt]arks` or `Cryptography`)

**Suggested Title:**
`1.21x Faster Plonky3 Poseidon2-16 (AVX2) via Lean-4-Gated Superoptimization — and the x = 2,130,706,271 Carry-Overflow Soundness Trap`

**Post Body (Copy-Paste Markdown):**

### TL;DR
We built **`Simmy`**, an ISA-level DAG superoptimizer driven by a compact-horizon ($\nu = 1/2$ quadratic Born-rule) acceptance law paired with a **zero-axiom Lean 4.36.0 equivalence & overflow gate** (`0` `sorry`). Applied to **Plonky3's 8-wide AVX2 `monty-31` backend** on a pinned Intel Raptor Lake P-core (`i9-14900HX`), `Simmy` achieves **with zero AIR/circuit changes**:

| Kernel (8-Wide AVX2, Bit-Exact) | `Plonky3` Baseline | `Simmy` + Lean 4 | Speedup (`[p1..p99]`) | Paired `AB/BA` Wins |
| :--- | :---: | :---: | :---: | :---: |
| **Full `Poseidon2-BabyBear-16` (`R_F=8, R_P=13`)** | `531.38 cyc` | **`439.30 cyc`** | **`1.21x` (`-17.3%`)** `[1.16..1.29x]` | **`200 / 200`** ($p = 6.2\times 10^{-61}$) |
| **Full `Poseidon2-KoalaBear-16` (`R_F=8, R_P=20`)** | `421.94 cyc` | **`372.30 cyc`** | **`1.13x` (`-11.8%`)** `[1.10..1.16x]` | **`200 / 200`** ($p = 6.2\times 10^{-61}$) |
| **`BabyBear` Lazy-Carry `x^7` S-Box** | `40.07 cyc` | **`30.65 cyc`** | **`1.35x` (`-23.5%`)** `[1.21..1.44x]` | **`200 / 200`** ($p = 6.2\times 10^{-61}$) |
| **NIST `ML-KEM-3329` BaseMul (vs Seiler AVX2 / `PQClean`)** | `102.53` / `350.59 cyc` | **`99.70 cyc`** | **`1.03x` / `3.52x`** | **`191 / 200`** ($p = 7.7\times 10^{-46}$) |

All C/AVX2 benchmarks and zero-axiom Lean 4.36.0 proofs are open-source and verifiable in `< 10 seconds`:
- **Repo:** https://github.com/zeugirdoR/droplet-lightcone (`benchmarks/poseidon2_plonky3_honeypot.c` & `lean/SimmyCPUSuperoptProofs.lean`)

---

### 1. Why `Plonky3` AVX2 Leaves 12–23% on the Table

In `Plonky3` (`monty-31`), 8-wide AVX2 Montgomery multiplication (`a * b * R^{-1} mod p`, $R = 2^{32}$) computes the low-32-bit quotient via `q = _mm256_mullo_epi32(prod, MU)` (`VPMULLD`), canonicalizes `[0, 2p) -> [0, p)` (`VPSUBD + VPMINUD`) after *every* multiplication, evaluates `BabyBear` $x^7$ serially (`x -> x^2 -> x^3 -> x^6 -> x^7`, depth 4), and in partial rounds waits for `s[0]^d` before reducing $\sum_{i=1}^{15} s_i$.

On Intel Golden Cove / Raptor Lake / Emerald Rapids and AMD Zen 4/5:
1. **`VPMULLD` costs 10 cycles latency and 2 $\mu$ops on Ports 0/1**, competing directly with widening `VPMULUDQ` (`5` cycles, `1` $\mu$op).
2. Greedy peephole passes stall because expanding `VPMULLD` *increases* static instruction count (`1 -> 4` instructions) before unlocking port parallelism.

`Simmy` crosses finite uphill cost barriers ($\Delta E > 0$) without simulated-annealing runaway using a hard causal horizon $P_{\mathrm{accept}}(\Delta E) = [1 - \Delta E / (2H_0)]_+^2$, discovering four compounding rewrites:

1. **Zero-`VPMULLD` Hensel Shift-Sub Quotient (`10 cyc -> 3 cyc`)**:
   For $p = 2^{31} - 2^k + 1$ ($k = 24$ `KoalaBear`, $k = 27$ `BabyBear`), $(2^{31} - 2^k + 1)(2^{31} - 2^k - 1) \equiv -1 \pmod{2^{32}}$ since $2k \ge 32$. Thus $\mu = 2^{31} - 2^k - 1$, and:
   $$q \;=\; ((x \ll 31) - (x \ll k)) - x \pmod{2^{32}}$$
   executes via two parallel 1-cycle shifts + two 1-cycle `VPSUBD` ops off critical multiplier ports.
2. **Depth-3 Parallel S-Box (`x^7 = x^4 * x^3`)**:
   Evaluates `x3 = x2 * x` and `x4 = x2 * x2` *in parallel* across dual vector pipes (`4` multiplies, critical-path depth `3` instead of `4`).
3. **Lean-4 Certified Lazy-Carry Deletion (`50%` Fewer Canonicalizations)**:
   Deletes the `VPSUBD + VPMINUD` canonicalization tail on `x2` and `x3` in `BabyBear` $x^7$ (and on `x2` in `KoalaBear` $x^3$).
4. **Partial-Round Critical-Path Decoupling**:
   Reduces $\Sigma_{\mathrm{tail}} = \sum_{i=1}^{15} s_i$ via a balanced depth-4 binary tree and computes $d_i s_i$ ($i = 1\dots 15$) *concurrently inside the out-of-order shadow of `s[0]^d`*, retiring `sum = s0_new + sum_tail` in 1 cycle.

---

### 2. The `x = 2,130,706,271` Soundness Trap (Why Unverified Assembly Is Dangerous)

Deleting intermediate canonicalizations in 31-bit Montgomery arithmetic walks a razor's edge against unsigned 64-bit (`VPADDQ`) carry wraparound in `prod + q * p < 2^64`.

Suppose an engineer (or LLM) takes `Simmy`'s `-23.5%` lazy-carry `x2 * x2` optimization from `BabyBear` ($p = 2{,}013{,}265{,}921$) and applies it to `KoalaBear` ($p = 2{,}130{,}706{,}433$):
- **Random fuzzing passes `> 99.9999%` of inputs!**
- **Yet at canonical `KoalaBear` input `x = 2,130,706,271 < p`**, the unreduced square is `x2 = 3,162,754,342`, and the next Montgomery step hits:
  $$x_2^2 + q_2 \cdot p \;=\; 18{,}679{,}297{,}637{,}751{,}980{,}032 \;\ge\; 2^{64} \;=\; 18{,}446{,}744{,}073{,}709{,}551{,}616,$$
  **silently wrapping 64-bit SIMD lanes and breaking prover/verifier soundness!**

In `lean/SimmyCPUSuperoptProofs.lean` (`#print axioms` $\to$ `does not depend on any axioms`), Lean 4's C++ kernel proves both sides deductively:
- `babybear_lazy_carry_sbox7_zero_u64_overflow`: Certifies that across **all** $x < p_{\mathrm{BB}}$ and $q_i < 2^{32}$, `s3_x4_max = 17,354,269,940,975,284,609 < 2^64` and `s4_x7_max < 2^64` (`0` overflow possible).
- `koalabear_lazy_sbox3_safe_and_sbox7_overflow_witness`: Certifies that `KoalaBear`'s $x^3$ lazy schedule (`x2` unreduced, `x3` canonical) satisfies `s2_x3_max < 2^64` for all $x < p_{\mathrm{KB}}$, while exhibiting the exact `x = 2,130,706,271` wraparound counterexample for unreduced `x2 * x2`.

---

### 3. Reproducing in 10 Seconds & Next Steps (`AVX-512`, `NEON/SVE2`, `Binius`)
```bash
git clone https://github.com/zeugirdoR/droplet-lightcone && cd droplet-lightcone
gcc -O3 -march=native benchmarks/poseidon2_plonky3_honeypot.c -o poseidon2_honeypot && ./poseidon2_honeypot
lean lean/SimmyCPUSuperoptProofs.lean
```
We are happy to upstream these schedules directly as a `Plonky3` `monty-31` PR (alongside `AVX-512` and `ARM64 NEON` ports for client-side proving and `LeanSig` post-quantum hash trees). Feedback from the `Plonky3` and Lean Ethereum teams is very welcome!
