# zensr Roadmap

Updated: 2026-12-20

This roadmap tracks concrete next milestones for `zensr` and records closed experiments so nobody spends time re-deriving them. Historical experiment logs remain in [docs/research/SYSTEMS.md](docs/research/SYSTEMS.md) and [docs/research/ROADMAP.md](docs/research/ROADMAP.md).

## Current State (`zensr 0.1.0` prerelease)

- **Single codec-independent runtime (`crates/zensr`):** Subsumes `zensr-micro`, `#![forbid(unsafe_code)]`, `std`, MSRV 1.89 (`smart-jpeg-restoration`: 1.93), bit-identical across threads, tiles, and SIMD tiers (x86-64 AVX2/AVX-512, ARM64 NEON, WASM SIMD128, scalar).
- **Lightweight default & strictly additive features:** `default = []` depends only on `zenpixels 0.6`, `how-far`, and `whereat`. `jpeg-restoration-core`, `fast-jpeg-restoration` (86,406-byte f16 `canon4` weights), `smart-jpeg-restoration` (34-input decoded-pixel router + two-way `zenanalyze-api` offer reuse), `model-loader` (`.zensr` v2 containers with XXH3-128 via `zenhash`), `upscale-core` (`Upscaler` over `Compact` ×2/×4, `Span` `fc=4..=64` ×2/×4, and `SPANF` ×4, plus `Upscaler::upscale_jpeg` when combined with `jpeg-restoration-core`), and `upscale-x4` (embedded 261,656-byte f16 `DSCF26` ×4 RGB weights + `Upscaler::x4()`) are all opt-in and additive.
- **Safety and resource bounds:** Checked constructors throughout `source`, explicit `Limits` (pixels, memory bytes, threads), `ResourceEstimate`, fallible `try_reserve` workspace allocation, and cooperative `how-far` cancellation.

## Milestone 1: `0.1.x` Release & `zenjpeg` Integration

1. **Publish `zensr 0.1.0`** to crates.io (pending name approval and README sign-off) with GitHub release notes and verified `.crate` packaging.
2. **Land `zenjpeg` optional restoration integration** (`fast-restoration` and `smart-restoration` features depending on `zensr 0.1.0`, exposing two-way `zenanalyze-api` offer reuse without re-exporting unstable internals, with full feature-enabled CI and coverage).
3. **Revalidate `canon4` routing cohort post-fixes:** Rescore the full 140,940-cell routing cohort with the corrected IEEE binary16 subnormal loader (`a01962d6`) and corrected partial-block DCT projection (`0bb29cf6`), and measure native multi-resolution behavior above 512 px (building on the 2026-12-20 480-JPEG + full-res validation where `Routing::Smart` halved `zenjpeg` harm from 4.2% to 2.1% and cut average latency 31%).
4. **Add 4:2:2 and 4:4:0 chroma projection:** Currently 4:2:2/4:4:0 inputs project luma only and report `NotProjected::ChromaGeometry`; add matching chroma back-projection with partial-block parity tests.

## Milestone 2: `0.2` — Clean Quality-Tier ×1 JPEG Model

### Why existing larger ×1 models are not shipped as defaults

| Model | Params / f16 size | Measured q5–20 / q25–60 ΔSSIM2 | Blocker |
|:--|--:|--:|:--|
| `dejpeg7_graphics` | 595k / 1.19 MB | +6.96 / +2.85 (projected, forced) | Fine-tuned on lineage with 20 corrupted targets; uncalibrated router (9.45% forced harm, −6.63 worst) |
| `dejpeg9_gfxycc` | 595k / 1.19 MB | Strong on low-q graphics | Negative on photographs at q ≥ 55 |
| MeanFlow 1-step (external oracle) | 65.3M / 261 MB | +7.40 / +1.76 (projected) | 17.5% harm at q5–20, −1.20 / 70.5% harm at q65–100; GPU-only size |

### Plan

1. **Enforce strict `imazen-26` train-only admission:** Require every training source ID to belong to published `imazen-26` `train` (never reassigning `validate`/`test` IDs into training) so held-out metrics are clean and reproducible.
2. **Train a clean from-scratch quality-tier ×1 model** (~64ch × 16b `Compact` baseline plus controlled architecture comparison against lightweight modern blocks) across `libjpeg-turbo`, `mozjpeg`, `jpegli`, and `zenjpeg` with clean identity regularization.
3. **Calibrate dedicated `Routing::Auto` and `Routing::Smart` heads** for the new weights on clean held-out splits, pack as a verified `.zensr` v2 release asset, and evaluate an opt-in `precise-jpeg-restoration` feature alongside `fast-jpeg-restoration`.

## Milestone 3: `0.2`–`0.3` — Native Super-Resolution Models (`upscale-*`)

### Current SR candidate landscape

| Model | License & size | Clean / q65–100 / cascade ΔSSIM2 | CPU 128→512 (4T) | Role |
|:--|:--|:--|--:|:--|
| `SPANF` ×4 (native Rust) | Open, compact | +2.88 direct / **+4.44** `canon4→SPANF` | 55.8 ms (84.4 ms @ 256→1024) | Fastest native ×4 and best measured JPEG-cascade upscaler |
| `Span` (`fc = 48`) ×2/×4 (native Rust) | CC BY 4.0 (`NomosUni`) | +2.60 q25–60 / +0.53 q65–100 (×4 raw) | 85.2 ms | Retained for ×2 (`nomosuni_span_2x`) and `.zensr` arch 2 |
| **`DSCF26` ×4 (native Rust, `upscale-x4`)** | **MIT**, 256 KiB f16 | **+12.15** clean (0% harm) / **+6.12** q65–100 / +4.01 `canon4→DSCF` | **37.5 ms** (102.6 ms @ 256→1024) | **Shipped** in `zensr 0.1` (`Upscaler::x4()`, `Upscaler::upscale_jpeg()`, `.zensr` arch 2 `nf=26`); faster than `tract` DSCF (40.3 ms) and native `SPANF` (55.8 ms) |
| `S3Diff` / `ResShift` ×4 | SD-Turbo / Noncommercial | −35.0 / −6.5 clean | 14,031–16,607 ms | Research oracles only; rejected for CPU shipping |

### Plan

1. **Add `.zensr` container support for `SPANF`** (currently loaded via `__internals`) so `SPANF` and `Span`/`Compact` models share one uniform `ModelBundle::into_upscaler()` path.
2. **Evaluate curated opt-in ×2 and repair-first cascade features** (`upscale-*` and GitHub release `.zensr` bundles, including `canon4 → DSCF26` / `canon4 → SPANF` composition for JPEG inputs).
3. **Human visual validation:** Complement SSIMULACRA2 and Butteraugli with blind pairwise preference studies before promoting new SR or quality-tier defaults.
4. **Re-check literature candidates** (`FreeTransformSR`, `PixelIR`) only if permissive checkpoints become publicly available.

## Closed Dead Ends (Do Not Re-derive)

| Experiment | Measured outcome | Disposition |
|:--|:--|:--|
| **Winograd F(2×2, 3×3) (`ZENSR_WINOGRAD=1`)** | 1.63×–2.32× *slower* than direct `conv3x3` across all 9 shape/thread configs on `canon4` and `64×16` (2026-12-20 ablation) | **Removed** from runtime |
| **21-feature `chooser` as default router** | 69.4% accuracy / 42.1% recall / 3.86 ms vs `dct_zero_ac` 73.1% accuracy / 88.8% recall / 0.30 ms (12.9× faster) on 480 real JPEGs (2026-12-20 ablation) | **Internalized** behind `__internals`; superseded by `Routing::Smart` |
| **`zensr-gpu-spike` prototype** | Transfer overhead made Vulkan/Metal slower than multi-threaded CPU on `rt24`; unmaintained | **Removed** from workspace |
| **INT8 PTQ for quality tier (`QLinearConv`/`ConvInteger`)** | Lost 3.58–4.71 mean SSIM2 and ran *slower* than native f32 SIMD (2026-11-08) | **Rejected**; native f32 SIMD retained |
| **W8A32 QAT for `canon4`** | Saved 41 KiB (45 KiB vs 86 KiB f16) while increasing harm rate (2026-11-08) | **Not adopted**; f16 storage retained |
| **`dejpeg_rt24z_zen` (zenjpeg-only specialist)** | Small median gains offset by mean losses and worse tails vs four-encoder `canon4` (2026-11-04) | **Rejected** |
| **Diffusion SR (`S3Diff`, `ResShift`) on CPU** | 14–16.6 s for 128→512 (4T), negative clean SSIM2, restrictive licenses (2026-11-09) | **Oracle only** |
