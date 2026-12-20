# <img src="https://raw.githubusercontent.com/imazen/zensr/main/assets/icon.svg" width="32" height="32" align="absmiddle" alt=""> zensr [![CI](https://img.shields.io/github/actions/workflow/status/imazen/zensr/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/imazen/zensr/actions/workflows/ci.yml)

<a href="#license--support">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://www.imazen.io/badges/zensr-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://www.imazen.io/badges/zensr-light.svg">
    <img alt="Imazen Support zensr spec plate" src="https://www.imazen.io/badges/zensr.svg">
  </picture>
</a>

Codec-independent JPEG artifact restoration and CPU super-resolution in pure Rust.

`#![forbid(unsafe_code)]` · `std` · MSRV 1.89 (`smart-jpeg-restoration`: 1.93) · x86-64 (AVX2 / AVX-512), ARM64 (NEON), WebAssembly (SIMD128), scalar fallback · bit-identical across threads, tiles, and SIMD tiers.

- **Lightweight default (`default = []`):** Compiles with only `zenpixels`, `how-far`, and `whereat` — zero SIMD crates, zero codec dependencies, zero proc macros.
- **Strictly additive features:** Every feature exposes new types, constructors, or variants without silently changing existing behavior (only `avx512` and `precise-portable` affect SIMD/math codegen).
- **Embedded 86 KiB realtime JPEG model (`fast-jpeg-restoration`):** Tiled ×1 CNN (`dejpeg_rt24i_canon4`, 86,406 bytes f16) followed by JPEG DCT quantization-consistency projection and residual/texture guards.
- **Learned smart routing & offer reuse (`smart-jpeg-restoration`):** Optional 34-input decoded-pixel + DCT router with two-way `zenanalyze-api` feature reuse across pipeline stages.
- **Checked ×2/×4 super-resolution (`upscale-core`, `upscale-x4`) & `.zensr` v2 containers (`model-loader`):** Fallible `zenpixels` `Upscaler` (with optional embedded 256 KiB f16 ×4 weights via `Upscaler::x4()`, plus combined JPEG repair-first `Upscaler::upscale_jpeg()` when paired with `fast-jpeg-restoration`), cooperative `how-far` cancellation, and explicit memory/pixel/thread `Limits`.

## Quick start

Add `zensr` with the capabilities you need:

```toml
[dependencies]
zensr = { version = "0.1", features = ["fast-jpeg-restoration"] }
```

Implement `source::Source` on your JPEG decoder (or enable `fast-restoration` / `smart-restoration` on `zenjpeg`), construct a `Restorer` once, and reuse it across images:

```rust,ignore
use zensr::{Limits, Restorer, Routing, Status};

let restorer = Restorer::fast_jpeg();
let outcome = restorer
    .restore(&mut jpeg_source)
    .routing(Routing::auto(0.25))
    .limits(Limits::default().with_max_pixels(16_000_000))
    .run()?;

if matches!(outcome.status(), Status::Restored { .. }) {
    let rgb8 = outcome.pixels().try_to_rgb8()?;
    // use rgb8 (width × height × 3 in coding RGB; apply ICC/EXIF in your codec)
}
```

With `smart-jpeg-restoration`, opt into learned decoded-pixel routing explicitly (and optionally reuse `zenanalyze-api` offers from upstream/downstream stages):

```rust,ignore
let outcome = restorer
    .restore(&mut jpeg_source)
    .smart_routing()
    .run()?;
let computed_offers = outcome.analysis_offers();
```

With `upscale-x4`, run embedded ×4 RGB super-resolution directly on a `zenpixels::PixelView` (`RGB8` or `RGBF32`) — or combine `fast-jpeg-restoration` + `upscale-x4` via `upscale_jpeg` so JPEG artifacts below the near-pristine gate are repaired in float space before ×4 upscaling:

```rust,ignore
use zensr::{Limits, Parallelism, Restorer, Upscaler};

// Clean / non-JPEG pixels (`upscale-x4`):
let upscaler = Upscaler::x4();
let hr_buf = upscaler
    .upscale(&lr_pixel_view)
    .parallelism(Parallelism::Auto)
    .limits(Limits::default().with_max_bytes(256 * 1024 * 1024))
    .run()?;

// Compressed JPEG inputs (`fast-jpeg-restoration` + `upscale-x4`):
let restorer = Restorer::fast_jpeg();
let hr_jpeg = upscaler
    .upscale_jpeg(&restorer, &mut jpeg_source)
    .parallelism(Parallelism::Auto)
    .limits(Limits::default().with_max_pixels(16_000_000))
    .run()?;
```

## Features

All features are **default-off** and **strictly additive**:

| Feature | Adds | Extra dependencies |
|:--|:--|:--|
| *(default)* | Core types (`Limits`, `Parallelism`, `RestoreError`, `CODING_RGB8`, `CODING_RGBF32`) | `zenpixels`, `how-far`, `whereat` |
| `jpeg-restoration-core` | ×1 `Compact` CNN runtime, DCT projection, guards, `Source`, `Restorer`, `Routing::Auto`, `RepairWorkspace` | `archmage`, `magetypes` |
| `fast-jpeg-restoration` | Embeds the 86,406-byte f16 realtime ×1 JPEG model and `Restorer::fast_jpeg()` | *(none beyond `jpeg-restoration-core`)* |
| `smart-jpeg-restoration` | `Routing::Smart`, `Request::smart_routing()`, `Options::smart_routing()`, two-way `zenanalyze-api` offer reuse (`smart_routing_request`, `smart_routing_windows`, `WindowOffer`) | `zenanalyze`, `zenanalyze-api` |
| `model-loader` | `ModelBundle` for `.zensr` v2 containers verified with XXH3-128 | `archmage`, `magetypes`, `zenhash` |
| `upscale-core` | `Upscaler`, `UpscaleRequest`, `UpscaleWorkspace` for ×2/×4 `Compact`, `Span`, and `SPANF` over `zenpixels` (plus `Upscaler::upscale_jpeg` when combined with `jpeg-restoration-core`) | `archmage`, `magetypes`, `bytemuck` |
| `upscale-x4` | Embeds the default ×4 RGB super-resolution weights (currently 261,656-byte f16 `DSCF26`, MIT) and adds `Upscaler::x4()` | *(none beyond `upscale-core`)* |
| `avx512`, `precise-portable` | SIMD / cross-platform portable math codegen flags (no API changes) | *(none)* |

## Status

`zensr 0.1` is an early release focused on codec-independent ×1 JPEG restoration (`Restorer::fast_jpeg()` + optional `smart-jpeg-restoration`) and the checked `.zensr` v2 container + `Upscaler` runtime.

- **Measured JPEG repair:** On 480 real `imazen-26` JPEGs (`cjpeg` + `zenjpeg`, q15–q90, photos + mobile screenshots) with corrected binary16 weight decoding and partial-block projection, `fast-jpeg-restoration` achieves **+2.89 mean SSIMULACRA2** (`Routing::Always`/`Auto`, 2.9% harm > 0.1 SSIM2) and **+2.52 mean SSIM2** with `Routing::Smart` (1.9% harm, −20% average latency; on `zenjpeg` inputs harm halves from 4.2% to 2.1% and latency drops 31%).
- **Super-resolution (`upscale-core`, `upscale-x4`) & JPEG repair cascade:** `upscale-core` runs ×2/×4 `Compact`, `Span` (`fc` in `4..=64`), and `SPANF` natively on CPU and WASM SIMD128. `upscale-x4` embeds verified f16 `DSCF26` ×4 weights (`37.5 ms` 4T at 128→512 and `102.6 ms` 4T at 256→1024 on x86-64 AVX-512; `64.2–70.4 dB` PSNR vs PyTorch f32 goldens, whole-image == tiled bit-exact). On 336 strictly held-out `imazen-26` `test` JPEG cases (`q20..q100` turbo + `d0.25..d7.0` cjpegli), `Upscaler::upscale_jpeg` (`canon4` → `DSCF26` ×4) adds **+0.63 to +5.47 mean SSIMULACRA2** with **0/224 harm** across `q20..q95` and `d1.0..d7.0` while automatically bypassing near-pristine JPEGs (`q >= 96` / `d <= 0.46`). See the [browser workbench](docs/BROWSER_DEMO.md), [CPU SR timings](benchmarks/sr_cpu_2026-11-09.md), and [repair → SR cascade measurements](benchmarks/sr_cascade_2026-11-09.md).
- **Known limits:** No routing policy guarantees per-image perceptual improvement, and `Consistency::Projected` records constraint application rather than bit-exact re-encoding. 4:2:2 and 4:4:0 chroma projection is luma-only. The embedded `canon4` weights were trained under zensr's historical split policy; a clean split-compliant quality-tier ×1 model is tracked on the [roadmap](ROADMAP.md).

### Production Supply Chain

Non-dev dependencies are 100% Imazen / Rust-ecosystem crates with zero C/C++ toolchains and zero third-party image crates:

- **Always:** `zenpixels 0.6`, `how-far 0.1` (`enough 0.4`), `whereat 0.1`
- **With `jpeg-restoration-core` / `upscale-core`:** `archmage 0.9`, `magetypes 0.9` (+ `bytemuck 1.25` already in `zenpixels`)
- **With `model-loader`:** `zenhash 0.1` (XXH3-128; no `sha2`)
- **With `smart-jpeg-restoration`:** `zenanalyze 0.2`, `zenanalyze-api 0.1`

## Development

```sh
cargo test -p zensr --no-default-features
cargo test -p zensr --no-default-features --features fast-jpeg-restoration,smart-jpeg-restoration,model-loader
cargo test -p zensr --all-features
cargo clippy -p zensr --all-features --all-targets -- -D warnings
```

[Roadmap](ROADMAP.md) · [Documentation](docs/README.md) · [API guide](docs/API.md) · [Models & training](docs/MODELS.md) · [Changelog](CHANGELOG.md).

## AI-Generated Code Notice

Developed with AI coding assistance. Not all code has been manually line-reviewed; review critical paths before production use.

## License & Support

**Imazen Support:** Tier 3 — Best-Effort / Niche · **Semver API:** Research

Sustainably maintained by [Imazen](https://www.imazen.io). Our business, for the last 15 years, has been entirely focused on providing reliable OSS libraries, tools, and imaging servers to developers. Your support, through commercial licenses and support plans, enables this.

Dual-licensed under a [commercial permissive license](https://github.com/imazen/zensr/blob/main/LICENSE-COMMERCIAL) or [AGPL-3.0](https://github.com/imazen/zensr/blob/main/LICENSE-AGPL3):

- **Commercial permissive — All Products Pack ($1+):** For as little as $1 (startup/OSS tiers, sliding scale by org size, 40% off for charities), buy a permissive-style (Apache-ish) license to use **ALL** of our products — every `zen*` crate, [Imageflow](https://github.com/imazen/imageflow), and [ImageResizer](https://github.com/imazen/resizer) — in closed-source and SaaS projects with no source-sharing requirement. [Pricing & 60-day free trial →](https://www.imazen.io/pricing)
- **AGPL-3.0:** Free for open use; requires sharing source if you distribute or serve over a network/SaaS.
- **Third-party weights, license & citation (`upscale-x4`):** Embedded `weights/dscf26_x4_f16.raw` weights are converted from [Yaozzz666/DSCF-SR](https://github.com/Yaozzz666/DSCF-SR) (`team23_DSCF`, MIT License, Copyright (c) 2025 BinRen). Paper: Xinning Chai, Yao Zhang, Yuxuan Zhang, Zhengxue Cheng, Yingsheng Qin, Yucai Yang, and Li Song, *"Distillation-Supervised Convolutional Low-Rank Adaptation for Efficient Image Super-Resolution"*, CVPRW / NTIRE 2025 ([arXiv:2504.11271](https://arxiv.org/abs/2504.11271)). Verbatim MIT license and BibTeX live in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) and `crates/zensr/weights/LICENSE-DSCF26-MIT`.

## Part of the Imazen Ecosystem

| | |
|:--|:--|
| **Codecs** ¹ | [zenjpeg] · [zenpng] · [zenwebp] · [zengif] · [zenavif] · [zenjxl] · [zenjxl-decoder] · [jxl-encoder] · [zenbitmaps] · [zentiff] · [ultrahdr] |
| Internals & compression | [rav1d-safe] · [zenavif-parse] · [zenavif-serialize] · [zenav1-svt] · [zenflate] · [zenzstd] · [zenhash] |
| Processing & color | [zenresize] · [zenquant] · [zenblend] · [zenfilters] · [zensally] · [zentone] · **zensr** · [zenpixels] · [zenpixels-convert] · [linear-srgb] · [garb] · [zenyuv] · [lcms] |
| Pipeline, metrics & ML | [zenpipe] · [zencodec] · [zencodecs] · [zenlayout] · [zennode] · [zenwasm] · [zensim] · [zensim-regress] · [fast-ssim2] · [butteraugli] · [zenanalyze] · [zenpredict] · [zenpicker] · [zenanalyze-api] · [imazen-26] |
| Rust foundations | [archmage] · [magetypes] · [magemath] · [enough] · [how-far] · [how-far-really] · [whereat] · [zenbench] · [winarm-cpufeatures] · [cargo-copter] · [cargo-read] |
| Products & catalog | [Imageflow] ([.NET][imageflow-dotnet] · [Node][imageflow-node] · [Go][imageflow-go]) · [Imageflow Server] · [ImageResizer] (C#) · [All 80+ crates & support tiers](https://www.imazen.io/open-source) · [All Products Pack](https://www.imazen.io/pricing) |

<sub>¹ 100% safe, pure-Rust codecs</sub>

[Imazen Open Source](https://www.imazen.io/open-source) · [All Products Pack ($1+)](https://www.imazen.io/pricing) · [@imazen](https://github.com/imazen) · [@lilith](https://github.com/lilith) · [lib.rs/~lilith](https://lib.rs/~lilith)

[zenjpeg]: https://github.com/imazen/zenjpeg
[zenpng]: https://github.com/imazen/zenpng
[zenwebp]: https://github.com/imazen/zenwebp
[zengif]: https://github.com/imazen/zengif
[zenavif]: https://github.com/imazen/zenavif
[zenjxl]: https://github.com/imazen/zenjxl
[zenjxl-decoder]: https://github.com/imazen/zenjxl-decoder
[jxl-encoder]: https://github.com/imazen/jxl-encoder
[zenbitmaps]: https://github.com/imazen/zenbitmaps
[zentiff]: https://github.com/imazen/zenextras
[ultrahdr]: https://github.com/imazen/ultrahdr
[rav1d-safe]: https://github.com/imazen/rav1d-safe
[zenavif-parse]: https://github.com/imazen/zenavif
[zenavif-serialize]: https://github.com/imazen/zenavif
[zenav1-svt]: https://github.com/imazen/zenav1-svt
[zenflate]: https://github.com/imazen/zenflate
[zenzstd]: https://github.com/imazen/zenzstd
[zenhash]: https://github.com/imazen/zenhash
[zenresize]: https://github.com/imazen/zenresize
[zenquant]: https://github.com/imazen/zenquant
[zenblend]: https://github.com/imazen/zenblend
[zenfilters]: https://github.com/imazen/zenpipe
[zensally]: https://github.com/imazen/zensally
[zentone]: https://github.com/imazen/zentone
[zenpixels]: https://github.com/imazen/zenpixels
[zenpixels-convert]: https://github.com/imazen/zenpixels
[linear-srgb]: https://github.com/imazen/linear-srgb
[garb]: https://github.com/imazen/garb
[zenyuv]: https://github.com/imazen/zenjpeg
[lcms]: https://github.com/imazen/lcms
[zenpipe]: https://github.com/imazen/zenpipe
[zencodec]: https://github.com/imazen/zencodec
[zencodecs]: https://github.com/imazen/zenpipe
[zenlayout]: https://github.com/imazen/zenpipe
[zennode]: https://github.com/imazen/zennode
[zenwasm]: https://github.com/imazen/zenwasm
[zensim]: https://github.com/imazen/zensim
[zensim-regress]: https://github.com/imazen/zensim
[fast-ssim2]: https://github.com/imazen/fast-ssim2
[butteraugli]: https://github.com/imazen/butteraugli
[zenanalyze]: https://github.com/imazen/zenanalyze
[zenpredict]: https://github.com/imazen/zenanalyze
[zenpicker]: https://github.com/imazen/zenanalyze
[zenanalyze-api]: https://github.com/imazen/zenanalyze
[imazen-26]: https://github.com/imazen/imazen-26
[archmage]: https://github.com/imazen/archmage
[magetypes]: https://github.com/imazen/archmage
[magemath]: https://github.com/imazen/archmage
[enough]: https://github.com/imazen/enough
[how-far]: https://github.com/imazen/how-far
[how-far-really]: https://github.com/imazen/how-far
[whereat]: https://github.com/lilith/whereat
[zenbench]: https://github.com/imazen/zenbench
[winarm-cpufeatures]: https://github.com/imazen/winarm-cpufeatures
[cargo-copter]: https://github.com/imazen/cargo-copter
[cargo-read]: https://github.com/imazen/cargo-read
[Imageflow]: https://github.com/imazen/imageflow
[Imageflow Server]: https://github.com/imazen/imageflow-dotnet-server
[ImageResizer]: https://github.com/imazen/resizer
[imageflow-dotnet]: https://github.com/imazen/imageflow-dotnet
[imageflow-node]: https://github.com/imazen/imageflow-node
[imageflow-go]: https://github.com/imazen/imageflow-go
