# <img src="https://raw.githubusercontent.com/imazen/zensr/main/assets/icon.svg" width="32" height="32" align="absmiddle" alt=""> zensr

<!-- crates.io:skip-start -->
[![CI](https://img.shields.io/github/actions/workflow/status/imazen/zensr/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/imazen/zensr/actions/workflows/ci.yml)
<!-- crates.io:skip-end -->

<a href="#license--support">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://www.imazen.io/badges/zensr-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://www.imazen.io/badges/zensr-light.svg">
    <img alt="Imazen Support zensr spec plate" src="https://www.imazen.io/badges/zensr.svg">
  </picture>
</a>

JPEG artifact repair and CPU super-resolution in Rust.

JPEG repair returns RGB pixels at the original resolution. The compact canon4
model uses **86,406 bytes of f16 weights**. Routing can leave an image unchanged;
repair uses a tiled CNN followed by JPEG coefficient constraints.

[Models and training](docs/MODELS.md) covers the larger quality models,
realtime retrains, SR models, and how canon4 was trained.

## JPEG repair

Load the model once, then reuse the restorer:

```rust
use zensr_zenjpeg::model_file::ModelBundle;

let restorer = ModelBundle::from_file("canon4.zensr")?.into_restorer()?;

let outcome = restorer.restore(&jpeg_bytes).run()?;
let pixels = outcome.pixels();
let rgb8 = pixels.to_rgb8(); // Interleaved RGB, pixels.width() × pixels.height().
```

[Single-file models](docs/MODEL_CONTAINER.md) bundle weights, routing and repair
settings; larger uncalibrated models require an explicit routing choice.

The [runnable example](crates/zensr-zenjpeg/examples/repair.rs) loads the included
weights (or accepts `--model path.zensr`) and writes raw RGB8, printing the dimensions:

```sh
cargo run --release --locked -p zensr-zenjpeg --example repair -- input.jpg output.rgb8
```

Use the committed lockfile. This is a source integration; the crates are not yet
published as a release. [Dependencies and integration](docs/PRODUCTION_DEPENDENCIES.md).

## Quality and limits

The approved default uses decoded-pixel and coefficient features to decide
whether to repair. On the **512-pixel** comparison cohort it achieved
**+2.417 mean SSIMULACRA2**, **0.566% observed harm**, and **79.75% repair coverage**.
The final policy was checked on a previously inspected cohort; these are not
fresh held-out estimates or per-image guarantees. The worst observed loss was
18.534 SSIM2. [Measurements and harm definition](benchmarks/routing_feature_ablation_2026-11-06.md).

Those routing measurements predate the November 9 weight-loader and November 10
partial-block projection corrections; the full routing cohort has not been
rescored. [Projection fix and qualification](benchmarks/projection_fix_2026-11-10.md).

Arbitrary input resolutions are supported, but quality across resolutions and
end-to-end deployment latency remain unmeasured. Coefficient projection does
not guarantee exact re-encoding or better perceptual quality.
[Routing behavior](docs/DEFAULT_ROUTING.md) · [Integration status and remaining work](docs/REPAIR_READINESS.md).

## Super-resolution

The CPU runtime also supports ×2 and ×4 models. Upscaling is separate from the
×1 JPEG repair API. Quality and timing coverage varies by model; GPU comparisons
use research adapters.

[Public-model evaluation](docs/research/EXTERNAL_MODELS_2026-11-09.md) covers
MeanFlow JPEG repair and separate S3Diff/ResShift/DSCF ×4 research comparisons.
[Codec-excluded CPU timings](benchmarks/sr_cpu_2026-11-09.md) compare native
SPAN/SPANF, the retained built-in SR models and those external ×4 models.
[Repair followed by SR](benchmarks/sr_cascade_2026-11-09.md) compares direct
SPANF/DSCF with routed canon4 repair before upscaling.
[8K GPU measurements](benchmarks/sr_8k_gpu_2026-11-09.md) cover PyTorch CUDA
latency, VRAM and transfers for SPANF and DSCF.
[Memory experiments](benchmarks/sr_memory_2026-11-09.md) measure integer output
storage and earlier activation release with exact paired output checks.

[Browser workbench](docs/BROWSER_DEMO.md): upload JPEG/PNG locally, compare
SPANF/DSCF ×2 or ×4, optionally repair JPEG artifacts, and download a streamed PNG.
[Browser versus author PyTorch](benchmarks/browser_torch_2026-11-09.md) records
per-category SSIM2 differences and the overview-resolution correction.
CPU tile workers and experimental WebGPU have explicit memory caps. The viewer
supports zoom, pan, flicker and native output tiles; 12 MP inputs are supported.

## Development

```sh
cargo test --locked -p zensr --all-features
cargo test --locked -p zensr-zenjpeg
cargo clippy --locked -p zensr --all-features --all-targets -- -D warnings
cargo clippy --locked -p zensr-zenjpeg --all-targets -- -D warnings
```

[Documentation](docs/README.md) · [Changelog](CHANGELOG.md).

## License & Support
**Imazen Support:** Tier 3 — Best-Effort / Niche · **Semver API:** Research

Sustainably maintained by [Imazen](https://www.imazen.io). Our business, for the last 15 years, has been entirely focused on providing reliable OSS libraries, tools, and imaging servers to developers. Your support, through commercial licenses and support plans, enables this.

Dual-licensed under a [commercial permissive license](https://github.com/imazen/zensr/blob/main/LICENSE-COMMERCIAL) or [AGPL-3.0](https://github.com/imazen/zensr/blob/main/LICENSE-AGPL3):

- **Commercial permissive — All Products Pack ($1+):** For as little as $1 (startup/OSS tiers, sliding scale by org size, 40% off for charities), buy a permissive-style (Apache-ish) license to use **ALL** of our products — every `zen*` crate, [Imageflow](https://github.com/imazen/imageflow), and [ImageResizer](https://github.com/imazen/resizer) — in closed-source and SaaS projects with no source-sharing requirement. [Pricing & 60-day free trial →](https://www.imazen.io/pricing)
- **AGPL-3.0:** Free for open use; requires sharing source if you distribute or serve over a network/SaaS.

[AGPL-3.0](https://github.com/imazen/zensr/blob/main/LICENSE-AGPL3) or a [commercial license](https://github.com/imazen/zensr/blob/main/LICENSE-COMMERCIAL).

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
