# Repair and Super-Resolution APIs

`zensr` is the single codec-independent runtime crate (inference, guards,
coefficient projection, routing, super-resolution, and `.zensr` v2 container
loading). All capabilities are default-off (`default = []`) and strictly
additive; only `avx512` and `precise-portable` alter SIMD/math codegen lowering.

| Feature | Adds |
|:--|:--|
| *(default)* | Core types (`Limits`, `Parallelism`, `ResourceEstimate`, `RestoreError`, `source::*`, `CODING_RGB8`, `CODING_RGBF32`). Zero SIMD or codec crates. |
| `jpeg-restoration-core` | ×1 `Compact` CNN (`conv3x3` + `prelu`), DCT projection, guards, scaling, `Restorer`, `Routing::Auto`, and `RepairWorkspace`. |
| `fast-jpeg-restoration` | Embeds the 86,406-byte f16 realtime ×1 JPEG restoration weights and adds `Restorer::fast_jpeg()`. |
| `smart-jpeg-restoration` | Adds `Routing::Smart`, `Request::smart_routing()`, `Options::smart_routing()`, and two-way `zenanalyze-api` offer reuse (`smart_routing_request`, `smart_routing_windows`, `WindowOffer`). Does not alter `Routing::Auto` or omitted routing. |
| `model-loader` | Adds `ModelBundle` for `.zensr` v2 containers verified with XXH3-128 (`zenhash`). |
| `upscale-core` | Adds `Upscaler`, `UpscaleRequest`, and `UpscaleWorkspace` for ×2/×4 `Compact`, `Span` (`fc` in `4..=64`), and `SPANF` over `zenpixels` (plus `Upscaler::upscale_jpeg`, `JpegUpscaleRequest`, `JpegUpscaleOutcome`, and `JpegUpscaleWorkspace` when combined with `jpeg-restoration-core`). |
| `upscale-x4` | Embeds the default ×4 RGB super-resolution weights (currently 261,656-byte f16 `DSCF26`, MIT; see `THIRD_PARTY_LICENSES.md`) and adds `Upscaler::x4()`. |
| `avx512`, `precise-portable` | SIMD / cross-platform portable math codegen lowering flags. |
| `__internals`, `__tier_v4` | Non-production internal flags (hidden from docs/crates.io; not covered by semver). |

## JPEG Restoration (`Restorer`)

With `fast-jpeg-restoration`, `Restorer::fast_jpeg()` constructs a reusable
restorer from the embedded 86 KiB realtime ×1 weights. With `model-loader`,
`ModelBundle::from_file` or `ModelBundle::from_bytes` validates a `.zensr` v2
container and loads its weights (`into_restorer()` or `Restorer::with_bundle()`
requires `jpeg-restoration-core` and a ×1 model). Reuse the resulting `Restorer`.

Requests support `intent`, `budget`, `routing`, `require_projection`,
`parallelism`, `limits`, `pulse`/`stop` cancellation, and `options`.
`Outcome::Unchanged` is a normal result. Default requests use calibrated
header/coefficient `Routing::Auto { min_gain: 0.25 }`; enabling
`smart-jpeg-restoration` never silently changes default routing (opt in via
`Request::smart_routing()` or `Routing::Smart`). Manual containers require
explicit `Routing::Always` or `Routing::Never`.

Use `Restorer::estimate(&info, &options)` to inspect predicted working-set
memory and worker count before decoding, and `Request::limits(Limits)` to
enforce pixel, byte, and thread caps before allocation.

## Codec Engine (`source::Source`)

A codec implements `source::Source` to supply:

- `info(&self) -> &JpegInfo` (`Copy`, using `EncoderFamily`, `QualityScale`, and
  `Subsampling` enums with zero heap allocations)
- `prepare(&mut self, needs: Needs, stop: &dyn Stop)` (two-phase decode planning
  so skipped images avoid allocating or decoding coefficients)
- `pixels(&self, mode: DecodeMode) -> Result<EncodedRgb8<'_>, At<RestoreError>>`
  (validated strided RGB8 in physical JPEG orientation and coding color space;
  ICC conversion, orientation, and crop stay in the codec)
- `coefficients_view(&self) -> Result<Option<CoefficientsView<'_>>, At<RestoreError>>`
  (stack-allocated view of up to four validated `Component` / `JpegDctBlocks`
  borrowing 64-element zigzag `i16` slices plus natural-order DQT tables)

All `source` constructors (`EncodedRgb8`, `JpegDctBlocks`, `Component`) validate
buffer lengths, non-zero dimensions/sampling factors, and arithmetic overflow,
returning traced `At<RestoreError>` instead of panicking.

## Super-Resolution (`Upscaler`, features `upscale-core`, `upscale-x4`)

`Upscaler::x4()` (under `upscale-x4`) constructs a reusable ×4 RGB upscaler
from the embedded default ×4 weights (currently 256 KiB f16 `DSCF26`, MIT).
With `model-loader`, `ModelBundle::into_upscaler()` / `Upscaler::from_bundle()`
builds a reusable ×2 or ×4 `Upscaler` from any `.zensr` v2 container (`Compact`
or `Span`). Call `upscaler.upscale(&pixel_view)` with a `zenpixels::PixelView`
(`SampleLayout::RGB8` or `SampleLayout::RGBF32`), optionally configuring
`.parallelism(...)`, `.tile(...)`, `.limits(...)`, and `.pulse(...)` / `.stop(...)`,
then execute with `.run()` (allocating a `PixelBuf`) or `.run_into(&mut dst, &mut ws)`
(reusing `UpscaleWorkspace` scratch).

When `jpeg-restoration-core` is also enabled (for example `fast-jpeg-restoration`
+ `upscale-x4`), `upscaler.upscale_jpeg(&restorer, &mut jpeg_source)` runs
1× JPEG artifact repair and DCT quantization-consistency projection directly
into floating-point planar RGB before super-resolution (no intermediate 8-bit
rounding). By default on calibrated restorers (`Restorer::fast_jpeg()`),
`upscale_jpeg` applies repair for all JPEGs below the calibrated near-pristine
gates (`IJG`/`libjpeg-turbo` `q < 96`, `mozjpeg` 4:4:4 `q < 96`,
`cjpegli`/`zenjpeg` 4:2:0 `d > 0.46` or 4:4:4 `d > 0.28`) and bypasses repair
cleanly into direct ×4 SR for near-pristine JPEGs. Override via `.routing(...)`
or `.smart_routing()`, check resource needs via `Upscaler::estimate_jpeg()`,
and inspect whether repair ran via `JpegUpscaleOutcome::repair()`.

## Cross-Stage `zenanalyze-api` Reuse (`smart-jpeg-restoration`)

`smart_routing_request()` returns the version-pinned `Select::Features` request
for the 24 decoded-pixel columns read by `Routing::Smart`, and
`smart_routing_windows(w, h)` returns the exact 16-pixel-aligned native
`AnalysisWindow`s (`<= 512×512`). Callers that already ran `zenanalyze` can pass
borrowed `Offer` or `&OwnedOffer` results via `Request::analysis_offer` or
`Request::analysis_offers(&[WindowOfferRef])`; version-satisfied windows skip
re-scanning and allocate zero bytes on a warm `RepairWorkspace`. Any window
`zensr` scans itself is retained on `Outcome::analysis_offers()` /
`take_analysis_offers()` and `WorkspaceOutcome::analysis_offers()`.

## Result Semantics

- `Intent::Fidelity` is the default; `Intent::Conservative` raises the routing
  bar. Neither guarantees per-image perceptual improvement.
- `Consistency::Projected` means DCT quantization-consistency projection was
  applied to all three components with calibrated slack. It does not guarantee
  bit-exact re-encoding or absence of perceptual harm.
- 4:2:2 and 4:4:0 chroma projection is not yet implemented; requests requiring
  projection skip with `SkipReason::ConsistencyUnavailable(NotProjected::ChromaGeometry)`.
- `Report` is `Copy` and zero-allocation, carrying `encoder_family`, `quality`,
  `subsampling`, `deblocked`, and `clamped_fraction: [Option<f32>; 3]`.
- `Summary` (`Copy`, `Display`) bundles `status` and `report` for concise logging.

See [Routing](DEFAULT_ROUTING.md), [Model containers](MODEL_CONTAINER.md),
[Dependencies](PRODUCTION_DEPENDENCIES.md), [Readiness](REPAIR_READINESS.md), and
[Roadmap](../ROADMAP.md).
