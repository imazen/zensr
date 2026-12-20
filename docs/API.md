# Repair entry points

`zensr` is the single codec-independent runtime crate (inference, guards,
coefficient projection, routing, super-resolution, and `.zensr` v2 container
loading). All capabilities are default-off (`default = []`) and strictly
additive; only `avx512`, `tier_v4`, and `strict-fma` alter SIMD/codegen lowering.

| Feature | Adds |
|---|---|
| `jpeg-restoration-core` | ×1 `Compact` CNN (`conv3x3` + Winograd + `prelu`), DCT projection, guards, scaling, `api::Restorer`, and `Routing::Auto`. Adds zero crates beyond `zenjpeg`. |
| `fast-jpeg-restoration` | Embeds the 86 KiB realtime ×1 JPEG restoration weights and adds `Restorer::fast_jpeg()`. |
| `smart-jpeg-restoration` | Adds `Routing::Smart`, `Request::smart_routing()`, `Options::smart_routing()`, and `chooser` (`zenanalyze`). Does not alter `Routing::Auto` or omitted routing. |
| `model-loader` | Adds `ModelBundle` for `.zensr` v2 containers verified with XXH3-128 (`zenhash`). |
| `upscale-core` | ×2/×4 `Compact` + `Span48` + legacy `SPANF` upscaling, tiled SR, and `zenpixels` SR bridges. |
| `avx512`, `tier_v4`, `strict-fma` | SIMD/codegen lowering flags. |

| Caller | Entry point | JPEG ownership |
|---|---|---|
| Codecs or apps using embedded weights, `.zensr` files, or raw models | `zensr::api::Restorer` (`fast_jpeg()`, `new()`), `zensr::ModelBundle`, and `zensr::source::Source` | The codec owns parsing, limits, decoding, color management and orientation. |
| Legacy standalone JPEG wrapper | `zensr_zenjpeg::model_file::ModelBundle` and `zensr_zenjpeg::api::Restorer` | `zensr-zenjpeg` parses and decodes JPEG bytes (compatibility path). |
| Native zenjpeg/browser preview | Draft zenjpeg `restoration` feature calling `zensr` | Pinned review integration; not on zenjpeg main. |

## Application API

With `fast-jpeg-restoration`, `Restorer::fast_jpeg()` constructs a reusable
restorer from the embedded 86 KiB realtime ×1 weights. With `model-loader`,
`ModelBundle::from_file` or `from_bytes` validates a `.zensr` v2 container and
loads its weights (`into_restorer` requires `jpeg-restoration-core` and a ×1
model; `model()` also exposes ×2/×4 models under `upscale-core`). Reuse the
resulting restorer. See the [format and loading guide](MODEL_CONTAINER.md) and
the runnable [`repair` example](../crates/zensr-zenjpeg/examples/repair.rs).

`Restorer::new().with_tier(...)` remains available for raw caller-loaded models.
Requests support intent, provenance, budget, explicit routing, consistency and
thread settings. `Outcome::Unchanged` is a normal result. Default requests
always use calibrated header/coefficient `Routing::Auto { min_gain: 0.25 }`;
enabling `smart-jpeg-restoration` never silently changes default routing (opt in
with `Request::smart_routing()` or `Routing::Smart`). Manual containers require
explicit `Routing::Always` or `Routing::Never`.

## Codec engine

A codec implements `Source` to provide a `Copy` `JpegInfo` (using
`EncoderFamily`, `QualityScale`, and `Subsampling` enums with zero heap
allocations), requested decoded RGB8, and borrowed coefficient views.
`EncodedRgb8` (`new`, `new_strided`, `from_pixel_view`) includes width, height
and byte stride. Samples are in physical JPEG orientation and coding color
space; ICC conversion, orientation and crop belong to the codec after repair.

### Strided pixel, native `zenpixels` 0.6, DCT blocks, cancellation, and containers

- **Single-file containers (`zensr::ModelBundle`, feature `model-loader`):**
  `ModelBundle::from_file` and `ModelBundle::from_bytes` validate `.zensr` v2
  containers (XXH3-128 checksum via `zenhash`, weight/metadata binding,
  parameter bounds, feature-schema digest) without a JPEG codec dependency.
- **Traced errors (`whereat`) & cooperative cancellation (`how-far`):**
  Fallible `zensr` operations return `whereat::At<RestoreError>` (`zensr::Traced`),
  and `Request::pulse(&dyn Pulse)` / `Request::stop(&dyn Stop)` check
  cancellation cooperatively before routing, before decode, between convolution
  layers and tiles inside `zensr::micro`, and before each projected plane.
- **Native `zenpixels 0.6` pixel bridges (always enabled):**
  `EncodedRgb8` bridges zero-copy with `zenpixels::PixelView`
  (`from_pixel_view`, `TryFrom`), tagging outgoing views with
  `zensr::CODING_RGB8` (`SampleLayout::RGB8`, `ColorSpace::Untagged`) because
  samples remain in JPEG coding RGB prior to ICC conversion.
- **Pixel output (`Pixels` and `PixelsRef`):** `write_rgb8_strided`,
  `write_rgb_f32_strided`, and `write_pixel_view` write interleaved output
  directly into caller-owned strided slices or `PixelViewMut` without touching
  row padding or allocating on the heap; `to_pixel_buf_rgb8` /
  `to_pixel_buf_rgb_f32` allocate owned `PixelBuf`s.
- **Borrowed JPEG DCT blocks (`JpegDctBlocks` and `CoefficientsView`):**
  `zensr::source::JpegDctBlocks` (`{ coeffs: &[i16], blocks_wide, blocks_high, quant_table }`)
  matches the zero-copy 64-element zigzag block layout used by `zenjpeg`
  (`ComponentCoefficients`) and sibling vision crates (`zensally::JpegDctBlocks`).
  `Coefficients::quant_tables` stores DQT tables in 8×8 natural (row-major)
  order; `quant_table_natural` borrows natural order while `quant_table_zigzag`
  permutes into 64-element zigzag order. Codecs can override
  `Source::coefficients_view` (`CoefficientsView`) to return up to four
  component views on the stack without allocating a `Vec<Component>`.
- **Cross-stage `zenanalyze-api` data reuse (feature `smart-jpeg-restoration`):**
  `smart_routing_request()` returns the version-pinned `Select::Features`
  request for the 24 decoded-pixel columns read by `Routing::Smart`, and
  `smart_routing_windows(w, h)` returns the exact 16-pixel aligned native
  `AnalysisWindow`s (`<= 512×512`, window 0 = center/whole image). Callers that
  already ran `zenanalyze` can pass borrowed `Offer` or `&OwnedOffer` results
  via `Request::analysis_offer` (single-window `<= 512×512`) or
  `Request::analysis_offers(&[WindowOfferRef])`; version-satisfied windows skip
  re-scanning and allocate zero bytes on a warm `RepairWorkspace`. Any window
  `zensr` scans itself is retained and returned on `Outcome::analysis_offers()`
  (`take_analysis_offers()`) and `WorkspaceOutcome::analysis_offers()` as
  `WindowOffer`s over the pre-restoration decoded pixels so downstream stages
  (`chooser`, encoder pickers, sibling crates) reuse them without re-scanning.
- **Zero-allocation workspaces (`RepairWorkspace` and `ModelWorkspace`):**
  `RepairWorkspace` (`new` or `with_capacity`) holds reusable planar buffers,
  `ModelWorkspace` tile scratch, `GuardScratch`, `ChromaScratch`,
  router window scratch and report storage. `Request::run_into_workspace(&mut ws)`
  returns a borrowed `WorkspaceOutcome` (`PixelsRef` + `&Report`) with zero
  warm heap allocations on single-threaded execution (including `Routing::Smart`
  when pre-computed offers satisfy the request); `Request::workspace(&mut ws).run()`
  reuses the same internal scratch while returning an owned `Outcome`.

## Meaning of the result

`Fidelity` is the default request intent; callers may choose `Conservative`.
Neither guarantees perceptual improvement. `Provenance::FreshEncode` expresses
caller knowledge; generation count is not inferred. `Consistency::Certified`
means projection was applied to all three components with calibrated slack.
It does not certify final RGB8 bounds, exact re-encoding or absence of harm.
422/440 chroma projection is unavailable; consistency requests report that.

These are unreleased source APIs.
[Routing](DEFAULT_ROUTING.md), [dependencies](PRODUCTION_DEPENDENCIES.md) and
[readiness](REPAIR_READINESS.md) describe the current implementation and limits.
