//! Unified ×2/×4 super-resolution API (`upscale-core`).
//!
//! Wraps `Compact` (×2/×4), `Span` (×2/×4, including the embedded ×4 model
//! under `upscale-x4`), and `SPANF` (×4) behind a single checked, fallible
//! `zenpixels` interface with cooperative `how-far` cancellation and explicit
//! memory/pixel/thread [`Limits`].
//!
//! When both `upscale-core` and `jpeg-restoration-core` are enabled (for
//! example `features = ["fast-jpeg-restoration", "upscale-x4"]`),
//! `Upscaler::upscale_jpeg` combines JPEG artifact restoration and DCT
//! quantization-consistency projection with super-resolution in a single
//! float-to-float pipeline gated for JPEG artifact levels.

use crate::micro::adopted::{AdoptedModel, ModelKind, ModelWorkspace};
use crate::micro::spanf::SpanfModel;
use crate::micro::tiled::spanf_x4_tiled_with_pulse;
use crate::{Limits, Parallelism, ResourceEstimate, RestoreError};
use how_far::{NoPulse, Pulse, Stop, StopOnly};
use whereat::{At, ResultAtExt, at};
use zenpixels::{PixelBuf, PixelView, PixelViewMut, SampleLayout};

enum Engine {
    #[cfg_attr(
        not(any(feature = "model-loader", feature = "upscale-x4")),
        allow(dead_code)
    )]
    Adopted(AdoptedModel),
    #[allow(dead_code)]
    Spanf(Box<SpanfModel>),
}

/// A reusable ×2 or ×4 super-resolution model.
///
/// Construct via `Upscaler::x4` (when `upscale-x4` is enabled), or
/// `ModelBundle::into_upscaler` / `Upscaler::from_bundle` (when `model-loader`
/// is enabled), then call [`Upscaler::upscale`] for decoded pixels or
/// `Upscaler::upscale_jpeg` (with `jpeg-restoration-core`) for artifact-aware
/// JPEG super-resolution.
pub struct Upscaler {
    engine: Engine,
}

impl core::fmt::Debug for Upscaler {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Upscaler")
            .field("kind", &self.kind())
            .field("scale", &self.scale())
            .finish_non_exhaustive()
    }
}

impl Upscaler {
    #[cfg_attr(
        not(any(feature = "model-loader", feature = "upscale-x4")),
        allow(dead_code)
    )]
    pub(crate) fn from_adopted(model: AdoptedModel) -> Self {
        Self {
            engine: Engine::Adopted(model),
        }
    }

    /// Build an [`Upscaler`] preloaded with the embedded default ×4 RGB
    /// super-resolution weights.
    ///
    /// In `zensr 0.1`, this embeds `DSCF26` ×4 (261,656 bytes f16, 130,828
    /// parameters, `Span(fc = 26)`), converted from `Yaozzz666/DSCF-SR`
    /// (`team23_DSCF`, MIT License, Copyright (c) 2025 BinRen; Chai et al.,
    /// CVPRW 2025, `arXiv:2504.11271`; see `THIRD_PARTY_LICENSES.md`). Embedded
    /// weights may be updated in future releases without changing this
    /// constructor or feature name.
    ///
    /// For compressed JPEG inputs, pair this with `Restorer::fast_jpeg` via
    /// `Upscaler::upscale_jpeg` (requires `fast-jpeg-restoration`) so JPEG
    /// artifacts are repaired before ×4 upscaling. Reuse the returned
    /// `Upscaler` across images to avoid re-packing weights.
    #[cfg(feature = "upscale-x4")]
    #[must_use]
    pub fn x4() -> Self {
        let weights = crate::micro::decode_all_f16(crate::micro::UPSCALE_X4_WEIGHTS_F16);
        let model = AdoptedModel::load_span(&weights, 26, 4)
            .expect("embedded x4 super-resolution weights are valid");
        Self::from_adopted(model)
    }

    #[cfg(feature = "__internals")]
    #[doc(hidden)]
    #[must_use]
    pub fn from_spanf(model: SpanfModel) -> Self {
        Self {
            engine: Engine::Spanf(Box::new(model)),
        }
    }

    /// Build an [`Upscaler`] from a validated ×2/×4 `.zensr` [`ModelBundle`](crate::ModelBundle).
    #[cfg(feature = "model-loader")]
    pub fn from_bundle(bundle: crate::ModelBundle) -> Result<Self, At<RestoreError>> {
        bundle.into_upscaler()
    }

    /// Spatial upscale factor (`2` or `4`).
    #[must_use]
    pub fn scale(&self) -> u32 {
        match &self.engine {
            Engine::Adopted(m) => m.scale() as u32,
            Engine::Spanf(_) => 4,
        }
    }

    /// Architecture family of this upscaler.
    #[must_use]
    pub fn kind(&self) -> ModelKind {
        match &self.engine {
            Engine::Adopted(m) => m.kind(),
            Engine::Spanf(_) => ModelKind::Spanf,
        }
    }

    /// Estimate peak working-set memory and thread count for upscaling an
    /// image of `width × height` pixels.
    pub fn estimate(
        &self,
        width: u32,
        height: u32,
        parallelism: Parallelism,
    ) -> Result<ResourceEstimate, At<RestoreError>> {
        if width == 0 || height == 0 {
            return Err(at!(RestoreError::InvalidInput(
                "upscale dimensions must be non-zero",
            )));
        }
        let s = self.scale();
        let ow = width
            .checked_mul(s)
            .ok_or_else(|| at!(RestoreError::InvalidInput("upscaled width overflows u32")))?;
        let oh = height
            .checked_mul(s)
            .ok_or_else(|| at!(RestoreError::InvalidInput("upscaled height overflows u32")))?;
        let in_px = u64::from(width) * u64::from(height);
        let out_px = u64::from(ow) * u64::from(oh);
        let in_planar_bytes = in_px
            .checked_mul(12)
            .ok_or_else(|| at!(RestoreError::InvalidInput("input buffer size overflow")))?;
        let out_planar_bytes = out_px
            .checked_mul(12)
            .ok_or_else(|| at!(RestoreError::InvalidInput("output buffer size overflow")))?;
        let requested_threads = parallelism.resolve();
        let (scratch_bytes, threads) = match &self.engine {
            Engine::Adopted(m) => {
                let (w, h) = (width as usize, height as usize);
                let tile = m.plan_tile_size(h, w, requested_threads, 0)?;
                let tiles = w.div_ceil(tile) * h.div_ceil(tile);
                let eff_threads = requested_threads.min(tiles.max(1));
                let halo = m.halo();
                let eh = h.min(tile).saturating_add(2 * halo);
                let ew = w.min(tile).saturating_add(2 * halo);
                let per_tile = m
                    .scratch_bytes_for_tile(eh, ew, tiles > 1)
                    .ok_or_else(|| at!(RestoreError::InvalidInput("tile scratch overflow")))?;
                let total_scratch = per_tile
                    .checked_mul(eff_threads as u64)
                    .ok_or_else(|| at!(RestoreError::InvalidInput("scratch size overflow")))?;
                (total_scratch, eff_threads)
            }
            Engine::Spanf(_) => {
                let (w, h) = (width as usize, height as usize);
                let tile = 128usize;
                let tiles = w.div_ceil(tile) * h.div_ceil(tile);
                let eff_threads = requested_threads.min(tiles.max(1));
                let eh = h.min(tile) + 32;
                let ew = w.min(tile) + 32;
                // SPANF Scratch holds ~195 f32 per extended tile pixel + tile_out (48 f32/px)
                let per_tile = (eh as u64) * (ew as u64) * 250 * 4;
                let total_scratch = per_tile
                    .checked_mul(eff_threads as u64)
                    .ok_or_else(|| at!(RestoreError::InvalidInput("scratch size overflow")))?;
                (total_scratch, eff_threads)
            }
        };
        let peak_bytes = in_planar_bytes
            .checked_add(out_planar_bytes)
            .and_then(|n| n.checked_add(scratch_bytes))
            .ok_or_else(|| at!(RestoreError::InvalidInput("peak memory estimate overflow")))?;
        Ok(ResourceEstimate {
            peak_bytes,
            scratch_bytes,
            threads,
        })
    }

    /// Begin an upscale request for `src` (`SampleLayout::RGB8` or `SampleLayout::RGBF32`).
    #[must_use]
    pub fn upscale<'a>(&'a self, src: &'a PixelView<'a>) -> UpscaleRequest<'a> {
        UpscaleRequest {
            upscaler: self,
            src,
            parallelism: Parallelism::Single,
            tile: 0,
            limits: Limits::default(),
            cancel: Cancel::Pulse(&NoPulse),
        }
    }

    /// Estimate combined peak working-set memory and worker count for
    /// repair-first JPEG super-resolution via [`Upscaler::upscale_jpeg`].
    #[cfg(feature = "jpeg-restoration-core")]
    pub fn estimate_jpeg(
        &self,
        restorer: &crate::api::Restorer,
        info: &crate::source::JpegInfo,
        options: &crate::api::Options,
    ) -> Result<ResourceEstimate, At<RestoreError>> {
        let dims = info.dimensions();
        let limits = options.get_limits().unwrap_or_default();
        let par = limits.clamp_parallelism(options.get_parallelism().unwrap_or_default());
        let upscale_est = self.estimate(dims.width, dims.height, par)?;
        if matches!(options.get_routing(), Some(crate::api::Routing::Never)) {
            return Ok(upscale_est);
        }
        let repair_est = restorer.estimate(info, options)?;
        Ok(ResourceEstimate {
            peak_bytes: repair_est.peak_bytes.max(upscale_est.peak_bytes),
            scratch_bytes: repair_est.scratch_bytes.max(upscale_est.scratch_bytes),
            threads: repair_est.threads.max(upscale_est.threads),
        })
    }

    /// Begin a JPEG repair-first super-resolution request combining `restorer`
    /// (for example `Restorer::fast_jpeg`) with this `Upscaler`.
    ///
    /// Repaired floating-point RGB planes pass directly into super-resolution
    /// without an intermediate 8-bit rounding step. By default, calibrated
    /// restorers apply JPEG restoration and DCT quantization-consistency
    /// projection for all JPEGs below the calibrated near-pristine gate
    /// (`IJG`/`libjpeg-turbo` `q < 96`, `mozjpeg` 4:4:4 `q < 96`,
    /// `cjpegli`/`zenjpeg` 4:2:0 `d > 0.46` or 4:4:4 `d > 0.28`), and bypass
    /// repair cleanly into direct super-resolution for near-pristine JPEGs.
    /// Override with [`JpegUpscaleRequest::routing`] if you want stricter
    /// thresholds (`Routing::Auto`), `Routing::Never`, or (with
    /// `smart-jpeg-restoration`) `JpegUpscaleRequest::smart_routing`.
    #[cfg(feature = "jpeg-restoration-core")]
    #[must_use]
    pub fn upscale_jpeg<'r, 's>(
        &'r self,
        restorer: &'r crate::api::Restorer,
        source: &'r mut (dyn crate::source::Source + 's),
    ) -> JpegUpscaleRequest<'r, 's> {
        JpegUpscaleRequest {
            upscaler: self,
            restorer,
            source,
            intent: crate::api::Intent::Fidelity,
            budget: None,
            routing: None,
            require_projection: false,
            parallelism: Parallelism::Single,
            tile: 0,
            limits: Limits::default(),
            cancel: Cancel::Pulse(&NoPulse),
            #[cfg(feature = "smart-jpeg-restoration")]
            inbound_offers: crate::decoded_router::InboundOffers::None,
        }
    }

    fn infer_planar(
        &self,
        in_planar: &[f32],
        dims: (usize, usize),
        threads: usize,
        tile: usize,
        ws: &mut UpscaleWorkspace,
        pulse: &dyn Pulse,
    ) -> Result<(), At<RestoreError>> {
        let (w, h) = dims;
        let s = self.scale() as usize;
        let ow = w
            .checked_mul(s)
            .ok_or_else(|| at!(RestoreError::InvalidInput("upscaled width overflows usize")))?;
        let oh = h.checked_mul(s).ok_or_else(|| {
            at!(RestoreError::InvalidInput(
                "upscaled height overflows usize"
            ))
        })?;
        let out_plane = ow
            .checked_mul(oh)
            .ok_or_else(|| at!(RestoreError::InvalidInput("output dimensions overflow")))?;
        let out_total = 3usize
            .checked_mul(out_plane)
            .ok_or_else(|| at!(RestoreError::InvalidInput("output buffer overflow")))?;
        match &self.engine {
            Engine::Adopted(m) => {
                try_resize_f32(&mut ws.out_planar, out_total)?;
                m.upscale_tiled_checked(
                    in_planar,
                    h,
                    w,
                    threads,
                    tile,
                    &mut ws.out_planar[..out_total],
                    &mut ws.model_ws,
                    pulse,
                )
            }
            Engine::Spanf(m) => {
                let out = spanf_x4_tiled_with_pulse(m, in_planar, h, w, threads, tile, pulse)
                    .map_err_at(RestoreError::Stopped)?;
                ws.out_planar = out;
                Ok(())
            }
        }
    }
}

/// Reusable planar & tile scratch buffers for [`UpscaleRequest::run_into`].
#[derive(Debug, Default)]
pub struct UpscaleWorkspace {
    model_ws: ModelWorkspace,
    in_planar: Vec<f32>,
    out_planar: Vec<f32>,
}

impl UpscaleWorkspace {
    /// Create an empty workspace whose buffers grow lazily on demand.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

#[derive(Clone, Copy)]
enum Cancel<'a> {
    Pulse(&'a dyn Pulse),
    Stop(&'a dyn Stop),
}

/// A pending super-resolution request.
pub struct UpscaleRequest<'a> {
    upscaler: &'a Upscaler,
    src: &'a PixelView<'a>,
    parallelism: Parallelism,
    tile: u32,
    limits: Limits,
    cancel: Cancel<'a>,
}

impl core::fmt::Debug for UpscaleRequest<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("UpscaleRequest")
            .field("upscaler", self.upscaler)
            .field("width", &self.src.width())
            .field("height", &self.src.height())
            .field("parallelism", &self.parallelism)
            .field("tile", &self.tile)
            .field("limits", &self.limits)
            .finish_non_exhaustive()
    }
}

impl<'a> UpscaleRequest<'a> {
    /// Configure worker parallelism. Defaults to [`Parallelism::Single`].
    #[must_use]
    pub fn parallelism(mut self, parallelism: Parallelism) -> Self {
        self.parallelism = parallelism;
        self
    }

    /// Explicit core tile size (`0` = automatic planner; non-zero must be `>= 32`).
    #[must_use]
    pub fn tile(mut self, tile: u32) -> Self {
        self.tile = tile;
        self
    }

    /// Enforce peak memory, pixel count, and worker thread bounds before allocation.
    #[must_use]
    pub fn limits(mut self, limits: Limits) -> Self {
        self.limits = limits;
        self
    }

    /// Attach a `how-far` [`Pulse`] for cooperative cancellation and tile progress.
    #[must_use]
    pub fn pulse(mut self, pulse: &'a dyn Pulse) -> Self {
        self.cancel = Cancel::Pulse(pulse);
        self
    }

    /// Attach a [`Stop`] token for cooperative cancellation.
    #[must_use]
    pub fn stop(mut self, stop: &'a dyn Stop) -> Self {
        self.cancel = Cancel::Stop(stop);
        self
    }

    /// Run upscaling into a newly allocated [`PixelBuf`] carrying the input's
    /// exact [`PixelFormat`](zenpixels::PixelFormat) (`RGB8` or `RGBF32`).
    pub fn run(self) -> Result<PixelBuf, At<RestoreError>> {
        let s = self.upscaler.scale();
        let ow = self
            .src
            .width()
            .checked_mul(s)
            .ok_or_else(|| at!(RestoreError::InvalidInput("upscaled width overflows u32")))?;
        let oh = self
            .src
            .height()
            .checked_mul(s)
            .ok_or_else(|| at!(RestoreError::InvalidInput("upscaled height overflows u32")))?;
        let fmt = self.src.format().clone();
        // Validate input, limits, and estimate BEFORE allocating the output PixelBuf.
        let mut ws = UpscaleWorkspace::new();
        self.prepare_and_infer(&mut ws)?;
        let mut buf = PixelBuf::new_raw_zeroed(ow, oh, fmt).map_err(|e| {
            at!(RestoreError::OutOfMemory {
                requested: (ow as usize)
                    .saturating_mul(oh as usize)
                    .saturating_mul(self.src.format().layout().bytes_per_pixel()),
            })
            .at_string(move || format!("zenpixels buffer allocation: {e}"))
        })?;
        {
            let mut dst = buf.as_view_mut();
            match self.cancel {
                Cancel::Pulse(p) => {
                    write_planar_to_view(&ws.out_planar, ow as usize, oh as usize, &mut dst, p)?
                }
                Cancel::Stop(st) => {
                    let p = StopOnly::borrowed(st);
                    write_planar_to_view(&ws.out_planar, ow as usize, oh as usize, &mut dst, &p)?
                }
            }
        }
        Ok(buf)
    }

    /// Run upscaling into caller-owned `dst` (`SampleLayout::RGB8` or `RGBF32`)
    /// while reusing `ws` scratch buffers.
    pub fn run_into(
        self,
        dst: &mut PixelViewMut<'_>,
        ws: &mut UpscaleWorkspace,
    ) -> Result<(), At<RestoreError>> {
        let s = self.upscaler.scale();
        let ow = self
            .src
            .width()
            .checked_mul(s)
            .ok_or_else(|| at!(RestoreError::InvalidInput("upscaled width overflows u32")))?;
        let oh = self
            .src
            .height()
            .checked_mul(s)
            .ok_or_else(|| at!(RestoreError::InvalidInput("upscaled height overflows u32")))?;
        if dst.width() != ow || dst.height() != oh {
            return Err(at!(RestoreError::InvalidInput(
                "destination PixelViewMut dimensions do not match scale * source dimensions",
            )));
        }
        let dlayout = dst.format().layout();
        if dlayout != SampleLayout::RGB8 && dlayout != SampleLayout::RGBF32 {
            return Err(at!(RestoreError::UnsupportedPixels(
                "destination PixelViewMut layout must be RGB8 or RGBF32",
            )));
        }
        self.prepare_and_infer(ws)?;
        match self.cancel {
            Cancel::Pulse(p) => {
                write_planar_to_view(&ws.out_planar, ow as usize, oh as usize, dst, p).at()
            }
            Cancel::Stop(st) => {
                let p = StopOnly::borrowed(st);
                write_planar_to_view(&ws.out_planar, ow as usize, oh as usize, dst, &p).at()
            }
        }
    }

    fn prepare_and_infer(&self, ws: &mut UpscaleWorkspace) -> Result<(), At<RestoreError>> {
        match self.cancel {
            Cancel::Pulse(p) => self.prepare_and_infer_with_pulse(ws, p),
            Cancel::Stop(st) => {
                let p = StopOnly::borrowed(st);
                self.prepare_and_infer_with_pulse(ws, &p)
            }
        }
    }

    fn prepare_and_infer_with_pulse(
        &self,
        ws: &mut UpscaleWorkspace,
        pulse: &dyn Pulse,
    ) -> Result<(), At<RestoreError>> {
        pulse.check().map_err(|r| at!(RestoreError::Stopped(r)))?;
        let layout = self.src.format().layout();
        if layout != SampleLayout::RGB8 && layout != SampleLayout::RGBF32 {
            return Err(at!(RestoreError::UnsupportedPixels(
                "source PixelView layout must be SampleLayout::RGB8 or SampleLayout::RGBF32",
            )));
        }
        let w = self.src.width();
        let h = self.src.height();
        if w == 0 || h == 0 {
            return Err(at!(RestoreError::InvalidInput(
                "upscale source image must have non-zero width and height",
            )));
        }
        if self.tile != 0 && !(32..=4096).contains(&self.tile) {
            return Err(at!(RestoreError::InvalidInput(
                "explicit tile size must be 0 (auto) or in 32..=4096",
            )));
        }
        let s = self.upscaler.scale();
        let ow = w
            .checked_mul(s)
            .ok_or_else(|| at!(RestoreError::InvalidInput("upscaled width overflows u32")))?;
        let oh = h
            .checked_mul(s)
            .ok_or_else(|| at!(RestoreError::InvalidInput("upscaled height overflows u32")))?;
        let out_pixels = u64::from(ow) * u64::from(oh);
        self.limits.check_pixels(out_pixels)?;

        let eff_par = self.limits.clamp_parallelism(self.parallelism);
        let est = self.upscaler.estimate(w, h, eff_par)?;
        self.limits.check_bytes(est.peak_bytes)?;
        let threads = est.threads;

        let (wu, hu) = (w as usize, h as usize);
        let in_plane = wu
            .checked_mul(hu)
            .ok_or_else(|| at!(RestoreError::InvalidInput("input dimensions overflow")))?;
        let in_total = 3usize
            .checked_mul(in_plane)
            .ok_or_else(|| at!(RestoreError::InvalidInput("input buffer overflow")))?;

        try_resize_f32(&mut ws.in_planar, in_total)?;
        if layout == SampleLayout::RGB8 {
            for y in 0..hu {
                if y & 63 == 0 {
                    pulse.check().map_err(|r| at!(RestoreError::Stopped(r)))?;
                }
                let row = self.src.row(y as u32);
                let p_off = y * wu;
                for x in 0..wu {
                    ws.in_planar[p_off + x] = row[x * 3] as f32 / 255.0;
                    ws.in_planar[in_plane + p_off + x] = row[x * 3 + 1] as f32 / 255.0;
                    ws.in_planar[2 * in_plane + p_off + x] = row[x * 3 + 2] as f32 / 255.0;
                }
            }
        } else {
            for y in 0..hu {
                if y & 63 == 0 {
                    pulse.check().map_err(|r| at!(RestoreError::Stopped(r)))?;
                }
                let raw = self.src.row(y as u32);
                let p_off = y * wu;
                if let Ok(row) = bytemuck::try_cast_slice::<u8, f32>(raw) {
                    for x in 0..wu {
                        ws.in_planar[p_off + x] = row[x * 3];
                        ws.in_planar[in_plane + p_off + x] = row[x * 3 + 1];
                        ws.in_planar[2 * in_plane + p_off + x] = row[x * 3 + 2];
                    }
                } else {
                    let (chunks, _) = raw.as_chunks::<4>();
                    for x in 0..wu {
                        ws.in_planar[p_off + x] = f32::from_ne_bytes(chunks[x * 3]);
                        ws.in_planar[in_plane + p_off + x] = f32::from_ne_bytes(chunks[x * 3 + 1]);
                        ws.in_planar[2 * in_plane + p_off + x] =
                            f32::from_ne_bytes(chunks[x * 3 + 2]);
                    }
                }
            }
        }

        let in_buf = core::mem::take(&mut ws.in_planar);
        let res = self.upscaler.infer_planar(
            &in_buf[..in_total],
            (wu, hu),
            threads,
            self.tile as usize,
            ws,
            pulse,
        );
        ws.in_planar = in_buf;
        res
    }
}

/// Reusable repair and super-resolution scratch buffers for
/// [`JpegUpscaleRequest::run_into`].
#[cfg(feature = "jpeg-restoration-core")]
#[derive(Debug, Default)]
pub struct JpegUpscaleWorkspace {
    repair: crate::api::RepairWorkspace,
    upscale: UpscaleWorkspace,
}

#[cfg(feature = "jpeg-restoration-core")]
impl JpegUpscaleWorkspace {
    /// Create an empty workspace whose repair and upscale buffers grow lazily
    /// on first use and are reused across subsequent calls.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// Owned result of [`JpegUpscaleRequest::run`]: the upscaled coding-space RGB8
/// [`PixelBuf`] paired with the 1× JPEG restoration [`Summary`](crate::api::Summary).
#[cfg(feature = "jpeg-restoration-core")]
#[derive(Debug)]
pub struct JpegUpscaleOutcome {
    pixels: PixelBuf,
    repair: crate::api::Summary,
    #[cfg(feature = "smart-jpeg-restoration")]
    analysis_offers: Vec<crate::api::WindowOffer>,
}

#[cfg(feature = "jpeg-restoration-core")]
impl JpegUpscaleOutcome {
    /// Borrow the upscaled RGB8 pixel buffer (coding RGB; apply ICC/EXIF in the codec).
    #[must_use]
    pub fn pixels(&self) -> &PixelBuf {
        &self.pixels
    }

    /// Consume the outcome and return the upscaled [`PixelBuf`].
    #[must_use]
    pub fn into_pixels(self) -> PixelBuf {
        self.pixels
    }

    /// Summary of the 1× JPEG repair stage (`Status::Restored` or `Status::Unchanged` + [`Report`](crate::api::Report)).
    #[must_use]
    pub const fn repair(&self) -> crate::api::Summary {
        self.repair
    }

    /// True when the 1× JPEG restoration model ran before upscaling.
    #[must_use]
    pub const fn repair_applied(&self) -> bool {
        self.repair.applied()
    }

    /// Borrow any `zenanalyze-api` [`WindowOffer`](crate::api::WindowOffer)s
    /// computed when `Routing::Smart` was explicitly selected.
    #[cfg(feature = "smart-jpeg-restoration")]
    #[must_use]
    pub fn analysis_offers(&self) -> &[crate::api::WindowOffer] {
        &self.analysis_offers
    }

    /// Take ownership of any newly computed `zenanalyze-api` offers.
    #[cfg(feature = "smart-jpeg-restoration")]
    #[must_use]
    pub fn take_analysis_offers(&mut self) -> Vec<crate::api::WindowOffer> {
        core::mem::take(&mut self.analysis_offers)
    }
}

/// A pending JPEG repair-first super-resolution request created by
/// [`Upscaler::upscale_jpeg`].
#[cfg(feature = "jpeg-restoration-core")]
pub struct JpegUpscaleRequest<'r, 's> {
    upscaler: &'r Upscaler,
    restorer: &'r crate::api::Restorer,
    source: &'r mut (dyn crate::source::Source + 's),
    intent: crate::api::Intent,
    budget: Option<crate::Budget>,
    routing: Option<crate::api::Routing>,
    require_projection: bool,
    parallelism: Parallelism,
    tile: u32,
    limits: Limits,
    cancel: Cancel<'r>,
    #[cfg(feature = "smart-jpeg-restoration")]
    inbound_offers: crate::decoded_router::InboundOffers<'r>,
}

#[cfg(feature = "jpeg-restoration-core")]
impl core::fmt::Debug for JpegUpscaleRequest<'_, '_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("JpegUpscaleRequest")
            .field("upscaler", self.upscaler)
            .field("restorer", self.restorer)
            .field("intent", &self.intent)
            .field("budget", &self.budget)
            .field("routing", &self.routing)
            .field("require_projection", &self.require_projection)
            .field("parallelism", &self.parallelism)
            .field("tile", &self.tile)
            .field("limits", &self.limits)
            .finish_non_exhaustive()
    }
}

#[cfg(feature = "jpeg-restoration-core")]
impl<'r, 's> JpegUpscaleRequest<'r, 's> {
    /// Apply per-image restoration [`Options`](crate::api::Options).
    #[must_use]
    pub fn options(mut self, options: crate::api::Options) -> Self {
        self.intent = options.get_intent();
        if let Some(b) = options.get_budget() {
            self.budget = Some(b);
        }
        self.require_projection = options.get_require_projection();
        if let Some(r) = options.get_routing() {
            self.routing = Some(r);
        }
        if let Some(p) = options.get_parallelism() {
            self.parallelism = p;
        }
        if let Some(l) = options.get_limits() {
            self.limits = l;
        }
        self
    }

    /// Set restoration [`Intent`](crate::api::Intent). Defaults to `Intent::Fidelity`.
    #[must_use]
    pub fn intent(mut self, intent: crate::api::Intent) -> Self {
        self.intent = intent;
        self
    }

    /// Select the 1× restoration [`Budget`](crate::Budget) tier.
    #[must_use]
    pub fn budget(mut self, budget: crate::Budget) -> Self {
        self.budget = Some(budget);
        self
    }

    /// Override JPEG repair routing explicitly.
    ///
    /// When omitted on a calibrated restorer (such as `Restorer::fast_jpeg`),
    /// `upscale_jpeg` defaults to `Routing::Always` so every JPEG below the
    /// calibrated near-pristine gate is repaired before upscaling while
    /// near-pristine JPEGs bypass repair cleanly.
    #[must_use]
    pub fn routing(mut self, routing: crate::api::Routing) -> Self {
        self.routing = Some(routing);
        self
    }

    /// Opt into learned decoded-pixel + coefficient routing (`Routing::Smart`)
    /// for the 1× repair stage.
    #[cfg(feature = "smart-jpeg-restoration")]
    #[must_use]
    pub fn smart_routing(mut self) -> Self {
        self.routing = Some(crate::api::Routing::Smart);
        self
    }

    /// Supply a pre-computed single-window `zenanalyze-api` offer for `Routing::Smart`.
    #[cfg(feature = "smart-jpeg-restoration")]
    #[must_use]
    pub fn analysis_offer(mut self, offer: impl Into<crate::api::AnalysisOfferRef<'r>>) -> Self {
        self.inbound_offers = crate::decoded_router::InboundOffers::Single(offer.into());
        self
    }

    /// Supply pre-computed multi-window `zenanalyze-api` offers for `Routing::Smart`.
    #[cfg(feature = "smart-jpeg-restoration")]
    #[must_use]
    pub fn analysis_offers(mut self, offers: &'r [crate::api::WindowOfferRef<'r>]) -> Self {
        self.inbound_offers = crate::decoded_router::InboundOffers::Windows(offers);
        self
    }

    /// Skip the 1× restoration stage if 3-component DCT coefficient projection
    /// cannot be applied (still upscaling the plain decoded pixels).
    #[must_use]
    pub fn require_projection(mut self, on: bool) -> Self {
        self.require_projection = on;
        self
    }

    /// Configure worker parallelism across both stages. Defaults to [`Parallelism::Single`].
    #[must_use]
    pub fn parallelism(mut self, parallelism: Parallelism) -> Self {
        self.parallelism = parallelism;
        self
    }

    /// Explicit core tile size for the super-resolution stage (`0` = automatic;
    /// non-zero must be in `32..=4096`).
    #[must_use]
    pub fn tile(mut self, tile: u32) -> Self {
        self.tile = tile;
        self
    }

    /// Enforce combined memory, upscaled output pixel count, and worker thread
    /// bounds before decoding or allocating.
    #[must_use]
    pub fn limits(mut self, limits: Limits) -> Self {
        self.limits = limits;
        self
    }

    /// Attach a `how-far` [`Pulse`] for cooperative cancellation across both stages.
    #[must_use]
    pub fn pulse(mut self, pulse: &'r dyn Pulse) -> Self {
        self.cancel = Cancel::Pulse(pulse);
        self
    }

    /// Attach a [`Stop`] token for cooperative cancellation across both stages.
    #[must_use]
    pub fn stop(mut self, stop: &'r dyn Stop) -> Self {
        self.cancel = Cancel::Stop(stop);
        self
    }

    /// Execute repair-first JPEG super-resolution into a newly allocated RGB8
    /// [`PixelBuf`] (coding space).
    pub fn run(self) -> Result<JpegUpscaleOutcome, At<RestoreError>> {
        let info = *self.source.info();
        let dims = info.dimensions();
        let s = self.upscaler.scale();
        let ow = dims
            .width
            .checked_mul(s)
            .ok_or_else(|| at!(RestoreError::InvalidInput("upscaled width overflows u32")))?;
        let oh = dims
            .height
            .checked_mul(s)
            .ok_or_else(|| at!(RestoreError::InvalidInput("upscaled height overflows u32")))?;
        let mut ws = JpegUpscaleWorkspace::new();
        let cancel = self.cancel;
        let repair = self.prepare_and_infer(&mut ws)?;
        #[cfg(feature = "smart-jpeg-restoration")]
        let analysis_offers = core::mem::take(&mut ws.repair.router_scratch.produced_offers);
        let mut buf =
            PixelBuf::new_raw_zeroed(ow, oh, crate::CODING_RGB8.clone()).map_err(|e| {
                at!(RestoreError::OutOfMemory {
                    requested: (ow as usize).saturating_mul(oh as usize).saturating_mul(3),
                })
                .at_string(move || format!("zenpixels buffer allocation: {e}"))
            })?;
        {
            let mut dst = buf.as_view_mut();
            match cancel {
                Cancel::Pulse(p) => write_planar_to_view(
                    &ws.upscale.out_planar,
                    ow as usize,
                    oh as usize,
                    &mut dst,
                    p,
                )?,
                Cancel::Stop(st) => {
                    let p = StopOnly::borrowed(st);
                    write_planar_to_view(
                        &ws.upscale.out_planar,
                        ow as usize,
                        oh as usize,
                        &mut dst,
                        &p,
                    )?;
                }
            }
        }
        Ok(JpegUpscaleOutcome {
            pixels: buf,
            repair,
            #[cfg(feature = "smart-jpeg-restoration")]
            analysis_offers,
        })
    }

    /// Execute repair-first JPEG super-resolution into caller-owned `dst`
    /// (`SampleLayout::RGB8` or `SampleLayout::RGBF32`), reusing `ws` buffers.
    pub fn run_into(
        self,
        dst: &mut PixelViewMut<'_>,
        ws: &mut JpegUpscaleWorkspace,
    ) -> Result<crate::api::Summary, At<RestoreError>> {
        let dims = self.source.info().dimensions();
        let s = self.upscaler.scale();
        let ow = dims
            .width
            .checked_mul(s)
            .ok_or_else(|| at!(RestoreError::InvalidInput("upscaled width overflows u32")))?;
        let oh = dims
            .height
            .checked_mul(s)
            .ok_or_else(|| at!(RestoreError::InvalidInput("upscaled height overflows u32")))?;
        if dst.width() != ow || dst.height() != oh {
            return Err(at!(RestoreError::InvalidInput(
                "destination PixelViewMut dimensions do not match scale * source dimensions",
            )));
        }
        let dlayout = dst.format().layout();
        if dlayout != SampleLayout::RGB8 && dlayout != SampleLayout::RGBF32 {
            return Err(at!(RestoreError::UnsupportedPixels(
                "destination PixelViewMut layout must be RGB8 or RGBF32",
            )));
        }
        let cancel = self.cancel;
        let summary = self.prepare_and_infer(ws)?;
        match cancel {
            Cancel::Pulse(p) => {
                write_planar_to_view(&ws.upscale.out_planar, ow as usize, oh as usize, dst, p)
                    .at()?
            }
            Cancel::Stop(st) => {
                let p = StopOnly::borrowed(st);
                write_planar_to_view(&ws.upscale.out_planar, ow as usize, oh as usize, dst, &p)
                    .at()?;
            }
        }
        Ok(summary)
    }

    fn prepare_and_infer(
        self,
        ws: &mut JpegUpscaleWorkspace,
    ) -> Result<crate::api::Summary, At<RestoreError>> {
        match self.cancel {
            Cancel::Pulse(p) => p.check().map_err(|r| at!(RestoreError::Stopped(r)))?,
            Cancel::Stop(st) => st.check().map_err(|r| at!(RestoreError::Stopped(r)))?,
        }
        if self.tile != 0 && !(32..=4096).contains(&self.tile) {
            return Err(at!(RestoreError::InvalidInput(
                "explicit tile size must be 0 (auto) or in 32..=4096",
            )));
        }
        let info = *self.source.info();
        let dims = info.dimensions();
        if dims.width == 0 || dims.height == 0 {
            return Err(at!(RestoreError::InvalidInput(
                "upscale source image must have non-zero width and height",
            )));
        }
        let s = self.upscaler.scale();
        let ow = dims
            .width
            .checked_mul(s)
            .ok_or_else(|| at!(RestoreError::InvalidInput("upscaled width overflows u32")))?;
        let oh = dims
            .height
            .checked_mul(s)
            .ok_or_else(|| at!(RestoreError::InvalidInput("upscaled height overflows u32")))?;
        self.limits.check_pixels(u64::from(ow) * u64::from(oh))?;

        let mut opts = crate::api::Options::new()
            .intent(self.intent)
            .require_projection(self.require_projection)
            .parallelism(self.parallelism)
            .limits(self.limits);
        if let Some(b) = self.budget {
            opts = opts.budget(b);
        }
        let effective_routing = self.routing.or_else(|| {
            if self.restorer.is_tier_uncalibrated(self.budget) {
                None
            } else {
                Some(crate::api::Routing::Always)
            }
        });
        if let Some(r) = effective_routing {
            opts = opts.routing(r);
        }

        let eff_par = self.limits.clamp_parallelism(self.parallelism);
        let up_est = self.upscaler.estimate(dims.width, dims.height, eff_par)?;
        let peak_bytes = self
            .upscaler
            .estimate_jpeg(self.restorer, &info, &opts)?
            .peak_bytes;
        self.limits.check_bytes(peak_bytes)?;

        // Stage 1: 1× JPEG decode + optional artifact restoration into ws.repair.buf_a (f32 planar).
        let mut req = self.restorer.restore(self.source).options(opts);
        match self.cancel {
            Cancel::Pulse(p) => req = req.pulse(p),
            Cancel::Stop(st) => req = req.stop(st),
        }
        #[cfg(feature = "smart-jpeg-restoration")]
        match self.inbound_offers {
            crate::decoded_router::InboundOffers::None => {}
            crate::decoded_router::InboundOffers::Single(offer) => {
                req = req.analysis_offer(offer);
            }
            crate::decoded_router::InboundOffers::Windows(offers) => {
                req = req.analysis_offers(offers);
            }
        }
        let summary = req.run_into_workspace(&mut ws.repair)?.summary();

        if ws.repair.width != dims.width || ws.repair.height != dims.height {
            return Err(at!(RestoreError::InvalidInput(
                "decoded Source pixel dimensions did not match JpegInfo::dimensions",
            )));
        }

        // Stage 2: Direct planar f32 handoff into ×2/×4 super-resolution (no RGB8 rounding).
        let (wu, hu) = (dims.width as usize, dims.height as usize);
        let in_total = 3usize
            .checked_mul(
                wu.checked_mul(hu)
                    .ok_or_else(|| at!(RestoreError::InvalidInput("input dimensions overflow")))?,
            )
            .ok_or_else(|| at!(RestoreError::InvalidInput("input buffer overflow")))?;
        if ws.repair.buf_a.len() < in_total {
            return Err(at!(RestoreError::InvalidInput(
                "repair workspace planar buffer shorter than decoded frame",
            )));
        }
        match self.cancel {
            Cancel::Pulse(p) => self.upscaler.infer_planar(
                &ws.repair.buf_a[..in_total],
                (wu, hu),
                up_est.threads,
                self.tile as usize,
                &mut ws.upscale,
                p,
            )?,
            Cancel::Stop(st) => {
                let p = StopOnly::borrowed(st);
                self.upscaler.infer_planar(
                    &ws.repair.buf_a[..in_total],
                    (wu, hu),
                    up_est.threads,
                    self.tile as usize,
                    &mut ws.upscale,
                    &p,
                )?;
            }
        }
        Ok(summary)
    }
}

fn try_resize_f32(buf: &mut Vec<f32>, len: usize) -> Result<(), At<RestoreError>> {
    if buf.len() < len {
        let extra = len - buf.len();
        buf.try_reserve(extra).map_err(|_| {
            at!(RestoreError::OutOfMemory {
                requested: len.saturating_mul(core::mem::size_of::<f32>()),
            })
        })?;
    }
    buf.resize(len, 0.0);
    Ok(())
}

fn write_planar_to_view(
    planes: &[f32],
    width: usize,
    height: usize,
    dst: &mut PixelViewMut<'_>,
    pulse: &dyn Pulse,
) -> Result<(), At<RestoreError>> {
    let layout = dst.format().layout();
    let plane = width * height;
    let (r_plane, rest) = planes.split_at(plane);
    let (g_plane, b_plane) = rest.split_at(plane);
    if layout == SampleLayout::RGB8 {
        for y in 0..height {
            if y & 63 == 0 {
                pulse.check().map_err(|r| at!(RestoreError::Stopped(r)))?;
            }
            let row = dst.row_mut(y as u32);
            let p_off = y * width;
            for x in 0..width {
                row[x * 3] = (r_plane[p_off + x] * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                row[x * 3 + 1] = (g_plane[p_off + x] * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                row[x * 3 + 2] = (b_plane[p_off + x] * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            }
        }
        Ok(())
    } else if layout == SampleLayout::RGBF32 {
        for y in 0..height {
            if y & 63 == 0 {
                pulse.check().map_err(|r| at!(RestoreError::Stopped(r)))?;
            }
            let raw = dst.row_mut(y as u32);
            let p_off = y * width;
            if let Ok(row) = bytemuck::try_cast_slice_mut::<u8, f32>(raw) {
                for x in 0..width {
                    row[x * 3] = r_plane[p_off + x];
                    row[x * 3 + 1] = g_plane[p_off + x];
                    row[x * 3 + 2] = b_plane[p_off + x];
                }
            } else {
                let (chunks, _) = raw.as_chunks_mut::<4>();
                for x in 0..width {
                    chunks[x * 3] = r_plane[p_off + x].to_ne_bytes();
                    chunks[x * 3 + 1] = g_plane[p_off + x].to_ne_bytes();
                    chunks[x * 3 + 2] = b_plane[p_off + x].to_ne_bytes();
                }
            }
        }
        Ok(())
    } else {
        Err(at!(RestoreError::UnsupportedPixels(
            "destination PixelViewMut layout must be RGB8 or RGBF32",
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use how_far::{StopReason, Unstoppable};
    use zenpixels::PixelFormat;

    fn tiny_compact_x2() -> Upscaler {
        // Minimal 2x Compact model: 4 feature channels, 1 body conv.
        let nc = 4usize;
        let nb = 1usize;
        let s2 = 4usize;
        let n_weights =
            (3 * nc * 9 + nc + nc) + nb * (nc * nc * 9 + nc + nc) + (nc * 3 * s2 * 9 + 3 * s2);
        let weights = vec![0.01f32; n_weights];
        let model = AdoptedModel::load_compact(&weights, nc, nb, 2).expect("load compact x2");
        Upscaler::from_adopted(model)
    }

    #[test]
    fn upscale_rgb8_and_rgbf32_run_and_run_into() {
        let up = tiny_compact_x2();
        assert_eq!(up.scale(), 2);
        assert_eq!(up.kind(), ModelKind::Compact);

        let est = up.estimate(12, 10, Parallelism::Single).unwrap();
        assert!(est.peak_bytes > 0);
        assert_eq!(est.threads, 1);

        // RGB8 roundtrip + workspace reuse
        let fmt8 = crate::CODING_RGB8.clone();
        let mut src8 = PixelBuf::new_raw_zeroed(12, 10, fmt8.clone()).unwrap();
        {
            let mut v = src8.as_view_mut();
            for y in 0..10 {
                let row = v.row_mut(y);
                for (i, px) in row.iter_mut().enumerate() {
                    *px = ((y as usize * 17 + i * 7) % 256) as u8;
                }
            }
        }
        let view8 = src8.as_view();
        let out8 = up.upscale(&view8).stop(&Unstoppable).run().unwrap();
        assert_eq!((out8.width(), out8.height()), (24, 20));
        assert_eq!(out8.format().layout(), SampleLayout::RGB8);

        let mut dst8 = PixelBuf::new_raw_zeroed(24, 20, fmt8).unwrap();
        let mut ws = UpscaleWorkspace::new();
        up.upscale(&view8)
            .run_into(&mut dst8.as_view_mut(), &mut ws)
            .unwrap();
        for y in 0..20 {
            assert_eq!(dst8.as_view().row(y), out8.as_view().row(y));
        }

        // RGBF32 run + run_into parity
        let fmtf = crate::CODING_RGBF32.clone();
        let mut srcf = PixelBuf::new_raw_zeroed(12, 10, fmtf.clone()).unwrap();
        {
            let mut v = srcf.as_view_mut();
            for y in 0..10 {
                let row: &mut [f32] = bytemuck::cast_slice_mut(v.row_mut(y));
                for (i, px) in row.iter_mut().enumerate() {
                    *px = ((y as usize * 13 + i) % 100) as f32 / 100.0;
                }
            }
        }
        let viewf = srcf.as_view();
        let outf = up.upscale(&viewf).run().unwrap();
        assert_eq!((outf.width(), outf.height()), (24, 20));
        let mut dstf = PixelBuf::new_raw_zeroed(24, 20, fmtf).unwrap();
        up.upscale(&viewf)
            .run_into(&mut dstf.as_view_mut(), &mut ws)
            .unwrap();
        for y in 0..20 {
            assert_eq!(dstf.as_view().row(y), outf.as_view().row(y));
        }
    }

    #[test]
    fn upscale_rejects_bad_tile_limits_layout_and_cancel() {
        let up = tiny_compact_x2();
        let fmt8 = crate::CODING_RGB8.clone();
        let src8 = PixelBuf::new_raw_zeroed(12, 10, fmt8).unwrap();
        let view8 = src8.as_view();

        let err = up.upscale(&view8).tile(1).run().unwrap_err();
        assert!(matches!(err.error(), RestoreError::InvalidInput(_)));

        let err = up
            .upscale(&view8)
            .limits(Limits::default().with_max_pixels(100))
            .run()
            .unwrap_err();
        assert!(matches!(err.error(), RestoreError::LimitExceeded { .. }));

        let err = up
            .upscale(&view8)
            .limits(Limits::default().with_max_bytes(16))
            .run()
            .unwrap_err();
        assert!(matches!(err.error(), RestoreError::LimitExceeded { .. }));

        let rgba = PixelBuf::new_raw_zeroed(
            8,
            8,
            PixelFormat::from_layout_assuming_color(SampleLayout::RGBA8).unwrap(),
        )
        .unwrap();
        let err = up.upscale(&rgba.as_view()).run().unwrap_err();
        assert!(matches!(err.error(), RestoreError::UnsupportedPixels(_)));

        struct AlwaysCancelled;
        impl Stop for AlwaysCancelled {
            fn check(&self) -> Result<(), StopReason> {
                Err(StopReason::Cancelled)
            }
        }
        let err = up.upscale(&view8).stop(&AlwaysCancelled).run().unwrap_err();
        assert!(matches!(
            err.error(),
            RestoreError::Stopped(StopReason::Cancelled)
        ));
    }

    #[cfg(feature = "upscale-x4")]
    #[test]
    fn x4_upscales_rgb8_and_matches_run_into() {
        let up = Upscaler::x4();
        assert_eq!(up.scale(), 4);
        assert_eq!(up.kind(), ModelKind::Span);

        let est = up.estimate(17, 13, Parallelism::Single).unwrap();
        assert!(est.peak_bytes > 0);
        assert_eq!(est.threads, 1);

        let fmt8 = crate::CODING_RGB8.clone();
        let mut src8 = PixelBuf::new_raw_zeroed(17, 13, fmt8.clone()).unwrap();
        {
            let mut v = src8.as_view_mut();
            for y in 0..13u32 {
                let row = v.row_mut(y);
                let yu = y as usize;
                for x in 0..17 {
                    row[x * 3] = ((x * 15 + yu * 9) % 256) as u8;
                    row[x * 3 + 1] = ((x * 7 + yu * 19 + 40) % 256) as u8;
                    row[x * 3 + 2] = ((x * 11 + yu * 5 + 90) % 256) as u8;
                }
            }
        }
        let view8 = src8.as_view();
        let out8 = up.upscale(&view8).stop(&Unstoppable).run().unwrap();
        assert_eq!((out8.width(), out8.height()), (68, 52));
        assert_eq!(out8.format().layout(), SampleLayout::RGB8);

        let mut dst8 = PixelBuf::new_raw_zeroed(68, 52, fmt8).unwrap();
        let mut ws = UpscaleWorkspace::new();
        up.upscale(&view8)
            .run_into(&mut dst8.as_view_mut(), &mut ws)
            .unwrap();
        let mut non_zero = false;
        for y in 0..52 {
            let r_out = out8.as_view().row(y);
            let r_dst = dst8.as_view().row(y);
            assert_eq!(r_dst, r_out);
            non_zero |= r_out.iter().any(|&b| b != 0);
        }
        assert!(non_zero, "x4 output should be non-trivial");
    }

    #[cfg(all(feature = "upscale-x4", feature = "fast-jpeg-restoration"))]
    #[test]
    fn upscale_jpeg_combines_canon4_and_x4_for_artifacted_jpegs_and_skips_near_pristine() {
        use crate::api::{Options, Restorer, Routing, SkipReason, Status};
        use crate::source::{
            CoefficientsView, DecodeMode, Dimensions, EncodedRgb8, EncoderFamily, JpegInfo, Needs,
            Quality, QualityScale, Source, Subsampling,
        };

        struct MockJpeg {
            info: JpegInfo,
            rgb: Vec<u8>,
            prepared_calls: usize,
        }
        impl MockJpeg {
            fn new(w: u32, h: u32, enc: EncoderFamily, q: Quality, sub: Subsampling) -> Self {
                let mut rgb = vec![0u8; (w * h * 3) as usize];
                for y in 0..h as usize {
                    for x in 0..w as usize {
                        let i = (y * w as usize + x) * 3;
                        rgb[i] = ((x * 17 + y * 9) % 256) as u8;
                        rgb[i + 1] = ((x * 5 + y * 23 + 30) % 256) as u8;
                        rgb[i + 2] = ((x * 13 + y * 7 + 80) % 256) as u8;
                    }
                }
                let info = JpegInfo::new(Dimensions::new(w, h), 3)
                    .with_encoder(enc)
                    .with_quality(q)
                    .with_subsampling(sub);
                Self {
                    info,
                    rgb,
                    prepared_calls: 0,
                }
            }
        }
        impl Source for MockJpeg {
            fn info(&self) -> &JpegInfo {
                &self.info
            }
            fn prepare(&mut self, _needs: Needs, stop: &dyn Stop) -> Result<(), At<RestoreError>> {
                stop.check().map_err(|r| at!(RestoreError::Stopped(r)))?;
                self.prepared_calls += 1;
                Ok(())
            }
            fn pixels(&self, _mode: DecodeMode) -> Result<EncodedRgb8<'_>, At<RestoreError>> {
                let d = self.info.dimensions();
                EncodedRgb8::new(&self.rgb, d.width, d.height)
            }
            fn coefficients_view(&self) -> Result<Option<CoefficientsView<'_>>, At<RestoreError>> {
                Ok(None)
            }
        }

        let restorer = Restorer::fast_jpeg();
        let up = Upscaler::x4();

        // 1. Artifacted JPEG (turbo q50 4:2:0): canon4 MUST run before x4 SR.
        let mut q50 = MockJpeg::new(
            16,
            12,
            EncoderFamily::LibjpegTurbo,
            Quality::new(50.0, QualityScale::IjgQuality),
            Subsampling::S420,
        );
        let est = up
            .estimate_jpeg(&restorer, q50.info(), &Options::new())
            .unwrap();
        assert!(est.peak_bytes > 0);
        let out_q50 = up.upscale_jpeg(&restorer, &mut q50).run().unwrap();
        assert!(out_q50.repair_applied());
        assert!(matches!(out_q50.repair().status, Status::Restored(_)));
        assert_eq!(
            (out_q50.pixels().width(), out_q50.pixels().height()),
            (64, 48)
        );

        // run_into parity (RGB8)
        let mut dst8 = PixelBuf::new_raw_zeroed(64, 48, crate::CODING_RGB8.clone()).unwrap();
        let mut jws = JpegUpscaleWorkspace::new();
        let sum = up
            .upscale_jpeg(&restorer, &mut q50)
            .run_into(&mut dst8.as_view_mut(), &mut jws)
            .unwrap();
        assert!(sum.applied());
        for y in 0..48 {
            assert_eq!(dst8.as_view().row(y), out_q50.pixels().as_view().row(y));
        }

        // 2. Near-pristine JPEG (turbo q98 4:2:0): MUST skip repair and match direct x4 bit-for-bit!
        let mut q98 = MockJpeg::new(
            16,
            12,
            EncoderFamily::LibjpegTurbo,
            Quality::new(98.0, QualityScale::IjgQuality),
            Subsampling::S420,
        );
        let out_q98 = up.upscale_jpeg(&restorer, &mut q98).run().unwrap();
        assert!(!out_q98.repair_applied());
        assert_eq!(
            out_q98.repair().status,
            Status::Unchanged(SkipReason::NearPristine)
        );
        let direct_view = PixelView::new(&q98.rgb, 16, 12, 48, &crate::CODING_RGB8).unwrap();
        let direct_out = up.upscale(&direct_view).run().unwrap();
        for y in 0..48 {
            assert_eq!(
                out_q98.pixels().as_view().row(y),
                direct_out.as_view().row(y),
                "NearPristine bypass must match direct Upscaler::x4 bit-for-bit"
            );
        }
        // And repaired q50 output must actually differ from direct un-repaired output!
        let mut diff_bytes = 0usize;
        for y in 0..48 {
            for (a, b) in out_q50
                .pixels()
                .as_view()
                .row(y)
                .iter()
                .zip(direct_out.as_view().row(y))
            {
                if a != b {
                    diff_bytes += 1;
                }
            }
        }
        assert!(
            diff_bytes > 0,
            "canon4 repair before x4 should alter output on q50"
        );

        // 3. cjpegli distance gating: d=1.5 restores, d=0.25 skips NearPristine.
        let mut d15 = MockJpeg::new(
            16,
            12,
            EncoderFamily::CjpegliYcbcr,
            Quality::new(1.5, QualityScale::ButteraugliDistance),
            Subsampling::S420,
        );
        assert!(
            up.upscale_jpeg(&restorer, &mut d15)
                .run()
                .unwrap()
                .repair_applied()
        );
        let mut d025 = MockJpeg::new(
            16,
            12,
            EncoderFamily::CjpegliYcbcr,
            Quality::new(0.25, QualityScale::ButteraugliDistance),
            Subsampling::S420,
        );
        let out_d025 = up.upscale_jpeg(&restorer, &mut d025).run().unwrap();
        assert_eq!(
            out_d025.repair().status,
            Status::Unchanged(SkipReason::NearPristine)
        );

        // 4. Explicit Routing::Never skips repair even on q50.
        let out_never = up
            .upscale_jpeg(&restorer, &mut q50)
            .routing(Routing::Never)
            .run()
            .unwrap();
        assert_eq!(
            out_never.repair().status,
            Status::Unchanged(SkipReason::Disabled)
        );

        // 5. Limits::with_max_pixels checks upscaled 4x output BEFORE calling source.prepare!
        let mut limited = MockJpeg::new(
            16,
            12,
            EncoderFamily::LibjpegTurbo,
            Quality::new(50.0, QualityScale::IjgQuality),
            Subsampling::S420,
        );
        let err = up
            .upscale_jpeg(&restorer, &mut limited)
            .limits(Limits::default().with_max_pixels(1000)) // 64*48 = 3072 > 1000
            .run()
            .unwrap_err();
        assert!(matches!(err.error(), RestoreError::LimitExceeded { .. }));
        assert_eq!(
            limited.prepared_calls, 0,
            "limits must reject before decoding JPEG"
        );
    }
}
