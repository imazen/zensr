//! Unified ×2/×4 super-resolution API (`upscale-core`).
//!
//! Wraps `Compact` (×2/×4), `Span48` (×2/×4), and `SPANF` (×4) behind a
//! single checked, fallible `zenpixels` interface with cooperative `how-far`
//! cancellation and explicit memory/pixel/thread [`Limits`].

use crate::micro::adopted::{AdoptedModel, ModelKind, ModelWorkspace};
use crate::micro::spanf::SpanfModel;
use crate::micro::tiled::spanf_x4_tiled_with_pulse;
use crate::{Limits, Parallelism, ResourceEstimate, RestoreError};
use how_far::{NoPulse, Pulse, Stop, StopOnly};
use whereat::{At, ResultAtExt, at};
use zenpixels::{PixelBuf, PixelView, PixelViewMut, SampleLayout};

enum Engine {
    #[cfg_attr(not(feature = "model-loader"), allow(dead_code))]
    Adopted(AdoptedModel),
    #[allow(dead_code)]
    Spanf(Box<SpanfModel>),
}

/// A reusable ×2 or ×4 super-resolution model.
///
/// Construct via [`ModelBundle::into_upscaler`](crate::ModelBundle::into_upscaler)
/// or [`Upscaler::from_bundle`] (when `model-loader` is enabled), then call
/// [`Upscaler::upscale`] for each image.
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
    #[cfg_attr(not(feature = "model-loader"), allow(dead_code))]
    pub(crate) fn from_adopted(model: AdoptedModel) -> Self {
        Self {
            engine: Engine::Adopted(model),
        }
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
        let (owu, ohu) = (ow as usize, oh as usize);
        let in_plane = wu
            .checked_mul(hu)
            .ok_or_else(|| at!(RestoreError::InvalidInput("input dimensions overflow")))?;
        let in_total = 3usize
            .checked_mul(in_plane)
            .ok_or_else(|| at!(RestoreError::InvalidInput("input buffer overflow")))?;
        let out_plane = owu
            .checked_mul(ohu)
            .ok_or_else(|| at!(RestoreError::InvalidInput("output dimensions overflow")))?;
        let out_total = 3usize
            .checked_mul(out_plane)
            .ok_or_else(|| at!(RestoreError::InvalidInput("output buffer overflow")))?;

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

        match &self.upscaler.engine {
            Engine::Adopted(m) => {
                try_resize_f32(&mut ws.out_planar, out_total)?;
                m.upscale_tiled_checked(
                    &ws.in_planar[..in_total],
                    hu,
                    wu,
                    threads,
                    self.tile as usize,
                    &mut ws.out_planar[..out_total],
                    &mut ws.model_ws,
                    pulse,
                )
            }
            Engine::Spanf(m) => {
                let out = spanf_x4_tiled_with_pulse(
                    m,
                    &ws.in_planar[..in_total],
                    hu,
                    wu,
                    threads,
                    self.tile as usize,
                    pulse,
                )
                .map_err_at(RestoreError::Stopped)?;
                ws.out_planar = out;
                Ok(())
            }
        }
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
}
