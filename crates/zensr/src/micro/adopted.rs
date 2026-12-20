//! Adopted-model support: SRVGGNetCompact ("compact") and official SPAN-48
//! ("span48") graphs running on the shared kernel set, with a generic
//! exact-halo tiled runner.
//!
//! Weight files come from tools/dump_adopted.py (fixed order, f32 LE);
//! Conv3XC branches are pre-merged and verified at dump time.
#![allow(clippy::too_many_arguments)]

#[cfg(feature = "upscale-core")]
use super::pack_conv1x1;
use super::pack_conv3x3;
#[cfg(feature = "upscale-core")]
use super::simd::{conv1x1_gen_dispatch, gate_all_dispatch, silu_all_dispatch};
use super::simd::{conv3x3_packed_dispatch_with_scratch, prelu_dispatch};
#[cfg(feature = "upscale-core")]
use super::spanf::{nearest_add, pixel_shuffle_s_strided};
use crate::RestoreError;
use how_far::{NoPulse, ProgressExt, Pulse, StopReason};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};
use whereat::{At, at};

/// Colorspace the model was trained in. Graph-identical either way; the
/// caller must feed planes in the matching space (see zensr-zenjpeg).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[non_exhaustive]
pub enum ModelSpace {
    #[default]
    Rgb,
    /// JFIF full-range YCbCr, `[0, 1]` planes, Cb/Cr offset +0.5.
    Ycbcr,
}

/// Architecture family of a loaded neural model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ModelKind {
    /// SRVGGNetCompact (`conv3x3 + PReLU` stack with skip residual).
    Compact,
    /// SPAN gated-attention upscaler (`upscale-core`; e.g. SPAN-48 and DSCF-26).
    #[cfg(feature = "upscale-core")]
    Span,
    /// SPANF ×4 gated attention upscaler (`upscale-core`).
    #[cfg(feature = "upscale-core")]
    Spanf,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Arch {
    /// [conv3x3+PReLU] x (nc+1) -> conv3x3(3*s^2) -> shuffle -> +nearest(x)
    Compact { nf: usize, nc: usize },
    /// conv_1 + 6 gated SPAB blocks + conv_2 + 4-way cat + conv1x1 + upsampler
    #[cfg(feature = "upscale-core")]
    Span { fc: usize },
}

pub struct AdoptedModel {
    arch: Arch,
    scale: usize,
    space: ModelSpace,
    /// packed conv weights in graph order
    packed: Vec<Vec<f32>>,
    biases: Vec<Vec<f32>>,
    /// per-channel PReLU slopes (compact only), in order
    slopes: Vec<Vec<f32>>,
}

impl core::fmt::Debug for AdoptedModel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("AdoptedModel")
            .field("kind", &self.kind())
            .field("scale", &self.scale)
            .field("space", &self.space)
            .field("halo", &self.halo())
            .finish_non_exhaustive()
    }
}

#[cfg(feature = "upscale-core")]
const SPAN_FC: usize = 48;

fn take<'a>(buf: &mut &'a [f32], n: usize) -> &'a [f32] {
    let (h, t) = buf.split_at(n);
    *buf = t;
    h
}

impl AdoptedModel {
    /// Output spatial scale factor (`1` for restoration, `2` or `4` for upscaling).
    #[must_use]
    pub fn scale(&self) -> usize {
        self.scale
    }

    /// High-level architecture family.
    #[must_use]
    pub fn kind(&self) -> ModelKind {
        match self.arch {
            Arch::Compact { .. } => ModelKind::Compact,
            #[cfg(feature = "upscale-core")]
            Arch::Span { .. } => ModelKind::Span,
        }
    }

    /// Internal layer geometry (unstable; requires `__internals`).
    #[cfg(feature = "__internals")]
    #[doc(hidden)]
    #[must_use]
    pub fn arch(&self) -> Arch {
        self.arch
    }

    #[must_use]
    pub fn space(&self) -> ModelSpace {
        self.space
    }

    #[cfg(feature = "model-loader")]
    pub(crate) fn set_space_internal(&mut self, space: ModelSpace) {
        self.space = space;
    }

    #[cfg(feature = "__internals")]
    #[doc(hidden)]
    pub fn set_space(&mut self, space: ModelSpace) {
        self.space = space;
    }

    /// Receptive-field radius in input pixels (number of chained 3x3 convs)
    /// needed for bit-exact halo tiling.
    #[must_use]
    pub fn halo(&self) -> usize {
        match self.arch {
            Arch::Compact { nc, .. } => nc + 2,
            #[cfg(feature = "upscale-core")]
            Arch::Span { .. } => 21,
        }
    }

    /// Estimated per-worker scratch bytes for an extended tile `eh × ew`.
    pub(crate) fn scratch_bytes_for_tile(&self, eh: usize, ew: usize, tiled: bool) -> Option<u64> {
        let plane = eh.checked_mul(ew)?;
        let s2 = self.scale.checked_mul(self.scale)?;
        let pwd = ew.checked_add(18)?.max(32);
        let pcs = 3usize.checked_mul(pwd)?;
        let mut floats: usize = match self.arch {
            Arch::Compact { nf, .. } => {
                let cpad = (3 * s2).next_multiple_of(4);
                let pin = nf.max(3).checked_mul(pcs)?;
                let cur = nf.checked_mul(plane)?;
                let pre = cpad.checked_mul(plane)?;
                pin.checked_add(cur)?.checked_add(cur)?.checked_add(pre)?
            }
            #[cfg(feature = "upscale-core")]
            Arch::Span { fc } => {
                let fcp = fc.next_multiple_of(4);
                let pin = fcp.checked_mul(pcs)?;
                let inp3 = 3usize.checked_mul(plane)?;
                let fc_plane = fcp.checked_mul(plane)?;
                let pre = (3 * s2).checked_mul(plane)?;
                pin.checked_add(inp3)?
                    .checked_add(fc_plane.checked_mul(7)?)?
                    .checked_add(pre)?
            }
        };
        if tiled {
            let ext = 3usize.checked_mul(plane)?;
            let out = ext.checked_mul(s2)?;
            floats = floats.checked_add(ext)?.checked_add(out)?;
        }
        u64::try_from(floats.checked_mul(core::mem::size_of::<f32>())?).ok()
    }

    pub fn load_compact(raw: &[f32], nf: usize, nc: usize, scale: usize) -> Result<Self, String> {
        #[cfg(not(feature = "upscale-core"))]
        if scale != 1 {
            return Err(format!(
                "compact: scale {scale} requires the `upscale-core` feature"
            ));
        }
        if !(1..=4).contains(&scale) {
            return Err(format!(
                "compact: scale {scale} cannot run (expected 1..=4)"
            ));
        }
        if nf < 4 || !nf.is_multiple_of(4) || nf > 64 {
            return Err(format!(
                "compact: nf {nf} cannot run (needs a multiple of 4 in 4..=64)"
            ));
        }
        if nc > 128 {
            return Err(format!(
                "compact: nc {nc} exceeds maximum supported depth 128"
            ));
        }
        let s2 = scale * scale;
        let expect = (3 * nf * 9 + nf + nf)
            .checked_add(
                nc.checked_mul(nf * nf * 9 + nf + nf)
                    .ok_or("compact: size overflow")?,
            )
            .and_then(|n| n.checked_add(nf * 3 * s2 * 9 + 3 * s2))
            .ok_or("compact: size overflow")?;
        if raw.len() != expect {
            return Err(format!(
                "compact: expected {expect} floats, got {}",
                raw.len()
            ));
        }
        if raw.iter().any(|v| !v.is_finite()) {
            return Err("compact: non-finite weight value".into());
        }
        // final cout must be a multiple of 4 for the quad-blocked kernel; pad
        // with zero output channels (s=1: 3->4, s=3: 27->28). The pixel shuffle
        // reads only the first 3*s^2 channels, so pad rows are never consumed.
        let cout = 3 * s2;
        let cpad = cout.next_multiple_of(4);
        let mut buf = raw;
        let mut packed = Vec::new();
        let mut biases = Vec::new();
        let mut slopes = Vec::new();
        // first conv 3->nf + prelu
        packed.push(pack_conv3x3(take(&mut buf, 3 * nf * 9), 3, nf));
        biases.push(take(&mut buf, nf).to_vec());
        slopes.push(take(&mut buf, nf).to_vec());
        for _ in 0..nc {
            let wraw = take(&mut buf, nf * nf * 9);
            packed.push(pack_conv3x3(wraw, nf, nf));
            biases.push(take(&mut buf, nf).to_vec());
            slopes.push(take(&mut buf, nf).to_vec());
        }
        let wfin = take(&mut buf, nf * cout * 9);
        if cpad == cout {
            packed.push(pack_conv3x3(wfin, nf, cout));
        } else {
            let mut wp = vec![0.0f32; cpad * nf * 9];
            wp[..wfin.len()].copy_from_slice(wfin);
            packed.push(pack_conv3x3(&wp, nf, cpad));
        }
        let mut bfin = take(&mut buf, cout).to_vec();
        bfin.resize(cpad, 0.0);
        biases.push(bfin);
        debug_assert!(buf.is_empty());
        Ok(AdoptedModel {
            arch: Arch::Compact { nf, nc },
            scale,
            space: ModelSpace::Rgb,
            packed,
            biases,
            slopes,
        })
    }

    /// Load a 6-SPAB SPAN-family upscaler (`fc` in `4..=64`, `scale` `2` or `4`).
    ///
    /// Covers both official SPAN-48 (`fc = 48`) and DSCF-26 (`fc = 26`). When
    /// `fc` is not a multiple of 4 (such as `26`), channels are zero-padded to
    /// `fc.next_multiple_of(4)`; zero-padded channels stay identically `0.0`
    /// through every `conv3x3`, `SiLU`, `SPAB` gate, `conv1x1`, and upsampler
    /// without altering any real output channel.
    #[cfg(feature = "upscale-core")]
    pub fn load_span(raw: &[f32], fc: usize, scale: usize) -> Result<Self, String> {
        if !(4..=64).contains(&fc) {
            return Err(format!("span: fc {fc} cannot run (expected 4..=64)"));
        }
        if !matches!(scale, 2 | 4) {
            return Err(format!("span: scale {scale} cannot run (expected 2 or 4)"));
        }
        let s2 = scale * scale;
        let expect = (3 * fc * 9 + fc)
            + 18 * (fc * fc * 9 + fc)
            + (fc * fc * 9 + fc)
            + (4 * fc * fc + fc)
            + (fc * 3 * s2 * 9 + 3 * s2);
        if raw.len() != expect {
            return Err(format!("span: expected {expect} floats, got {}", raw.len()));
        }
        if raw.iter().any(|v| !v.is_finite()) {
            return Err("span: non-finite weight value".into());
        }
        let fcp = fc.next_multiple_of(4);
        let pad_bias = |b: &[f32]| -> Vec<f32> {
            let mut v = vec![0.0f32; fcp];
            v[..fc].copy_from_slice(b);
            v
        };
        let pack_c3 = |w: &[f32], cin: usize, cout: usize, cin_p: usize, cout_p: usize| {
            if cin == cin_p && cout == cout_p {
                pack_conv3x3(w, cin, cout)
            } else {
                let mut wp = vec![0.0f32; cout_p * cin_p * 9];
                for oc in 0..cout {
                    wp[oc * cin_p * 9..oc * cin_p * 9 + cin * 9]
                        .copy_from_slice(&w[oc * cin * 9..(oc + 1) * cin * 9]);
                }
                pack_conv3x3(&wp, cin_p, cout_p)
            }
        };
        let mut buf = raw;
        let mut packed = Vec::with_capacity(22);
        let mut biases = Vec::with_capacity(22);
        // conv_1: 3 -> fc
        packed.push(pack_c3(take(&mut buf, 3 * fc * 9), 3, fc, 3, fcp));
        biases.push(pad_bias(take(&mut buf, fc)));
        // 6 SPAB blocks × 3 conv3x3: fc -> fc
        for _ in 0..18 {
            packed.push(pack_c3(take(&mut buf, fc * fc * 9), fc, fc, fcp, fcp));
            biases.push(pad_bias(take(&mut buf, fc)));
        }
        // conv_2: fc -> fc
        packed.push(pack_c3(take(&mut buf, fc * fc * 9), fc, fc, fcp, fcp));
        biases.push(pad_bias(take(&mut buf, fc)));
        // conv_cat: 4*fc -> fc (each of 4 concatenated inputs padded fc -> fcp)
        let wcat = take(&mut buf, 4 * fc * fc);
        if fc == fcp {
            packed.push(pack_conv1x1(wcat, 4 * fc, fc));
        } else {
            let mut wp = vec![0.0f32; fcp * (4 * fcp)];
            for oc in 0..fc {
                for grp in 0..4 {
                    let src_off = oc * (4 * fc) + grp * fc;
                    let dst_off = oc * (4 * fcp) + grp * fcp;
                    wp[dst_off..dst_off + fc].copy_from_slice(&wcat[src_off..src_off + fc]);
                }
            }
            packed.push(pack_conv1x1(&wp, 4 * fcp, fcp));
        }
        biases.push(pad_bias(take(&mut buf, fc)));
        // upsampler: fc -> 3*s^2 (cout already multiple of 4 for scale 2 and 4)
        let cout_up = 3 * s2;
        packed.push(pack_c3(
            take(&mut buf, fc * cout_up * 9),
            fc,
            cout_up,
            fcp,
            cout_up,
        ));
        biases.push(take(&mut buf, cout_up).to_vec());
        debug_assert!(buf.is_empty());
        Ok(AdoptedModel {
            arch: Arch::Span { fc },
            scale,
            space: ModelSpace::Rgb,
            packed,
            biases,
            slopes: Vec::new(),
        })
    }

    #[cfg(feature = "upscale-core")]
    pub fn load_span48(raw: &[f32], scale: usize) -> Result<Self, String> {
        Self::load_span(raw, SPAN_FC, scale)
    }
}

#[derive(Default, Debug)]
struct TileScratch {
    pin_buf: Vec<f32>,
    #[cfg(feature = "upscale-core")]
    inp3: Vec<f32>,
    cur: Vec<f32>,
    nxt: Vec<f32>,
    pre: Vec<f32>,
    #[cfg(feature = "upscale-core")]
    feat: Vec<f32>,
    #[cfg(feature = "upscale-core")]
    b_prev: Vec<f32>,
    #[cfg(feature = "upscale-core")]
    b1_keep: Vec<f32>,
    #[cfg(feature = "upscale-core")]
    b6_o1: Vec<f32>,
    #[cfg(feature = "upscale-core")]
    catd: Vec<f32>,
    ext_in: Vec<f32>,
    tile_out: Vec<f32>,
}

impl TileScratch {
    fn try_reserve_for(
        &mut self,
        model: &AdoptedModel,
        eh: usize,
        ew: usize,
        tiled: bool,
    ) -> Result<(), At<RestoreError>> {
        let plane = eh
            .checked_mul(ew)
            .ok_or_else(|| at!(RestoreError::InvalidInput("tile dimensions overflow")))?;
        if plane == 0 {
            return Ok(());
        }
        let s2 = model.scale * model.scale;
        let pwd = ew
            .checked_add(18)
            .ok_or_else(|| at!(RestoreError::InvalidInput("tile width overflow")))?
            .max(32);
        let pcs = 3usize
            .checked_mul(pwd)
            .ok_or_else(|| at!(RestoreError::InvalidInput("tile scratch overflow")))?;
        match model.arch {
            Arch::Compact { nf, .. } => {
                let cpad = (3 * s2).next_multiple_of(4);
                let max_cin = nf.max(3);
                try_ensure_len(
                    &mut self.pin_buf,
                    max_cin
                        .checked_mul(pcs)
                        .ok_or_else(|| at!(RestoreError::InvalidInput("pin_buf overflow")))?,
                )?;
                let nf_plane = nf
                    .checked_mul(plane)
                    .ok_or_else(|| at!(RestoreError::InvalidInput("feature buffer overflow")))?;
                try_ensure_len(&mut self.cur, nf_plane)?;
                try_ensure_len(&mut self.nxt, nf_plane)?;
                try_ensure_len(
                    &mut self.pre,
                    cpad.checked_mul(plane)
                        .ok_or_else(|| at!(RestoreError::InvalidInput("output buffer overflow")))?,
                )?;
            }
            #[cfg(feature = "upscale-core")]
            Arch::Span { fc } => {
                let fc = fc.next_multiple_of(4);
                let fc_plane = fc
                    .checked_mul(plane)
                    .ok_or_else(|| at!(RestoreError::InvalidInput("feature buffer overflow")))?;
                try_ensure_len(
                    &mut self.pin_buf,
                    fc.checked_mul(pcs)
                        .ok_or_else(|| at!(RestoreError::InvalidInput("pin_buf overflow")))?,
                )?;
                try_ensure_len(
                    &mut self.inp3,
                    3usize
                        .checked_mul(plane)
                        .ok_or_else(|| at!(RestoreError::InvalidInput("input buffer overflow")))?,
                )?;
                try_ensure_len(&mut self.feat, fc_plane)?;
                try_ensure_len(&mut self.b_prev, fc_plane)?;
                try_ensure_len(&mut self.b1_keep, fc_plane)?;
                try_ensure_len(&mut self.b6_o1, fc_plane)?;
                try_ensure_len(&mut self.cur, fc_plane)?;
                try_ensure_len(&mut self.nxt, fc_plane)?;
                try_ensure_len(&mut self.catd, fc_plane)?;
                try_ensure_len(
                    &mut self.pre,
                    (3 * s2)
                        .checked_mul(plane)
                        .ok_or_else(|| at!(RestoreError::InvalidInput("output buffer overflow")))?,
                )?;
            }
        }
        if tiled {
            let ext_len = 3usize
                .checked_mul(plane)
                .ok_or_else(|| at!(RestoreError::InvalidInput("tile input overflow")))?;
            let out_len = ext_len
                .checked_mul(s2)
                .ok_or_else(|| at!(RestoreError::InvalidInput("tile output overflow")))?;
            try_ensure_len(&mut self.ext_in, ext_len)?;
            try_ensure_len(&mut self.tile_out, out_len)?;
        }
        Ok(())
    }
}

#[inline]
fn try_ensure_len(buf: &mut Vec<f32>, len: usize) -> Result<&mut [f32], At<RestoreError>> {
    if buf.len() < len {
        let extra = len - buf.len();
        buf.try_reserve(extra).map_err(|_| {
            at!(RestoreError::OutOfMemory {
                requested: len.saturating_mul(core::mem::size_of::<f32>()),
            })
        })?;
        buf.resize(len, 0.0);
    }
    Ok(&mut buf[..len])
}

// The caller still owns the destination if it catches an inference panic.
struct TiledOutput<'a> {
    pixels: &'a mut [f32],
    complete: bool,
}

impl Drop for TiledOutput<'_> {
    fn drop(&mut self) {
        if !self.complete {
            self.pixels.fill(0.0);
        }
    }
}

/// Reusable scratch buffers for zero-allocation [`AdoptedModel`] inference.
///
/// Once warmed on a given tile or image extent (or pre-sized with
/// [`ModelWorkspace::with_tile_capacity`]), single-threaded calls to
/// [`AdoptedModel::forward_with_workspace`] and
/// [`AdoptedModel::upscale_tiled_into`] at equal or smaller tile sizes perform
/// zero heap allocations.
#[derive(Default, Debug)]
pub struct ModelWorkspace {
    primary: TileScratch,
    workers: Vec<TileScratch>,
}

impl ModelWorkspace {
    /// Creates an empty workspace that allocates lazily on first use.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Pre-allocates single-thread scratch for tiles up to `max_tile_h × max_tile_w`
    /// (plus `2 * model.halo()` when `tiled` halo extraction may be used).
    pub fn try_with_tile_capacity(
        model: &AdoptedModel,
        max_tile_h: usize,
        max_tile_w: usize,
    ) -> Result<Self, At<RestoreError>> {
        let mut ws = Self::new();
        let halo2 = model.halo().saturating_mul(2);
        let eh = max_tile_h
            .checked_add(halo2)
            .ok_or_else(|| at!(RestoreError::InvalidInput("tile height overflow")))?;
        let ew = max_tile_w
            .checked_add(halo2)
            .ok_or_else(|| at!(RestoreError::InvalidInput("tile width overflow")))?;
        ws.primary.try_reserve_for(model, eh, ew, true)?;
        Ok(ws)
    }

    /// Pre-allocates single-thread scratch for tiles up to `max_tile_h × max_tile_w`
    /// (plus `2 * model.halo()` when `tiled` halo extraction may be used).
    #[must_use]
    pub fn with_tile_capacity(model: &AdoptedModel, max_tile_h: usize, max_tile_w: usize) -> Self {
        Self::try_with_tile_capacity(model, max_tile_h, max_tile_w)
            .expect("ModelWorkspace::with_tile_capacity allocation failed")
    }
}

impl AdoptedModel {
    /// Whole-tile forward: input `[3, h, w]` tight -> out `[3, s*h, s*w]` tight.
    pub fn forward(&self, input: &[f32], h: usize, w: usize, out: &mut [f32]) {
        let mut ws = ModelWorkspace::new();
        self.forward_with_workspace(input, h, w, out, &mut ws);
    }

    /// Whole-tile forward reusing `ws` scratch buffers.
    pub fn forward_with_workspace(
        &self,
        input: &[f32],
        h: usize,
        w: usize,
        out: &mut [f32],
        ws: &mut ModelWorkspace,
    ) {
        self.forward_with_pulse(input, h, w, out, ws, &NoPulse)
            .expect("NoPulse never cancels");
    }

    /// Whole-tile forward reusing `ws` scratch buffers with cooperative
    /// `how-far` cancellation checked between convolution layers.
    pub fn forward_with_pulse(
        &self,
        input: &[f32],
        h: usize,
        w: usize,
        out: &mut [f32],
        ws: &mut ModelWorkspace,
        pulse: &dyn Pulse,
    ) -> Result<(), At<StopReason>> {
        match self.forward_checked_with_scratch(input, h, w, out, &mut ws.primary, pulse) {
            Ok(()) => Ok(()),
            Err(e) => match e.decompose().0 {
                RestoreError::Stopped(r) => Err(at!(r)),
                other => panic!("forward_with_pulse failed: {other}"),
            },
        }
    }

    fn forward_checked_with_scratch(
        &self,
        input: &[f32],
        h: usize,
        w: usize,
        out: &mut [f32],
        sc: &mut TileScratch,
        pulse: &dyn Pulse,
    ) -> Result<(), At<RestoreError>> {
        let plane = h
            .checked_mul(w)
            .ok_or_else(|| at!(RestoreError::InvalidInput("image dimensions overflow")))?;
        let cs = plane; // identity stride (padding measured 2x slower — see PLAN appendix)
        let s = self.scale;
        let expected_in = 3usize
            .checked_mul(plane)
            .ok_or_else(|| at!(RestoreError::InvalidInput("input buffer size overflow")))?;
        let expected_out = expected_in
            .checked_mul(s * s)
            .ok_or_else(|| at!(RestoreError::InvalidInput("output buffer size overflow")))?;
        if input.len() != expected_in {
            return Err(at!(RestoreError::InvalidInput(
                "input planar slice length does not match 3 * height * width",
            )));
        }
        if out.len() != expected_out {
            return Err(at!(RestoreError::InvalidInput(
                "output planar slice length does not match 3 * (s*height) * (s*width)",
            )));
        }
        pulse.check().map_err(|r| at!(RestoreError::Stopped(r)))?;
        if plane == 0 {
            return Ok(());
        }
        match self.arch {
            Arch::Compact { nf, nc } => {
                let s2 = s * s;
                let span3 = 2 * cs + plane;
                let span_nf = (nf - 1) * cs + plane;
                let TileScratch {
                    pin_buf,
                    cur: cur_vec,
                    nxt: nxt_vec,
                    pre: pre_vec,
                    ..
                } = sc;
                let nf_cs = nf
                    .checked_mul(cs)
                    .ok_or_else(|| at!(RestoreError::InvalidInput("feature buffer overflow")))?;
                let mut cur = try_ensure_len(cur_vec, nf_cs)?;
                let mut nxt = try_ensure_len(nxt_vec, nf_cs)?;
                conv3x3_packed_dispatch_with_scratch(
                    &input[..span3],
                    3,
                    &self.packed[0],
                    &self.biases[0],
                    cur,
                    nf,
                    h,
                    w,
                    cs,
                    pin_buf,
                );
                prelu_dispatch(&mut cur[..span_nf], &self.slopes[0], nf, plane, cs);
                for i in 0..nc {
                    pulse.check().map_err(|r| at!(RestoreError::Stopped(r)))?;
                    conv3x3_packed_dispatch_with_scratch(
                        &cur[..span_nf],
                        nf,
                        &self.packed[1 + i],
                        &self.biases[1 + i],
                        nxt,
                        nf,
                        h,
                        w,
                        cs,
                        pin_buf,
                    );
                    prelu_dispatch(&mut nxt[..span_nf], &self.slopes[1 + i], nf, plane, cs);
                    core::mem::swap(&mut cur, &mut nxt);
                }
                pulse.check().map_err(|r| at!(RestoreError::Stopped(r)))?;
                let cpad = (3 * s2).next_multiple_of(4);
                let pre = try_ensure_len(
                    pre_vec,
                    cpad.checked_mul(cs)
                        .ok_or_else(|| at!(RestoreError::InvalidInput("output buffer overflow")))?,
                )?;
                conv3x3_packed_dispatch_with_scratch(
                    &cur[..span_nf],
                    nf,
                    &self.packed[1 + nc],
                    &self.biases[1 + nc],
                    pre,
                    cpad,
                    h,
                    w,
                    cs,
                    pin_buf,
                );
                if s == 1 {
                    for c in 0..3 {
                        let src_c = &pre[c * cs..c * cs + plane];
                        let inp_c = &input[c * plane..(c + 1) * plane];
                        let dst_c = &mut out[c * plane..(c + 1) * plane];
                        for i in 0..plane {
                            dst_c[i] = src_c[i] + inp_c[i];
                        }
                    }
                } else {
                    #[cfg(feature = "upscale-core")]
                    {
                        pixel_shuffle_s_strided(pre, cs, out, h, w, s);
                        nearest_add(input, out, h, w, s);
                    }
                    #[cfg(not(feature = "upscale-core"))]
                    unreachable!("load_compact rejects scale != 1 without upscale-core");
                }
            }
            #[cfg(feature = "upscale-core")]
            Arch::Span { fc } => {
                let fc = fc.next_multiple_of(4);
                let s2 = s * s;
                const SPAN_MEAN: [f32; 3] = [0.4488, 0.4371, 0.4040];
                const SPAN_IMG_RANGE: f32 = 255.0;
                let TileScratch {
                    pin_buf,
                    inp3: inp3_vec,
                    feat: feat_vec,
                    b_prev: b_prev_vec,
                    b1_keep: b1_keep_vec,
                    b6_o1: b6_o1_vec,
                    cur: t1_vec,
                    nxt: t2_vec,
                    catd: catd_vec,
                    pre: pre_vec,
                    ..
                } = sc;
                let fc_cs = fc
                    .checked_mul(cs)
                    .ok_or_else(|| at!(RestoreError::InvalidInput("feature buffer overflow")))?;
                let inp3 = try_ensure_len(inp3_vec, expected_in)?;
                for c in 0..3 {
                    for (d, sv) in inp3[c * cs..c * cs + plane]
                        .iter_mut()
                        .zip(&input[c * plane..(c + 1) * plane])
                    {
                        *d = (sv - SPAN_MEAN[c]) * SPAN_IMG_RANGE;
                    }
                }
                let span3 = 2 * cs + plane;
                let span_fc = (fc - 1) * cs + plane;
                let feat = try_ensure_len(feat_vec, fc_cs)?;
                conv3x3_packed_dispatch_with_scratch(
                    &inp3[..span3],
                    3,
                    &self.packed[0],
                    &self.biases[0],
                    feat,
                    fc,
                    h,
                    w,
                    cs,
                    pin_buf,
                );

                let mut b_prev = try_ensure_len(b_prev_vec, fc_cs)?;
                b_prev[..span_fc].copy_from_slice(&feat[..span_fc]);
                let b1_keep = try_ensure_len(b1_keep_vec, fc_cs)?;
                let b6_o1 = try_ensure_len(b6_o1_vec, fc_cs)?;
                let t1 = try_ensure_len(t1_vec, fc_cs)?;
                let mut t2 = try_ensure_len(t2_vec, fc_cs)?;
                for blk in 0..6 {
                    pulse.check().map_err(|r| at!(RestoreError::Stopped(r)))?;
                    let base = 1 + blk * 3;
                    conv3x3_packed_dispatch_with_scratch(
                        &b_prev[..span_fc],
                        fc,
                        &self.packed[base],
                        &self.biases[base],
                        t1,
                        fc,
                        h,
                        w,
                        cs,
                        pin_buf,
                    );
                    silu_all_dispatch(&mut t1[..span_fc]);
                    if blk == 5 {
                        b6_o1[..span_fc].copy_from_slice(&t1[..span_fc]);
                    }
                    pulse.check().map_err(|r| at!(RestoreError::Stopped(r)))?;
                    conv3x3_packed_dispatch_with_scratch(
                        &t1[..span_fc],
                        fc,
                        &self.packed[base + 1],
                        &self.biases[base + 1],
                        t2,
                        fc,
                        h,
                        w,
                        cs,
                        pin_buf,
                    );
                    silu_all_dispatch(&mut t2[..span_fc]);
                    pulse.check().map_err(|r| at!(RestoreError::Stopped(r)))?;
                    conv3x3_packed_dispatch_with_scratch(
                        &t2[..span_fc],
                        fc,
                        &self.packed[base + 2],
                        &self.biases[base + 2],
                        t1,
                        fc,
                        h,
                        w,
                        cs,
                        pin_buf,
                    );
                    gate_all_dispatch(&t1[..span_fc], &b_prev[..span_fc], &mut t2[..span_fc]);
                    core::mem::swap(&mut b_prev, &mut t2);
                    if blk == 0 {
                        b1_keep[..span_fc].copy_from_slice(&b_prev[..span_fc]);
                    }
                }
                pulse.check().map_err(|r| at!(RestoreError::Stopped(r)))?;
                conv3x3_packed_dispatch_with_scratch(
                    &b_prev[..span_fc],
                    fc,
                    &self.packed[19],
                    &self.biases[19],
                    t1,
                    fc,
                    h,
                    w,
                    cs,
                    pin_buf,
                );
                let catd = try_ensure_len(catd_vec, fc_cs)?;
                conv1x1_gen_dispatch(
                    &[
                        (&feat[..span_fc], fc),
                        (&t1[..span_fc], fc),
                        (&b1_keep[..span_fc], fc),
                        (&b6_o1[..span_fc], fc),
                    ],
                    &self.packed[20],
                    &self.biases[20],
                    catd,
                    fc,
                    4 * fc,
                    plane,
                    cs,
                );
                pulse.check().map_err(|r| at!(RestoreError::Stopped(r)))?;
                let pre = try_ensure_len(pre_vec, expected_out)?;
                conv3x3_packed_dispatch_with_scratch(
                    &catd[..span_fc],
                    fc,
                    &self.packed[21],
                    &self.biases[21],
                    pre,
                    3 * s2,
                    h,
                    w,
                    cs,
                    pin_buf,
                );
                pixel_shuffle_s_strided(pre, cs, out, h, w, s);
            }
        }
        Ok(())
    }

    pub(crate) fn plan_tile_size(
        &self,
        h: usize,
        w: usize,
        threads: usize,
        tile: usize,
    ) -> Result<usize, At<RestoreError>> {
        if tile != 0 && tile < 32 {
            return Err(at!(RestoreError::InvalidInput(
                "explicit tile size must be 0 (auto) or >= 32",
            )));
        }
        Ok(self.choose_tile_size(h, w, threads, tile))
    }

    fn choose_tile_size(&self, h: usize, w: usize, threads: usize, tile: usize) -> usize {
        let halo = self.halo();
        // tile == 0 asks for the default, which is chosen from the thread count.
        //
        // A fixed 128 was leaving 21-45% on the table. Every tile recomputes a
        // `halo` border it then discards, so small tiles waste work:
        // (tile + 2*halo)^2 / tile^2 is 1.34x for the realtime tier at 128 and
        // 1.64x for the quality tier (halo 10 and 18). Bigger tiles amortise
        // that — but they also produce fewer tiles, and once n_tiles drops near
        // the thread count the run loses parallelism, so the optimum falls as
        // threads rise. Measured 2026-09-08 at 1024px (median ms, vs tile=128):
        //
        //   realtime nf=24 halo=10   T=1 512:896/1212  T=2 512:476/610
        //                            T=4 512:247/312   T=8 256:145/185
        //                            T=12 128:118 (128 already optimal)
        //   quality  nf=64 halo=18   T=1 512:11249/20309   T=8 384:2094/3038
        //
        // The ladder below never regresses against the old fixed 128 on either
        // model at any measured thread count, and captures most of the gain.
        // Tiling is BIT-EXACT in the tile size, so this changes speed only.
        // (The 2026-09-08 checksum sweep that first said so did not reach the
        // overlapped-tail and narrow-row paths, which until 2026-10-18 made tiled
        // runs differ from whole ones in the last bit; enforced now by
        // `simd::exactness::adopted_models_tiled_equals_whole_bitwise`.)
        // benchmarks/realtime_kernels_x86_2026-09-08.md
        //
        // 2026-09-08: the ladder above picks a tile SIZE, which is the wrong
        // quantity. A size that does not divide the image leaves a RUNT tile,
        // and a tiled run is paced by its LARGEST tile, so the cost is the
        // ratio of their convolved areas. At 512px the T=3..4 rung picks 396,
        // giving tiles of 396 and 116 — (416/288)^2 = 2.09x — and the measured
        // penalty is 2.25x. Same defect at the T=5..8 rung.
        //
        // So: choose the tile COUNT first and let the size follow, which makes
        // every tile the same size by construction. Then raise the count until
        // there is at least one tile per thread — four tiles across eight
        // threads leaves half of them idle for the whole run, worth another
        // 1.85x at 512px.
        //
        // MEASURED 2026-09-08, 2 models x 3 sizes x 4 thread counts x 7 tiles
        // (benchmarks/tile_ladder_2026-09-08.tsv). Against the size-only
        // ladder this is NEVER worse in any measured cell, and at 512px:
        //   realtime T=4  396 -> 268   142.8 -> 67.4 ms   -53%
        //   realtime T=8  268 -> 172    68.8 -> 54.8 ms   -20%
        //   quality  T=4  396 -> 268  1584.3 -> 791.5 ms  -50%
        //   quality  T=8  268 -> 172   765.9 -> 677.0 ms  -12%
        // Mean penalty against the per-cell optimum falls 20.4% -> 6.8%, worst
        // case 125% -> 47%. The residual is the tile COUNT, which the measured
        // optimum picks differently for the two models at the same thread count
        // (halo 10 wants more, smaller tiles than halo 18) — a thread-count
        // ladder cannot express that, and every analytic rule I fitted for it
        // regressed at least one cell, so the count rule is left alone. See the
        // benchmark note for the rules tried and rejected.
        let tile = if tile == 0 {
            // Plan for the REQUESTED threads. Planning for a measured
            // machine-wide saturation instead was tried and FALSIFIED — see
            // crate::scaling, which keeps the probe as a diagnostic and the
            // numbers that rejected it.
            let t = threads.max(1);
            let base = match t {
                1..=2 => 512,
                3..=4 => 384,
                5..=8 => 256,
                _ => 128,
            };
            // Only RE-TILE when the ladder's tile is actually pathological.
            // Re-tiling for its own sake loses: at 1024px with 4 threads both
            // the ladder's 396 and the even 348 give three tiles per axis and
            // the same total convolved area, and 348 measured 6.7% (realtime)
            // and 11.9% (quality) SLOWER, 0/3 — the tile-size landscape is
            // bumpy in ways an area model does not see. Pathological means one
            // of two things, both of which cost far more than that:
            //   starved   — fewer tiles than threads, so threads sit idle
            //   lopsided  — the last tile is under half the others, and the run
            //               is paced by the largest, so the cost is the ratio
            //               of their convolved areas
            // A floor on the tile, so a small image at many threads cannot be
            // subdivided into nothing. It has to exist — the loop below stops
            // only when there are enough tiles, and on a 64px image at 12
            // threads that would run the tile to zero.
            //
            // MEASURED 2026-09-08, and it wants to be much lower than the halo
            // cost alone suggests. Halo cost is (1 + 2*halo/tile)^2, so 2*halo
            // pays 4x in wasted border — and paying it is still right, because
            // it buys threads:
            //   halo 10, 128px, 12T   tile 44 (4.4x halo) 3.8 ms   vs 76: 6.6
            //   halo 10, 128px, 28T   tile 44             3.8 ms   vs 140: 12.3
            //   halo 18, 128px, 12T   tile 44 (2.4x halo) 70.2 ms  vs 140: 156.0
            //   halo 21, 256px, 12T   tile 86 (4.1x halo) 154.0 ms vs 134: 204.4
            // A 6*halo floor (the first version of this) picks the right-hand
            // column: it is 74% slow at 128px on the realtime model and 2.2x
            // slow on the quality one. 2*halo lands within 8% of the measured
            // optimum in every cell swept, across halos 10/18/21 and 8/12/28
            // threads.
            let min_tile = (2 * halo).max(32);
            // Tile count on the LONGER axis; the size follows from it.
            let side = h.max(w);
            let mut n = side.div_ceil(base).max(1);
            while side.div_ceil(n + 1) >= min_tile {
                let cand = side.div_ceil(n);
                // The real tile count, not n^2 — a wide image tiles once on its
                // short axis and n^2 would over-count it into starvation.
                if w.div_ceil(cand) * h.div_ceil(cand) >= t {
                    break;
                }
                n += 1;
            }
            let even = side.div_ceil(n).max(min_tile.min(side));
            // Round UP so that the CONVOLVED width, tile + 2*halo, is a multiple
            // of the widest vector (16 f32). Otherwise the row kernel needs an
            // overlapping tail tile that recomputes (16 - width%16) columns on
            // every row. At the production shape that is tile 128 + 2*10 = 148,
            // a 4-column tail, and rounding to 140 (width 160) measured -3.5%.
            // Rounding up rather than down also shrinks the discarded halo
            // fraction, so it wins on both counts. It reintroduces a runt of at
            // most 15*(n-1) px, which is a fraction of a tile rather than the
            // 3.4x imbalance a size-first ladder produces.
            let align = |tile: usize| tile + (16 - (tile + 2 * halo) % 16) % 16;
            let ladder = align(base);
            // Is the ladder's own tile pathological on this image?
            let runt = |extent: usize| -> bool {
                extent > ladder && 2 * (extent - (extent.div_ceil(ladder) - 1) * ladder) < ladder
            };
            let n_tiles = w.div_ceil(ladder) * h.div_ceil(ladder);
            let starved = n_tiles < t;
            // Lopsidedness only costs when the run is PACED by one tile. On a
            // single thread the tiles are sequential, so only the total matters
            // and re-tiling is pure added halo: at 768x512 with one thread it
            // measured -15.2% (quality, 0/3). Once there are several tiles per
            // thread the runt is a small share of the work and averages out.
            let lopsided = t > 1 && n_tiles <= 2 * t && (runt(w) || runt(h));
            let chosen = if starved || lopsided {
                align(even)
            } else {
                ladder
            };
            // An image under 32 px on a side made `even` (and so `chosen`) smaller
            // than the 32 asserted below, panicking whenever threads >= 2. At
            // least 32 covers such an image with one tile.
            chosen.max(32)
        } else {
            tile
        };
        assert!(tile >= 32);
        tile
    }

    /// Multithreaded exact-halo tiled upscale (same guarantees as spanf_x4_tiled).
    pub fn upscale_tiled(
        &self,
        input: &[f32],
        h: usize,
        w: usize,
        threads: usize,
        tile: usize,
    ) -> Vec<f32> {
        let s = self.scale;
        let mut out = vec![0.0f32; 3 * (s * h) * (s * w)];
        let mut ws = ModelWorkspace::new();
        self.upscale_tiled_into(input, h, w, threads, tile, &mut out, &mut ws);
        out
    }

    /// Exact-halo tiled upscale writing into caller-supplied `out` (`[3, s*h, s*w]`)
    /// and reusing `ws` scratch buffers.
    ///
    /// When `threads <= 1` and `ws` is already warmed for the chosen tile size,
    /// this method performs zero heap allocations.
    ///
    /// If inference unwinds after validation, the destination is cleared to
    /// zero before control returns to a panic catcher.
    pub fn upscale_tiled_into(
        &self,
        input: &[f32],
        h: usize,
        w: usize,
        threads: usize,
        tile: usize,
        out: &mut [f32],
        ws: &mut ModelWorkspace,
    ) {
        self.upscale_tiled_with_pulse(input, h, w, threads, tile, out, ws, &NoPulse)
            .expect("NoPulse never cancels");
    }

    /// Exact-halo tiled upscale writing into caller-supplied `out` (`[3, s*h, s*w]`)
    /// and reusing `ws` scratch buffers, with cooperative `how-far` cancellation
    /// (checked per tile and between convolution layers) and per-tile progress.
    ///
    /// When `threads <= 1` and `ws` is already warmed for the chosen tile size,
    /// this method performs zero heap allocations.
    ///
    /// If inference unwinds or is cancelled before completion, the destination is
    /// cleared to zero so partial tile outputs never escape.
    pub fn upscale_tiled_with_pulse(
        &self,
        input: &[f32],
        h: usize,
        w: usize,
        threads: usize,
        tile: usize,
        out: &mut [f32],
        ws: &mut ModelWorkspace,
        pulse: &dyn Pulse,
    ) -> Result<(), At<StopReason>> {
        match self.upscale_tiled_checked(input, h, w, threads, tile, out, ws, pulse) {
            Ok(()) => Ok(()),
            Err(e) => match e.decompose().0 {
                RestoreError::Stopped(r) => Err(at!(r)),
                other => panic!("upscale_tiled_with_pulse failed: {other}"),
            },
        }
    }

    /// Checked, fallible exact-halo tiled execution with `try_reserve` scratch
    /// growth, checked dimensions, and cooperative `how-far` cancellation.
    pub(crate) fn upscale_tiled_checked(
        &self,
        input: &[f32],
        h: usize,
        w: usize,
        threads: usize,
        tile: usize,
        out: &mut [f32],
        ws: &mut ModelWorkspace,
        pulse: &dyn Pulse,
    ) -> Result<(), At<RestoreError>> {
        let s = self.scale;
        let halo = self.halo();
        let tile = self.plan_tile_size(h, w, threads, tile)?;
        let plane = h
            .checked_mul(w)
            .ok_or_else(|| at!(RestoreError::InvalidInput("image dimensions overflow")))?;
        let expected_in = 3usize
            .checked_mul(plane)
            .ok_or_else(|| at!(RestoreError::InvalidInput("input buffer size overflow")))?;
        let oh = s
            .checked_mul(h)
            .ok_or_else(|| at!(RestoreError::InvalidInput("scaled height overflow")))?;
        let ow = s
            .checked_mul(w)
            .ok_or_else(|| at!(RestoreError::InvalidInput("scaled width overflow")))?;
        let expected_out = 3usize
            .checked_mul(oh)
            .and_then(|n| n.checked_mul(ow))
            .ok_or_else(|| at!(RestoreError::InvalidInput("output buffer size overflow")))?;
        if input.len() != expected_in {
            return Err(at!(RestoreError::InvalidInput(
                "input planar slice length does not match 3 * height * width",
            )));
        }
        if out.len() != expected_out {
            return Err(at!(RestoreError::InvalidInput(
                "output planar slice length does not match 3 * (s*height) * (s*width)",
            )));
        }
        pulse.check().map_err(|r| at!(RestoreError::Stopped(r)))?;
        if h == 0 || w == 0 {
            return Ok(());
        }
        let mut output = TiledOutput {
            pixels: out,
            complete: false,
        };
        let out = &mut *output.pixels;
        let tiles_x = w.div_ceil(tile);
        let tiles_y = h.div_ceil(tile);
        let n_tiles = tiles_x * tiles_y;
        if n_tiles == 1 {
            self.forward_checked_with_scratch(input, h, w, out, &mut ws.primary, pulse)?;
            pulse.step(1).map_err(|r| at!(RestoreError::Stopped(r)))?;
            output.complete = true;
            return Ok(());
        }
        struct TileRect {
            x0: usize,
            y0: usize,
            ew: usize,
            eh: usize,
            cx: usize,
            cy: usize,
            cw: usize,
            ch: usize,
        }
        let threads = threads.max(1).min(n_tiles);
        let run_tile = |idx: usize, sc: &mut TileScratch| -> Result<TileRect, At<RestoreError>> {
            let (tx, ty) = (idx % tiles_x, idx / tiles_x);
            let x0 = tx * tile;
            let y0 = ty * tile;
            let x1 = (x0 + tile).min(w);
            let y1 = (y0 + tile).min(h);
            let ex0 = x0.saturating_sub(halo);
            let ey0 = y0.saturating_sub(halo);
            let ex1 = (x1 + halo).min(w);
            let ey1 = (y1 + halo).min(h);
            let (ew, eh) = (ex1 - ex0, ey1 - ey0);
            let ext_len = 3usize
                .checked_mul(eh)
                .and_then(|n| n.checked_mul(ew))
                .ok_or_else(|| at!(RestoreError::InvalidInput("tile input overflow")))?;
            try_ensure_len(&mut sc.ext_in, ext_len)?;
            for c in 0..3 {
                for y in 0..eh {
                    let src = &input[c * h * w + (ey0 + y) * w + ex0..][..ew];
                    sc.ext_in[c * eh * ew + y * ew..][..ew].copy_from_slice(src);
                }
            }
            let tile_out_len = ext_len
                .checked_mul(s * s)
                .ok_or_else(|| at!(RestoreError::InvalidInput("tile output overflow")))?;
            try_ensure_len(&mut sc.tile_out, tile_out_len)?;
            let ext_in = core::mem::take(&mut sc.ext_in);
            let mut tile_out = core::mem::take(&mut sc.tile_out);
            let res = self.forward_checked_with_scratch(
                &ext_in[..ext_len],
                eh,
                ew,
                &mut tile_out[..tile_out_len],
                sc,
                pulse,
            );
            sc.ext_in = ext_in;
            sc.tile_out = tile_out;
            res?;
            let (cx, cy) = ((x0 - ex0) * s, (y0 - ey0) * s);
            let (cw, ch) = ((x1 - x0) * s, (y1 - y0) * s);
            Ok(TileRect {
                x0,
                y0,
                ew,
                eh,
                cx,
                cy,
                cw,
                ch,
            })
        };

        if threads == 1 {
            for idx in 0..n_tiles {
                let TileRect {
                    x0,
                    y0,
                    ew,
                    eh,
                    cx,
                    cy,
                    cw,
                    ch,
                } = run_tile(idx, &mut ws.primary)?;
                for c in 0..3 {
                    for y in 0..ch {
                        let src = &ws.primary.tile_out
                            [c * (s * eh) * (s * ew) + (cy + y) * (s * ew) + cx..][..cw];
                        out[c * oh * ow + (y0 * s + y) * ow + x0 * s..][..cw].copy_from_slice(src);
                    }
                }
                pulse.step(1).map_err(|r| at!(RestoreError::Stopped(r)))?;
            }
        } else {
            let extra = threads - 1;
            if ws.workers.len() < extra {
                ws.workers
                    .try_reserve(extra - ws.workers.len())
                    .map_err(|_| {
                        at!(RestoreError::OutOfMemory {
                            requested: extra * core::mem::size_of::<TileScratch>(),
                        })
                    })?;
                ws.workers.resize_with(extra, TileScratch::default);
            }
            let out_mu = Mutex::new(out);
            let next = AtomicUsize::new(0);
            let cancelled = AtomicBool::new(false);
            let stop_err: Mutex<Option<At<RestoreError>>> = Mutex::new(None);
            let record_stop = |err: At<RestoreError>| {
                cancelled.store(true, Ordering::Relaxed);
                let mut slot = stop_err.lock().unwrap_or_else(PoisonError::into_inner);
                if slot.is_none() {
                    *slot = Some(err);
                }
            };
            let worker_loop = |sc: &mut TileScratch| loop {
                if cancelled.load(Ordering::Relaxed) {
                    break;
                }
                let idx = next.fetch_add(1, Ordering::Relaxed);
                if idx >= n_tiles {
                    break;
                }
                let TileRect {
                    x0,
                    y0,
                    ew,
                    eh,
                    cx,
                    cy,
                    cw,
                    ch,
                } = match run_tile(idx, sc) {
                    Ok(rect) => rect,
                    Err(err) => {
                        record_stop(err);
                        break;
                    }
                };
                // Each tile owns a disjoint core. If a sibling panics, the
                // scope joins every worker before the output guard clears it.
                let mut guard = out_mu.lock().unwrap_or_else(PoisonError::into_inner);
                for c in 0..3 {
                    for y in 0..ch {
                        let src = &sc.tile_out
                            [c * (s * eh) * (s * ew) + (cy + y) * (s * ew) + cx..][..cw];
                        guard[c * oh * ow + (y0 * s + y) * ow + x0 * s..][..cw]
                            .copy_from_slice(src);
                    }
                }
                drop(guard);
                if let Err(reason) = pulse.step(1) {
                    record_stop(at!(RestoreError::Stopped(reason)));
                    break;
                }
            };
            let primary = &mut ws.primary;
            let extras = &mut ws.workers[..extra];
            std::thread::scope(|sc_scope| {
                for worker_sc in extras.iter_mut() {
                    sc_scope.spawn(move || worker_loop(worker_sc));
                }
                worker_loop(primary);
            });
            if let Some(err) = stop_err
                .into_inner()
                .unwrap_or_else(PoisonError::into_inner)
            {
                return Err(err);
            }
        }
        output.complete = true;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn bundled_canon4_weights_load_and_tile_identically() {
        let raw_bytes = include_bytes!("../../weights/dejpeg_rt24i_canon4_f16.raw");
        let weights = super::super::decode_all_f16(raw_bytes);
        let model = super::AdoptedModel::load_compact(&weights, 24, 8, 1).unwrap();
        let (h, w) = (40usize, 36usize);
        let input: Vec<f32> = (0..3 * h * w)
            .map(|i| ((i * 29 + 7) % 256) as f32 / 255.0)
            .collect();
        let mut whole = vec![0.0; input.len()];
        model.forward(&input, h, w, &mut whole);
        let tiled = model.upscale_tiled(&input, h, w, 2, 32);
        assert_eq!(whole, tiled, "whole/tiled mismatch");
        assert!(whole.iter().all(|v| v.is_finite()));
    }

    use super::*;

    #[test]
    fn scoped_tile_panic_clears_caller_buffer() {
        let mut pixels = [17.0; 6];
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut output = TiledOutput {
                pixels: &mut pixels,
                complete: false,
            };
            let shared = Mutex::new(&mut *output.pixels);
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    let mut dest = shared.lock().unwrap();
                    dest[0] = 42.0;
                    panic!("unwind during tile copy");
                });
            });
            output.complete = true;
        }));
        assert!(outcome.is_err());
        assert_eq!(pixels.map(f32::to_bits), [0; 6]);
    }

    fn lcg_vec(n: usize, seed: u32, scale: f32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                ((s >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * scale
            })
            .collect()
    }

    fn compact_len(nf: usize, nc: usize, s: usize) -> usize {
        (3 * nf * 9 + nf + nf) + nc * (nf * nf * 9 + nf + nf) + (nf * 3 * s * s * 9 + 3 * s * s)
    }

    #[cfg(feature = "upscale-core")]
    fn span48_len(s: usize) -> usize {
        let fc = SPAN_FC;
        (3 * fc * 9 + fc)
            + 18 * (fc * fc * 9 + fc)
            + (fc * fc * 9 + fc)
            + (4 * fc * fc + fc)
            + (fc * 3 * s * s * 9 + 3 * s * s)
    }

    /// These nf loaded and then panicked in the first forward (quad-blocked
    /// output channels; at most 64 input channels); they are now an error. Every
    /// multiple of 4 in 4..=64 still loads and runs.
    #[test]
    fn compact_rejects_nf_the_kernel_cannot_run() {
        for nf in [0usize, 1, 2, 3, 5, 6, 7, 10, 62, 66, 68, 72] {
            let raw = vec![0.01f32; compact_len(nf, 1, 1)];
            let e = AdoptedModel::load_compact(&raw, nf, 1, 1).err();
            assert!(
                e.is_some_and(|e| e.contains("cannot run")),
                "nf={nf} must be rejected"
            );
        }
        let test_scale = if cfg!(feature = "upscale-core") { 2 } else { 1 };
        for nf in (4..=64).step_by(4) {
            let raw = lcg_vec(compact_len(nf, 1, test_scale), nf as u32, 0.1);
            let m = AdoptedModel::load_compact(&raw, nf, 1, test_scale)
                .unwrap_or_else(|e| panic!("nf={nf}: {e}"));
            let mut out = vec![0.0f32; 3 * 5 * 7 * test_scale * test_scale];
            m.forward(&lcg_vec(3 * 5 * 7, 7, 1.0), 5, 7, &mut out);
            assert!(out.iter().all(|v| v.is_finite()), "nf={nf}");
        }
    }

    /// The span48 upsampler runs 3*s^2 output channels unpadded, so scales 1 and
    /// 3 loaded and then panicked; they are now an error. 2 and 4 still run.
    #[cfg(feature = "upscale-core")]
    #[test]
    fn span48_rejects_scales_the_kernel_cannot_run() {
        for s in [1usize, 3] {
            let e = AdoptedModel::load_span48(&vec![0.01f32; span48_len(s)], s).err();
            assert!(
                e.is_some_and(|e| e.contains("cannot run")),
                "scale={s} must be rejected"
            );
        }
        for s in [2usize, 4] {
            let m = AdoptedModel::load_span48(&lcg_vec(span48_len(s), s as u32, 0.02), s).unwrap();
            let mut out = vec![0.0f32; 3 * 6 * 5 * s * s];
            m.forward(&lcg_vec(3 * 6 * 5, 9, 1.0), 6, 5, &mut out);
            assert!(out.iter().all(|v| v.is_finite()), "scale={s}");
        }
    }

    /// A zero-sized image upscales to a zero-sized one instead of panicking in
    /// the kernels; input and output lengths are still checked first.
    #[test]
    fn zero_sized_images_give_empty_output() {
        let s = if cfg!(feature = "upscale-core") { 2 } else { 1 };
        let raw = lcg_vec(compact_len(8, 1, s), 3, 0.1);
        let m = AdoptedModel::load_compact(&raw, 8, 1, s).unwrap();
        for (h, w) in [(0usize, 0usize), (0, 5), (5, 0), (0, 40), (40, 0)] {
            let mut out: Vec<f32> = Vec::new();
            m.forward(&[], h, w, &mut out);
            for threads in [1usize, 4] {
                assert!(
                    m.upscale_tiled(&[], h, w, threads, 0).is_empty(),
                    "{h}x{w} t{threads}"
                );
                assert!(
                    m.upscale_tiled(&[], h, w, threads, 32).is_empty(),
                    "{h}x{w} t{threads}"
                );
            }
        }
    }

    /// Images under 32 px on a side with threads >= 2 and the automatic tile
    /// used to panic (`tile >= 32`); they now run as one tile and match the
    /// whole-image forward bit for bit.
    #[test]
    fn tiny_images_with_auto_tiles_match_whole() {
        let raw = lcg_vec(compact_len(24, 2, 1), 11, 0.1);
        let m = AdoptedModel::load_compact(&raw, 24, 2, 1).unwrap();
        for (h, w) in [(1usize, 1usize), (5, 7), (13, 9), (31, 31), (8, 30)] {
            let input = lcg_vec(3 * h * w, (h * 31 + w) as u32, 1.0);
            let mut whole = vec![0.0f32; 3 * h * w];
            m.forward(&input, h, w, &mut whole);
            for threads in [1usize, 2, 4, 16] {
                let tiled = m.upscale_tiled(&input, h, w, threads, 0);
                let same = tiled
                    .iter()
                    .zip(&whole)
                    .all(|(a, b)| a.to_bits() == b.to_bits());
                assert!(
                    same && tiled.len() == whole.len(),
                    "{h}x{w} threads={threads}"
                );
            }
        }
    }
}
