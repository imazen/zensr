//! Codec-independent JPEG artifact restoration, learned routing,
//! super-resolution, and DCT quantization-consistency projection.
//!
//! All capabilities are opt-in and strictly additive behind Cargo features
//! (`default = []`):
//! - `jpeg-restoration-core`: ×1 `Compact` CNN (`conv3x3` + `prelu`), DCT
//!   quantization-consistency projection, guards, `Restorer` / `Request`
//!   API, and header/coefficient `Routing::Auto`.
//! - `fast-jpeg-restoration`: embeds the 86 KiB realtime ×1 JPEG restoration
//!   weights and adds `Restorer::fast_jpeg`.
//! - `smart-jpeg-restoration`: adds `Routing::Smart`,
//!   `Request::smart_routing`, and two-way `zenanalyze-api` offer reuse
//!   (`smart_routing_request`, `smart_routing_windows`, `WindowOffer`).
//!   Never alters `Routing::Auto`.
//! - `model-loader`: adds `ModelBundle` for `.zensr` v2 containers verified
//!   with XXH3-128 (`zenhash`).
//! - `upscale-core`: unified ×2/×4 super-resolution (`Upscaler`,
//!   `UpscaleRequest`, `UpscaleWorkspace`) over `Compact` ×2/×4, `Span` ×2/×4,
//!   and `SPANF` ×4. When combined with `jpeg-restoration-core`, also adds
//!   JPEG repair-first super-resolution (`Upscaler::upscale_jpeg`,
//!   `JpegUpscaleRequest`, `JpegUpscaleOutcome`, `JpegUpscaleWorkspace`).
//! - `upscale-x4`: embeds the default ×4 RGB super-resolution weights
//!   (currently 256 KiB f16 `DSCF26`, MIT — see `THIRD_PARTY_LICENSES.md`) and
//!   adds `Upscaler::x4`.
//!
//! # Public dependencies
//! `zensr` exposes types from `zenpixels`, `how-far` (`enough`), `whereat`,
//! and (under `smart-jpeg-restoration`) `zenanalyze-api` in its public API.
//! No SIMD implementation crates (`archmage`, `magetypes`) appear in public
//! signatures.

#![forbid(unsafe_code)]

whereat::define_at_crate_info!(path = "crates/zensr/");

#[cfg(feature = "__internals")]
#[doc(hidden)]
#[allow(
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::manual_is_multiple_of
)]
pub mod micro;

#[cfg(not(feature = "__internals"))]
#[allow(
    dead_code,
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::manual_is_multiple_of
)]
pub(crate) mod micro;

#[cfg(feature = "jpeg-restoration-core")]
pub mod api;
#[cfg(feature = "jpeg-restoration-core")]
mod calibration;
#[cfg(all(feature = "smart-jpeg-restoration", feature = "__internals"))]
#[doc(hidden)]
pub mod chooser;
#[cfg(feature = "smart-jpeg-restoration")]
mod decoded_router;
#[cfg(feature = "smart-jpeg-restoration")]
mod decoded_router_features;
#[cfg(all(feature = "smart-jpeg-restoration", test))]
mod decoded_router_model;
#[cfg(feature = "model-loader")]
pub mod model_file;
#[cfg(feature = "jpeg-restoration-core")]
mod record;
#[cfg(feature = "smart-jpeg-restoration")]
mod router_coefficients;
pub mod source;
#[cfg(feature = "upscale-core")]
pub mod upscale;

#[cfg(feature = "jpeg-restoration-core")]
use crate::micro::adopted::AdoptedModel;
#[cfg(feature = "jpeg-restoration-core")]
use crate::micro::consist::{
    CoeffOrder, CoeffView, ProjectionConfig, project_chroma_420_with_scratch, project_plane,
    rgb_to_ycbcr_planes_inplace, ycbcr_to_rgb_planes_inplace,
};
#[cfg(feature = "jpeg-restoration-core")]
use crate::micro::guards::{GuardConfig, GuardReport, guarded_merge_with_scratch};
use core::num::NonZeroUsize;
#[cfg(feature = "jpeg-restoration-core")]
use whereat::ResultAtExt;
#[cfg(any(feature = "jpeg-restoration-core", feature = "upscale-core"))]
use whereat::at;

// --- Root public re-exports -------------------------------------------------

#[cfg(feature = "smart-jpeg-restoration")]
pub use crate::api::{
    AnalysisOfferRef, AnalysisWindow, AnalysisWindows, WindowOffer, WindowOfferRef,
    smart_routing_request, smart_routing_windows,
};
#[cfg(feature = "jpeg-restoration-core")]
pub use crate::api::{
    Consistency, Intent, NotProjected, Options, Outcome, Pixels, PixelsRef, RepairWorkspace,
    Report, Request, Restorer, Routing, SkipReason, Status, Summary, WorkspaceOutcome,
};
#[cfg(any(
    feature = "jpeg-restoration-core",
    feature = "upscale-core",
    feature = "model-loader"
))]
pub use crate::micro::adopted::{ModelKind, ModelSpace};
#[cfg(feature = "model-loader")]
pub use crate::model_file::ModelBundle;
pub use crate::source::{
    CODING_RGB8, CODING_RGBF32, CoefficientsView, EncoderFamily, JpegDctBlocks, QualityScale,
    Subsampling,
};
#[cfg(all(feature = "upscale-core", feature = "jpeg-restoration-core"))]
pub use crate::upscale::{JpegUpscaleOutcome, JpegUpscaleRequest, JpegUpscaleWorkspace};
#[cfg(feature = "upscale-core")]
pub use crate::upscale::{UpscaleRequest, UpscaleWorkspace, Upscaler};

pub use how_far::{NoPulse, Pulse, Stop, StopReason, Unstoppable};
pub use whereat::At;
#[cfg(feature = "smart-jpeg-restoration")]
pub use zenanalyze_api::{Offer, OwnedOffer};
pub use zenpixels::{PixelBuf, PixelFormat, PixelView, PixelViewMut};

/// Convenience result alias carrying a `whereat`-traced [`RestoreError`].
pub type RestoreResult<T> = core::result::Result<T, At<RestoreError>>;

/// Select a model compute tier.
///
/// Current built-in routing calibration targets the embedded realtime model;
/// other model weights carry their own calibration inside a `.zensr` container
/// or require explicit `Routing::Always` / `Routing::Never`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Budget {
    /// Compact realtime tier (86,406 bytes of f16 weights for the embedded model).
    Realtime,
    /// Larger, slower quality-oriented tier (caller-loaded).
    Quality,
}

/// Worker-thread policy for tiled neural inference.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Parallelism {
    /// Run strictly on the calling thread (zero OS thread spawns).
    #[default]
    Single,
    /// Spawn up to `n` worker threads (capped to the image's tile count).
    Fixed(NonZeroUsize),
    /// Choose automatically from `std::thread::available_parallelism()`,
    /// capped to 4 workers to bound scratch memory and cache contention.
    Auto,
}

impl Parallelism {
    /// Resolve to a positive worker thread count (`>= 1`).
    #[must_use]
    pub fn resolve(self) -> usize {
        match self {
            Self::Single => 1,
            Self::Fixed(n) => n.get(),
            Self::Auto => std::thread::available_parallelism().map_or(1, |n| n.get().clamp(1, 4)),
        }
    }
}

/// Explicit memory, pixel, and concurrency limits enforced before allocating
/// working buffers or decoding pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Limits {
    max_bytes: Option<u64>,
    max_pixels: Option<u64>,
    max_threads: Option<usize>,
}

impl Limits {
    /// Unrestricted limits (checked arithmetic and fallible allocation still apply).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            max_bytes: None,
            max_pixels: None,
            max_threads: None,
        }
    }

    /// Reject requests whose estimated peak working-set exceeds `bytes`.
    #[must_use]
    pub const fn with_max_bytes(mut self, bytes: u64) -> Self {
        self.max_bytes = Some(bytes);
        self
    }

    /// Reject images with more than `pixels` output pixels (`width * height`).
    #[must_use]
    pub const fn with_max_pixels(mut self, pixels: u64) -> Self {
        self.max_pixels = Some(pixels);
        self
    }

    /// Cap worker thread count to at most `threads` (minimum 1).
    #[must_use]
    pub const fn with_max_threads(mut self, threads: usize) -> Self {
        self.max_threads = Some(if threads == 0 { 1 } else { threads });
        self
    }

    #[must_use]
    pub const fn max_bytes(&self) -> Option<u64> {
        self.max_bytes
    }

    #[must_use]
    pub const fn max_pixels(&self) -> Option<u64> {
        self.max_pixels
    }

    #[must_use]
    pub const fn max_threads(&self) -> Option<usize> {
        self.max_threads
    }

    #[cfg(any(feature = "jpeg-restoration-core", feature = "upscale-core"))]
    pub(crate) fn check_pixels(&self, pixels: u64) -> Result<(), At<RestoreError>> {
        if let Some(limit) = self.max_pixels
            && pixels > limit
        {
            return Err(at!(RestoreError::LimitExceeded {
                what: "pixels",
                requested: pixels,
                limit,
            }));
        }
        Ok(())
    }

    #[cfg(any(feature = "jpeg-restoration-core", feature = "upscale-core"))]
    pub(crate) fn check_bytes(&self, bytes: u64) -> Result<(), At<RestoreError>> {
        if let Some(limit) = self.max_bytes
            && bytes > limit
        {
            return Err(at!(RestoreError::LimitExceeded {
                what: "peak_bytes",
                requested: bytes,
                limit,
            }));
        }
        Ok(())
    }

    #[cfg(any(feature = "jpeg-restoration-core", feature = "upscale-core"))]
    pub(crate) fn clamp_parallelism(&self, parallelism: Parallelism) -> Parallelism {
        let Some(cap) = self.max_threads else {
            return parallelism;
        };
        let resolved = parallelism.resolve().min(cap.max(1));
        if resolved <= 1 {
            Parallelism::Single
        } else {
            Parallelism::Fixed(NonZeroUsize::new(resolved).expect("resolved >= 2"))
        }
    }
}

/// Estimated peak working-set memory and effective worker thread count for a
/// restoration or super-resolution request.
///
/// Covers `zensr`-owned planar buffers and per-worker tile scratch; codec-owned
/// decode buffers and caller output buffers are separate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ResourceEstimate {
    /// Estimated peak `zensr`-owned working-set bytes (planes + scratch).
    pub peak_bytes: u64,
    /// Estimated per-run tile/guard/chroma scratch bytes across active workers.
    pub scratch_bytes: u64,
    /// Effective worker thread count after capping to the tile grid.
    pub threads: usize,
}

/// Errors returned by `zensr` restoration, model loading, and super-resolution.
#[derive(Debug)]
#[non_exhaustive]
pub enum RestoreError {
    /// Failure reported by the caller's codec [`Source`](crate::source::Source),
    /// preserving the original error chain.
    Source(Box<dyn core::error::Error + Send + Sync>),
    /// Invalid caller argument, geometry, stride, or tile configuration.
    InvalidInput(&'static str),
    /// Unsupported pixel layout, sample format, or color model.
    UnsupportedPixels(&'static str),
    /// Model architecture, scale, or calibration incompatible with the request.
    UnsupportedModel(&'static str),
    /// The requested [`Budget`] tier has no weights loaded on this `Restorer`.
    TierNotLoaded,
    /// Invalid, corrupted, or incompatible `.zensr` model container.
    Model(String),
    /// Feature-analysis failure during `Routing::Smart`.
    Analysis(String),
    /// Fallible heap allocation failed for the requested byte count.
    OutOfMemory { requested: usize },
    /// Caller-configured [`Limits`] prevented the request from running.
    LimitExceeded {
        what: &'static str,
        requested: u64,
        limit: u64,
    },
    /// Cooperatively cancelled via `how-far`.
    Stopped(how_far::StopReason),
}

impl RestoreError {
    /// Wrap any codec error into [`RestoreError::Source`].
    #[must_use]
    pub fn source(err: impl core::error::Error + Send + Sync + 'static) -> Self {
        Self::Source(Box::new(err))
    }
}

impl core::fmt::Display for RestoreError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            RestoreError::Source(e) => write!(f, "codec source error: {e}"),
            RestoreError::InvalidInput(e) => write!(f, "invalid input: {e}"),
            RestoreError::UnsupportedPixels(e) => write!(f, "unsupported pixels: {e}"),
            RestoreError::UnsupportedModel(e) => write!(f, "unsupported model: {e}"),
            RestoreError::TierNotLoaded => {
                write!(f, "no weights loaded for the requested budget tier")
            }
            RestoreError::Model(e) => write!(f, "model container: {e}"),
            RestoreError::Analysis(e) => write!(f, "analysis error: {e}"),
            RestoreError::OutOfMemory { requested } => {
                write!(f, "out of memory allocating {requested} bytes")
            }
            RestoreError::LimitExceeded {
                what,
                requested,
                limit,
            } => write!(
                f,
                "limit exceeded for {what}: requested {requested} > limit {limit}"
            ),
            RestoreError::Stopped(r) => write!(f, "stopped: {r}"),
        }
    }
}

impl std::error::Error for RestoreError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            RestoreError::Source(e) => Some(e.as_ref()),
            _ => None,
        }
    }
}

// --- Internal policy helpers (not part of the stable 0.1 API) ---------------

#[cfg(feature = "jpeg-restoration-core")]
pub(crate) fn policy_wants_auto_at(probe: &crate::source::JpegInfo, max_quality: f32) -> bool {
    let q = probe.quality();
    !probe.encoder().is_cjpegli()
        && matches!(
            q.scale,
            QualityScale::IjgQuality | QualityScale::MozjpegQuality
        )
        && q.value <= max_quality
}

#[cfg(feature = "jpeg-restoration-core")]
pub(crate) fn slack_for(probe: &crate::source::JpegInfo) -> f32 {
    let enc = probe.encoder();
    if enc.is_cjpegli() {
        0.45
    } else if enc == EncoderFamily::Mozjpeg {
        0.35
    } else if enc.is_round_to_nearest() {
        0.15
    } else {
        0.45
    }
}

#[cfg(feature = "jpeg-restoration-core")]
pub(crate) fn slack_abs_for(probe: &crate::source::JpegInfo) -> f32 {
    if probe.encoder().is_cjpegli() {
        0.5
    } else {
        1.5
    }
}

#[cfg(feature = "jpeg-restoration-core")]
pub(crate) fn chroma_full_of(probe: &crate::source::JpegInfo) -> Option<bool> {
    match probe.subsampling() {
        Subsampling::S444 => Some(true),
        Subsampling::S420 => Some(false),
        _ => None,
    }
}

#[cfg(feature = "jpeg-restoration-core")]
pub(crate) fn policy_high_q_identity_with_margin(
    probe: &crate::source::JpegInfo,
    margin: f32,
) -> bool {
    policy_high_q_identity_with_gates(
        probe,
        margin,
        [
            calibration::GATE_IJG_420,
            calibration::GATE_IJG_444,
            calibration::GATE_MOZJPEG_420,
            calibration::GATE_MOZJPEG_444,
            calibration::GATE_DISTANCE_420,
            calibration::GATE_DISTANCE_444,
        ],
    )
}

#[cfg(feature = "jpeg-restoration-core")]
pub(crate) fn policy_high_q_identity_with_gates(
    probe: &crate::source::JpegInfo,
    margin: f32,
    gates: [f32; 6],
) -> bool {
    let _ = record::is_recorded(probe);
    let full_chroma = probe.subsampling() == Subsampling::S444;
    let q = probe.quality();
    match q.scale {
        QualityScale::IjgQuality | QualityScale::MozjpegQuality => {
            let mozjpeg = probe.encoder() == EncoderFamily::Mozjpeg;
            let threshold = match (mozjpeg, full_chroma) {
                (false, false) => gates[0],
                (false, true) => gates[1],
                (true, false) => gates[2],
                (true, true) => gates[3],
            };
            q.value >= threshold - margin
        }
        QualityScale::ButteraugliDistance => {
            q.value <= (if full_chroma { gates[5] } else { gates[4] }) + margin
        }
        _ => false,
    }
}

#[cfg(feature = "jpeg-restoration-core")]
#[derive(Clone, Copy, Debug)]
pub(crate) enum Projection {
    Off,
    Auto,
    #[cfg_attr(not(feature = "model-loader"), allow(dead_code))]
    Fixed(ProjectionConfig),
}

#[cfg(feature = "jpeg-restoration-core")]
pub(crate) struct RestoreConfig {
    pub(crate) guard: GuardConfig,
    pub(crate) projection: Projection,
    pub(crate) deblock_policy: bool,
    pub(crate) high_q_identity: bool,
    pub(crate) high_q_margin: f32,
    pub(crate) threads: usize,
    pub(crate) tile: usize,
    pub(crate) deblock_max_quality: f32,
    pub(crate) model_gates: Option<[f32; 6]>,
}

#[cfg(feature = "jpeg-restoration-core")]
impl RestoreConfig {
    pub(crate) fn with_threads(mut self, threads: usize) -> Self {
        self.threads = threads;
        self
    }
    pub(crate) fn with_projection(mut self, p: Projection) -> Self {
        self.projection = p;
        self
    }
    pub(crate) fn with_high_q_identity(mut self, on: bool) -> Self {
        self.high_q_identity = on;
        self
    }
    pub(crate) fn with_high_q_margin(mut self, margin: f32) -> Self {
        self.high_q_margin = margin;
        self
    }
}

#[cfg(feature = "jpeg-restoration-core")]
impl Default for RestoreConfig {
    fn default() -> Self {
        RestoreConfig {
            guard: GuardConfig::default(),
            projection: Projection::Auto,
            deblock_policy: true,
            high_q_identity: true,
            high_q_margin: 0.0,
            threads: 1,
            tile: 0,
            deblock_max_quality: 9.5,
            model_gates: None,
        }
    }
}

#[cfg(feature = "jpeg-restoration-core")]
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct RestoreReport {
    pub(crate) encoder_family: EncoderFamily,
    pub(crate) quality: crate::source::Quality,
    pub(crate) subsampling: Subsampling,
    pub(crate) used_deblock_auto: bool,
    pub(crate) skipped_model_high_q: bool,
    pub(crate) guard: GuardReport,
    /// Per-component projection clamped fractions (`[Y, Cb, Cr]`).
    pub(crate) clamped_fraction: [Option<f32>; 3],
    pub(crate) projected_count: u8,
    pub(crate) projection_failure: Option<crate::api::NotProjected>,
}

#[cfg(feature = "jpeg-restoration-core")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PlaneGeometry {
    Full,
    HalfBoth,
    Other,
}

#[cfg(feature = "jpeg-restoration-core")]
fn plane_geometry(
    h_samp: u8,
    v_samp: u8,
    coefficients: &crate::source::CoefficientsView<'_>,
) -> PlaneGeometry {
    let max_h = coefficients.iter().map(|c| c.h_samp()).max().unwrap_or(0);
    let max_v = coefficients.iter().map(|c| c.v_samp()).max().unwrap_or(0);
    if max_h == 0 || max_v == 0 || h_samp == 0 || v_samp == 0 {
        return PlaneGeometry::Other;
    }
    if h_samp == max_h && v_samp == max_v {
        PlaneGeometry::Full
    } else if u16::from(h_samp) * 2 == u16::from(max_h) && u16::from(v_samp) * 2 == u16::from(max_v)
    {
        PlaneGeometry::HalfBoth
    } else {
        PlaneGeometry::Other
    }
}

#[cfg(feature = "jpeg-restoration-core")]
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

#[cfg(feature = "jpeg-restoration-core")]
pub(crate) fn restore_prepared_into(
    model: Option<&AdoptedModel>,
    cfg: &RestoreConfig,
    skip_model: bool,
    prepared: &mut dyn source::Source,
    ws: &mut crate::api::RepairWorkspace,
    pulse: &dyn Pulse,
) -> Result<(), At<RestoreError>> {
    pulse.check().map_err(|r| at!(RestoreError::Stopped(r)))?;
    if let Some(m) = model
        && m.scale() != 1
    {
        return Err(at!(RestoreError::UnsupportedModel(
            "JPEG restoration requires a x1 model",
        )));
    }

    // Reset reusable RestoreReport fields in place.
    ws.restore_report = RestoreReport::default();

    // 1. Fingerprint, identity gate, and deblock policy.
    // Evaluate `skip_high_q` BEFORE deciding `want_auto`, so ANY skipped image
    // (`Unchanged`) ALWAYS uses `DecodeMode::Plain` and reports `deblocked = false`.
    let (want_auto, skip_high_q, pcfg) = {
        let probe = prepared.info();
        ws.restore_report.encoder_family = probe.encoder();
        ws.restore_report.quality = probe.quality();
        ws.restore_report.subsampling = probe.subsampling();
        let high_q = match cfg.model_gates {
            Some(gates) => policy_high_q_identity_with_gates(probe, cfg.high_q_margin, gates),
            None => policy_high_q_identity_with_margin(probe, cfg.high_q_margin),
        };
        let skip_high_q = skip_model || (cfg.high_q_identity && high_q);
        let want_auto = !skip_high_q
            && cfg.deblock_policy
            && policy_wants_auto_at(probe, cfg.deblock_max_quality);
        ws.restore_report.used_deblock_auto = want_auto;
        let pcfg = match cfg.projection {
            Projection::Off => None,
            Projection::Auto => Some(
                ProjectionConfig::with_slack_q(slack_for(probe))
                    .with_slack_abs(slack_abs_for(probe)),
            ),
            Projection::Fixed(c) => Some(c),
        };
        (want_auto, skip_high_q, pcfg)
    };

    let mode = if want_auto {
        source::DecodeMode::Deblocked
    } else {
        source::DecodeMode::Plain
    };
    prepared
        .prepare(source::Needs::pixels_only(mode), pulse)
        .at()?;
    let dec = prepared.pixels(mode).at()?;
    let (w32, h32) = dec.dimensions();
    let (w, h) = (w32 as usize, h32 as usize);
    if w == 0 || h == 0 {
        return Err(at!(RestoreError::UnsupportedPixels("empty RGB geometry")));
    }
    let px = dec.data();
    let stride = dec.stride();
    let plane = w
        .checked_mul(h)
        .ok_or_else(|| at!(RestoreError::InvalidInput("image dimensions overflow")))?;
    let total = 3usize
        .checked_mul(plane)
        .ok_or_else(|| at!(RestoreError::InvalidInput("planar pixel buffer overflow")))?;
    try_resize_f32(&mut ws.buf_a, total)?;
    for y in 0..h {
        if y & 63 == 0 {
            pulse.check().map_err(|r| at!(RestoreError::Stopped(r)))?;
        }
        let row = &px[y * stride..y * stride + w * 3];
        let off = y * w;
        for x in 0..w {
            ws.buf_a[off + x] = row[x * 3] as f32 / 255.0;
            ws.buf_a[plane + off + x] = row[x * 3 + 1] as f32 / 255.0;
            ws.buf_a[2 * plane + off + x] = row[x * 3 + 2] as f32 / 255.0;
        }
    }
    ws.width = w32;
    ws.height = h32;

    // 2. Skip model (Never / Auto / Smart / UnsupportedColorModel / NearPristine).
    if skip_high_q {
        ws.restore_report.skipped_model_high_q = !skip_model;
        return Ok(());
    }

    let model = model.ok_or_else(|| at!(RestoreError::TierNotLoaded))?;
    pulse.check().map_err(|r| at!(RestoreError::Stopped(r)))?;

    // 3. Model colour space.
    let ycbcr_native = model.space() == ModelSpace::Ycbcr;
    if ycbcr_native {
        rgb_to_ycbcr_planes_inplace(&mut ws.buf_a[..total], plane);
    }

    // 4. Guarded CNN inference.
    try_resize_f32(&mut ws.buf_b, total)?;
    model.upscale_tiled_checked(
        &ws.buf_a[..total],
        h,
        w,
        cfg.threads,
        cfg.tile,
        &mut ws.buf_b[..total],
        &mut ws.model_ws,
        pulse,
    )?;
    pulse.check().map_err(|r| at!(RestoreError::Stopped(r)))?;
    ws.restore_report.guard = guarded_merge_with_scratch(
        &mut ws.buf_b[..total],
        &ws.buf_a[..total],
        h,
        w,
        1,
        &cfg.guard,
        &mut ws.guard_scratch,
    );

    // 5. Quantization-consistency projection with full hostile-Source validation.
    if !ycbcr_native {
        rgb_to_ycbcr_planes_inplace(&mut ws.buf_b[..total], plane);
    }
    if let Some(pcfg) = pcfg {
        pulse.check().map_err(|r| at!(RestoreError::Stopped(r)))?;
        prepared
            .prepare(source::Needs::coefficients_only(), pulse)
            .at()?;
        match prepared.coefficients_view().at()? {
            None => {
                ws.restore_report.projection_failure =
                    Some(crate::api::NotProjected::MissingCoefficients);
            }
            Some(coeffs) => {
                let ncomp = coeffs.total_components();
                let projectable = ncomp == 1 || ncomp == 3;
                if !projectable {
                    ws.restore_report.projection_failure =
                        Some(crate::api::NotProjected::ChromaGeometry);
                } else {
                    for (ci, comp) in coeffs.iter().enumerate().take(3) {
                        pulse.check().map_err(|r| at!(RestoreError::Stopped(r)))?;
                        let Some(qt) = coeffs.quant_table_natural(comp.quant_table_idx()) else {
                            ws.restore_report.projection_failure =
                                Some(crate::api::NotProjected::InvalidCoefficients);
                            continue;
                        };
                        if qt.contains(&0) {
                            ws.restore_report.projection_failure =
                                Some(crate::api::NotProjected::InvalidCoefficients);
                            continue;
                        }
                        let geom = plane_geometry(comp.h_samp(), comp.v_samp(), &coeffs);
                        let (req_w, req_h) = match geom {
                            PlaneGeometry::Full => (w, h),
                            PlaneGeometry::HalfBoth => (w.div_ceil(2), h.div_ceil(2)),
                            PlaneGeometry::Other => {
                                ws.restore_report.projection_failure =
                                    Some(crate::api::NotProjected::ChromaGeometry);
                                continue;
                            }
                        };
                        let grid_w = comp.blocks_wide().saturating_mul(8);
                        let grid_h = comp.blocks_high().saturating_mul(8);
                        if grid_w < req_w || grid_h < req_h {
                            ws.restore_report.projection_failure =
                                Some(crate::api::NotProjected::InvalidCoefficients);
                            continue;
                        }
                        let cv = CoeffView {
                            coeffs: comp.coeffs(),
                            blocks_wide: comp.blocks_wide(),
                            blocks_high: comp.blocks_high(),
                            order: CoeffOrder::Zigzag,
                            quant: qt,
                        };
                        let target = &mut ws.buf_b[ci * plane..(ci + 1) * plane];
                        let rep = match geom {
                            PlaneGeometry::Full => project_plane(target, w, h, &cv, &pcfg),
                            PlaneGeometry::HalfBoth => project_chroma_420_with_scratch(
                                target,
                                w,
                                h,
                                &cv,
                                &pcfg,
                                &mut ws.chroma_scratch,
                            ),
                            PlaneGeometry::Other => unreachable!(),
                        };
                        ws.restore_report.clamped_fraction[ci] = Some(rep.clamped_frac);
                        ws.restore_report.projected_count += 1;
                    }
                }
            }
        }
    }
    pulse.check().map_err(|r| at!(RestoreError::Stopped(r)))?;
    ycbcr_to_rgb_planes_inplace(&mut ws.buf_b[..total], plane);
    core::mem::swap(&mut ws.buf_a, &mut ws.buf_b);
    Ok(())
}
