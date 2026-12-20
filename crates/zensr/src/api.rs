//! The JPEG restoration API.
//!
//! Callers declare *intent* and optional resource [`Limits`];
//! the library owns policy, routing calibration, and projection slack.

use crate::calibration::*;
use crate::{
    Budget, Limits, Parallelism, Projection, ResourceEstimate, RestoreConfig, RestoreError,
};
use core::fmt;
use how_far::{NoPulse, Pulse, Stop, StopOnly};
#[cfg(feature = "model-loader")]
use std::sync::Arc;
use whereat::{At, ResultAtExt, at};

/// What the caller is optimising for.
///
/// Requests start with [`Intent::Fidelity`] and calibrated header/coefficient
/// [`Routing::Auto`] (`min_gain = 0.25`) unless overridden explicitly.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Intent {
    /// Maximise measured closeness to the pre-compression original.
    ///
    /// Individual files can still come out worse; this is not a guarantee.
    #[default]
    Fidelity,
    /// Prefer leaving a file alone when the expected gain is small.
    ///
    /// Uses the header/coefficient policy with an earlier identity gate.
    Conservative,
}

/// Why a file was returned unmodified.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum SkipReason {
    /// The input is near-pristine for its chroma subsampling, where the model
    /// is measured to lose frequently.
    NearPristine,
    /// Full 3-component projection was required (`require_projection(true)`)
    /// but could not be applied.
    ConsistencyUnavailable(NotProjected),
    /// Routing estimated expected benefit below the active threshold.
    #[non_exhaustive]
    NotWorthIt { estimated_gain: f32 },
    /// Restoration was explicitly disabled via [`Routing::Never`].
    Disabled,
    /// The colour model is not supported for restoration (e.g. 4-component
    /// CMYK/YCCK); decoded pixels were returned untouched.
    UnsupportedColorModel,
}

/// Why full 3-component DCT quantization projection could not be applied.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum NotProjected {
    /// 4:2:2, 4:4:0, grayscale, or exotic subsampling cannot project all 3
    /// YCbCr components today.
    ChromaGeometry,
    /// The codec [`Source`](crate::source::Source) did not expose DCT coefficients.
    MissingCoefficients,
    /// The supplied DCT coefficient grid or quantization table did not cover
    /// the decoded frame geometry or contained invalid (zero) quantizers.
    InvalidCoefficients,
}

/// Whether DCT quantization-consistency projection was applied to all three
/// YCbCr components of the restored output.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Consistency {
    /// Projection was applied to all three YCbCr components using the
    /// family-calibrated slack. This is not a bit-exact re-encoding guarantee:
    /// slack expands the quantisation intervals, and RGB conversion and
    /// rounding can move coefficients after projection.
    Projected,
    /// Full 3-component projection was not applied; the payload explains why
    /// (individual components that were projected still appear in
    /// [`Report::clamped_fraction`]).
    NotEnforced(NotProjected),
}

/// Compact typed outcome status without pixel storage.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Status {
    /// Restoration ran on the decoded frame.
    Restored(Consistency),
    /// Restoration was skipped and the plain decode was returned.
    Unchanged(SkipReason),
}

impl Status {
    /// True when restoration was applied (`Status::Restored(_)`).
    #[must_use]
    pub const fn applied(self) -> bool {
        matches!(self, Self::Restored(_))
    }
}

impl fmt::Display for Status {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Restored(Consistency::Projected) => {
                f.write_str("restoration and 3-component coefficient projection applied")
            }
            Self::Restored(Consistency::NotEnforced(why)) => {
                write!(f, "restoration applied without full projection ({why:?})")
            }
            Self::Unchanged(SkipReason::NearPristine) => {
                f.write_str("restoration skipped: near-pristine input")
            }
            Self::Unchanged(SkipReason::Disabled) => {
                f.write_str("restoration skipped: disabled by caller")
            }
            Self::Unchanged(SkipReason::UnsupportedColorModel) => {
                f.write_str("restoration skipped: unsupported color model")
            }
            Self::Unchanged(SkipReason::ConsistencyUnavailable(why)) => {
                write!(
                    f,
                    "restoration skipped: required projection unavailable ({why:?})"
                )
            }
            Self::Unchanged(SkipReason::NotWorthIt { estimated_gain }) => {
                write!(
                    f,
                    "restoration skipped: estimated gain {estimated_gain:.3} below threshold"
                )
            }
        }
    }
}

/// Typed, allocation-free provenance and policy report for one restoration call.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct Report {
    /// Detected or recorded encoder family.
    pub encoder_family: crate::source::EncoderFamily,
    /// Estimated or encoder-recorded quality value, scale, and confidence flag.
    pub quality: crate::source::Quality,
    /// Chroma subsampling reported by the probe.
    pub subsampling: crate::source::Subsampling,
    /// Whether coefficient-domain deblocking was requested from the codec.
    /// Always `false` on [`Outcome::Unchanged`].
    pub deblocked: bool,
    /// Fraction of projected DCT coefficients clamped per component (`[Y, Cb, Cr]`).
    /// `None` for any component that was not projected.
    pub clamped_fraction: [Option<f32>; 3],
}

impl Default for Report {
    fn default() -> Self {
        Self {
            encoder_family: crate::source::EncoderFamily::Unknown,
            quality: crate::source::Quality::unknown(),
            subsampling: crate::source::Subsampling::Other,
            deblocked: false,
            clamped_fraction: [None; 3],
        }
    }
}

/// Codec-visible restoration status and metadata, separate from decoded sample storage.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct Summary {
    /// Typed applied/unchanged decision with consistency or skip reason.
    pub status: Status,
    /// Provenance, quality, deblock, and per-component projection diagnostics.
    pub report: Report,
}

impl Summary {
    /// True when restoration was applied (`Status::Restored(_)`).
    #[must_use]
    pub const fn applied(&self) -> bool {
        self.status.applied()
    }
}

impl core::fmt::Display for Summary {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "{} ({} {} {:.1} {})",
            self.status,
            self.report.encoder_family,
            self.report.quality.scale,
            self.report.quality.value,
            self.report.subsampling,
        )
    }
}

/// Native-resolution pixel window evaluated by [`Routing::Smart`].
///
/// Coordinates are 16-pixel MCU-aligned offsets into the decoded RGB8 frame,
/// with `width <= 512` and `height <= 512` (never resampled).
#[cfg(feature = "smart-jpeg-restoration")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct AnalysisWindow {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
}

#[cfg(feature = "smart-jpeg-restoration")]
impl AnalysisWindow {
    /// Construct a native-resolution analysis rectangle.
    #[must_use]
    pub const fn new(x: u32, y: u32, width: u32, height: u32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    #[must_use]
    pub const fn x(&self) -> u32 {
        self.x
    }

    #[must_use]
    pub const fn y(&self) -> u32 {
        self.y
    }

    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }
}

/// Up to five native-resolution [`AnalysisWindow`]s evaluated by
/// [`Routing::Smart`]. Window `0` is always the center window (equal to the
/// whole image whenever `width <= 512 && height <= 512`).
#[cfg(feature = "smart-jpeg-restoration")]
#[derive(Clone, Copy, Debug)]
pub struct AnalysisWindows {
    buf: [AnalysisWindow; 5],
    len: usize,
}

#[cfg(feature = "smart-jpeg-restoration")]
impl AnalysisWindows {
    pub(crate) const fn empty() -> Self {
        Self {
            buf: [AnalysisWindow::new(0, 0, 0, 0); 5],
            len: 0,
        }
    }

    pub(crate) fn push_unique(&mut self, window: AnalysisWindow) {
        if !self.buf[..self.len].contains(&window) && self.len < self.buf.len() {
            self.buf[self.len] = window;
            self.len += 1;
        }
    }
}

#[cfg(feature = "smart-jpeg-restoration")]
impl core::ops::Deref for AnalysisWindows {
    type Target = [AnalysisWindow];
    fn deref(&self) -> &[AnalysisWindow] {
        &self.buf[..self.len]
    }
}

/// Return the exact native-resolution windows that [`Routing::Smart`] evaluates
/// for an image of size `width × height`.
///
/// Returns an empty list when `width.min(height) < 8` (smart routing falls back
/// to [`Routing::Auto`] for sub-block images).
#[cfg(feature = "smart-jpeg-restoration")]
#[must_use]
pub fn smart_routing_windows(width: u32, height: u32) -> AnalysisWindows {
    crate::decoded_router::windows(width, height)
}

/// Version-pinned `zenanalyze-api` feature request naming the 24 decoded-pixel
/// columns consumed by [`Routing::Smart`].
///
/// Pass this into `zenanalyze_api::Catalog::union` so an orchestrator can scan
/// pixels once across multiple pipeline stages and supply the resulting offer
/// via [`Request::analysis_offer`] or [`Request::analysis_offers`].
#[cfg(feature = "smart-jpeg-restoration")]
#[must_use]
pub const fn smart_routing_request() -> zenanalyze_api::Request<'static> {
    zenanalyze_api::Request::new(zenanalyze_api::Select::Features(
        &crate::decoded_router::SMART_ROUTING_FEATURES,
    ))
}

/// Borrowed view of a pre-computed `zenanalyze-api` offer — accepts either a
/// zero-copy [`zenanalyze_api::Offer`] or a borrowed [`zenanalyze_api::OwnedOffer`].
#[cfg(feature = "smart-jpeg-restoration")]
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub enum AnalysisOfferRef<'a> {
    /// Borrowed feature slice from an orchestrator pass.
    Borrowed(zenanalyze_api::Offer<'a>),
    /// Reference to an owned offer produced by a prior pipeline stage.
    Owned(&'a zenanalyze_api::OwnedOffer),
}

#[cfg(feature = "smart-jpeg-restoration")]
impl<'a> AnalysisOfferRef<'a> {
    /// Zero-allocation exact version-pinned check against [`smart_routing_request`].
    #[must_use]
    pub fn satisfies_smart_routing(&self) -> bool {
        match *self {
            Self::Borrowed(offer) => offer.satisfies(&smart_routing_request()),
            Self::Owned(owned) => {
                let features = owned.features();
                crate::decoded_router::SMART_ROUTING_FEATURES
                    .iter()
                    .all(|want| {
                        features
                            .iter()
                            .any(|f| f.qualified_name() == want.qualified_name())
                    })
            }
        }
    }

    pub(crate) fn get_qualified(&self, want: zenanalyze_api::NamedFeature<'_>) -> Option<f32> {
        match *self {
            Self::Borrowed(offer) => offer
                .features()
                .iter()
                .find(|f| f.feature().qualified_name() == want.qualified_name())
                .map(|f| f.float()),
            Self::Owned(owned) => owned
                .features()
                .iter()
                .find(|f| f.qualified_name() == want.qualified_name())
                .map(|f| f.float()),
        }
    }
}

#[cfg(feature = "smart-jpeg-restoration")]
impl<'a> From<zenanalyze_api::Offer<'a>> for AnalysisOfferRef<'a> {
    fn from(offer: zenanalyze_api::Offer<'a>) -> Self {
        Self::Borrowed(offer)
    }
}

#[cfg(feature = "smart-jpeg-restoration")]
impl<'a> From<&'a zenanalyze_api::OwnedOffer> for AnalysisOfferRef<'a> {
    fn from(offer: &'a zenanalyze_api::OwnedOffer) -> Self {
        Self::Owned(offer)
    }
}

/// Caller-supplied `zenanalyze-api` analysis offer bound to a specific
/// native-resolution [`AnalysisWindow`] over the pre-restoration plain RGB8 frame.
#[cfg(feature = "smart-jpeg-restoration")]
#[derive(Clone, Copy, Debug)]
pub struct WindowOfferRef<'a> {
    pub(crate) window: AnalysisWindow,
    pub(crate) offer: AnalysisOfferRef<'a>,
}

#[cfg(feature = "smart-jpeg-restoration")]
impl<'a> WindowOfferRef<'a> {
    #[must_use]
    pub fn new(window: AnalysisWindow, offer: impl Into<AnalysisOfferRef<'a>>) -> Self {
        Self {
            window,
            offer: offer.into(),
        }
    }

    #[must_use]
    pub const fn window(&self) -> AnalysisWindow {
        self.window
    }

    #[must_use]
    pub const fn offer(&self) -> AnalysisOfferRef<'a> {
        self.offer
    }
}

/// Owned `zenanalyze-api` analysis offer computed for one native-resolution
/// [`AnalysisWindow`] over pre-restoration plain decoded RGB8 pixels.
///
/// Window `0` is always the center window (the whole image when
/// `width <= 512 && height <= 512`), directly reusable by downstream
/// `zenanalyze-api` consumers.
#[cfg(feature = "smart-jpeg-restoration")]
#[derive(Clone, Debug)]
pub struct WindowOffer {
    window: AnalysisWindow,
    offer: zenanalyze_api::OwnedOffer,
}

#[cfg(feature = "smart-jpeg-restoration")]
impl WindowOffer {
    /// Pair a native-resolution [`AnalysisWindow`] with an owned `zenanalyze-api` offer.
    #[must_use]
    pub fn new(window: AnalysisWindow, offer: zenanalyze_api::OwnedOffer) -> Self {
        Self { window, offer }
    }

    #[must_use]
    pub const fn window(&self) -> AnalysisWindow {
        self.window
    }

    #[must_use]
    pub fn offer(&self) -> &zenanalyze_api::OwnedOffer {
        &self.offer
    }

    /// Borrow as a [`WindowOfferRef`] to feed into another consumer or request.
    #[must_use]
    pub fn as_ref(&self) -> WindowOfferRef<'_> {
        WindowOfferRef {
            window: self.window,
            offer: AnalysisOfferRef::Owned(&self.offer),
        }
    }

    /// Consume and return the underlying [`zenanalyze_api::OwnedOffer`].
    #[must_use]
    pub fn into_offer(self) -> zenanalyze_api::OwnedOffer {
        self.offer
    }
}

/// The owned result of a restoration request.
///
/// `Unchanged` is a first-class outcome, not an error: on high-quality traffic
/// it is the common path, and callers can skip re-encoding when they see one.
#[derive(Debug)]
pub enum Outcome {
    /// Policy determined restoration would not help, or could not be applied
    /// safely. `pixels` is always the plain decode (`report.deblocked == false`).
    #[non_exhaustive]
    Unchanged {
        pixels: Pixels,
        why: SkipReason,
        report: Report,
        #[cfg(feature = "smart-jpeg-restoration")]
        analysis_offers: Vec<WindowOffer>,
    },
    /// Restoration applied.
    #[non_exhaustive]
    Restored {
        pixels: Pixels,
        consistency: Consistency,
        report: Report,
        #[cfg(feature = "smart-jpeg-restoration")]
        analysis_offers: Vec<WindowOffer>,
    },
}

impl Outcome {
    /// True when restoration ran (`Outcome::Restored`).
    #[must_use]
    pub fn applied(&self) -> bool {
        matches!(self, Self::Restored { .. })
    }

    /// Typed outcome status (`Status::Restored` or `Status::Unchanged`).
    #[must_use]
    pub fn status(&self) -> Status {
        match *self {
            Self::Restored { consistency, .. } => Status::Restored(consistency),
            Self::Unchanged { why, .. } => Status::Unchanged(why),
        }
    }

    /// A lightweight `Copy` summary without retaining pixel planes.
    #[must_use]
    pub fn summary(&self) -> Summary {
        Summary {
            status: self.status(),
            report: *self.report(),
        }
    }

    /// Consume the result without cloning its pixel planes.
    #[must_use]
    pub fn into_pixels(self) -> Pixels {
        match self {
            Self::Restored { pixels, .. } | Self::Unchanged { pixels, .. } => pixels,
        }
    }

    /// The pixels, whichever arm this is.
    #[must_use]
    pub fn pixels(&self) -> &Pixels {
        match self {
            Outcome::Unchanged { pixels, .. } | Outcome::Restored { pixels, .. } => pixels,
        }
    }

    /// The report, whichever arm this is.
    #[must_use]
    pub fn report(&self) -> &Report {
        match self {
            Outcome::Unchanged { report, .. } | Outcome::Restored { report, .. } => report,
        }
    }

    /// Any `zenanalyze-api` [`WindowOffer`]s newly computed by `zensr` during
    /// [`Routing::Smart`], retained for downstream pipeline consumers.
    ///
    /// Empty when smart routing did not run or when every window was satisfied
    /// by caller-supplied offers.
    #[cfg(feature = "smart-jpeg-restoration")]
    #[must_use]
    pub fn analysis_offers(&self) -> &[WindowOffer] {
        match self {
            Outcome::Unchanged {
                analysis_offers, ..
            }
            | Outcome::Restored {
                analysis_offers, ..
            } => analysis_offers,
        }
    }

    /// Move out any newly computed [`WindowOffer`]s without cloning.
    #[cfg(feature = "smart-jpeg-restoration")]
    #[must_use]
    pub fn take_analysis_offers(&mut self) -> Vec<WindowOffer> {
        match self {
            Outcome::Unchanged {
                analysis_offers, ..
            }
            | Outcome::Restored {
                analysis_offers, ..
            } => core::mem::take(analysis_offers),
        }
    }
}

fn write_planar_to_rgb8_strided(
    planes: &[f32],
    width: usize,
    height: usize,
    dst: &mut [u8],
    stride_bytes: usize,
) -> Result<(), At<RestoreError>> {
    let row_bytes = width
        .checked_mul(3)
        .ok_or_else(|| at!(RestoreError::InvalidInput("RGB8 row width overflow")))?;
    if stride_bytes < row_bytes {
        return Err(at!(RestoreError::InvalidInput(
            "RGB8 destination stride smaller than width * 3",
        )));
    }
    let needed = if height == 0 {
        0
    } else {
        (height - 1)
            .checked_mul(stride_bytes)
            .and_then(|n| n.checked_add(row_bytes))
            .ok_or_else(|| at!(RestoreError::InvalidInput("RGB8 destination size overflow")))?
    };
    if dst.len() < needed {
        return Err(at!(RestoreError::InvalidInput(
            "RGB8 destination buffer too small for dimensions and stride",
        )));
    }
    let plane = width * height;
    let (r_plane, rest) = planes.split_at(plane);
    let (g_plane, b_plane) = rest.split_at(plane);
    for y in 0..height {
        let row = &mut dst[y * stride_bytes..y * stride_bytes + row_bytes];
        let p_off = y * width;
        for x in 0..width {
            row[x * 3] = (r_plane[p_off + x] * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            row[x * 3 + 1] = (g_plane[p_off + x] * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            row[x * 3 + 2] = (b_plane[p_off + x] * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
        }
    }
    Ok(())
}

fn write_planar_to_rgb_f32_strided(
    planes: &[f32],
    width: usize,
    height: usize,
    dst: &mut [f32],
    stride_floats: usize,
) -> Result<(), At<RestoreError>> {
    let row_floats = width
        .checked_mul(3)
        .ok_or_else(|| at!(RestoreError::InvalidInput("RGB f32 row width overflow")))?;
    if stride_floats < row_floats {
        return Err(at!(RestoreError::InvalidInput(
            "RGB f32 destination stride smaller than width * 3",
        )));
    }
    let needed = if height == 0 {
        0
    } else {
        (height - 1)
            .checked_mul(stride_floats)
            .and_then(|n| n.checked_add(row_floats))
            .ok_or_else(|| {
                at!(RestoreError::InvalidInput(
                    "RGB f32 destination size overflow"
                ))
            })?
    };
    if dst.len() < needed {
        return Err(at!(RestoreError::InvalidInput(
            "RGB f32 destination buffer too small for dimensions and stride",
        )));
    }
    let plane = width * height;
    let (r_plane, rest) = planes.split_at(plane);
    let (g_plane, b_plane) = rest.split_at(plane);
    for y in 0..height {
        let row = &mut dst[y * stride_floats..y * stride_floats + row_floats];
        let p_off = y * width;
        for x in 0..width {
            row[x * 3] = r_plane[p_off + x];
            row[x * 3 + 1] = g_plane[p_off + x];
            row[x * 3 + 2] = b_plane[p_off + x];
        }
    }
    Ok(())
}

fn write_planar_to_pixel_view(
    planes: &[f32],
    width: usize,
    height: usize,
    dst: &mut zenpixels::PixelViewMut<'_>,
) -> Result<(), At<RestoreError>> {
    if dst.width() as usize != width || dst.height() as usize != height {
        return Err(at!(RestoreError::InvalidInput(
            "destination PixelViewMut dimensions do not match restored image",
        )));
    }
    let layout = dst.format().layout();
    let plane = width * height;
    let (r_plane, rest) = planes.split_at(plane);
    let (g_plane, b_plane) = rest.split_at(plane);
    if layout == zenpixels::SampleLayout::RGB8 {
        for y in 0..height {
            let row = dst.row_mut(y as u32);
            let p_off = y * width;
            for x in 0..width {
                row[x * 3] = (r_plane[p_off + x] * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                row[x * 3 + 1] = (g_plane[p_off + x] * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                row[x * 3 + 2] = (b_plane[p_off + x] * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            }
        }
        Ok(())
    } else if layout == zenpixels::SampleLayout::RGBF32 {
        for y in 0..height {
            let row = dst.row_mut(y as u32);
            let p_off = y * width;
            for (x, px_bytes) in row.as_chunks_mut::<12>().0.iter_mut().enumerate() {
                px_bytes[0..4].copy_from_slice(&r_plane[p_off + x].to_ne_bytes());
                px_bytes[4..8].copy_from_slice(&g_plane[p_off + x].to_ne_bytes());
                px_bytes[8..12].copy_from_slice(&b_plane[p_off + x].to_ne_bytes());
            }
        }
        Ok(())
    } else {
        Err(at!(RestoreError::UnsupportedPixels(
            "destination PixelViewMut layout must be SampleLayout::RGB8 or SampleLayout::RGBF32",
        )))
    }
}

/// Borrowed planar f32 pixels (`[3, height, width]` in `0.0..=1.0`) backed by a
/// [`RepairWorkspace`] or [`Pixels`].
///
/// Samples remain in the JPEG's coding RGB space prior to ICC profile
/// conversion; callers using the `zenpixels` helpers should attach or preserve
/// color context on the codec side.
#[derive(Clone, Copy, Debug)]
pub struct PixelsRef<'a> {
    planes: &'a [f32],
    width: u32,
    height: u32,
}

impl<'a> PixelsRef<'a> {
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Planar f32, three planes of `width * height`, values in `0.0..=1.0`.
    #[must_use]
    pub const fn planes(&self) -> &'a [f32] {
        self.planes
    }

    /// Fallibly allocate tightly packed interleaved `f32` RGB (`width * height * 3`).
    pub fn try_to_rgb_f32(&self) -> Result<Vec<f32>, At<RestoreError>> {
        let (w, h) = (self.width as usize, self.height as usize);
        let len = w
            .checked_mul(h)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| at!(RestoreError::InvalidInput("RGB f32 size overflow")))?;
        let mut out = Vec::new();
        out.try_reserve_exact(len).map_err(|_| {
            at!(RestoreError::OutOfMemory {
                requested: len.saturating_mul(core::mem::size_of::<f32>()),
            })
        })?;
        out.resize(len, 0.0);
        write_planar_to_rgb_f32_strided(self.planes, w, h, &mut out, w * 3)?;
        Ok(out)
    }

    /// Allocate tightly packed interleaved `f32` RGB (`width * height * 3`).
    #[must_use]
    pub fn to_rgb_f32(&self) -> Vec<f32> {
        self.try_to_rgb_f32()
            .expect("RGB f32 output buffer allocation failed")
    }

    /// Fallibly allocate tightly packed interleaved 8-bit RGB (`width * height * 3`).
    pub fn try_to_rgb8(&self) -> Result<Vec<u8>, At<RestoreError>> {
        let (w, h) = (self.width as usize, self.height as usize);
        let len = w
            .checked_mul(h)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| at!(RestoreError::InvalidInput("RGB8 size overflow")))?;
        let mut out = Vec::new();
        out.try_reserve_exact(len)
            .map_err(|_| at!(RestoreError::OutOfMemory { requested: len }))?;
        out.resize(len, 0);
        write_planar_to_rgb8_strided(self.planes, w, h, &mut out, w * 3)?;
        Ok(out)
    }

    /// Allocate tightly packed interleaved 8-bit RGB (`width * height * 3`).
    #[must_use]
    pub fn to_rgb8(&self) -> Vec<u8> {
        self.try_to_rgb8()
            .expect("RGB8 output buffer allocation failed")
    }

    /// Write interleaved 8-bit RGB into caller-owned strided storage with zero
    /// heap allocations. Row padding bytes (`width * 3 .. stride_bytes`) are
    /// left untouched.
    pub fn write_rgb8_strided(
        &self,
        dst: &mut [u8],
        stride_bytes: usize,
    ) -> Result<(), At<RestoreError>> {
        write_planar_to_rgb8_strided(
            self.planes,
            self.width as usize,
            self.height as usize,
            dst,
            stride_bytes,
        )
        .at()
    }

    /// Write interleaved `f32` RGB into caller-owned strided storage
    /// (`stride_floats >= width * 3`) with zero heap allocations.
    pub fn write_rgb_f32_strided(
        &self,
        dst: &mut [f32],
        stride_floats: usize,
    ) -> Result<(), At<RestoreError>> {
        write_planar_to_rgb_f32_strided(
            self.planes,
            self.width as usize,
            self.height as usize,
            dst,
            stride_floats,
        )
        .at()
    }

    /// Write interleaved RGB (`SampleLayout::RGB8` or `SampleLayout::RGBF32`)
    /// directly into a caller-owned [`zenpixels::PixelViewMut`] with zero heap
    /// allocations, preserving any row-stride padding.
    pub fn write_pixel_view(
        &self,
        dst: &mut zenpixels::PixelViewMut<'_>,
    ) -> Result<(), At<RestoreError>> {
        write_planar_to_pixel_view(self.planes, self.width as usize, self.height as usize, dst).at()
    }

    /// Allocate an owned [`zenpixels::PixelBuf`] tagged with
    /// [`CODING_RGB8`](crate::source::CODING_RGB8) (`ColorSpace::Untagged`, coding RGB).
    pub fn to_pixel_buf_rgb8(&self) -> Result<zenpixels::PixelBuf, At<RestoreError>> {
        let mut buf = zenpixels::PixelBuf::new_raw_zeroed(
            self.width,
            self.height,
            crate::source::CODING_RGB8.clone(),
        )
        .map_err(|e| {
            at!(RestoreError::OutOfMemory {
                requested: (self.width as usize)
                    .saturating_mul(self.height as usize)
                    .saturating_mul(3),
            })
            .at_string(move || format!("zenpixels RGB8 allocation: {e}"))
        })?;
        {
            let mut view = buf.as_view_mut();
            write_planar_to_pixel_view(
                self.planes,
                self.width as usize,
                self.height as usize,
                &mut view,
            )?;
        }
        Ok(buf)
    }

    /// Allocate an owned [`zenpixels::PixelBuf`] tagged with
    /// [`CODING_RGBF32`](crate::source::CODING_RGBF32) (`ColorSpace::Untagged`, coding RGB).
    pub fn to_pixel_buf_rgb_f32(&self) -> Result<zenpixels::PixelBuf, At<RestoreError>> {
        let mut buf = zenpixels::PixelBuf::new_raw_zeroed(
            self.width,
            self.height,
            crate::source::CODING_RGBF32.clone(),
        )
        .map_err(|e| {
            at!(RestoreError::OutOfMemory {
                requested: (self.width as usize)
                    .saturating_mul(self.height as usize)
                    .saturating_mul(12),
            })
            .at_string(move || format!("zenpixels RGBF32 allocation: {e}"))
        })?;
        {
            let mut view = buf.as_view_mut();
            write_planar_to_pixel_view(
                self.planes,
                self.width as usize,
                self.height as usize,
                &mut view,
            )?;
        }
        Ok(buf)
    }
}

/// Owned planar f32 pixels (`[3, height, width]` in `0.0..=1.0`, coding RGB).
#[derive(Clone, Debug)]
pub struct Pixels {
    planes: Vec<f32>,
    width: u32,
    height: u32,
}

impl Pixels {
    /// Borrow these pixels as a [`PixelsRef`].
    #[must_use]
    pub fn as_pixels_ref(&self) -> PixelsRef<'_> {
        PixelsRef {
            planes: &self.planes,
            width: self.width,
            height: self.height,
        }
    }

    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Planar f32, three planes of `width * height`, values in `0.0..=1.0`.
    #[must_use]
    pub fn planes(&self) -> &[f32] {
        &self.planes
    }

    /// Consume and return the underlying planar `Vec<f32>` (`[3, height, width]`)
    /// with zero allocation.
    #[must_use]
    pub fn into_planes(self) -> Vec<f32> {
        self.planes
    }

    /// Fallibly allocate tightly packed interleaved `f32` RGB (`width * height * 3`).
    pub fn try_to_rgb_f32(&self) -> Result<Vec<f32>, At<RestoreError>> {
        self.as_pixels_ref().try_to_rgb_f32()
    }

    /// Allocate tightly packed interleaved `f32` RGB (`width * height * 3`).
    #[must_use]
    pub fn to_rgb_f32(&self) -> Vec<f32> {
        self.as_pixels_ref().to_rgb_f32()
    }

    /// Fallibly allocate tightly packed interleaved 8-bit RGB (`width * height * 3`).
    pub fn try_to_rgb8(&self) -> Result<Vec<u8>, At<RestoreError>> {
        self.as_pixels_ref().try_to_rgb8()
    }

    /// Interleaved 8-bit RGB.
    #[must_use]
    pub fn to_rgb8(&self) -> Vec<u8> {
        self.as_pixels_ref().to_rgb8()
    }

    /// Write interleaved 8-bit RGB into caller-owned strided storage with zero
    /// heap allocations.
    pub fn write_rgb8_strided(
        &self,
        dst: &mut [u8],
        stride_bytes: usize,
    ) -> Result<(), At<RestoreError>> {
        self.as_pixels_ref()
            .write_rgb8_strided(dst, stride_bytes)
            .at()
    }

    /// Write interleaved `f32` RGB into caller-owned strided storage with zero
    /// heap allocations.
    pub fn write_rgb_f32_strided(
        &self,
        dst: &mut [f32],
        stride_floats: usize,
    ) -> Result<(), At<RestoreError>> {
        self.as_pixels_ref()
            .write_rgb_f32_strided(dst, stride_floats)
            .at()
    }

    /// Write interleaved RGB (`SampleLayout::RGB8` or `SampleLayout::RGBF32`)
    /// directly into a caller-owned [`zenpixels::PixelViewMut`] with zero heap
    /// allocations.
    pub fn write_pixel_view(
        &self,
        dst: &mut zenpixels::PixelViewMut<'_>,
    ) -> Result<(), At<RestoreError>> {
        self.as_pixels_ref().write_pixel_view(dst).at()
    }

    /// Allocate an owned [`zenpixels::PixelBuf`] tagged with
    /// [`CODING_RGB8`](crate::source::CODING_RGB8).
    pub fn to_pixel_buf_rgb8(&self) -> Result<zenpixels::PixelBuf, At<RestoreError>> {
        self.as_pixels_ref().to_pixel_buf_rgb8()
    }

    /// Allocate an owned [`zenpixels::PixelBuf`] tagged with
    /// [`CODING_RGBF32`](crate::source::CODING_RGBF32).
    pub fn to_pixel_buf_rgb_f32(&self) -> Result<zenpixels::PixelBuf, At<RestoreError>> {
        self.as_pixels_ref().to_pixel_buf_rgb_f32()
    }
}

/// Coefficient-domain content class used by the calibrated routing curves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Content {
    Graphic,
    Photographic,
}

fn classify_coefficients_view_at(
    coeffs: &crate::source::CoefficientsView<'_>,
    threshold: f32,
) -> Option<Content> {
    let luma = coeffs.first()?;
    let nblocks = luma.coeffs().len() / 64;
    if nblocks == 0 {
        return None;
    }
    let zero_ac = luma.coeffs()[..nblocks * 64]
        .as_chunks::<64>()
        .0
        .iter()
        .filter(|b| b[1..].iter().all(|&c| c == 0))
        .count();
    Some(if zero_ac as f32 / nblocks as f32 >= threshold {
        Content::Graphic
    } else {
        Content::Photographic
    })
}

pub(crate) fn estimate_gain_for(probe: &crate::source::JpegInfo, content: Option<Content>) -> f32 {
    estimate_gain_with_curves(
        probe,
        content,
        [
            G420,
            GRAPHIC420,
            PHOTO420,
            G444,
            GRAPHIC444,
            PHOTO444,
            DIST420,
            GRAPHIC_DIST420,
            PHOTO_DIST420,
            DIST444,
            GRAPHIC_DIST444,
            PHOTO_DIST444,
            AQ_OFF_DELTA_420,
            AQ_OFF_DELTA_444,
        ],
    )
}

pub(crate) fn estimate_gain_with_curves(
    probe: &crate::source::JpegInfo,
    content: Option<Content>,
    curves: [&[(f32, f32)]; 14],
) -> f32 {
    let full = crate::chroma_full_of(probe) == Some(true);
    let q = probe.quality();
    match q.scale {
        crate::source::QualityScale::ButteraugliDistance => {
            let idx = match (content, full) {
                (None, false) => 6,
                (Some(Content::Graphic), false) => 7,
                (Some(Content::Photographic), false) => 8,
                (None, true) => 9,
                (Some(Content::Graphic), true) => 10,
                (Some(Content::Photographic), true) => 11,
            };
            let aq_delta = if probe.jpegli_aq_off() {
                lerp(curves[if full { 13 } else { 12 }], q.value)
            } else {
                0.0
            };
            lerp(curves[idx], q.value) + aq_delta
        }
        crate::source::QualityScale::IjgQuality | crate::source::QualityScale::MozjpegQuality => {
            let idx = match (content, full) {
                (None, false) => 0,
                (Some(Content::Graphic), false) => 1,
                (Some(Content::Photographic), false) => 2,
                (None, true) => 3,
                (Some(Content::Graphic), true) => 4,
                (Some(Content::Photographic), true) => 5,
            };
            lerp(curves[idx], q.value)
        }
        _ => 0.0,
    }
}

/// Linear interpolation over an ascending table, clamped at both ends.
pub(crate) fn lerp(pts: &[(f32, f32)], x: f32) -> f32 {
    if x <= pts[0].0 {
        return pts[0].1;
    }
    for w in pts.windows(2) {
        let ((x0, y0), (x1, y1)) = (w[0], w[1]);
        if x <= x1 {
            let t = if x1 > x0 { (x - x0) / (x1 - x0) } else { 0.0 };
            return y0 + t * (y1 - y0);
        }
    }
    pts[pts.len() - 1].1
}

/// When to spend cycles on restoration.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Routing {
    /// Restore whenever the near-pristine gate allows it.
    Always,
    /// Never restore; return the plain decode (`SkipReason::Disabled`).
    Never,
    /// Restore when the header + coefficient estimate reaches `min_gain` SSIM2
    /// and the near-pristine gate permits it.
    #[non_exhaustive]
    Auto { min_gain: f32 },
    /// Learned decoded-pixel + coefficient router over native-resolution
    /// analysis windows (`zenanalyze`). Only available when the
    /// `smart-jpeg-restoration` feature is enabled.
    #[cfg(feature = "smart-jpeg-restoration")]
    Smart,
}

impl Routing {
    /// Construct [`Routing::Auto`] with an explicit minimum expected SSIM2 gain.
    #[must_use]
    pub const fn auto(min_gain: f32) -> Self {
        Self::Auto { min_gain }
    }
}

impl Default for Routing {
    /// Header/coefficient [`Routing::Auto`] at 0.25 SSIM2.
    fn default() -> Self {
        Routing::Auto { min_gain: 0.25 }
    }
}

/// Per-image restoration choices shared by codec and direct engine callers.
///
/// Leaving `budget`, `routing`, `parallelism`, or `limits` unset inherits the
/// [`Restorer`]'s own defaults (for example, a Quality-only bundle defaults to
/// [`Budget::Quality`]).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Options {
    intent: Intent,
    budget: Option<Budget>,
    require_projection: bool,
    routing: Option<Routing>,
    parallelism: Option<Parallelism>,
    limits: Option<Limits>,
}

impl Options {
    /// Construct default options (inherits restorer's default tier and routing).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            intent: Intent::Fidelity,
            budget: None,
            require_projection: false,
            routing: None,
            parallelism: None,
            limits: None,
        }
    }

    /// Set the requested quality/coverage tradeoff.
    #[must_use]
    pub fn intent(mut self, value: Intent) -> Self {
        self.intent = value;
        self
    }

    /// Explicitly select a model compute tier instead of the restorer's default.
    #[must_use]
    pub fn budget(mut self, value: Budget) -> Self {
        self.budget = Some(value);
        self
    }

    /// Return [`Outcome::Unchanged`] if 3-component DCT coefficient projection
    /// cannot be applied.
    #[must_use]
    pub fn require_projection(mut self, value: bool) -> Self {
        self.require_projection = value;
        self
    }

    /// Override routing explicitly.
    #[must_use]
    pub fn routing(mut self, value: Routing) -> Self {
        self.routing = Some(value);
        self
    }

    /// Select the learned decoded-pixel + coefficient router ([`Routing::Smart`]).
    #[cfg(feature = "smart-jpeg-restoration")]
    #[must_use]
    pub fn smart_routing(mut self) -> Self {
        self.routing = Some(Routing::Smart);
        self
    }

    /// Configure worker parallelism.
    #[must_use]
    pub fn parallelism(mut self, value: Parallelism) -> Self {
        self.parallelism = Some(value);
        self
    }

    /// Enforce memory, pixel, and worker thread bounds.
    #[must_use]
    pub fn limits(mut self, value: Limits) -> Self {
        self.limits = Some(value);
        self
    }

    #[must_use]
    pub const fn get_intent(&self) -> Intent {
        self.intent
    }

    #[must_use]
    pub const fn get_budget(&self) -> Option<Budget> {
        self.budget
    }

    #[must_use]
    pub const fn get_require_projection(&self) -> bool {
        self.require_projection
    }

    #[must_use]
    pub const fn get_routing(&self) -> Option<Routing> {
        self.routing
    }

    #[must_use]
    pub const fn get_parallelism(&self) -> Option<Parallelism> {
        self.parallelism
    }

    #[must_use]
    pub const fn get_limits(&self) -> Option<Limits> {
        self.limits
    }
}

struct LoadedTier {
    model: crate::micro::adopted::AdoptedModel,
    /// True when this tier carries uncalibrated raw weights (mode-0 manual policy).
    uncalibrated: bool,
    #[cfg(feature = "model-loader")]
    policy: Option<Arc<crate::model_file::RuntimePolicy>>,
}

/// A reusable JPEG artifact restorer. Build once, reuse across many images.
///
/// Holds one calibrated or manual ×1 model per [`Budget`] tier. Requesting a
/// tier that was not loaded returns [`RestoreError::TierNotLoaded`] rather
/// than silently downgrading.
pub struct Restorer {
    realtime: Option<LoadedTier>,
    quality: Option<LoadedTier>,
    default_budget: Budget,
}

impl fmt::Debug for Restorer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Restorer")
            .field("has_realtime", &self.realtime.is_some())
            .field("has_quality", &self.quality.is_some())
            .field("default_budget", &self.default_budget)
            .finish_non_exhaustive()
    }
}

impl Default for Restorer {
    fn default() -> Self {
        Self::new()
    }
}

impl Restorer {
    /// An empty restorer; load tiers with [`Restorer::with_bundle`] (under
    /// `model-loader`) or start from [`Restorer::fast_jpeg`] (under
    /// `fast-jpeg-restoration`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            realtime: None,
            quality: None,
            default_budget: Budget::Realtime,
        }
    }

    /// Construct a reusable restorer loaded with the embedded 86 KiB realtime
    /// ×1 JPEG restoration weights (`canon4`) on [`Budget::Realtime`].
    ///
    /// Requires the `fast-jpeg-restoration` feature.
    #[cfg(feature = "fast-jpeg-restoration")]
    #[must_use]
    pub fn fast_jpeg() -> Self {
        let weights = crate::micro::decode_all_f16(crate::micro::FAST_JPEG_WEIGHTS_F16);
        let model = crate::micro::adopted::AdoptedModel::load_compact(&weights, 24, 8, 1)
            .expect("embedded fast JPEG restoration weights are valid");
        Self {
            realtime: Some(LoadedTier {
                model,
                uncalibrated: false,
                #[cfg(feature = "model-loader")]
                policy: None,
            }),
            quality: None,
            default_budget: Budget::Realtime,
        }
    }

    /// Attach a validated ×1 `.zensr` [`ModelBundle`](crate::ModelBundle) to
    /// its declared [`Budget`] tier, preserving its weight-bound calibration.
    ///
    /// Multiple bundles (e.g. Realtime + Quality) can be combined on one
    /// `Restorer`. If this is the first tier loaded, it becomes the restorer's
    /// default budget.
    #[cfg(feature = "model-loader")]
    pub fn with_bundle(mut self, bundle: crate::ModelBundle) -> Result<Self, At<RestoreError>> {
        let (model, budget, policy) = bundle.into_restorer_parts()?;
        let had_any = self.realtime.is_some() || self.quality.is_some();
        let entry = LoadedTier {
            model,
            uncalibrated: policy.mode == 0,
            policy: Some(policy),
        };
        match budget {
            Budget::Realtime => self.realtime = Some(entry),
            Budget::Quality => self.quality = Some(entry),
        }
        if !had_any {
            self.default_budget = budget;
        }
        Ok(self)
    }

    /// Load an uncalibrated raw ×1 model onto `tier` (unstable; requires `__internals`).
    ///
    /// Enforces manual mode (`Routing::Always` or `Routing::Never`) so foreign
    /// weights never silently inherit `canon4` routing curves.
    #[cfg(feature = "__internals")]
    #[doc(hidden)]
    pub fn with_uncalibrated_tier(
        mut self,
        tier: Budget,
        model: crate::micro::adopted::AdoptedModel,
    ) -> Result<Self, At<RestoreError>> {
        if model.scale() != 1 {
            return Err(at!(RestoreError::UnsupportedModel(
                "JPEG restoration requires a x1 model",
            )));
        }
        let had_any = self.realtime.is_some() || self.quality.is_some();
        let entry = LoadedTier {
            model,
            uncalibrated: true,
            #[cfg(feature = "model-loader")]
            policy: None,
        };
        match tier {
            Budget::Realtime => self.realtime = Some(entry),
            Budget::Quality => self.quality = Some(entry),
        }
        if !had_any {
            self.default_budget = tier;
        }
        Ok(self)
    }

    #[cfg(feature = "model-loader")]
    pub(crate) fn from_bundle(
        model: crate::micro::adopted::AdoptedModel,
        budget: Budget,
        policy: Arc<crate::model_file::RuntimePolicy>,
    ) -> Self {
        let entry = LoadedTier {
            model,
            uncalibrated: policy.mode == 0,
            policy: Some(policy),
        };
        let mut r = Self::new();
        match budget {
            Budget::Realtime => r.realtime = Some(entry),
            Budget::Quality => r.quality = Some(entry),
        }
        r.default_budget = budget;
        r
    }

    fn tier(&self, b: Budget) -> Option<&LoadedTier> {
        match b {
            Budget::Realtime => self.realtime.as_ref(),
            Budget::Quality => self.quality.as_ref(),
        }
    }

    #[cfg(feature = "upscale-core")]
    pub(crate) fn is_tier_uncalibrated(&self, budget: Option<Budget>) -> bool {
        self.tier(budget.unwrap_or(self.default_budget))
            .is_some_and(|t| t.uncalibrated)
    }

    /// The default [`Budget`] tier selected when [`Options::budget`] is not set.
    #[must_use]
    pub const fn default_budget(&self) -> Budget {
        self.default_budget
    }

    /// Estimate `zensr`-owned peak working-set memory and effective thread count
    /// for restoring `info` with `options`.
    pub fn estimate(
        &self,
        info: &crate::source::JpegInfo,
        options: &Options,
    ) -> Result<ResourceEstimate, At<RestoreError>> {
        let dims = info.dimensions();
        if dims.width == 0 || dims.height == 0 {
            return Err(at!(RestoreError::InvalidInput(
                "image dimensions must be non-zero",
            )));
        }
        let pixels = u64::from(dims.width) * u64::from(dims.height);
        let plane_bytes = pixels
            .checked_mul(12)
            .ok_or_else(|| at!(RestoreError::InvalidInput("frame buffer overflow")))?;

        let budget = options.budget.unwrap_or(self.default_budget);
        let Some(loaded) = self.tier(budget) else {
            return Err(at!(RestoreError::TierNotLoaded));
        };
        let limits = options.limits.unwrap_or_default();
        let par = limits.clamp_parallelism(options.parallelism.unwrap_or_default());
        let req_threads = par.resolve();

        #[cfg(feature = "model-loader")]
        let explicit_tile = loaded.policy.as_deref().map_or(0, |p| p.tile);
        #[cfg(not(feature = "model-loader"))]
        let explicit_tile = 0usize;

        let (w, h) = (dims.width as usize, dims.height as usize);
        let tile = loaded
            .model
            .plan_tile_size(h, w, req_threads, explicit_tile)?;
        let tiles = w.div_ceil(tile) * h.div_ceil(tile);
        let threads = req_threads.min(tiles.max(1));
        let halo = loaded.model.halo();
        let eh = h.min(tile).saturating_add(2 * halo);
        let ew = w.min(tile).saturating_add(2 * halo);
        let per_tile = loaded
            .model
            .scratch_bytes_for_tile(eh, ew, tiles > 1)
            .ok_or_else(|| at!(RestoreError::InvalidInput("tile scratch overflow")))?;
        let model_scratch = per_tile
            .checked_mul(threads as u64)
            .ok_or_else(|| at!(RestoreError::InvalidInput("scratch size overflow")))?;
        // Guard scratch (~5 f32/px) + 4:2:0 chroma scratch (~2 f32/px)
        let aux_scratch = pixels.saturating_mul(28);
        let scratch_bytes = model_scratch.saturating_add(aux_scratch);
        // Two full-frame f32 planar buffers (buf_a + buf_b) + scratch
        let peak_bytes = plane_bytes.saturating_mul(2).saturating_add(scratch_bytes);
        Ok(ResourceEstimate {
            peak_bytes,
            scratch_bytes,
            threads,
        })
    }

    /// Pre-allocate a [`RepairWorkspace`] sized for frames up to
    /// `max_width × max_height` on `budget` using the model's real tile planner.
    pub fn workspace(
        &self,
        budget: Budget,
        max_width: u32,
        max_height: u32,
    ) -> Result<RepairWorkspace, At<RestoreError>> {
        if max_width == 0 || max_height == 0 {
            return Err(at!(RestoreError::InvalidInput(
                "workspace dimensions must be non-zero",
            )));
        }
        let loaded = self
            .tier(budget)
            .ok_or_else(|| at!(RestoreError::TierNotLoaded))?;
        #[cfg(feature = "model-loader")]
        let explicit_tile = loaded.policy.as_deref().map_or(0, |p| p.tile);
        #[cfg(not(feature = "model-loader"))]
        let explicit_tile = 0usize;

        let (w, h) = (max_width as usize, max_height as usize);
        let tile = loaded.model.plan_tile_size(h, w, 1, explicit_tile)?;
        let tile_h = h.min(tile);
        let tile_w = w.min(tile);
        let plane = w
            .checked_mul(h)
            .ok_or_else(|| at!(RestoreError::InvalidInput("workspace dimensions overflow")))?;
        let total = 3usize
            .checked_mul(plane)
            .ok_or_else(|| at!(RestoreError::InvalidInput("workspace buffer overflow")))?;

        let mut ws = RepairWorkspace::new();
        ws.model_ws = crate::micro::adopted::ModelWorkspace::try_with_tile_capacity(
            &loaded.model,
            tile_h,
            tile_w,
        )?;
        ws.guard_scratch = crate::micro::guards::GuardScratch::with_capacity(h, w);
        ws.chroma_scratch = crate::micro::consist::ChromaScratch::with_capacity(
            w.div_ceil(16) * 8,
            h.div_ceil(16) * 8,
        );
        ws.buf_a.try_reserve(total).map_err(|_| {
            at!(RestoreError::OutOfMemory {
                requested: total.saturating_mul(core::mem::size_of::<f32>()),
            })
        })?;
        ws.buf_b.try_reserve(total).map_err(|_| {
            at!(RestoreError::OutOfMemory {
                requested: total.saturating_mul(core::mem::size_of::<f32>()),
            })
        })?;
        Ok(ws)
    }

    /// Begin a restoration request.
    #[must_use]
    pub fn restore<'r, 's>(
        &'r self,
        source: &'r mut (dyn crate::source::Source + 's),
    ) -> Request<'r, 's> {
        Request {
            restorer: self,
            source,
            intent: Intent::Fidelity,
            budget: None,
            routing: None,
            require_projection: false,
            parallelism: Parallelism::Single,
            limits: Limits::default(),
            cancel: Cancel::Pulse(&NoPulse),
            #[cfg(feature = "smart-jpeg-restoration")]
            inbound_offers: crate::decoded_router::InboundOffers::None,
        }
    }
}

/// Reusable scratch buffers for zero-allocation steady-state single-threaded
/// restoration via [`Request::run_into_workspace`].
///
/// Create lazily with [`RepairWorkspace::new`] or pre-size for a known maximum
/// frame with [`Restorer::workspace`].
#[derive(Debug)]
pub struct RepairWorkspace {
    pub(crate) model_ws: crate::micro::adopted::ModelWorkspace,
    pub(crate) guard_scratch: crate::micro::guards::GuardScratch,
    pub(crate) chroma_scratch: crate::micro::consist::ChromaScratch,
    #[cfg(feature = "smart-jpeg-restoration")]
    pub(crate) router_scratch: crate::decoded_router::DecodedRouterScratch,
    pub(crate) buf_a: Vec<f32>,
    pub(crate) buf_b: Vec<f32>,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) restore_report: crate::RestoreReport,
    pub(crate) api_report: Report,
}

impl RepairWorkspace {
    /// Create an empty workspace whose buffers grow lazily on first use and are
    /// reused across subsequent frames without reallocation.
    #[must_use]
    pub fn new() -> Self {
        Self {
            model_ws: crate::micro::adopted::ModelWorkspace::new(),
            guard_scratch: crate::micro::guards::GuardScratch::new(),
            chroma_scratch: crate::micro::consist::ChromaScratch::new(),
            #[cfg(feature = "smart-jpeg-restoration")]
            router_scratch: crate::decoded_router::DecodedRouterScratch::default(),
            buf_a: Vec::new(),
            buf_b: Vec::new(),
            width: 0,
            height: 0,
            restore_report: crate::RestoreReport::default(),
            api_report: Report::default(),
        }
    }
}

impl Default for RepairWorkspace {
    fn default() -> Self {
        Self::new()
    }
}

/// Borrowed outcome of [`Request::run_into_workspace`], referencing pixels and
/// provenance metadata stored inside the caller's [`RepairWorkspace`].
#[derive(Debug)]
pub enum WorkspaceOutcome<'a> {
    /// Policy determined restoration would not help, or could not be applied
    /// safely. `pixels` is always the plain decode (`report.deblocked == false`).
    #[non_exhaustive]
    Unchanged {
        pixels: PixelsRef<'a>,
        why: SkipReason,
        report: &'a Report,
        #[cfg(feature = "smart-jpeg-restoration")]
        analysis_offers: &'a [WindowOffer],
    },
    /// Restoration applied.
    #[non_exhaustive]
    Restored {
        pixels: PixelsRef<'a>,
        consistency: Consistency,
        report: &'a Report,
        #[cfg(feature = "smart-jpeg-restoration")]
        analysis_offers: &'a [WindowOffer],
    },
}

impl<'a> WorkspaceOutcome<'a> {
    /// True when restoration ran (`WorkspaceOutcome::Restored`).
    #[must_use]
    pub fn applied(&self) -> bool {
        matches!(self, Self::Restored { .. })
    }

    /// Typed outcome status (`Status::Restored` or `Status::Unchanged`).
    #[must_use]
    pub fn status(&self) -> Status {
        match *self {
            Self::Restored { consistency, .. } => Status::Restored(consistency),
            Self::Unchanged { why, .. } => Status::Unchanged(why),
        }
    }

    /// Borrow the decoded or restored planar pixels.
    #[must_use]
    pub fn pixels(&self) -> PixelsRef<'a> {
        match *self {
            Self::Unchanged { pixels, .. } | Self::Restored { pixels, .. } => pixels,
        }
    }

    /// Borrow the provenance and policy report.
    #[must_use]
    pub fn report(&self) -> &'a Report {
        match self {
            Self::Unchanged { report, .. } | Self::Restored { report, .. } => report,
        }
    }

    /// Borrow any `zenanalyze-api` [`WindowOffer`]s newly computed by `zensr`
    /// during [`Routing::Smart`], stored inside the caller's [`RepairWorkspace`].
    #[cfg(feature = "smart-jpeg-restoration")]
    #[must_use]
    pub fn analysis_offers(&self) -> &'a [WindowOffer] {
        match self {
            Self::Unchanged {
                analysis_offers, ..
            }
            | Self::Restored {
                analysis_offers, ..
            } => analysis_offers,
        }
    }

    /// Lightweight `Copy` summary snapshot.
    #[must_use]
    pub fn summary(&self) -> Summary {
        Summary {
            status: self.status(),
            report: *self.report(),
        }
    }

    /// Fallibly clone into an owned [`Outcome`].
    pub fn to_owned_outcome(&self) -> Result<Outcome, At<RestoreError>> {
        let src = self.pixels();
        let mut planes = Vec::new();
        planes.try_reserve_exact(src.planes.len()).map_err(|_| {
            at!(RestoreError::OutOfMemory {
                requested: src.planes.len().saturating_mul(core::mem::size_of::<f32>()),
            })
        })?;
        planes.extend_from_slice(src.planes);
        let pixels = Pixels {
            planes,
            width: src.width,
            height: src.height,
        };
        let report = *self.report();
        #[cfg(feature = "smart-jpeg-restoration")]
        let analysis_offers = self.analysis_offers().to_vec();
        Ok(match *self {
            Self::Unchanged { why, .. } => Outcome::Unchanged {
                pixels,
                why,
                report,
                #[cfg(feature = "smart-jpeg-restoration")]
                analysis_offers,
            },
            Self::Restored { consistency, .. } => Outcome::Restored {
                pixels,
                consistency,
                report,
                #[cfg(feature = "smart-jpeg-restoration")]
                analysis_offers,
            },
        })
    }
}

#[derive(Clone, Copy, Debug)]
enum OutcomeKind {
    Unchanged(SkipReason),
    Restored(Consistency),
}

#[derive(Clone, Copy)]
enum Cancel<'a> {
    Pulse(&'a dyn Pulse),
    Stop(&'a dyn Stop),
}

/// A pending JPEG restoration request.
pub struct Request<'r, 's> {
    restorer: &'r Restorer,
    source: &'r mut (dyn crate::source::Source + 's),
    intent: Intent,
    budget: Option<Budget>,
    routing: Option<Routing>,
    require_projection: bool,
    parallelism: Parallelism,
    limits: Limits,
    cancel: Cancel<'r>,
    #[cfg(feature = "smart-jpeg-restoration")]
    inbound_offers: crate::decoded_router::InboundOffers<'r>,
}

impl fmt::Debug for Request<'_, '_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Request")
            .field("restorer", self.restorer)
            .field("intent", &self.intent)
            .field("budget", &self.budget)
            .field("routing", &self.routing)
            .field("require_projection", &self.require_projection)
            .field("parallelism", &self.parallelism)
            .field("limits", &self.limits)
            .finish_non_exhaustive()
    }
}

impl<'r, 's> Request<'r, 's> {
    /// Apply per-image [`Options`]; only explicitly configured fields on
    /// `options` override earlier setters on this request.
    #[must_use]
    pub fn options(mut self, options: Options) -> Self {
        self.intent = options.intent;
        if let Some(b) = options.budget {
            self.budget = Some(b);
        }
        self.require_projection = options.require_projection;
        if let Some(r) = options.routing {
            self.routing = Some(r);
        }
        if let Some(p) = options.parallelism {
            self.parallelism = p;
        }
        if let Some(l) = options.limits {
            self.limits = l;
        }
        self
    }

    /// What to optimise for. Defaults to [`Intent::Fidelity`].
    #[must_use]
    pub fn intent(mut self, intent: Intent) -> Self {
        self.intent = intent;
        self
    }

    /// Compute budget tier. Defaults to the restorer's [`Restorer::default_budget`].
    #[must_use]
    pub fn budget(mut self, b: Budget) -> Self {
        self.budget = Some(b);
        self
    }

    /// Return [`Outcome::Unchanged`] if 3-component DCT coefficient projection
    /// cannot be applied.
    #[must_use]
    pub fn require_projection(mut self, on: bool) -> Self {
        self.require_projection = on;
        self
    }

    /// Override routing explicitly.
    ///
    /// By default, requests use calibrated header/coefficient [`Routing::Auto`]
    /// at 0.25 SSIM2 (or a mode-1 `.zensr` container's embedded router when loaded
    /// via `model-loader`). Enabling `smart-jpeg-restoration` never silently
    /// alters default routing on [`Restorer::fast_jpeg`].
    #[must_use]
    pub fn routing(mut self, r: Routing) -> Self {
        self.routing = Some(r);
        self
    }

    /// Opt in to learned decoded-pixel + coefficient routing ([`Routing::Smart`]).
    ///
    /// Requires the `smart-jpeg-restoration` feature.
    #[cfg(feature = "smart-jpeg-restoration")]
    #[must_use]
    pub fn smart_routing(mut self) -> Self {
        self.routing = Some(Routing::Smart);
        self
    }

    /// Supply a pre-computed `zenanalyze-api` offer for single-window images
    /// (`width <= 512 && height <= 512`) so [`Routing::Smart`] reuses it
    /// without re-scanning pixels.
    ///
    /// Ignored for images larger than 512 px on either axis; use
    /// [`Request::analysis_offers`] with explicit [`AnalysisWindow`]
    /// coordinates for larger images.
    #[cfg(feature = "smart-jpeg-restoration")]
    #[must_use]
    pub fn analysis_offer(mut self, offer: impl Into<AnalysisOfferRef<'r>>) -> Self {
        self.inbound_offers = crate::decoded_router::InboundOffers::Single(offer.into());
        self
    }

    /// Supply pre-computed `zenanalyze-api` offers keyed by native
    /// [`AnalysisWindow`] (see [`smart_routing_windows`] and
    /// [`smart_routing_request`]).
    #[cfg(feature = "smart-jpeg-restoration")]
    #[must_use]
    pub fn analysis_offers(mut self, offers: &'r [WindowOfferRef<'r>]) -> Self {
        self.inbound_offers = crate::decoded_router::InboundOffers::Windows(offers);
        self
    }

    /// Configure worker parallelism. Defaults to [`Parallelism::Single`].
    #[must_use]
    pub fn parallelism(mut self, parallelism: Parallelism) -> Self {
        self.parallelism = parallelism;
        self
    }

    /// Enforce memory, pixel count, and worker thread bounds before allocation.
    #[must_use]
    pub fn limits(mut self, limits: Limits) -> Self {
        self.limits = limits;
        self
    }

    /// Attach a `how-far` [`Pulse`] for cooperative cancellation and per-tile
    /// progress reporting.
    #[must_use]
    pub fn pulse(mut self, pulse: &'r dyn Pulse) -> Self {
        self.cancel = Cancel::Pulse(pulse);
        self
    }

    /// Attach a [`Stop`] token for cooperative cancellation without progress
    /// reporting.
    #[must_use]
    pub fn stop(mut self, stop: &'r dyn Stop) -> Self {
        self.cancel = Cancel::Stop(stop);
        self
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_with_cancel(
        restorer: &Restorer,
        prepared: &mut dyn crate::source::Source,
        intent: Intent,
        budget: Budget,
        routing_override: Option<Routing>,
        require_projection: bool,
        parallelism: Parallelism,
        limits: Limits,
        ws: &mut RepairWorkspace,
        cancel: Cancel<'_>,
        #[cfg(feature = "smart-jpeg-restoration")]
        inbound_offers: crate::decoded_router::InboundOffers<'_>,
    ) -> Result<OutcomeKind, At<RestoreError>> {
        match cancel {
            Cancel::Pulse(pulse) => Self::execute_into_workspace(
                restorer,
                prepared,
                intent,
                budget,
                routing_override,
                require_projection,
                parallelism,
                limits,
                ws,
                pulse,
                #[cfg(feature = "smart-jpeg-restoration")]
                inbound_offers,
            ),
            Cancel::Stop(stop) => {
                let pulse = StopOnly::borrowed(stop);
                Self::execute_into_workspace(
                    restorer,
                    prepared,
                    intent,
                    budget,
                    routing_override,
                    require_projection,
                    parallelism,
                    limits,
                    ws,
                    &pulse,
                    #[cfg(feature = "smart-jpeg-restoration")]
                    inbound_offers,
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_into_workspace(
        restorer: &Restorer,
        prepared: &mut dyn crate::source::Source,
        intent: Intent,
        budget: Budget,
        routing_override: Option<Routing>,
        require_projection: bool,
        parallelism: Parallelism,
        limits: Limits,
        ws: &mut RepairWorkspace,
        pulse: &dyn Pulse,
        #[cfg(feature = "smart-jpeg-restoration")]
        inbound_offers: crate::decoded_router::InboundOffers<'_>,
    ) -> Result<OutcomeKind, At<RestoreError>> {
        pulse.check().map_err(|r| at!(RestoreError::Stopped(r)))?;
        #[cfg(feature = "smart-jpeg-restoration")]
        ws.router_scratch.produced_offers.clear();

        if let Some(Routing::Auto { min_gain }) = routing_override
            && !min_gain.is_finite()
        {
            return Err(at!(RestoreError::InvalidInput(
                "Routing::Auto min_gain must be finite",
            )));
        }

        // Enforce pixel limit upfront before any decoding or allocation.
        let (num_components, dims, recorded, geometry_unavailable) = {
            let probe = prepared.info();
            let dims = probe.dimensions();
            if dims.width == 0 || dims.height == 0 {
                return Err(at!(RestoreError::InvalidInput(
                    "image dimensions must be non-zero",
                )));
            }
            limits.check_pixels(u64::from(dims.width) * u64::from(dims.height))?;
            (
                probe.num_components(),
                dims,
                crate::record::is_recorded(probe),
                crate::chroma_full_of(probe).is_none(),
            )
        };

        // Explicit `Routing::Never` bypasses model lookup & inference cleanly.
        if matches!(routing_override, Some(Routing::Never)) {
            let cfg = RestoreConfig::default().with_projection(Projection::Off);
            crate::restore_prepared_into(None, &cfg, true, prepared, ws, pulse).at()?;
            sync_report(ws);
            return Ok(OutcomeKind::Unchanged(SkipReason::Disabled));
        }

        // 4-component (CMYK/YCCK) or unsupported component counts return plain pixels untouched.
        if num_components != 1 && num_components != 3 {
            let cfg = RestoreConfig::default().with_projection(Projection::Off);
            crate::restore_prepared_into(None, &cfg, true, prepared, ws, pulse).at()?;
            sync_report(ws);
            return Ok(OutcomeKind::Unchanged(SkipReason::UnsupportedColorModel));
        }

        let loaded = restorer
            .tier(budget)
            .ok_or_else(|| at!(RestoreError::TierNotLoaded))?;
        let model = &loaded.model;

        #[cfg(feature = "model-loader")]
        let policy = loaded.policy.as_deref();
        let manual = loaded.uncalibrated;
        if manual && !matches!(routing_override, Some(Routing::Always | Routing::Never)) {
            return Err(at!(RestoreError::UnsupportedModel(
                "uncalibrated model requires explicit Routing::Always or Routing::Never",
            )));
        }

        // Enforce peak memory limit before heavy work.
        let eff_par = limits.clamp_parallelism(parallelism);
        let eff_threads = eff_par.resolve();
        if limits.max_bytes().is_some() {
            let est_opts = Options::new()
                .budget(budget)
                .parallelism(eff_par)
                .limits(limits);
            let est = restorer.estimate(prepared.info(), &est_opts)?;
            limits.check_bytes(est.peak_bytes)?;
        }
        let _ = dims;

        #[cfg(feature = "model-loader")]
        let default_min_gain = policy.map_or(0.25, |p| p.min_gain);
        #[cfg(not(feature = "model-loader"))]
        let default_min_gain = 0.25;

        #[cfg(feature = "model-loader")]
        let graphic_threshold = policy.map_or(GRAPHIC_ZERO_AC_THRESHOLD, |p| p.graphic_threshold);
        #[cfg(not(feature = "model-loader"))]
        let graphic_threshold = GRAPHIC_ZERO_AC_THRESHOLD;

        #[cfg(feature = "smart-jpeg-restoration")]
        let use_smart = match routing_override {
            Some(Routing::Smart) => {
                #[cfg(feature = "model-loader")]
                if let Some(p) = policy
                    && p.router.is_none()
                {
                    return Err(at!(RestoreError::UnsupportedModel(
                        "loaded model container has no calibrated smart router",
                    )));
                }
                true
            }
            None => {
                #[cfg(feature = "model-loader")]
                {
                    intent == Intent::Fidelity && policy.is_some_and(|p| p.mode == 1)
                }
                #[cfg(not(feature = "model-loader"))]
                {
                    false
                }
            }
            Some(_) => false,
        };

        let routing = routing_override.unwrap_or(Routing::Auto {
            min_gain: default_min_gain,
        });
        let needs_content = matches!(routing, Routing::Auto { .. }) || {
            #[cfg(feature = "smart-jpeg-restoration")]
            {
                use_smart
            }
            #[cfg(not(feature = "smart-jpeg-restoration"))]
            {
                false
            }
        };
        let content = if needs_content {
            prepared
                .prepare(crate::source::Needs::coefficients_only(), pulse)
                .at()?;
            prepared
                .coefficients_view()
                .at()?
                .as_ref()
                .and_then(|c| classify_coefficients_view_at(c, graphic_threshold))
        } else {
            None
        };
        let predicted = if manual {
            0.0
        } else {
            #[cfg(feature = "model-loader")]
            {
                policy.map_or_else(
                    || estimate_gain_for(prepared.info(), content),
                    |p| p.gain(prepared.info(), content),
                )
            }
            #[cfg(not(feature = "model-loader"))]
            {
                estimate_gain_for(prepared.info(), content)
            }
        };
        if !predicted.is_finite() {
            return Err(at!(RestoreError::UnsupportedModel(
                "non-finite calibrated gain estimate",
            )));
        }
        let skip = match routing {
            Routing::Always => false,
            Routing::Never => true,
            Routing::Auto { min_gain } => predicted < min_gain,
            #[cfg(feature = "smart-jpeg-restoration")]
            Routing::Smart => predicted < default_min_gain,
        };
        let learned = false;
        #[cfg(feature = "smart-jpeg-restoration")]
        let (predicted, skip, learned) = if use_smart {
            #[cfg(feature = "model-loader")]
            let smart_res = crate::decoded_router::for_source_prepared_with_policy_and_scratch(
                predicted,
                recorded,
                prepared,
                policy,
                inbound_offers,
                &mut ws.router_scratch,
                pulse,
            )
            .at()?;
            #[cfg(not(feature = "model-loader"))]
            let smart_res = crate::decoded_router::for_source_prepared_with_scratch(
                predicted,
                recorded,
                prepared,
                inbound_offers,
                &mut ws.router_scratch,
                pulse,
            )
            .at()?;
            match smart_res {
                Some(decision) => (decision.score() as f32, !decision.restore(), true),
                None => (predicted, skip, learned),
            }
        } else {
            let _ = (recorded, inbound_offers);
            (predicted, skip, learned)
        };
        #[cfg(not(feature = "smart-jpeg-restoration"))]
        let _ = recorded;

        let mut cfg = RestoreConfig::default()
            .with_threads(eff_threads)
            .with_high_q_identity(!learned && !manual)
            .with_projection(Projection::Auto);

        #[cfg(feature = "model-loader")]
        let conservative_margin = policy.map_or(6.0, |p| p.conservative_margin);
        #[cfg(not(feature = "model-loader"))]
        let conservative_margin = 6.0;
        cfg = cfg.with_high_q_margin(match intent {
            Intent::Fidelity => 0.0,
            Intent::Conservative => conservative_margin,
        });

        #[cfg(feature = "model-loader")]
        if let Some(policy) = policy {
            cfg.guard = policy.guard;
            cfg.tile = policy.tile;
            cfg.deblock_max_quality = policy.deblock_max_quality;
            cfg.model_gates = (policy.mode != 0).then_some(policy.gates);
            cfg.projection = Projection::Fixed(policy.projection(prepared.info()));
        }

        if skip {
            cfg = cfg.with_projection(Projection::Off);
        }
        crate::restore_prepared_into(
            Some(model),
            &cfg,
            skip || (require_projection && geometry_unavailable),
            prepared,
            ws,
            pulse,
        )
        .at()?;

        let consistency_unavailable =
            geometry_unavailable || ws.restore_report.projected_count != 3;
        let not_projected_reason = ws
            .restore_report
            .projection_failure
            .unwrap_or(NotProjected::ChromaGeometry);

        if require_projection
            && consistency_unavailable
            && !skip
            && !ws.restore_report.skipped_model_high_q
            && !geometry_unavailable
        {
            // Partial or missing projection cannot satisfy `require_projection(true)`.
            // Return plain decoded pixels, never restored pixels labeled Unchanged.
            let plain_cfg = RestoreConfig::default().with_projection(Projection::Off);
            crate::restore_prepared_into(None, &plain_cfg, true, prepared, ws, pulse).at()?;
            sync_report(ws);
            return Ok(OutcomeKind::Unchanged(SkipReason::ConsistencyUnavailable(
                not_projected_reason,
            )));
        }

        sync_report(ws);

        if skip {
            return Ok(OutcomeKind::Unchanged(SkipReason::NotWorthIt {
                estimated_gain: predicted,
            }));
        }
        if ws.restore_report.skipped_model_high_q {
            return Ok(OutcomeKind::Unchanged(SkipReason::NearPristine));
        }
        let consistency = if consistency_unavailable {
            Consistency::NotEnforced(not_projected_reason)
        } else {
            Consistency::Projected
        };
        if require_projection && let Consistency::NotEnforced(why) = consistency {
            return Ok(OutcomeKind::Unchanged(SkipReason::ConsistencyUnavailable(
                why,
            )));
        }
        Ok(OutcomeKind::Restored(consistency))
    }

    /// Execute into `ws`, returning borrowed planar pixels and report views
    /// without allocating an owned [`Outcome`].
    ///
    /// When `ws` is already warmed to the frame/tile dimensions (or constructed
    /// with [`Restorer::workspace`]), `parallelism == Parallelism::Single`,
    /// `Source` reuses its decode buffers, and (if [`Routing::Smart`]) pre-computed
    /// offers satisfy the windows, engine execution, guards, projection, and
    /// strided writers perform zero heap allocations.
    pub fn run_into_workspace<'w>(
        self,
        ws: &'w mut RepairWorkspace,
    ) -> Result<WorkspaceOutcome<'w>, At<RestoreError>> {
        let budget = self.budget.unwrap_or(self.restorer.default_budget);
        let kind = Self::execute_with_cancel(
            self.restorer,
            self.source,
            self.intent,
            budget,
            self.routing,
            self.require_projection,
            self.parallelism,
            self.limits,
            ws,
            self.cancel,
            #[cfg(feature = "smart-jpeg-restoration")]
            self.inbound_offers,
        )
        .at()?;
        let total = (ws.width as usize) * (ws.height as usize) * 3;
        let pixels = PixelsRef {
            planes: &ws.buf_a[..total],
            width: ws.width,
            height: ws.height,
        };
        let report = &ws.api_report;
        #[cfg(feature = "smart-jpeg-restoration")]
        let analysis_offers: &[WindowOffer] = &ws.router_scratch.produced_offers;
        Ok(match kind {
            OutcomeKind::Unchanged(why) => WorkspaceOutcome::Unchanged {
                pixels,
                why,
                report,
                #[cfg(feature = "smart-jpeg-restoration")]
                analysis_offers,
            },
            OutcomeKind::Restored(consistency) => WorkspaceOutcome::Restored {
                pixels,
                consistency,
                report,
                #[cfg(feature = "smart-jpeg-restoration")]
                analysis_offers,
            },
        })
    }

    /// Run restoration into `ws` and write the final RGB8 or RGBF32 pixels
    /// directly into caller-owned `dst`, returning the [`Summary`].
    ///
    /// Symmetric with [`UpscaleRequest::run_into`](crate::UpscaleRequest::run_into).
    /// Performs zero warm heap allocations on single-threaded execution when
    /// `ws` is already sized for the image.
    pub fn run_into(
        self,
        dst: &mut zenpixels::PixelViewMut<'_>,
        ws: &mut RepairWorkspace,
    ) -> Result<Summary, At<RestoreError>> {
        let out = self.run_into_workspace(ws)?;
        out.pixels().write_pixel_view(dst).at()?;
        Ok(out.summary())
    }

    /// Run restoration and return an owned [`Outcome`].
    pub fn run(self) -> Result<Outcome, At<RestoreError>> {
        let budget = self.budget.unwrap_or(self.restorer.default_budget);
        let mut temp_ws = RepairWorkspace::new();
        let kind = Self::execute_with_cancel(
            self.restorer,
            self.source,
            self.intent,
            budget,
            self.routing,
            self.require_projection,
            self.parallelism,
            self.limits,
            &mut temp_ws,
            self.cancel,
            #[cfg(feature = "smart-jpeg-restoration")]
            self.inbound_offers,
        )
        .at()?;
        let total = (temp_ws.width as usize) * (temp_ws.height as usize) * 3;
        temp_ws.buf_a.truncate(total);
        let pixels = Pixels {
            planes: core::mem::take(&mut temp_ws.buf_a),
            width: temp_ws.width,
            height: temp_ws.height,
        };
        let report = temp_ws.api_report;
        #[cfg(feature = "smart-jpeg-restoration")]
        let analysis_offers = core::mem::take(&mut temp_ws.router_scratch.produced_offers);
        Ok(match kind {
            OutcomeKind::Unchanged(why) => Outcome::Unchanged {
                pixels,
                why,
                report,
                #[cfg(feature = "smart-jpeg-restoration")]
                analysis_offers,
            },
            OutcomeKind::Restored(consistency) => Outcome::Restored {
                pixels,
                consistency,
                report,
                #[cfg(feature = "smart-jpeg-restoration")]
                analysis_offers,
            },
        })
    }
}

fn sync_report(ws: &mut RepairWorkspace) {
    ws.api_report = Report {
        encoder_family: ws.restore_report.encoder_family,
        quality: ws.restore_report.quality,
        subsampling: ws.restore_report.subsampling,
        deblocked: ws.restore_report.used_deblock_auto,
        clamped_fraction: ws.restore_report.clamped_fraction,
    };
}
