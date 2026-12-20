//! The restoration API.
//!
//! Callers declare *intent* and what they *know about the file*; the library
//! owns policy. Nothing here exposes a research constant, because a caller has
//! no way to reason about one — they cannot know whether a projection slack of
//! 0.15 is right, but they can know whether they just encoded the file.
//!
//! Current entry points and result semantics: `docs/API.md`.

use crate::calibration::*;
use crate::{Projection, RestoreConfig, RestoreError};
use how_far::{NoPulse, Pulse, Stop, StopOnly};
#[cfg(feature = "model-loader")]
use std::sync::Arc;
use whereat::{At, ResultAtExt, at};

pub use crate::Budget;

/// What the caller is optimising for.
///
/// The enum has no `Default` implementation. Requests start with `Fidelity`
/// and `Routing::Auto { min_gain: 0.25 }` unless overridden explicitly (or by a
/// mode-1 `.zensr` container).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Intent {
    /// Maximise measured closeness to the pre-compression original.
    ///
    /// Individual files can still come out worse; this is not a guarantee.
    Fidelity,
    /// Prefer leaving a file alone when the expected gain is small.
    ///
    /// Uses the header/coefficient policy with an earlier identity gate.
    Conservative,
}

/// What the caller knows about where these bytes came from.
///
/// This cannot be measured from the file. Generation detection was
/// implemented and falsified: there is no operating point where a
/// conservative answer exists (zero false-gen1 implies zero gen1 recall), and
/// same-encoder equal-quality recompression is essentially invisible at 9.4%
/// recall. So it is an input, and absence of evidence is never read as
/// "freshly encoded".
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Provenance {
    /// Third-party file of unknown history. The safe default.
    Unknown,
    /// This process encoded it, once, from an uncompressed source.
    FreshEncode,
    // `Generations(u8)` was here and has been REMOVED, not deferred.
    //
    // Two separate reasons, and the second is the disqualifying one:
    //
    // 1. Generation count is not recoverable from a file. Detection was
    //    implemented and falsified — no operating point exists where a
    //    conservative answer is possible, and resizing (which CDNs do
    //    constantly) destroys the double-quantisation periodicity it relies
    //    on. So only a caller could supply it, and few can.
    // 2. Nothing validated existed to DO with it. The measurement is "each
    //    generation adds roughly 1-2.5 quantizer steps of excess" — an
    //    ABSOLUTE figure, i.e. `slack_abs`. A first implementation here wired
    //    it into `slack_q`, which is a FRACTION of the quantizer, with an
    //    invented per-generation coefficient. Wrong units and a fabricated
    //    constant.
    //
    // Treating it as `Unknown` would have been safe but decorative: identical
    // behaviour under a different name. Restore the variant when the
    // n -> slack_abs mapping is measured end to end (ROADMAP 1.9).
}

/// Why a file was returned unmodified.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum SkipReason {
    /// The input is near-pristine for its chroma subsampling, where the model
    /// is measured to lose frequently. Thresholds depend on the corrected
    /// probe family, quality scale, and subsampling.
    NearPristine,
    /// Consistency was required but cannot be certified for this file's
    /// chroma geometry.
    ConsistencyUnavailable(NotCertified),
    /// The default policy declined restoration, [`Routing::Auto`] estimated
    /// benefit below the caller's threshold, or [`Routing::Never`] was set.
    /// Carries the policy score: risk-adjusted gain for the decoded default,
    /// or the legacy estimated gain for an explicit Auto override.
    NotWorthIt { estimated_gain: f32 },
    /// The colour model is not one restoration understands — 4-component
    /// (CMYK/YCCK) files are decoded and returned untouched.
    UnsupportedColorModel,
}

/// Why the quantisation box could not be certified.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum NotCertified {
    /// 4:2:2 and 4:4:0 chroma are not back-projected today.
    ChromaGeometry,
    /// The caller opted out.
    CallerDisabled,
}

/// Whether coefficient projection was applied to the output.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Consistency {
    /// Projection was applied to all three YCbCr components using the
    /// family-calibrated slack. This is not a bit-exact re-encoding guarantee:
    /// slack expands the quantisation intervals, and RGB conversion and
    /// rounding can move coefficients after projection.
    ///
    /// This records application of the projection, not a final RGB8 bound
    /// check or a guarantee of improved perceptual quality.
    Certified,
    /// Projection was not applied; `why` is specific.
    NotEnforced(NotCertified),
}

/// Chroma subsampling, as a routing input rather than trivia: it decides
/// whether restoration helps at all at a given quality.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Chroma {
    /// 4:4:4 — full chroma resolution. Least damaged at a given quality, so
    /// the near-pristine threshold is *lower* here.
    Full,
    /// 4:2:0 — chroma halved in both axes. The common web case.
    HalfBoth,
    /// 4:2:2, 4:4:0, or anything else. Not back-projected today.
    Other,
}

/// Why the library did what it did. Every field answers "why did it do that",
/// which is what was missing during two weeks of measurement.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Report {
    /// Encoder family as the probe names it, from markers and structure.
    ///
    /// Note this describes provenance, not the quantiser: measured over 17,739
    /// files the probe reports `ImageMagick` for 9,626 of which only 180 use
    /// the ImageMagick table. Use `quality` for quantiser behaviour.
    pub encoder_family: String,
    /// Estimated quality on that family's own scale.
    pub quality: f32,
    /// Which scale `quality` is on — IJG quality, or a Butteraugli distance.
    pub quality_scale: String,
    /// Chroma subsampling; see [`Chroma`].
    pub chroma: Chroma,
    /// Whether the coefficient-domain deblock ran.
    pub deblocked: bool,
    /// Fraction of projected coefficients that were clamped, per component.
    pub clamped_fraction: Vec<f32>,
}

/// Native-resolution pixel window evaluated by [`Routing::Smart`].
///
/// Coordinates are 16-pixel MCU-aligned offsets into the decoded RGB8 frame,
/// with `width <= 512` and `height <= 512` (never resampled).
#[cfg(feature = "smart-jpeg-restoration")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct AnalysisWindow {
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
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
            buf: [AnalysisWindow {
                x: 0,
                y: 0,
                width: 0,
                height: 0,
            }; 5],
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
pub fn smart_routing_windows(width: usize, height: usize) -> AnalysisWindows {
    crate::decoded_router::windows(width, height)
}

/// Version-pinned `zenanalyze-api` feature request naming the 24 decoded-pixel
/// columns consumed by [`Routing::Smart`].
///
/// Pass this into `zenanalyze_api::Catalog::union` so an orchestrator can scan
/// pixels once across multiple pipeline stages (restoration, content chooser,
/// encoder selection) and supply the resulting offer via
/// [`Request::analysis_offer`] or [`Request::analysis_offers`].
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
/// native-resolution [`AnalysisWindow`].
#[cfg(feature = "smart-jpeg-restoration")]
#[derive(Clone, Copy, Debug)]
pub struct WindowOfferRef<'a> {
    pub window: AnalysisWindow,
    pub offer: AnalysisOfferRef<'a>,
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
}

/// Owned `zenanalyze-api` analysis offer computed by `zensr` for one
/// native-resolution [`AnalysisWindow`] during [`Routing::Smart`].
///
/// Computed over the **pre-restoration plain decoded RGB8 pixels** (identical
/// to output pixels on [`Outcome::Unchanged`]; pre-repair decode on
/// [`Outcome::Restored`]). Window `0` is always the center window (the whole
/// image when `width <= 512 && height <= 512`), directly reusable with
/// [`crate::chooser::classify_from_owned_offer`] and downstream
/// `zenanalyze-api` consumers.
#[cfg(feature = "smart-jpeg-restoration")]
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct WindowOffer {
    pub window: AnalysisWindow,
    pub offer: zenanalyze_api::OwnedOffer,
}

#[cfg(feature = "smart-jpeg-restoration")]
impl WindowOffer {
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

/// The result of a restoration request.
///
/// `Unchanged` is a first-class outcome, not an error and not a flag: on
/// high-quality traffic it is the common path, and a CDN can skip re-encoding
/// entirely when it sees one.
#[derive(Debug)]
pub enum Outcome {
    /// Policy determined restoration would not help, or could not be applied
    /// safely. `pixels` is the plain decode.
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
    /// A lightweight outcome record without retaining a second image buffer.
    pub fn summary(&self) -> Summary {
        Summary {
            applied: matches!(self, Self::Restored { .. }),
            reason: match self {
                Self::Restored { .. } => "Restoration and coefficient projection applied".into(),
                Self::Unchanged { why, .. } => format!("Restoration bypassed: {why:?}"),
            },
            report: self.report().clone(),
        }
    }
    /// Consume the result without cloning its pixel planes.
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

    /// Any `zenanalyze-api` [`WindowOffer`]s computed by `zensr` during
    /// [`Routing::Smart`], retained for downstream pipeline consumers.
    ///
    /// Empty when smart routing did not run or when all windows were satisfied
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

    /// Move out any `zenanalyze-api` [`WindowOffer`]s computed during
    /// [`Routing::Smart`] without cloning.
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

/// Codec-visible restoration status, separate from decoded sample storage.
#[derive(Clone, Debug)]
pub struct Summary {
    pub applied: bool,
    pub reason: String,
    pub report: Report,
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
        .ok_or_else(|| at!(RestoreError::UnsupportedPixels("RGB8 row width overflow")))?;
    if stride_bytes < row_bytes {
        return Err(at!(RestoreError::UnsupportedPixels(
            "RGB8 destination stride smaller than width * 3",
        )));
    }
    let needed = if height == 0 {
        0
    } else {
        (height - 1)
            .checked_mul(stride_bytes)
            .and_then(|n| n.checked_add(row_bytes))
            .ok_or_else(|| {
                at!(RestoreError::UnsupportedPixels(
                    "RGB8 destination size overflow",
                ))
            })?
    };
    if dst.len() < needed {
        return Err(at!(RestoreError::UnsupportedPixels(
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
    let row_floats = width.checked_mul(3).ok_or_else(|| {
        at!(RestoreError::UnsupportedPixels(
            "RGB f32 row width overflow"
        ))
    })?;
    if stride_floats < row_floats {
        return Err(at!(RestoreError::UnsupportedPixels(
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
                at!(RestoreError::UnsupportedPixels(
                    "RGB f32 destination size overflow",
                ))
            })?
    };
    if dst.len() < needed {
        return Err(at!(RestoreError::UnsupportedPixels(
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
        return Err(at!(RestoreError::UnsupportedPixels(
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
    width: usize,
    height: usize,
}

impl<'a> PixelsRef<'a> {
    #[must_use]
    pub fn width(&self) -> usize {
        self.width
    }

    #[must_use]
    pub fn height(&self) -> usize {
        self.height
    }

    /// Planar f32, three planes of `width * height`, values in `0.0..=1.0`.
    #[must_use]
    pub fn planes(&self) -> &'a [f32] {
        self.planes
    }

    /// Allocate tightly packed interleaved `f32` RGB (`width * height * 3`).
    #[must_use]
    pub fn to_rgb_f32(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.width * self.height * 3];
        write_planar_to_rgb_f32_strided(
            self.planes,
            self.width,
            self.height,
            &mut out,
            self.width * 3,
        )
        .expect("tightly packed RGB f32 buffer matches dimensions");
        out
    }

    /// Allocate tightly packed interleaved 8-bit RGB (`width * height * 3`).
    #[must_use]
    pub fn to_rgb8(&self) -> Vec<u8> {
        let mut out = vec![0u8; self.width * self.height * 3];
        write_planar_to_rgb8_strided(
            self.planes,
            self.width,
            self.height,
            &mut out,
            self.width * 3,
        )
        .expect("tightly packed RGB8 buffer matches dimensions");
        out
    }

    /// Write interleaved 8-bit RGB into caller-owned strided storage with zero
    /// heap allocations. Row padding bytes (`width * 3 .. stride_bytes`) are
    /// left untouched.
    pub fn write_rgb8_strided(
        &self,
        dst: &mut [u8],
        stride_bytes: usize,
    ) -> Result<(), At<RestoreError>> {
        write_planar_to_rgb8_strided(self.planes, self.width, self.height, dst, stride_bytes).at()
    }

    /// Write interleaved `f32` RGB into caller-owned strided storage (`stride_floats >= width * 3`)
    /// with zero heap allocations. Row padding elements (`width * 3 .. stride_floats`)
    /// are left untouched.
    pub fn write_rgb_f32_strided(
        &self,
        dst: &mut [f32],
        stride_floats: usize,
    ) -> Result<(), At<RestoreError>> {
        write_planar_to_rgb_f32_strided(self.planes, self.width, self.height, dst, stride_floats)
            .at()
    }

    /// Write interleaved RGB (`SampleLayout::RGB8` or `SampleLayout::RGBF32`)
    /// directly into a caller-owned [`zenpixels::PixelViewMut`] (single-slab or
    /// banded) with zero heap allocations, preserving any row-stride padding.
    pub fn write_pixel_view(
        &self,
        dst: &mut zenpixels::PixelViewMut<'_>,
    ) -> Result<(), At<RestoreError>> {
        write_planar_to_pixel_view(self.planes, self.width, self.height, dst).at()
    }

    /// Allocate an owned [`zenpixels::PixelBuf`] tagged with
    /// [`CODING_RGB8`](crate::source::CODING_RGB8) (`ColorSpace::Untagged`, coding RGB).
    pub fn to_pixel_buf_rgb8(&self) -> Result<zenpixels::PixelBuf, At<zenpixels::BufferError>> {
        let mut buf = zenpixels::PixelBuf::new_raw_zeroed(
            self.width as u32,
            self.height as u32,
            crate::source::CODING_RGB8.clone(),
        )?;
        {
            let mut view = buf.as_view_mut();
            write_planar_to_pixel_view(self.planes, self.width, self.height, &mut view)
                .expect("freshly allocated RGB8 PixelBuf matches dimensions");
        }
        Ok(buf)
    }

    /// Allocate an owned [`zenpixels::PixelBuf`] tagged with
    /// [`CODING_RGBF32`](crate::source::CODING_RGBF32) (`ColorSpace::Untagged`, coding RGB).
    pub fn to_pixel_buf_rgb_f32(&self) -> Result<zenpixels::PixelBuf, At<zenpixels::BufferError>> {
        let mut buf = zenpixels::PixelBuf::new_raw_zeroed(
            self.width as u32,
            self.height as u32,
            crate::source::CODING_RGBF32.clone(),
        )?;
        {
            let mut view = buf.as_view_mut();
            write_planar_to_pixel_view(self.planes, self.width, self.height, &mut view)
                .expect("freshly allocated RGBF32 PixelBuf matches dimensions");
        }
        Ok(buf)
    }
}

/// Decoded pixels, planar f32 in 0..=1, three components.
#[derive(Debug)]
pub struct Pixels {
    planes: Vec<f32>,
    width: usize,
    height: usize,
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
    pub fn width(&self) -> usize {
        self.width
    }
    #[must_use]
    pub fn height(&self) -> usize {
        self.height
    }
    /// Planar f32, three planes of `width * height`, values in 0..=1.
    #[must_use]
    pub fn planes(&self) -> &[f32] {
        &self.planes
    }
    /// Consume unquantized planes into interleaved f32 RGB.
    pub fn into_rgb_f32(self) -> Vec<f32> {
        self.as_pixels_ref().to_rgb_f32()
    }
    /// Allocate tightly packed interleaved `f32` RGB (`width * height * 3`).
    #[must_use]
    pub fn to_rgb_f32(&self) -> Vec<f32> {
        self.as_pixels_ref().to_rgb_f32()
    }
    /// Interleaved 8-bit RGB.
    #[must_use]
    pub fn to_rgb8(&self) -> Vec<u8> {
        self.as_pixels_ref().to_rgb8()
    }
    /// Write interleaved 8-bit RGB into caller-owned strided storage with zero
    /// heap allocations. Row padding bytes (`width * 3 .. stride_bytes`) are
    /// left untouched.
    pub fn write_rgb8_strided(
        &self,
        dst: &mut [u8],
        stride_bytes: usize,
    ) -> Result<(), At<RestoreError>> {
        self.as_pixels_ref()
            .write_rgb8_strided(dst, stride_bytes)
            .at()
    }
    /// Write interleaved `f32` RGB into caller-owned strided storage (`stride_floats >= width * 3`)
    /// with zero heap allocations.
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
    /// allocations, preserving any row-stride padding.
    pub fn write_pixel_view(
        &self,
        dst: &mut zenpixels::PixelViewMut<'_>,
    ) -> Result<(), At<RestoreError>> {
        self.as_pixels_ref().write_pixel_view(dst).at()
    }
    /// Allocate an owned [`zenpixels::PixelBuf`] tagged with
    /// [`CODING_RGB8`](crate::source::CODING_RGB8) (`ColorSpace::Untagged`, coding RGB).
    pub fn to_pixel_buf_rgb8(&self) -> Result<zenpixels::PixelBuf, At<zenpixels::BufferError>> {
        self.as_pixels_ref().to_pixel_buf_rgb8()
    }
    /// Allocate an owned [`zenpixels::PixelBuf`] tagged with
    /// [`CODING_RGBF32`](crate::source::CODING_RGBF32) (`ColorSpace::Untagged`, coding RGB).
    pub fn to_pixel_buf_rgb_f32(&self) -> Result<zenpixels::PixelBuf, At<zenpixels::BufferError>> {
        self.as_pixels_ref().to_pixel_buf_rgb_f32()
    }
}

/// Estimated projected restoration gain for the canon4 realtime model, in
/// SSIM2 points. Uses the record-corrected header probe without model inference.
///
/// Curves are monotone fits to calibration-image medians, not guarantees for
/// individual files. Auto routing also measures the luma zero-AC fraction.
/// See `benchmarks/ship_rt24i_canon4_2026-11-04.md` for held-out results and
/// the quality/work/harm tradeoff. Other models require separate calibration.
#[must_use]
pub fn estimate_gain(probe: &crate::source::JpegInfo) -> f32 {
    let _ = crate::record::is_recorded(probe);
    estimate_gain_for(probe, None)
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
    let nblocks = luma.coeffs.len() / 64;
    if nblocks == 0 {
        return None;
    }
    let zero_ac = luma.coeffs[..nblocks * 64]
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

/// [`estimate_gain`] with an optional content class. `None` reproduces the
/// quality-only estimate exactly.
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
    match probe.quality.scale {
        crate::source::QualityScale::ButteraugliDistance => {
            let idx = match (content, full) {
                (None, false) => 6,
                (Some(Content::Graphic), false) => 7,
                (Some(Content::Photographic), false) => 8,
                (None, true) => 9,
                (Some(Content::Graphic), true) => 10,
                (Some(Content::Photographic), true) => 11,
            };
            let aq_delta = if probe.jpegli_aq_off {
                lerp(curves[if full { 13 } else { 12 }], probe.quality.value)
            } else {
                0.0
            };
            lerp(curves[idx], probe.quality.value) + aq_delta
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
            lerp(curves[idx], probe.quality.value)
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
    /// Never restore; decode and return. Useful for A/B and for kill switches.
    Never,
    /// Restore when the header + coefficient estimate reaches `min_gain` SSIM2
    /// and the near-pristine gate permits it. Larger thresholds save work and
    /// suppress some regressions, but also discard real gains.
    Auto { min_gain: f32 },
    /// Learned decoded-pixel + coefficient router over native-resolution
    /// analysis windows (`zenanalyze`). Only available when the
    /// `smart-jpeg-restoration` feature is enabled.
    #[cfg(feature = "smart-jpeg-restoration")]
    Smart,
}

impl Default for Routing {
    /// Header/coefficient [`Routing::Auto`] at 0.25 SSIM2.
    fn default() -> Self {
        Routing::Auto { min_gain: 0.25 }
    }
}

/// Per-image restoration choices shared by codec and direct engine callers.
#[derive(Clone, Copy, Debug)]
pub struct Options {
    intent: Intent,
    provenance: Provenance,
    budget: Budget,
    require_consistency: bool,
    routing: Option<Routing>,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            intent: Intent::Fidelity,
            provenance: Provenance::Unknown,
            budget: Budget::Realtime,
            require_consistency: false,
            routing: None,
        }
    }
}
impl Options {
    /// Set the requested quality/coverage tradeoff.
    pub fn intent(mut self, value: Intent) -> Self {
        self.intent = value;
        self
    }
    /// Declare what the caller knows about the encoded input.
    pub fn provenance(mut self, value: Provenance) -> Self {
        self.provenance = value;
        self
    }
    /// Select the caller-loaded model tier.
    pub fn budget(mut self, value: Budget) -> Self {
        self.budget = value;
        self
    }
    /// Require projection of every supported component.
    pub fn require_consistency(mut self, value: bool) -> Self {
        self.require_consistency = value;
        self
    }
    /// Override routing explicitly.
    pub fn routing(mut self, value: Routing) -> Self {
        self.routing = Some(value);
        self
    }
    /// Select the learned decoded-pixel + coefficient router ([`Routing::Smart`]).
    #[cfg(feature = "smart-jpeg-restoration")]
    pub fn smart_routing(mut self) -> Self {
        self.routing = Some(Routing::Smart);
        self
    }
}

/// A reusable restorer. Build once, use for many images.
///
/// Holds one model per [`Budget`] tier the caller chooses to load. Requesting
/// a tier that was not loaded is an error rather than a silent downgrade —
/// quietly serving 84 KB weights to a caller who asked for the 1.16 MB tier
/// would misreport quality with no way to notice.
pub struct Restorer {
    realtime: Option<crate::micro::adopted::AdoptedModel>,
    quality: Option<crate::micro::adopted::AdoptedModel>,
    #[cfg(feature = "model-loader")]
    realtime_policy: Option<Arc<crate::model_file::RuntimePolicy>>,
    #[cfg(feature = "model-loader")]
    quality_policy: Option<Arc<crate::model_file::RuntimePolicy>>,
    default_budget: Budget,
}

impl Restorer {
    /// An empty restorer; add tiers with [`Restorer::with_tier`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            realtime: None,
            quality: None,
            #[cfg(feature = "model-loader")]
            realtime_policy: None,
            #[cfg(feature = "model-loader")]
            quality_policy: None,
            default_budget: Budget::Realtime,
        }
    }

    /// Construct a reusable restorer loaded with the embedded fast/realtime ×1
    /// JPEG restoration model on [`Budget::Realtime`].
    ///
    /// Requires the `fast-jpeg-restoration` feature.
    #[cfg(feature = "fast-jpeg-restoration")]
    #[must_use]
    pub fn fast_jpeg() -> Self {
        let weights = crate::micro::decode_all_f16(crate::micro::FAST_JPEG_WEIGHTS_F16);
        let model = crate::micro::adopted::AdoptedModel::load_compact(&weights, 24, 8, 1)
            .expect("embedded fast JPEG restoration weights are valid");
        Self::new().with_tier(Budget::Realtime, model)
    }

    /// Load weights for a tier. Which tier a set of weights belongs to is the
    /// caller's to track; it is not derivable from the bytes.
    #[must_use]
    pub fn with_tier(mut self, tier: Budget, model: crate::micro::adopted::AdoptedModel) -> Self {
        match tier {
            Budget::Realtime => {
                self.realtime = Some(model);
                #[cfg(feature = "model-loader")]
                {
                    self.realtime_policy = None;
                }
            }
            Budget::Quality => {
                self.quality = Some(model);
                #[cfg(feature = "model-loader")]
                {
                    self.quality_policy = None;
                }
            }
        }
        self
    }

    #[cfg(feature = "model-loader")]
    pub(crate) fn from_bundle(
        model: crate::micro::adopted::AdoptedModel,
        budget: Budget,
        policy: Arc<crate::model_file::RuntimePolicy>,
    ) -> Self {
        let mut restorer = Self::new().with_tier(budget, model);
        match budget {
            Budget::Realtime => restorer.realtime_policy = Some(policy),
            Budget::Quality => restorer.quality_policy = Some(policy),
        }
        restorer.default_budget = budget;
        restorer
    }

    fn tier(&self, b: Budget) -> Option<&crate::micro::adopted::AdoptedModel> {
        match b {
            Budget::Realtime => self.realtime.as_ref(),
            Budget::Quality => self.quality.as_ref(),
        }
    }

    #[cfg(feature = "model-loader")]
    fn policy(&self, b: Budget) -> Option<&crate::model_file::RuntimePolicy> {
        match b {
            Budget::Realtime => self.realtime_policy.as_deref(),
            Budget::Quality => self.quality_policy.as_deref(),
        }
    }

    /// Begin a restoration request.
    #[must_use]
    pub fn restore<'a>(&'a self, source: &'a mut dyn crate::source::Source) -> Request<'a> {
        Request {
            restorer: self,
            source,
            intent: Intent::Fidelity,
            provenance: Provenance::Unknown,
            budget: self.default_budget,
            routing: None,
            require_consistency: false,
            threads: 0,
            workspace: None,
            cancel: Cancel::Pulse(&NoPulse),
            #[cfg(feature = "smart-jpeg-restoration")]
            inbound_offers: crate::decoded_router::InboundOffers::None,
        }
    }
}

/// Reusable scratch buffers for zero-allocation steady-state restoration.
///
/// Allocate one `RepairWorkspace` per worker thread (or pipeline instance) and
/// pass it across images via [`Request::run_into_workspace`] (zero warm heap
/// allocations when paired with caller-owned strided output buffers) or
/// [`Request::workspace`] (reuses internal scratch while returning an owned
/// [`Outcome`]).
#[derive(Debug)]
pub struct RepairWorkspace {
    pub(crate) model_ws: crate::micro::adopted::ModelWorkspace,
    pub(crate) guard_scratch: crate::micro::guards::GuardScratch,
    pub(crate) chroma_scratch: crate::micro::consist::ChromaScratch,
    #[cfg(feature = "smart-jpeg-restoration")]
    pub(crate) router_scratch: crate::decoded_router::DecodedRouterScratch,
    pub(crate) buf_a: Vec<f32>,
    pub(crate) buf_b: Vec<f32>,
    pub(crate) width: usize,
    pub(crate) height: usize,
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
            api_report: Report {
                encoder_family: String::new(),
                quality: 0.0,
                quality_scale: String::new(),
                chroma: Chroma::Other,
                deblocked: false,
                clamped_fraction: Vec::new(),
            },
        }
    }

    /// Create a pre-sized workspace for frames up to `max_width × max_height`
    /// and a specific [`AdoptedModel`](crate::micro::adopted::AdoptedModel) /
    /// tile geometry (`tile == 0` uses 192, the largest automatic tile size).
    #[must_use]
    pub fn with_capacity(
        max_width: usize,
        max_height: usize,
        model: &crate::micro::adopted::AdoptedModel,
        tile: usize,
    ) -> Self {
        let max_tile = if tile == 0 { 192 } else { tile };
        let tile_h = max_height.min(max_tile).max(32);
        let tile_w = max_width.min(max_tile).max(32);
        let plane = max_width.saturating_mul(max_height);
        let total = plane.saturating_mul(3);
        let mut ws = Self::new();
        ws.model_ws =
            crate::micro::adopted::ModelWorkspace::with_tile_capacity(model, tile_h, tile_w);
        ws.guard_scratch = crate::micro::guards::GuardScratch::with_capacity(max_height, max_width);
        ws.chroma_scratch = crate::micro::consist::ChromaScratch::with_capacity(
            max_width.div_ceil(16) * 8,
            max_height.div_ceil(16) * 8,
        );
        ws.buf_a.reserve(total);
        ws.buf_b.reserve(total);
        ws.restore_report.encoder_family.reserve(64);
        ws.restore_report.quality_scale.reserve(32);
        ws.restore_report.projection.reserve(3);
        ws.api_report.encoder_family.reserve(64);
        ws.api_report.quality_scale.reserve(32);
        ws.api_report.clamped_fraction.reserve(3);
        ws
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
    /// safely. `pixels` is the plain decode.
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

    /// Borrow any `zenanalyze-api` [`WindowOffer`]s computed by `zensr` during
    /// [`Routing::Smart`], stored inside the caller's [`RepairWorkspace`].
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

    /// Allocate an owned [`Summary`] snapshot.
    #[must_use]
    pub fn summary(&self) -> Summary {
        Summary {
            applied: self.applied(),
            reason: match self {
                Self::Restored { .. } => "Restoration and coefficient projection applied".into(),
                Self::Unchanged { why, .. } => format!("Restoration bypassed: {why:?}"),
            },
            report: self.report().clone(),
        }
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

/// A pending restoration request.
pub struct Request<'a> {
    restorer: &'a Restorer,
    source: &'a mut dyn crate::source::Source,
    intent: Intent,
    provenance: Provenance,
    budget: Budget,
    routing: Option<Routing>,
    require_consistency: bool,
    threads: usize,
    workspace: Option<&'a mut RepairWorkspace>,
    cancel: Cancel<'a>,
    #[cfg(feature = "smart-jpeg-restoration")]
    inbound_offers: crate::decoded_router::InboundOffers<'a>,
}

impl Default for Restorer {
    fn default() -> Self {
        Self::new()
    }
}

impl<'a> Request<'a> {
    /// Apply the same per-image choices used by codec integrations.
    pub fn options(mut self, options: Options) -> Self {
        self.intent = options.intent;
        self.provenance = options.provenance;
        self.budget = options.budget;
        self.require_consistency = options.require_consistency;
        self.routing = options.routing;
        self
    }

    /// What to optimise for. Defaults to [`Intent::Fidelity`].
    #[must_use]
    pub fn intent(mut self, intent: Intent) -> Self {
        self.intent = intent;
        self
    }

    /// What is known about the file's history. Defaults to
    /// [`Provenance::Unknown`], which is the safe reading.
    #[must_use]
    pub fn provenance(mut self, p: Provenance) -> Self {
        self.provenance = p;
        self
    }

    /// Compute budget. Defaults to [`Budget::Realtime`].
    #[must_use]
    pub fn budget(mut self, b: Budget) -> Self {
        self.budget = b;
        self
    }

    /// Return [`Outcome::Unchanged`] if coefficient projection cannot be applied
    /// to all three YCbCr components. This requires projection availability;
    /// it does not verify the bounds again after RGB conversion and rounding.
    /// See [`Consistency::Certified`] for the scope of that report.
    #[must_use]
    pub fn require_consistency(mut self, on: bool) -> Self {
        self.require_consistency = on;
        self
    }

    /// Override routing explicitly.
    ///
    /// By default, requests use calibrated header/coefficient [`Routing::Auto`]
    /// at 0.25 SSIM2 (or a mode-1 `.zensr` container's embedded router when loaded
    /// via `model-loader`). Enabling `smart-jpeg-restoration` never silently
    /// alters default routing; opt in with [`Request::smart_routing`] or
    /// `Request::routing(Routing::Smart)`.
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
    /// Ignored for images larger than 512 px on either axis (preventing
    /// whole-image/downscaled features from being misapplied to native 512×512
    /// windows); use [`Request::analysis_offers`] with explicit
    /// [`AnalysisWindow`] coordinates for larger images.
    #[cfg(feature = "smart-jpeg-restoration")]
    #[must_use]
    pub fn analysis_offer(mut self, offer: impl Into<AnalysisOfferRef<'a>>) -> Self {
        self.inbound_offers = crate::decoded_router::InboundOffers::Single(offer.into());
        self
    }

    /// Supply pre-computed `zenanalyze-api` offers keyed by native
    /// [`AnalysisWindow`] (see [`smart_routing_windows`] and
    /// [`smart_routing_request`]). Any window whose offer satisfies
    /// [`smart_routing_request`] is reused with zero `zenanalyze` work; missing
    /// or version-drifted windows fall back to `zensr`'s own scan and are
    /// returned in `Outcome::analysis_offers()`.
    #[cfg(feature = "smart-jpeg-restoration")]
    #[must_use]
    pub fn analysis_offers(mut self, offers: &'a [WindowOfferRef<'a>]) -> Self {
        self.inbound_offers = crate::decoded_router::InboundOffers::Windows(offers);
        self
    }

    /// Worker threads; 0 means choose automatically.
    #[must_use]
    pub fn threads(mut self, n: usize) -> Self {
        self.threads = n;
        self
    }

    /// Reuse `ws` scratch buffers when executing [`Request::run`].
    ///
    /// For zero-allocation steady-state execution that also avoids allocating
    /// an owned [`Outcome`] per frame, call [`Request::run_into_workspace`].
    #[must_use]
    pub fn workspace(mut self, ws: &'a mut RepairWorkspace) -> Self {
        self.workspace = Some(ws);
        self
    }

    /// Attach a `how-far` [`Pulse`] for cooperative cancellation and per-tile
    /// progress reporting (checked between convolution layers and tiles).
    #[must_use]
    pub fn pulse(mut self, pulse: &'a dyn Pulse) -> Self {
        self.cancel = Cancel::Pulse(pulse);
        self
    }

    /// Attach an `enough` / `how-far` [`Stop`] token for cooperative
    /// cancellation without progress reporting.
    #[must_use]
    pub fn stop(mut self, stop: &'a dyn Stop) -> Self {
        self.cancel = Cancel::Stop(stop);
        self
    }

    fn execute_with_cancel(
        restorer: &Restorer,
        prepared: &mut dyn crate::source::Source,
        options: Options,
        threads: usize,
        ws: &mut RepairWorkspace,
        cancel: Cancel<'_>,
        #[cfg(feature = "smart-jpeg-restoration")]
        inbound_offers: crate::decoded_router::InboundOffers<'_>,
    ) -> Result<OutcomeKind, At<RestoreError>> {
        match cancel {
            Cancel::Pulse(pulse) => Self::execute_into_workspace(
                restorer,
                prepared,
                options,
                threads,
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
                    options,
                    threads,
                    ws,
                    &pulse,
                    #[cfg(feature = "smart-jpeg-restoration")]
                    inbound_offers,
                )
            }
        }
    }

    fn execute_into_workspace(
        restorer: &Restorer,
        prepared: &mut dyn crate::source::Source,
        options: Options,
        threads: usize,
        ws: &mut RepairWorkspace,
        pulse: &dyn Pulse,
        #[cfg(feature = "smart-jpeg-restoration")]
        inbound_offers: crate::decoded_router::InboundOffers<'_>,
    ) -> Result<OutcomeKind, At<RestoreError>> {
        pulse.check().map_err(|r| at!(RestoreError::Stopped(r)))?;
        #[cfg(feature = "smart-jpeg-restoration")]
        ws.router_scratch.produced_offers.clear();
        let Options {
            intent,
            provenance,
            budget,
            require_consistency,
            routing: routing_override,
        } = options;
        let model = restorer
            .tier(budget)
            .ok_or_else(|| at!(RestoreError::TierNotLoaded))?;

        #[cfg(feature = "model-loader")]
        let policy = restorer.policy(budget);
        #[cfg(feature = "model-loader")]
        let manual = policy.is_some_and(|p| p.mode == 0);
        #[cfg(not(feature = "model-loader"))]
        let manual = false;
        if manual && !matches!(routing_override, Some(Routing::Always | Routing::Never)) {
            return Err(at!(RestoreError::UnsupportedModel(
                "uncalibrated model requires explicit Routing::Always or Routing::Never",
            )));
        }

        let (recorded, geometry_unavailable) = {
            let probe = prepared.info();
            (
                crate::record::is_recorded(probe),
                crate::chroma_full_of(probe).is_none(),
            )
        };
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
                .prepare(crate::source::Needs {
                    pixels: None,
                    coefficients: true,
                })
                .at()?;
            prepared
                .coefficients_view()
                .ok()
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

        // Slack, gate thresholds and deblock policy are derived from the probe
        // and the caller's declarations — never surfaced.
        let mut cfg = RestoreConfig::default()
            .with_threads(threads)
            .with_high_q_identity(!learned && !manual)
            .with_projection(Projection::Auto);

        // Conservative gates earlier, trading restoration coverage for fewer
        // observed regressions on the calibration grid. It is not a per-file
        // quality guarantee; alternative routing policies are evaluated separately.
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

        // Provenance currently affects only whether the strict box is
        // available. `FreshEncode` is the one claim that unlocks anything, and
        // even that is left to the family calibration today rather than
        // hard-coded here.
        let _ = provenance;

        // A routed-out file still gets a faithful decode; the caller needs
        // pixels either way, and Unchanged is a first-class outcome.
        if skip {
            cfg = cfg.with_projection(Projection::Off);
        }
        crate::restore_prepared_into(
            model,
            &cfg,
            skip || (require_consistency && geometry_unavailable),
            prepared,
            ws,
            pulse,
        )
        .at()?;
        let consistency_unavailable =
            geometry_unavailable || ws.restore_report.projection.len() != 3;
        if require_consistency
            && consistency_unavailable
            && !skip
            && !ws.restore_report.skipped_model_high_q
            && !geometry_unavailable
        {
            // A partial projection cannot satisfy the request. Return the
            // decode, never restored pixels labeled Unchanged.
            crate::restore_prepared_into(model, &cfg, true, prepared, ws, pulse).at()?;
        }
        let chroma = match ws.restore_report.chroma_full {
            Some(true) => Chroma::Full,
            Some(false) => Chroma::HalfBoth,
            None => Chroma::Other,
        };
        ws.api_report.encoder_family.clear();
        ws.api_report
            .encoder_family
            .push_str(&ws.restore_report.encoder_family);
        ws.api_report.quality = ws.restore_report.est_quality;
        ws.api_report.quality_scale.clear();
        ws.api_report
            .quality_scale
            .push_str(&ws.restore_report.quality_scale);
        ws.api_report.chroma = chroma;
        ws.api_report.deblocked = ws.restore_report.used_deblock_auto;
        ws.api_report.clamped_fraction.clear();
        ws.api_report
            .clamped_fraction
            .extend(ws.restore_report.projection.iter().map(|p| p.clamped_frac));

        if skip {
            return Ok(OutcomeKind::Unchanged(SkipReason::NotWorthIt {
                estimated_gain: predicted,
            }));
        }
        if ws.restore_report.skipped_model_high_q {
            return Ok(OutcomeKind::Unchanged(SkipReason::NearPristine));
        }
        let consistency = if consistency_unavailable {
            Consistency::NotEnforced(NotCertified::ChromaGeometry)
        } else {
            Consistency::Certified
        };
        if require_consistency && let Consistency::NotEnforced(why) = consistency {
            return Ok(OutcomeKind::Unchanged(SkipReason::ConsistencyUnavailable(
                why,
            )));
        }
        Ok(OutcomeKind::Restored(consistency))
    }

    /// Execute into `ws`, returning borrowed planar pixels and report views
    /// without allocating an owned [`Outcome`].
    ///
    /// When `ws` has already warmed up to the frame/tile dimensions (or was
    /// constructed with [`RepairWorkspace::with_capacity`]) and the caller's
    /// [`Source`](crate::source::Source) reuses its decode buffers (including
    /// [`Source::coefficients_view`](crate::source::Source::coefficients_view)),
    /// engine execution, guards, projection, and strided output writers perform
    /// zero heap allocations.
    ///
    /// (Note: when [`Routing::Smart`] runs under `smart-jpeg-restoration`, the
    /// external `zenanalyze::offer_for_request` feature scanner allocates its
    /// internal `OwnedOffer`.)
    pub fn run_into_workspace<'w>(
        self,
        ws: &'w mut RepairWorkspace,
    ) -> Result<WorkspaceOutcome<'w>, At<RestoreError>> {
        let options = Options {
            intent: self.intent,
            provenance: self.provenance,
            budget: self.budget,
            require_consistency: self.require_consistency,
            routing: self.routing,
        };
        let kind = Self::execute_with_cancel(
            self.restorer,
            self.source,
            options,
            self.threads,
            ws,
            self.cancel,
            #[cfg(feature = "smart-jpeg-restoration")]
            self.inbound_offers,
        )
        .at()?;
        let total = ws.width * ws.height * 3;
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

    /// Run it.
    pub fn run(self) -> Result<Outcome, At<RestoreError>> {
        let Self {
            restorer,
            source,
            intent,
            provenance,
            budget,
            routing,
            require_consistency,
            threads,
            workspace,
            cancel,
            #[cfg(feature = "smart-jpeg-restoration")]
            inbound_offers,
        } = self;

        let mut temp_ws;
        let (ws, take_planes) = match workspace {
            Some(ws) => (ws, false),
            None => {
                temp_ws = RepairWorkspace::new();
                (&mut temp_ws, true)
            }
        };

        let options = Options {
            intent,
            provenance,
            budget,
            require_consistency,
            routing,
        };
        let kind = Self::execute_with_cancel(
            restorer,
            source,
            options,
            threads,
            ws,
            cancel,
            #[cfg(feature = "smart-jpeg-restoration")]
            inbound_offers,
        )
        .at()?;
        let total = ws.width * ws.height * 3;
        let planes = if take_planes {
            ws.buf_a.truncate(total);
            core::mem::take(&mut ws.buf_a)
        } else {
            ws.buf_a[..total].to_vec()
        };
        let pixels = Pixels {
            planes,
            width: ws.width,
            height: ws.height,
        };
        let report = ws.api_report.clone();
        #[cfg(feature = "smart-jpeg-restoration")]
        let analysis_offers = core::mem::take(&mut ws.router_scratch.produced_offers);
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
