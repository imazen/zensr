//! Codec-supplied samples, probe metadata, and DCT coefficient views.
//!
//! `zensr` never parses or decodes JPEG files itself; a JPEG codec implements
//! [`Source`] to supply metadata, decoded coding-space RGB8 pixels, and
//! optional quantized DCT coefficients.

use crate::RestoreError;
use core::fmt;
use core::str::FromStr;
use how_far::Stop;
use whereat::{At, at};

/// Zigzag index → natural (row-major) index, JPEG standard order.
pub const ZIGZAG_TO_NATURAL: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// Color-unspecified 8-bit RGB format (`SampleLayout::RGB8`, `ColorSpace::Untagged`)
/// representing JPEG coding-space RGB samples prior to ICC conversion.
pub static CODING_RGB8: zenpixels::PixelFormat = zenpixels::PixelFormat::new_const(
    zenpixels::SampleLayout::RGB8,
    zenpixels::ColorSpace::untagged(3, zenpixels::AlphaMode::None),
);

/// Color-unspecified 32-bit float RGB format (`SampleLayout::RGBF32`, `ColorSpace::Untagged`)
/// representing JPEG coding-space RGB samples prior to ICC conversion.
pub static CODING_RGBF32: zenpixels::PixelFormat = zenpixels::PixelFormat::new_const(
    zenpixels::SampleLayout::RGBF32,
    zenpixels::ColorSpace::untagged(3, zenpixels::AlphaMode::None),
);

/// Codec-independent JPEG encoder family used by restoration policy and routing.
///
/// Mirrors `zenjpeg::detect::EncoderFamily` as a zero-allocation `Copy` enum.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum EncoderFamily {
    /// IJG tables + standard Huffman (libjpeg-turbo, Pillow, etc.).
    LibjpegTurbo,
    /// IJG tables + optimized Huffman (typically ImageMagick).
    ImageMagick,
    /// IJG tables where turbo/Pillow/ImageMagick cannot be distinguished.
    IjgFamily,
    /// Progressive + Robidoux tables + optimized Huffman (mozjpeg).
    Mozjpeg,
    /// 3-table YCbCr cjpegli / zenjpeg lineage.
    CjpegliYcbcr,
    /// 3-table XYB cjpegli / zenjpeg lineage.
    CjpegliXyb,
    /// Adobe Photoshop tables and APP14/APP13 markers.
    Photoshop,
    /// Windows GDI+ / WIC.
    WindowsImaging,
    /// Unrecognised or custom encoder tables.
    #[default]
    Unknown,
}

impl EncoderFamily {
    /// Stable canonical spelling matching calibrated routing categories.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LibjpegTurbo => "LibjpegTurbo",
            Self::ImageMagick => "ImageMagick",
            Self::IjgFamily => "IjgFamily",
            Self::Mozjpeg => "Mozjpeg",
            Self::CjpegliYcbcr => "CjpegliYcbcr",
            Self::CjpegliXyb => "CjpegliXyb",
            Self::Photoshop => "Photoshop",
            Self::WindowsImaging => "WindowsImaging",
            Self::Unknown => "Unknown",
        }
    }

    /// Parse from a canonical variant name (unknown names fall back to [`Self::Unknown`]).
    #[must_use]
    pub fn from_name(name: &str) -> Self {
        match name {
            "LibjpegTurbo" => Self::LibjpegTurbo,
            "ImageMagick" => Self::ImageMagick,
            "IjgFamily" => Self::IjgFamily,
            "Mozjpeg" => Self::Mozjpeg,
            "CjpegliYcbcr" | "Cjpegli" => Self::CjpegliYcbcr,
            "CjpegliXyb" => Self::CjpegliXyb,
            "Photoshop" => Self::Photoshop,
            "WindowsImaging" => Self::WindowsImaging,
            _ => Self::Unknown,
        }
    }

    /// True for adaptive-quantization cjpegli/zenjpeg families (`CjpegliYcbcr`, `CjpegliXyb`).
    #[must_use]
    pub const fn is_cjpegli(self) -> bool {
        matches!(self, Self::CjpegliYcbcr | Self::CjpegliXyb)
    }

    /// True for families measured to quantize via plain round-to-nearest.
    #[must_use]
    pub const fn is_round_to_nearest(self) -> bool {
        matches!(
            self,
            Self::LibjpegTurbo
                | Self::IjgFamily
                | Self::ImageMagick
                | Self::WindowsImaging
                | Self::Photoshop
        )
    }
}

impl fmt::Display for EncoderFamily {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for EncoderFamily {
    type Err = core::convert::Infallible;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Ok(Self::from_name(s))
    }
}

/// Codec-independent quality scale reported by the JPEG probe.
///
/// Mirrors `zenjpeg::detect::QualityScale` as a zero-allocation `Copy` enum.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum QualityScale {
    /// IJG quality 1..=100 (standard JPEG scale).
    IjgQuality,
    /// mozjpeg quality 1..=100 (Robidoux preset).
    MozjpegQuality,
    /// Butteraugli distance (lower is higher fidelity; 1.0 ≈ visually lossless).
    ButteraugliDistance,
    /// Windows GDI+ / WIC quality 1..=100.
    WindowsQuality,
    /// Unrecognised or absent quality scale.
    #[default]
    Unknown,
}

impl QualityScale {
    /// Stable canonical spelling matching calibrated routing categories.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::IjgQuality => "IjgQuality",
            Self::MozjpegQuality => "MozjpegQuality",
            Self::ButteraugliDistance => "ButteraugliDistance",
            Self::WindowsQuality => "WindowsQuality",
            Self::Unknown => "Unknown",
        }
    }

    /// Parse from a canonical variant name (unknown names fall back to [`Self::Unknown`]).
    #[must_use]
    pub fn from_name(name: &str) -> Self {
        match name {
            "IjgQuality" => Self::IjgQuality,
            "MozjpegQuality" => Self::MozjpegQuality,
            "ButteraugliDistance" => Self::ButteraugliDistance,
            "WindowsQuality" => Self::WindowsQuality,
            _ => Self::Unknown,
        }
    }
}

impl fmt::Display for QualityScale {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for QualityScale {
    type Err = core::convert::Infallible;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Ok(Self::from_name(s))
    }
}

/// Codec-independent chroma subsampling geometry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Subsampling {
    /// 4:4:4 — full chroma resolution.
    S444,
    /// 4:2:2 — horizontally subsampled chroma.
    S422,
    /// 4:2:0 — horizontally and vertically subsampled chroma.
    S420,
    /// 4:4:0 — vertically subsampled chroma.
    S440,
    /// Single-component grayscale.
    Gray,
    /// Exotic or unspecified sampling geometry.
    #[default]
    Other,
}

impl Subsampling {
    /// Stable canonical spelling matching probe identifiers.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::S444 => "S444",
            Self::S422 => "S422",
            Self::S420 => "S420",
            Self::S440 => "S440",
            Self::Gray => "Gray",
            Self::Other => "Other",
        }
    }

    /// Parse from a canonical variant name (unknown names fall back to [`Self::Other`]).
    #[must_use]
    pub fn from_name(name: &str) -> Self {
        match name {
            "S444" => Self::S444,
            "S422" => Self::S422,
            "S420" => Self::S420,
            "S440" => Self::S440,
            "Gray" => Self::Gray,
            _ => Self::Other,
        }
    }
}

impl fmt::Display for Subsampling {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Subsampling {
    type Err = core::convert::Infallible;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Ok(Self::from_name(s))
    }
}

/// Image width and height in pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Dimensions {
    pub width: u32,
    pub height: u32,
}

impl Dimensions {
    /// Construct image dimensions.
    #[must_use]
    pub const fn new(width: u32, height: u32) -> Self {
        Self { width, height }
    }
}

/// Estimated or encoder-recorded JPEG quality value and scale.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct Quality {
    /// Quality score on `scale` (`0.0` when `scale == QualityScale::Unknown`).
    pub value: f32,
    /// Which quality scale `value` uses.
    pub scale: QualityScale,
    /// True when authenticated encoder metadata recorded `value` directly
    /// rather than estimating it from quantization tables.
    pub recorded: bool,
}

impl Quality {
    /// Construct an estimated quality value on `scale`.
    #[must_use]
    pub const fn new(value: f32, scale: QualityScale) -> Self {
        Self {
            value,
            scale,
            recorded: false,
        }
    }

    /// Unknown or absent quality estimate.
    #[must_use]
    pub const fn unknown() -> Self {
        Self {
            value: 0.0,
            scale: QualityScale::Unknown,
            recorded: false,
        }
    }

    /// Mark whether `value` came from an authenticated encoder record.
    #[must_use]
    pub const fn with_recorded(mut self, recorded: bool) -> Self {
        self.recorded = recorded;
        self
    }
}

impl Default for Quality {
    fn default() -> Self {
        Self::unknown()
    }
}

/// Codec fingerprint after applying any authenticated encoder metadata.
///
/// Construct via [`JpegInfo::new`] and attach known fields with its builder
/// methods. Fields are private so future probe evidence can be added without
/// breaking `Source` implementors.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct JpegInfo {
    dimensions: Dimensions,
    encoder: EncoderFamily,
    subsampling: Subsampling,
    quality: Quality,
    num_components: u8,
    adaptive_quantization: Option<bool>,
    encoded_len: usize,
}

impl JpegInfo {
    /// Construct minimal JPEG metadata for an image of `dimensions` with
    /// `num_components` colour components (typically `3` for YCbCr/RGB, `1`
    /// for grayscale, `4` for CMYK/YCCK).
    #[must_use]
    pub const fn new(dimensions: Dimensions, num_components: u8) -> Self {
        Self {
            dimensions,
            encoder: EncoderFamily::Unknown,
            subsampling: Subsampling::Other,
            quality: Quality::unknown(),
            num_components,
            adaptive_quantization: None,
            encoded_len: 0,
        }
    }

    /// Set the detected or recorded encoder family.
    #[must_use]
    pub const fn with_encoder(mut self, encoder: EncoderFamily) -> Self {
        self.encoder = encoder;
        self
    }

    /// Set the chroma subsampling geometry.
    #[must_use]
    pub const fn with_subsampling(mut self, subsampling: Subsampling) -> Self {
        self.subsampling = subsampling;
        self
    }

    /// Set the estimated or recorded quality.
    #[must_use]
    pub const fn with_quality(mut self, quality: Quality) -> Self {
        self.quality = quality;
        self
    }

    /// Declare whether adaptive quantization (e.g. jpegli AQ) was known to be
    /// enabled (`Some(true)`), disabled (`Some(false)`), or unknown (`None`).
    #[must_use]
    pub const fn with_adaptive_quantization(mut self, aq: Option<bool>) -> Self {
        self.adaptive_quantization = aq;
        self
    }

    /// Set the compressed JPEG byte length (informational only; routing ignores
    /// file byte size to stay invariant under opaque metadata padding).
    #[must_use]
    pub const fn with_encoded_len(mut self, encoded_len: usize) -> Self {
        self.encoded_len = encoded_len;
        self
    }

    #[must_use]
    pub const fn dimensions(&self) -> Dimensions {
        self.dimensions
    }

    #[must_use]
    pub const fn encoder(&self) -> EncoderFamily {
        self.encoder
    }

    #[must_use]
    pub const fn subsampling(&self) -> Subsampling {
        self.subsampling
    }

    #[must_use]
    pub const fn quality(&self) -> Quality {
        self.quality
    }

    #[must_use]
    pub const fn num_components(&self) -> u8 {
        self.num_components
    }

    #[must_use]
    pub const fn is_recorded(&self) -> bool {
        self.quality.recorded
    }

    #[must_use]
    pub const fn adaptive_quantization(&self) -> Option<bool> {
        self.adaptive_quantization
    }

    #[must_use]
    pub const fn jpegli_aq_off(&self) -> bool {
        matches!(self.adaptive_quantization, Some(false))
    }

    #[must_use]
    pub const fn encoded_len(&self) -> usize {
        self.encoded_len
    }
}

/// Borrowed 8×8 JPEG DCT coefficient grid in standard 64-element zigzag order.
///
/// Matches the zero-copy `(coeffs: &[i16], blocks_wide, blocks_high)` layout
/// exposed by `zenjpeg` (`ComponentCoefficients`) and sibling vision crates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JpegDctBlocks<'a> {
    coeffs: &'a [i16],
    blocks_wide: usize,
    blocks_high: usize,
    quant_table: Option<&'a [u16; 64]>,
}

impl<'a> JpegDctBlocks<'a> {
    /// Construct a validated JPEG 8×8 zigzag DCT block grid.
    ///
    /// Rejects zero dimensions, integer overflow, or slices shorter than
    /// `blocks_wide * blocks_high * 64`. Any trailing padding beyond
    /// `blocks_wide * blocks_high * 64` is trimmed so [`coeffs()`](Self::coeffs)
    /// always has exact block-grid length.
    pub fn new(
        coeffs: &'a [i16],
        blocks_wide: usize,
        blocks_high: usize,
    ) -> Result<Self, At<RestoreError>> {
        if blocks_wide == 0 || blocks_high == 0 {
            return Err(at!(RestoreError::InvalidInput(
                "JPEG DCT block grid must have non-zero width and height",
            )));
        }
        let needed = blocks_wide
            .checked_mul(blocks_high)
            .and_then(|n| n.checked_mul(64))
            .ok_or_else(|| {
                at!(RestoreError::InvalidInput(
                    "JPEG block grid dimensions overflow"
                ))
            })?;
        let exact = coeffs.get(..needed).ok_or_else(|| {
            at!(RestoreError::InvalidInput(
                "JPEG DCT coefficient slice too small for blocks_wide * blocks_high * 64",
            ))
        })?;
        Ok(Self {
            coeffs: exact,
            blocks_wide,
            blocks_high,
            quant_table: None,
        })
    }

    /// Attach a 64-element zigzag quantization table.
    #[must_use]
    pub fn with_quant_table(mut self, quant_table: &'a [u16; 64]) -> Self {
        self.quant_table = Some(quant_table);
        self
    }

    /// Exact `blocks_wide * blocks_high * 64` quantized DCT coefficients in zigzag order.
    #[must_use]
    pub const fn coeffs(&self) -> &'a [i16] {
        self.coeffs
    }

    /// Number of 8×8 blocks horizontally.
    #[must_use]
    pub const fn blocks_wide(&self) -> usize {
        self.blocks_wide
    }

    /// Number of 8×8 blocks vertically.
    #[must_use]
    pub const fn blocks_high(&self) -> usize {
        self.blocks_high
    }

    /// Optional 64-element quantization table in zigzag order.
    #[must_use]
    pub const fn quant_table(&self) -> Option<&'a [u16; 64]> {
        self.quant_table
    }
}

/// Validated component DCT coefficients in JPEG zigzag order (zero-copy).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Component<'a> {
    coeffs: &'a [i16],
    blocks_wide: usize,
    blocks_high: usize,
    quant_table_idx: u8,
    h_samp: u8,
    v_samp: u8,
}

impl<'a> Component<'a> {
    /// Construct a validated component coefficient view in JPEG zigzag order.
    ///
    /// Rejects zero block dimensions, zero sampling factors, overflow, or
    /// undersized coefficient slices.
    pub fn new(
        coeffs: &'a [i16],
        blocks_wide: usize,
        blocks_high: usize,
        quant_table_idx: u8,
        h_samp: u8,
        v_samp: u8,
    ) -> Result<Self, At<RestoreError>> {
        let blocks = JpegDctBlocks::new(coeffs, blocks_wide, blocks_high)?;
        Self::from_dct_blocks(blocks, quant_table_idx, h_samp, v_samp)
    }

    /// Wrap a validated [`JpegDctBlocks`] grid with JPEG component metadata.
    pub fn from_dct_blocks(
        blocks: JpegDctBlocks<'a>,
        quant_table_idx: u8,
        h_samp: u8,
        v_samp: u8,
    ) -> Result<Self, At<RestoreError>> {
        if h_samp == 0 || v_samp == 0 {
            return Err(at!(RestoreError::InvalidInput(
                "JPEG component sampling factors must be non-zero",
            )));
        }
        Ok(Self {
            coeffs: blocks.coeffs,
            blocks_wide: blocks.blocks_wide,
            blocks_high: blocks.blocks_high,
            quant_table_idx,
            h_samp,
            v_samp,
        })
    }

    /// Exact `blocks_wide * blocks_high * 64` zigzag coefficients.
    #[must_use]
    pub const fn coeffs(&self) -> &'a [i16] {
        self.coeffs
    }

    #[must_use]
    pub const fn blocks_wide(&self) -> usize {
        self.blocks_wide
    }

    #[must_use]
    pub const fn blocks_high(&self) -> usize {
        self.blocks_high
    }

    #[must_use]
    pub const fn quant_table_idx(&self) -> u8 {
        self.quant_table_idx
    }

    #[must_use]
    pub const fn h_samp(&self) -> u8 {
        self.h_samp
    }

    #[must_use]
    pub const fn v_samp(&self) -> u8 {
        self.v_samp
    }

    /// Borrow this component's 8×8 zigzag coefficient grid as [`JpegDctBlocks`].
    #[must_use]
    pub const fn dct_blocks(&self) -> JpegDctBlocks<'a> {
        JpegDctBlocks {
            coeffs: self.coeffs,
            blocks_wide: self.blocks_wide,
            blocks_high: self.blocks_high,
            quant_table: None,
        }
    }
}

/// Stack-borrowed view of up to 4 JPEG component coefficient planes and DQT
/// tables, requiring zero heap allocations.
#[derive(Clone, Copy, Debug)]
pub struct CoefficientsView<'a> {
    components: [Option<Component<'a>>; 4],
    stored: usize,
    total_components: usize,
    quant_tables: &'a [Option<[u16; 64]>],
}

impl<'a> CoefficientsView<'a> {
    /// Construct a zero-allocation stack view from a borrowed slice of
    /// validated components and natural-order (row-major 8×8) DQT tables.
    ///
    /// At most 4 components are retained inline; [`total_components()`](Self::total_components)
    /// records the full count passed in.
    #[must_use]
    pub fn new(components: &[Component<'a>], quant_tables: &'a [Option<[u16; 64]>]) -> Self {
        let mut arr = [None; 4];
        let stored = components.len().min(4);
        for (dst, &src) in arr[..stored].iter_mut().zip(&components[..stored]) {
            *dst = Some(src);
        }
        Self {
            components: arr,
            stored,
            total_components: components.len(),
            quant_tables,
        }
    }

    /// Total number of components reported by the codec (including any past 4).
    #[must_use]
    pub const fn total_components(&self) -> usize {
        self.total_components
    }

    /// Number of inline components stored in this view (`<= 4`).
    #[must_use]
    pub const fn len(&self) -> usize {
        self.stored
    }

    /// True when the view holds zero components.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.stored == 0
    }

    /// Get inline component `idx` (`0..4`).
    #[must_use]
    pub fn get(&self, idx: usize) -> Option<&Component<'a>> {
        self.components.get(idx).and_then(Option::as_ref)
    }

    /// Borrow the first (luma) component if present.
    #[must_use]
    pub fn first(&self) -> Option<&Component<'a>> {
        self.get(0)
    }

    /// Iterate over the inline borrowed components (`0..self.len()`).
    pub fn iter(&self) -> impl Iterator<Item = &Component<'a>> {
        self.components[..self.stored].iter().flatten()
    }

    /// Raw slice of natural-order DQT tables.
    #[must_use]
    pub const fn quant_tables(&self) -> &'a [Option<[u16; 64]>] {
        self.quant_tables
    }

    /// Borrow quantization table `idx` in 8×8 natural (row-major) order.
    #[must_use]
    pub fn quant_table_natural(&self, idx: u8) -> Option<&'a [u16; 64]> {
        self.quant_tables
            .get(usize::from(idx))
            .and_then(Option::as_ref)
    }

    /// Return quantization table `idx` permuted into 64-element JPEG zigzag order.
    #[must_use]
    pub fn quant_table_zigzag(&self, idx: u8) -> Option<[u16; 64]> {
        let qt = self.quant_table_natural(idx)?;
        Some(std::array::from_fn(|k| qt[ZIGZAG_TO_NATURAL[k]]))
    }
}

/// Validated strided interleaved RGB8 view in the JPEG's coding color space,
/// before ICC conversion.
#[derive(Clone, Copy, Debug)]
pub struct EncodedRgb8<'a> {
    data: &'a [u8],
    width: u32,
    height: u32,
    stride: usize,
}

impl<'a> EncodedRgb8<'a> {
    /// Construct a tightly packed (`stride = width * 3`) RGB8 view, validating
    /// dimensions and slice length.
    pub fn new(data: &'a [u8], width: u32, height: u32) -> Result<Self, At<RestoreError>> {
        let stride = (width as usize)
            .checked_mul(3)
            .ok_or_else(|| at!(RestoreError::InvalidInput("RGB8 row width overflow")))?;
        Self::new_strided(data, width, height, stride)
    }

    /// Construct a strided RGB8 view (`stride >= width * 3`), validating that
    /// `data` covers all `height` rows (allowing an unpadded final row).
    pub fn new_strided(
        data: &'a [u8],
        width: u32,
        height: u32,
        stride: usize,
    ) -> Result<Self, At<RestoreError>> {
        let row_bytes = (width as usize)
            .checked_mul(3)
            .ok_or_else(|| at!(RestoreError::InvalidInput("RGB8 row width overflow")))?;
        if stride < row_bytes {
            return Err(at!(RestoreError::InvalidInput(
                "row stride smaller than width * 3",
            )));
        }
        let expected = if height == 0 {
            0
        } else {
            (height as usize - 1)
                .checked_mul(stride)
                .and_then(|n| n.checked_add(row_bytes))
                .ok_or_else(|| {
                    at!(RestoreError::InvalidInput(
                        "RGB8 strided buffer size overflow",
                    ))
                })?
        };
        if data.len() < expected {
            return Err(at!(RestoreError::InvalidInput(
                "RGB8 slice too small for given dimensions and stride",
            )));
        }
        Ok(Self {
            data,
            width,
            height,
            stride,
        })
    }

    #[must_use]
    pub const fn data(&self) -> &'a [u8] {
        self.data
    }

    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    #[must_use]
    pub const fn stride(&self) -> usize {
        self.stride
    }

    #[must_use]
    pub const fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Borrow any single-slab 8-bit 3-channel RGB [`zenpixels::PixelView`] as a
    /// zero-copy strided [`EncodedRgb8`].
    ///
    /// Note that `zensr` operates in the JPEG's coding RGB space before ICC
    /// conversion; any colorimetry attached to `view` is the caller/codec's
    /// responsibility to preserve across restoration.
    pub fn from_pixel_view(view: zenpixels::PixelView<'a>) -> Result<Self, At<RestoreError>> {
        if view.format().layout() != zenpixels::SampleLayout::RGB8 {
            return Err(at!(RestoreError::UnsupportedPixels(
                "EncodedRgb8 requires an 8-bit 3-channel RGB PixelView",
            )));
        }
        let (data, stride) = view.as_strided().ok_or_else(|| {
            at!(RestoreError::UnsupportedPixels(
                "EncodedRgb8 requires a contiguous single-band strided PixelView",
            ))
        })?;
        Self::new_strided(data, view.width(), view.height(), stride)
    }
}

impl<'a> TryFrom<zenpixels::PixelView<'a>> for EncodedRgb8<'a> {
    type Error = At<RestoreError>;

    fn try_from(view: zenpixels::PixelView<'a>) -> Result<Self, Self::Error> {
        Self::from_pixel_view(view)
    }
}

/// Converts [`EncodedRgb8`] into a [`zenpixels::PixelView`] tagged with
/// [`CODING_RGB8`] (`ColorSpace::Untagged`), reflecting that [`EncodedRgb8`]
/// holds coding-space RGB samples prior to ICC conversion rather than
/// guaranteed sRGB.
impl<'a> TryFrom<EncodedRgb8<'a>> for zenpixels::PixelView<'a> {
    type Error = At<RestoreError>;

    fn try_from(rgb: EncodedRgb8<'a>) -> Result<Self, Self::Error> {
        zenpixels::PixelView::new(rgb.data, rgb.width, rgb.height, rgb.stride, &CODING_RGB8)
            .map_err(|e| {
                at!(RestoreError::InvalidInput("invalid RGB8 pixel view layout"))
                    .at_string(move || format!("zenpixels buffer error: {e}"))
            })
    }
}

/// Which decoded RGB representation `zensr` requests from a [`Source`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum DecodeMode {
    /// Plain pixel-exact JPEG decode (always used for `Outcome::Unchanged` and
    /// for qualities above the deblock threshold).
    Plain,
    /// Coefficient-domain deblocked decode (used only when restoring low-quality
    /// Annex-K JPEGs where measured quality improves). Codecs that do not
    /// implement deblocking may serve their plain decode here.
    Deblocked,
}

/// What `zensr` needs prepared before the next step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Needs {
    pixels: Option<DecodeMode>,
    coefficients: bool,
}

impl Needs {
    /// Request decoded RGB8 pixels in `mode`.
    #[must_use]
    pub const fn pixels_only(mode: DecodeMode) -> Self {
        Self {
            pixels: Some(mode),
            coefficients: false,
        }
    }

    /// Request quantized DCT coefficients (for routing or projection).
    #[must_use]
    pub const fn coefficients_only() -> Self {
        Self {
            pixels: None,
            coefficients: true,
        }
    }

    /// Request both decoded RGB8 pixels in `mode` and quantized DCT coefficients.
    #[must_use]
    pub const fn pixels_and_coefficients(mode: DecodeMode) -> Self {
        Self {
            pixels: Some(mode),
            coefficients: true,
        }
    }

    /// Which decoded pixel mode is needed, if any.
    #[must_use]
    pub const fn pixels(&self) -> Option<DecodeMode> {
        self.pixels
    }

    /// Whether quantized DCT coefficients are needed.
    #[must_use]
    pub const fn coefficients(&self) -> bool {
        self.coefficients
    }
}

/// Codec-owned JPEG data provider.
///
/// The codec owns parsing, allocation limits, color management, orientation,
/// and decoding; `zensr` owns all restoration policy, CNN inference, guards,
/// and DCT coefficient projection.
///
/// # Protocol
/// 1. `zensr` reads [`Source::info`] first (zero decode cost).
/// 2. Before reading pixels or coefficients, `zensr` calls [`Source::prepare`]
///    with the requested [`Needs`] and a cooperative [`Stop`] token.
/// 3. `zensr` then calls [`Source::pixels`] and/or [`Source::coefficients_view`].
///    A plain-only codec that cannot expose DCT coefficients may leave
///    [`Source::coefficients_view`] returning `Ok(None)`; `zensr` falls back to
///    header-only gain estimates and reports `NotProjected::MissingCoefficients`.
pub trait Source {
    /// Cheap header-level JPEG metadata (no pixel decode).
    fn info(&self) -> &JpegInfo;

    /// Prepare whichever pixel buffer and/or coefficient grid `needs` requests,
    /// honouring cooperative cancellation via `stop`.
    fn prepare(&mut self, needs: Needs, stop: &dyn Stop) -> Result<(), At<RestoreError>>;

    /// Borrow the previously prepared RGB8 coding-space pixels for `mode`.
    fn pixels(&self, mode: DecodeMode) -> Result<EncodedRgb8<'_>, At<RestoreError>>;

    /// Borrow a zero-allocation stack view of up to 4 quantized DCT component
    /// planes and natural-order DQT tables, or `Ok(None)` if this codec does
    /// not expose DCT coefficients.
    fn coefficients_view(&self) -> Result<Option<CoefficientsView<'_>>, At<RestoreError>> {
        Ok(None)
    }
}
