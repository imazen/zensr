//! Codec-supplied samples and coefficient views. This crate never decodes JPEG.
use crate::RestoreError;
use whereat::At;

/// Zigzag index -> natural (row-major) index, JPEG standard order.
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

#[derive(Clone, Copy, Debug)]
pub struct Dimensions {
    pub width: u32,
    pub height: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct Quality {
    pub value: f32,
    pub scale: QualityScale,
}

/// Codec fingerprint after applying any authenticated encoder metadata.
#[derive(Clone, Copy, Debug)]
pub struct JpegInfo {
    pub dimensions: Dimensions,
    pub encoder: EncoderFamily,
    pub subsampling: Subsampling,
    pub quality: Quality,
    pub num_components: u8,
    pub recorded: bool,
    pub jpegli_aq_off: bool,
    pub encoded_len: usize,
}

/// Borrowed 8×8 JPEG DCT coefficient grid in standard 64-element zigzag order.
///
/// Matches the zero-copy `(coeffs: &[i16], blocks_wide, blocks_high)` layout
/// exposed by `zenjpeg` (`ComponentCoefficients`) and `zensally`
/// (`zensally::JpegDctBlocks`), so a single decoded coefficient plane can feed
/// both restoration projection and smart-crop AC energy folding without copying
/// or reordering coefficients.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JpegDctBlocks<'a> {
    /// Quantized (or dequantized) 8×8 block coefficients in JPEG zigzag order:
    /// `blocks_wide * blocks_high * 64` `i16` elements, row-major by block.
    /// Within each 64-element block slice `b`, `b[0]` is DC and `b[1..64]` are
    /// the 63 AC coefficients in zigzag order.
    pub coeffs: &'a [i16],
    /// Number of 8×8 blocks horizontally.
    pub blocks_wide: usize,
    /// Number of 8×8 blocks vertically.
    pub blocks_high: usize,
    /// Optional 64-element quantization table in JPEG zigzag order (matching
    /// `coeffs`). Note that [`Coefficients::quant_tables`] stores DQT tables in
    /// 8×8 natural (row-major) order; use [`Coefficients::quant_table_zigzag`]
    /// when converting a DQT table to zigzag order.
    pub quant_table: Option<&'a [u16; 64]>,
}

impl<'a> JpegDctBlocks<'a> {
    /// Construct a borrowed JPEG 8×8 zigzag DCT block grid, validating that
    /// `coeffs.len() >= blocks_wide * blocks_high * 64`.
    pub fn new(
        coeffs: &'a [i16],
        blocks_wide: usize,
        blocks_high: usize,
    ) -> Result<Self, &'static str> {
        let needed = blocks_wide
            .checked_mul(blocks_high)
            .and_then(|n| n.checked_mul(64))
            .ok_or("JPEG block grid dimensions overflow")?;
        if coeffs.len() < needed {
            return Err("JPEG DCT coefficient slice too small for blocks_wide * blocks_high * 64");
        }
        Ok(Self {
            coeffs,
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
}

/// Component coefficients in JPEG zigzag order; no coefficient samples are copied.
#[derive(Clone, Copy, Debug)]
pub struct Component<'a> {
    pub coeffs: &'a [i16],
    pub blocks_wide: usize,
    pub blocks_high: usize,
    pub quant_table_idx: u8,
    pub h_samp: u8,
    pub v_samp: u8,
}

impl<'a> Component<'a> {
    /// Construct a validated component coefficient view in JPEG zigzag order.
    pub fn new(
        coeffs: &'a [i16],
        blocks_wide: usize,
        blocks_high: usize,
        quant_table_idx: u8,
        h_samp: u8,
        v_samp: u8,
    ) -> Result<Self, &'static str> {
        let blocks = JpegDctBlocks::new(coeffs, blocks_wide, blocks_high)?;
        Ok(Self::from_dct_blocks(
            blocks,
            quant_table_idx,
            h_samp,
            v_samp,
        ))
    }

    /// Wrap a validated [`JpegDctBlocks`] grid with JPEG component metadata.
    #[must_use]
    pub fn from_dct_blocks(
        blocks: JpegDctBlocks<'a>,
        quant_table_idx: u8,
        h_samp: u8,
        v_samp: u8,
    ) -> Self {
        Self {
            coeffs: blocks.coeffs,
            blocks_wide: blocks.blocks_wide,
            blocks_high: blocks.blocks_high,
            quant_table_idx,
            h_samp,
            v_samp,
        }
    }

    /// Borrow this component's 8×8 zigzag coefficient grid as [`JpegDctBlocks`].
    pub fn dct_blocks(&self) -> Result<JpegDctBlocks<'a>, &'static str> {
        JpegDctBlocks::new(self.coeffs, self.blocks_wide, self.blocks_high)
    }
}

#[derive(Debug)]
pub struct Coefficients<'a> {
    pub components: Vec<Component<'a>>,
    /// 8×8 quantization tables in natural (row-major) order, indexed by
    /// [`Component::quant_table_idx`].
    pub quant_tables: &'a [Option<[u16; 64]>],
}

impl<'a> Coefficients<'a> {
    /// Borrow quantization table `idx` in 8×8 natural (row-major) order.
    #[must_use]
    pub fn quant_table_natural(&self, idx: u8) -> Option<&'a [u16; 64]> {
        self.quant_tables
            .get(usize::from(idx))
            .and_then(Option::as_ref)
    }

    /// Return quantization table `idx` permuted into 64-element JPEG zigzag
    /// order (matching [`Component::coeffs`] and [`JpegDctBlocks::coeffs`]).
    #[must_use]
    pub fn quant_table_zigzag(&self, idx: u8) -> Option<[u16; 64]> {
        let qt = self.quant_table_natural(idx)?;
        Some(std::array::from_fn(|k| qt[ZIGZAG_TO_NATURAL[k]]))
    }
}

/// Stack-borrowed view of up to 4 JPEG component coefficient planes and DQT
/// tables, avoiding the per-call `Vec` allocation of [`Coefficients`] on warm
/// workspace execution paths.
#[derive(Clone, Copy, Debug)]
pub struct CoefficientsView<'a> {
    components: [Option<Component<'a>>; 4],
    stored: usize,
    total_components: usize,
    /// 8×8 quantization tables in natural (row-major) order.
    pub quant_tables: &'a [Option<[u16; 64]>],
}

impl<'a> CoefficientsView<'a> {
    /// Construct a zero-allocation stack view from a borrowed slice of components.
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

    /// Construct from an owned-`Vec` [`Coefficients`] container.
    #[must_use]
    pub fn from_coefficients(coeffs: &Coefficients<'a>) -> Self {
        Self::new(&coeffs.components, coeffs.quant_tables)
    }

    /// Total number of components reported by the codec (including any past 4).
    #[must_use]
    pub fn total_components(&self) -> usize {
        self.total_components
    }

    /// Number of inline components stored in this view (`<= 4`).
    #[must_use]
    pub fn len(&self) -> usize {
        self.stored
    }

    /// True when the view holds zero components.
    #[must_use]
    pub fn is_empty(&self) -> bool {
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

/// Interleaved RGB8 in the JPEG's coding color space, before ICC conversion.
#[derive(Clone, Copy, Debug)]
pub struct EncodedRgb8<'a> {
    pub data: &'a [u8],
    pub width: u32,
    pub height: u32,
    pub stride: usize,
}

impl<'a> EncodedRgb8<'a> {
    /// Construct a tightly packed (`stride = width * 3`) RGB8 view, validating
    /// dimensions and slice length.
    pub fn new(data: &'a [u8], width: u32, height: u32) -> Result<Self, &'static str> {
        let stride = (width as usize)
            .checked_mul(3)
            .ok_or("RGB8 row width overflow")?;
        Self::new_strided(data, width, height, stride)
    }

    /// Construct a strided RGB8 view (`stride >= width * 3`), validating that
    /// `data` covers all `height` rows (allowing an unpadded final row).
    pub fn new_strided(
        data: &'a [u8],
        width: u32,
        height: u32,
        stride: usize,
    ) -> Result<Self, &'static str> {
        let row_bytes = (width as usize)
            .checked_mul(3)
            .ok_or("RGB8 row width overflow")?;
        if stride < row_bytes {
            return Err("row stride smaller than width * 3");
        }
        let expected = if height == 0 {
            0
        } else {
            (height as usize - 1)
                .checked_mul(stride)
                .and_then(|n| n.checked_add(row_bytes))
                .ok_or("RGB8 strided buffer size overflow")?
        };
        if data.len() < expected {
            return Err("RGB8 slice too small for given dimensions and stride");
        }
        Ok(Self {
            data,
            width,
            height,
            stride,
        })
    }

    pub fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Borrow any single-slab 8-bit 3-channel RGB [`zenpixels::PixelView`] as a
    /// zero-copy strided [`EncodedRgb8`].
    ///
    /// Note that `zensr` operates in the JPEG's coding RGB space before ICC
    /// conversion; any colorimetry attached to `view` is the caller/codec's
    /// responsibility to preserve across restoration.
    pub fn from_pixel_view(view: zenpixels::PixelView<'a>) -> Result<Self, &'static str> {
        if view.format().layout() != zenpixels::SampleLayout::RGB8 {
            return Err("EncodedRgb8 requires an 8-bit 3-channel RGB PixelView");
        }
        let (data, stride) = view
            .as_strided()
            .ok_or("EncodedRgb8 requires a contiguous single-band strided PixelView")?;
        Ok(Self {
            data,
            width: view.width(),
            height: view.height(),
            stride,
        })
    }
}

impl<'a> TryFrom<zenpixels::PixelView<'a>> for EncodedRgb8<'a> {
    type Error = &'static str;

    fn try_from(view: zenpixels::PixelView<'a>) -> Result<Self, Self::Error> {
        Self::from_pixel_view(view)
    }
}

/// Converts [`EncodedRgb8`] into a [`zenpixels::PixelView`] tagged with
/// [`CODING_RGB8`] (`ColorSpace::Untagged`), reflecting that [`EncodedRgb8`]
/// holds coding-space RGB samples prior to ICC conversion rather than
/// guaranteed sRGB.
impl<'a> TryFrom<EncodedRgb8<'a>> for zenpixels::PixelView<'a> {
    type Error = At<zenpixels::BufferError>;

    fn try_from(rgb: EncodedRgb8<'a>) -> Result<Self, Self::Error> {
        zenpixels::PixelView::new(rgb.data, rgb.width, rgb.height, rgb.stride, &CODING_RGB8)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeMode {
    Plain,
    Deblocked,
}

#[derive(Clone, Copy, Debug)]
pub struct Needs {
    pub pixels: Option<DecodeMode>,
    pub coefficients: bool,
}

/// The codec owns parsing, allocation limits and decoding. The engine owns all repair policy.
pub trait Source {
    fn info(&self) -> &JpegInfo;
    fn prepare(&mut self, needs: Needs) -> Result<(), At<RestoreError>>;
    fn pixels(&self, mode: DecodeMode) -> Result<EncodedRgb8<'_>, At<RestoreError>>;
    fn coefficients(&self) -> Result<Coefficients<'_>, At<RestoreError>>;

    /// Return a stack-borrowed view of up to 4 component coefficient planes
    /// without allocating a per-call `Vec` when overridden by the codec.
    ///
    /// The default implementation delegates to [`Source::coefficients`] for
    /// full backwards compatibility with existing `Source` implementations.
    fn coefficients_view(&self) -> Result<CoefficientsView<'_>, At<RestoreError>> {
        let coeffs = self.coefficients()?;
        Ok(CoefficientsView::from_coefficients(&coeffs))
    }
}
