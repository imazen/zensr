//! Safe-Rust (`#![forbid(unsafe_code)]`) SIMD CNN kernels, halo tiling,
//! quantization-consistency projection, guards, and thread-scaling planner.
//!
//! Exposed publicly only behind the unstable `__internals` feature for workspace
//! tools and benchmarks; stable callers should use the root `zensr` APIs.

#[cfg(any(
    feature = "jpeg-restoration-core",
    feature = "upscale-core",
    feature = "model-loader"
))]
pub mod adopted;
#[cfg(feature = "jpeg-restoration-core")]
pub mod consist;
#[cfg(any(
    feature = "jpeg-restoration-core",
    feature = "upscale-core",
    feature = "model-loader"
))]
pub mod guards;
#[cfg(any(
    feature = "jpeg-restoration-core",
    feature = "upscale-core",
    feature = "model-loader"
))]
pub mod scaling;

#[cfg(all(
    any(
        feature = "jpeg-restoration-core",
        feature = "upscale-core",
        feature = "model-loader"
    ),
    feature = "__internals"
))]
pub mod simd;
#[cfg(all(
    any(
        feature = "jpeg-restoration-core",
        feature = "upscale-core",
        feature = "model-loader"
    ),
    not(feature = "__internals")
))]
#[allow(dead_code)]
pub(crate) mod simd;

#[cfg(feature = "upscale-core")]
pub mod px;
#[cfg(feature = "upscale-core")]
pub mod spanf;
#[cfg(feature = "upscale-core")]
pub mod tiled;

#[cfg(all(
    feature = "__internals",
    any(
        feature = "jpeg-restoration-core",
        feature = "upscale-core",
        feature = "model-loader"
    )
))]
pub use scaling::{effective_threads, thread_saturation};

#[cfg(all(feature = "__internals", feature = "upscale-core"))]
pub use px::{PxError, spanf_x4_px, spanf_x4_px_with_pulse};
#[cfg(all(feature = "__internals", feature = "upscale-core"))]
pub use simd::spanf_x4_simd;
#[cfg(all(feature = "__internals", feature = "upscale-core"))]
pub use spanf::{
    CAT_CH, FC, NEAR_CH, S2, Scratch, SpanfModel, SpanfWeights, TENSOR_LAYOUT, TOTAL_FLOATS,
    decode_f16_weights, decode_int8pc_weights, spanf_x4,
};
#[cfg(all(feature = "__internals", feature = "upscale-core"))]
pub use tiled::{HALO, spanf_x4_tiled, spanf_x4_tiled_with_pulse};

/// Embedded fast/realtime ×1 JPEG artifact-removal weights (f16, 86,406 bytes).
#[cfg(feature = "fast-jpeg-restoration")]
pub(crate) const FAST_JPEG_WEIGHTS_F16: &[u8] =
    include_bytes!("../../weights/dejpeg_rt24i_canon4_f16.raw");

/// Embedded default ×4 RGB super-resolution weights (currently DSCF26,
/// `Span(fc = 26)`, 261,656 bytes f16; MIT-licensed `Yaozzz666/DSCF-SR`
/// `team23_DSCF`, see `THIRD_PARTY_LICENSES.md`).
#[cfg(feature = "upscale-x4")]
pub(crate) const UPSCALE_X4_WEIGHTS_F16: &[u8] = include_bytes!("../../weights/dscf26_x4_f16.raw");

/// IEEE 754 binary16 → f32 (safe, handles subnormals/inf/nan).
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let man = (bits & 0x3ff) as u32;
    let f = match (exp, man) {
        (0, 0) => sign << 31,
        (0, m) => {
            // subnormal: normalize
            let shift = m.leading_zeros() - 22;
            let m2 = (m << (shift + 1)) & 0x3ff;
            let e2 = 127 - 15 - shift;
            (sign << 31) | (e2 << 23) | (m2 << 13)
        }
        (0x1f, 0) => (sign << 31) | 0x7f80_0000,
        (0x1f, _) => (sign << 31) | 0x7fc0_0000,
        (e, m) => (sign << 31) | ((e + 127 - 15) << 23) | (m << 13),
    };
    f32::from_bits(f)
}

/// Decode an all-f16 weight buffer (little-endian IEEE binary16) into f32.
pub fn decode_all_f16(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| f16_to_f32(u16::from_le_bytes(*c)))
        .collect()
}

/// Repack a `[cout][cin][3][3]` conv weight into quad-major iteration order:
/// per output-channel-quad q, per `(ic, ky)`: 12 floats `[ob0 t0,t1,t2, ob1 t0,..]`.
#[cfg(any(
    feature = "jpeg-restoration-core",
    feature = "upscale-core",
    feature = "model-loader"
))]
pub(crate) fn pack_conv3x3(wts: &[f32], cin: usize, cout: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(cout * cin * 9);
    for q in 0..cout / 4 {
        for ic in 0..cin {
            for ky in 0..3 {
                for ob in 0..4 {
                    let base = ((q * 4 + ob) * cin + ic) * 9 + ky * 3;
                    out.extend_from_slice(&wts[base..base + 3]);
                }
            }
        }
    }
    out
}

/// Repack a `[cout][cin]` 1×1 conv weight into quad-major `[wi][4]` order.
#[cfg(feature = "upscale-core")]
pub(crate) fn pack_conv1x1(wts: &[f32], cin_total: usize, cout: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(cout * cin_total);
    for q in 0..cout / 4 {
        for wi in 0..cin_total {
            for ob in 0..4 {
                out.push(wts[(q * 4 + ob) * cin_total + wi]);
            }
        }
    }
    out
}

/// Stage-level non-finite reporting, active only under `--cfg zensr_nan_debug`.
#[cfg(all(feature = "upscale-core", zensr_nan_debug))]
#[allow(unexpected_cfgs)]
pub(crate) fn nan_debug(stage: &str, data: &[f32]) {
    let bad = data.iter().filter(|v| !v.is_finite()).count();
    let first = data.iter().position(|v| !v.is_finite());
    let mx = data.iter().cloned().fold(
        0.0f32,
        |a, v| if v.is_finite() { a.max(v.abs()) } else { a },
    );
    eprintln!(
        "nan-debug {stage}: nonfinite={bad}/{} first={first:?} max_abs={mx:.3e}",
        data.len()
    );
}
#[cfg(all(feature = "upscale-core", not(zensr_nan_debug)))]
#[allow(unexpected_cfgs)]
#[inline(always)]
pub(crate) fn nan_debug(_stage: &str, _data: &[f32]) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_ieee_values_match_independent_mathematical_definition() {
        for bits in 0u16..=u16::MAX {
            let sign = if bits & 0x8000 == 0 { 1.0f64 } else { -1.0f64 };
            let exponent = (bits >> 10) & 31;
            let fraction = bits & 1023;
            let actual = f16_to_f32(bits);
            let expected = match exponent {
                0 => (sign * f64::from(fraction) * 2f64.powi(-24)) as f32,
                31 if fraction == 0 => (sign * f64::INFINITY) as f32,
                31 => {
                    assert!(actual.is_nan(), "binary16 NaN {bits:04x}");
                    continue;
                }
                _ => {
                    (sign
                        * (1.0 + f64::from(fraction) / 1024.0)
                        * 2f64.powi(i32::from(exponent) - 15)) as f32
                }
            };
            assert_eq!(actual.to_bits(), expected.to_bits(), "binary16 {bits:04x}");
        }
    }
}
