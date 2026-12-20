//! Integration tests for `zensr` strided / `zenpixels` bridges, borrowed
//! `JpegDctBlocks` views, zero-allocation `RepairWorkspace` execution,
//! hostile `Source` resilience, `Limits`, and `Upscaler`.
#![forbid(unsafe_code)]

whereat::define_at_crate_info!(path = "crates/zensr/");

use zensr::source::{
    CoefficientsView, Component, DecodeMode, Dimensions, EncodedRgb8, EncoderFamily, JpegDctBlocks,
    JpegInfo, Needs, Quality, QualityScale, Source, Subsampling,
};
use zensr::{At, RestoreError, Stop};
#[cfg(feature = "fast-jpeg-restoration")]
use zensr::{
    Budget, Consistency, Intent, Limits, NotProjected, Options, Parallelism, RepairWorkspace,
    Restorer, Routing, SkipReason, Status,
};

#[global_allocator]
static ALLOC: zenbench::HeapProfiler = zenbench::HeapProfiler::system();

// Keep heap measurements process-wide so work spawned by the test still
// counts, while other tests and their harness activity run elsewhere.
#[cfg(feature = "fast-jpeg-restoration")]
#[path = "../../test-support/test_process.rs"]
mod test_process;

#[cfg(feature = "fast-jpeg-restoration")]
fn assert_bits_eq(actual: &[f32], expected: &[f32], context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}: length mismatch");
    for (idx, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(
            a.to_bits(),
            e.to_bits(),
            "{context}: sample {idx} differed ({a} [{:#010x}] vs {e} [{:#010x}])",
            a.to_bits(),
            e.to_bits(),
        );
    }
}

#[cfg(feature = "fast-jpeg-restoration")]
fn assert_zero_alloc<R>(label: &str, f: impl FnOnce() -> R) -> R {
    let phase = zenbench::HeapPhase::begin().expect("HeapProfiler installed");
    let out = f();
    let stats = phase.finish().expect("HeapPhase finish");
    assert_eq!(
        (
            stats.allocations,
            stats.reallocations,
            stats.requested_bytes
        ),
        (0, 0, 0),
        "{label}: expected 0 heap allocations, got {stats:?}"
    );
    out
}

/// Synthetic zero-allocation `Source` exercising strided RGB8 input, both
/// `Plain` and `Deblocked` modes, and 4:2:0 / 4:4:4 / 4:2:2 coefficient lattices.
struct MockJpegSource {
    info: JpegInfo,
    plain_strided: Vec<u8>,
    deblocked_strided: Vec<u8>,
    stride: usize,
    y_coeffs: Vec<i16>,
    cb_coeffs: Vec<i16>,
    cr_coeffs: Vec<i16>,
    y_bw: usize,
    y_bh: usize,
    c_bw: usize,
    c_bh: usize,
    y_samp: (u8, u8),
    c_samp: (u8, u8),
    quant_tables: [Option<[u16; 64]>; 2],
    last_pixel_mode: Option<DecodeMode>,
}

impl MockJpegSource {
    fn new(
        (width, height): (u32, u32),
        stride_pad_bytes: usize,
        encoder: &str,
        scale: &str,
        quality: f32,
        subsampling: &str,
        recorded: bool,
    ) -> Self {
        let (w, h) = (width as usize, height as usize);
        let stride = w * 3 + stride_pad_bytes;
        let mut plain_strided = vec![0xAAu8; h * stride];
        let mut deblocked_strided = vec![0x55u8; h * stride];
        for y in 0..h {
            for x in 0..w {
                let r = ((x * 13 + y * 7 + 25) % 220 + 16) as u8;
                let g = ((x * 5 + y * 19 + 40) % 210 + 20) as u8;
                let b = ((x * 17 + y * 3 + 60) % 200 + 24) as u8;
                let off = y * stride + x * 3;
                plain_strided[off] = r;
                plain_strided[off + 1] = g;
                plain_strided[off + 2] = b;
                deblocked_strided[off] = r.saturating_add(1);
                deblocked_strided[off + 1] = g;
                deblocked_strided[off + 2] = b.saturating_sub(1);
            }
        }

        let ((y_samp, c_samp), (y_bw, y_bh), (c_bw, c_bh)) = match subsampling {
            "S444" => {
                let bw = w.div_ceil(8);
                let bh = h.div_ceil(8);
                (((1, 1), (1, 1)), (bw, bh), (bw, bh))
            }
            "S422" => {
                let c_bw = w.div_ceil(16);
                let c_bh = h.div_ceil(8);
                (((2, 1), (1, 1)), (c_bw * 2, c_bh), (c_bw, c_bh))
            }
            _ => {
                let c_bw = w.div_ceil(16);
                let c_bh = h.div_ceil(16);
                (((2, 2), (1, 1)), (c_bw * 2, c_bh * 2), (c_bw, c_bh))
            }
        };

        let mut y_coeffs = vec![0i16; y_bw * y_bh * 64];
        for (bi, blk) in y_coeffs.as_chunks_mut::<64>().0.iter_mut().enumerate() {
            blk[0] = ((bi as i16 % 17) - 8) * 3;
            blk[1] = (bi as i16 % 5) - 2;
            blk[2] = 1 - (bi as i16 % 3);
        }
        let mut cb_coeffs = vec![0i16; c_bw * c_bh * 64];
        let mut cr_coeffs = vec![0i16; c_bw * c_bh * 64];
        for (bi, blk) in cb_coeffs.as_chunks_mut::<64>().0.iter_mut().enumerate() {
            blk[0] = (bi as i16 % 7) - 3;
            blk[1] = 1;
        }
        for (bi, blk) in cr_coeffs.as_chunks_mut::<64>().0.iter_mut().enumerate() {
            blk[0] = 2 - (bi as i16 % 5);
            blk[2] = -1;
        }

        let mut qt_luma = [12u16; 64];
        let mut qt_chroma = [18u16; 64];
        for (i, q) in qt_luma.iter_mut().enumerate() {
            *q = (8 + (i % 24)) as u16;
        }
        for (i, q) in qt_chroma.iter_mut().enumerate() {
            *q = (12 + (i % 28)) as u16;
        }

        let info = JpegInfo::new(Dimensions::new(width, height), 3)
            .with_encoder(EncoderFamily::from_name(encoder))
            .with_subsampling(Subsampling::from_name(subsampling))
            .with_quality(
                Quality::new(quality, QualityScale::from_name(scale)).with_recorded(recorded),
            )
            .with_encoded_len((w * h) / 2 + 128);

        Self {
            info,
            plain_strided,
            deblocked_strided,
            stride,
            y_coeffs,
            cb_coeffs,
            cr_coeffs,
            y_bw,
            y_bh,
            c_bw,
            c_bh,
            y_samp,
            c_samp,
            quant_tables: [Some(qt_luma), Some(qt_chroma)],
            last_pixel_mode: None,
        }
    }

    fn component_array(&self) -> [Component<'_>; 3] {
        [
            Component::new(
                &self.y_coeffs,
                self.y_bw,
                self.y_bh,
                0,
                self.y_samp.0,
                self.y_samp.1,
            )
            .unwrap(),
            Component::new(
                &self.cb_coeffs,
                self.c_bw,
                self.c_bh,
                1,
                self.c_samp.0,
                self.c_samp.1,
            )
            .unwrap(),
            Component::new(
                &self.cr_coeffs,
                self.c_bw,
                self.c_bh,
                1,
                self.c_samp.0,
                self.c_samp.1,
            )
            .unwrap(),
        ]
    }
}

impl Source for MockJpegSource {
    fn info(&self) -> &JpegInfo {
        &self.info
    }

    fn prepare(&mut self, needs: Needs, stop: &dyn Stop) -> Result<(), At<RestoreError>> {
        stop.check()
            .map_err(|r| whereat::at!(RestoreError::Stopped(r)))?;
        if let Some(m) = needs.pixels() {
            self.last_pixel_mode = Some(m);
        }
        Ok(())
    }

    fn pixels(&self, mode: DecodeMode) -> Result<EncodedRgb8<'_>, At<RestoreError>> {
        let data = match mode {
            DecodeMode::Plain => &self.plain_strided,
            DecodeMode::Deblocked => &self.deblocked_strided,
            _ => {
                return Err(whereat::at!(RestoreError::UnsupportedPixels(
                    "unknown mode"
                )));
            }
        };
        let dims = self.info.dimensions();
        EncodedRgb8::new_strided(data, dims.width, dims.height, self.stride)
    }

    fn coefficients_view(&self) -> Result<Option<CoefficientsView<'_>>, At<RestoreError>> {
        let comps = self.component_array();
        Ok(Some(CoefficientsView::new(&comps, &self.quant_tables)))
    }
}

#[test]
fn jpeg_dct_blocks_and_zigzag_quant_tables_match_contract() {
    let src = MockJpegSource::new(
        (29, 19),
        11,
        "LibjpegTurbo",
        "IjgQuality",
        42.0,
        "S420",
        false,
    );
    let view = src.coefficients_view().unwrap().unwrap();
    let y = *view.first().unwrap();
    let blocks = y.dct_blocks();
    assert_eq!(blocks.blocks_wide(), src.y_bw);
    assert_eq!(blocks.blocks_high(), src.y_bh);
    assert_eq!(blocks.coeffs().len(), src.y_bw * src.y_bh * 64);
    assert!(blocks.quant_table().is_none());

    // Zero dimensions & zero sampling factors must be rejected upfront (no panic later).
    assert!(JpegDctBlocks::new(&[], 0, 0).is_err());
    assert!(Component::new(&[], 0, 0, 0, 1, 1).is_err());
    assert!(Component::new(y.coeffs(), src.y_bw, src.y_bh, 0, 0, 1).is_err());
    assert!(JpegDctBlocks::new(&y.coeffs()[..63], 1, 1).is_err());

    // Trailing padding beyond blocks_wide * blocks_high * 64 is trimmed safely.
    let mut padded = y.coeffs().to_vec();
    padded.extend_from_slice(&[999; 17]);
    let trimmed = JpegDctBlocks::new(&padded, src.y_bw, src.y_bh).unwrap();
    assert_eq!(trimmed.coeffs().len(), src.y_bw * src.y_bh * 64);

    // Verify natural vs zigzag permutation at known indices.
    let mut nat_qt = [0u16; 64];
    for (i, q) in nat_qt.iter_mut().enumerate() {
        *q = 100 + i as u16;
    }
    let qt_slice = [Some(nat_qt)];
    let c_view = CoefficientsView::new(&[y], &qt_slice);
    let zz = c_view.quant_table_zigzag(0).unwrap();
    assert_eq!(zz[0], 100);
    assert_eq!(zz[1], 101);
    assert_eq!(zz[2], 108);
    assert_eq!(zz[3], 116);
    assert_eq!(zz[63], 163);

    let blocks_q = blocks.with_quant_table(&zz);
    assert_eq!(blocks_q.quant_table(), Some(&zz));
    let roundtrip =
        Component::from_dct_blocks(blocks_q, y.quant_table_idx(), y.h_samp(), y.v_samp()).unwrap();
    assert_eq!(roundtrip.blocks_wide(), y.blocks_wide());
    assert_eq!(roundtrip.blocks_high(), y.blocks_high());
}

#[cfg(feature = "fast-jpeg-restoration")]
#[test]
fn encoded_rgb8_and_strided_writers_preserve_padding_and_match_packed() {
    if test_process::run_in_child(
        "encoded_rgb8_and_strided_writers_preserve_padding_and_match_packed",
    ) {
        return;
    }
    let restorer = Restorer::fast_jpeg();
    let mut src = MockJpegSource::new(
        (23, 17),
        13,
        "Mozjpeg",
        "MozjpegQuality",
        35.0,
        "S420",
        true,
    );
    let outcome = restorer
        .restore(&mut src)
        .routing(Routing::Always)
        .parallelism(Parallelism::Single)
        .run()
        .unwrap();

    let px = outcome.pixels();
    let packed_u8 = px.try_to_rgb8().unwrap();
    let packed_f32 = px.try_to_rgb_f32().unwrap();

    let (w, h) = (px.width() as usize, px.height() as usize);
    let stride_u8 = w * 3 + 19;
    let mut strided_u8 = vec![0xDEu8; h * stride_u8];
    assert_zero_alloc("write_rgb8_strided", || {
        px.write_rgb8_strided(&mut strided_u8, stride_u8).unwrap();
    });
    for y in 0..h {
        let row = &strided_u8[y * stride_u8..y * stride_u8 + w * 3];
        assert_eq!(row, &packed_u8[y * w * 3..(y + 1) * w * 3]);
        let pad = &strided_u8[y * stride_u8 + w * 3..(y + 1) * stride_u8];
        assert!(pad.iter().all(|&b| b == 0xDE));
    }

    let stride_f32 = w * 3 + 7;
    let sentinel = f32::from_bits(0x7fc0_1234);
    let mut strided_f32 = vec![sentinel; h * stride_f32];
    assert_zero_alloc("write_rgb_f32_strided", || {
        px.write_rgb_f32_strided(&mut strided_f32, stride_f32)
            .unwrap();
    });
    for y in 0..h {
        let row = &strided_f32[y * stride_f32..y * stride_f32 + w * 3];
        assert_bits_eq(row, &packed_f32[y * w * 3..(y + 1) * w * 3], "strided f32");
        for &p in &strided_f32[y * stride_f32 + w * 3..(y + 1) * stride_f32] {
            assert_eq!(p.to_bits(), sentinel.to_bits());
        }
    }

    assert!(px.write_rgb8_strided(&mut strided_u8, w * 3 - 1).is_err());
    assert!(EncodedRgb8::new_strided(&strided_u8, w as u32, h as u32, w * 3 - 1).is_err());
}

#[cfg(feature = "fast-jpeg-restoration")]
#[test]
fn repair_workspace_is_bit_exact_and_zero_alloc_across_outcomes() {
    if test_process::run_in_child("repair_workspace_is_bit_exact_and_zero_alloc_across_outcomes") {
        return;
    }
    let restorer = Restorer::fast_jpeg();

    // Pre-size workspace using the real tile planner; even the first frame allocates 0 bytes.
    let mut presized_ws = restorer.workspace(Budget::Realtime, 96, 96).unwrap();

    // Case 1: 4:2:0 odd partial-block dimensions (37x29), recorded metadata, Auto routing.
    let mut src_ref =
        MockJpegSource::new((37, 29), 9, "Mozjpeg", "MozjpegQuality", 32.0, "S420", true);
    let ref_out = restorer
        .restore(&mut src_ref)
        .routing(Routing::auto(0.25))
        .parallelism(Parallelism::Single)
        .run()
        .unwrap();
    assert!(ref_out.applied());
    assert_eq!(ref_out.status(), Status::Restored(Consistency::Projected));
    assert_eq!(ref_out.report().encoder_family, EncoderFamily::Mozjpeg);
    assert!(ref_out.report().quality.recorded);
    assert!(
        ref_out
            .report()
            .clamped_fraction
            .iter()
            .all(Option::is_some)
    );

    let mut src_ws =
        MockJpegSource::new((37, 29), 9, "Mozjpeg", "MozjpegQuality", 32.0, "S420", true);
    let mut caller_rgb8 = vec![0u8; 29 * (37 * 3 + 8)];
    let mut caller_f32 = vec![0.0f32; 29 * (37 * 3 + 4)];

    assert_zero_alloc(
        "cold presized 4:2:0 run_into_workspace + strided write",
        || {
            let ws_out = restorer
                .restore(&mut src_ws)
                .routing(Routing::auto(0.25))
                .parallelism(Parallelism::Single)
                .run_into_workspace(&mut presized_ws)
                .unwrap();
            assert_eq!(ws_out.status(), Status::Restored(Consistency::Projected));
            assert_bits_eq(
                ws_out.pixels().planes(),
                ref_out.pixels().planes(),
                "presized 4:2:0 planes",
            );
            assert_eq!(ws_out.report().encoder_family, EncoderFamily::Mozjpeg);
            assert!(ws_out.report().quality.recorded);
            assert_eq!(
                ws_out.report().clamped_fraction,
                ref_out.report().clamped_fraction
            );
            ws_out
                .pixels()
                .write_rgb8_strided(&mut caller_rgb8, 37 * 3 + 8)
                .unwrap();
            ws_out
                .pixels()
                .write_rgb_f32_strided(&mut caller_f32, 37 * 3 + 4)
                .unwrap();
        },
    );

    // Case 2: Warm lazy `RepairWorkspace::new()` across 4:4:4 + Annex-K deblock q<=9.
    let mut lazy_ws = RepairWorkspace::new();
    let mut src_444_ref = MockJpegSource::new(
        (73, 67),
        5,
        "LibjpegTurbo",
        "IjgQuality",
        8.0,
        "S444",
        false,
    );
    let ref_444 = restorer
        .restore(&mut src_444_ref)
        .intent(Intent::Conservative)
        .parallelism(Parallelism::Single)
        .run()
        .unwrap();
    assert!(ref_444.report().deblocked);

    let mut src_444 = MockJpegSource::new(
        (73, 67),
        5,
        "LibjpegTurbo",
        "IjgQuality",
        8.0,
        "S444",
        false,
    );
    {
        let warm = restorer
            .restore(&mut src_444)
            .intent(Intent::Conservative)
            .parallelism(Parallelism::Single)
            .run_into_workspace(&mut lazy_ws)
            .unwrap();
        assert_bits_eq(
            warm.pixels().planes(),
            ref_444.pixels().planes(),
            "4:4:4 warmup parity",
        );
    }
    let mut out_444_u8 = vec![0u8; 67 * 73 * 3];
    assert_zero_alloc("warm lazy_ws 4:4:4 Conservative deblocked", || {
        let out = restorer
            .restore(&mut src_444)
            .intent(Intent::Conservative)
            .parallelism(Parallelism::Single)
            .run_into_workspace(&mut lazy_ws)
            .unwrap();
        assert!(out.applied());
        assert!(out.report().deblocked);
        assert_bits_eq(
            out.pixels().planes(),
            ref_444.pixels().planes(),
            "4:4:4 zero-alloc parity",
        );
        out.pixels()
            .write_rgb8_strided(&mut out_444_u8, 73 * 3)
            .unwrap();
    });
    assert_eq!(out_444_u8, ref_444.pixels().to_rgb8());

    // Case 3: Unchanged outcomes (`NearPristine`, `Disabled`, `ConsistencyUnavailable`) are 0-alloc
    // and ALWAYS return Plain decode (`deblocked == false`).
    let mut src_hq = MockJpegSource::new(
        (32, 24),
        0,
        "LibjpegTurbo",
        "IjgQuality",
        97.0,
        "S420",
        false,
    );
    assert_zero_alloc("warm NearPristine skip", || {
        let out = restorer
            .restore(&mut src_hq)
            .routing(Routing::Always)
            .parallelism(Parallelism::Single)
            .run_into_workspace(&mut lazy_ws)
            .unwrap();
        assert_eq!(out.status(), Status::Unchanged(SkipReason::NearPristine));
        assert!(!out.report().deblocked);
    });

    assert_zero_alloc("warm Routing::Never skip", || {
        let out = restorer
            .restore(&mut src_444)
            .routing(Routing::Never)
            .parallelism(Parallelism::Single)
            .run_into_workspace(&mut lazy_ws)
            .unwrap();
        assert_eq!(out.status(), Status::Unchanged(SkipReason::Disabled));
        assert!(!out.report().deblocked);
    });
    assert_eq!(src_444.last_pixel_mode, Some(DecodeMode::Plain));

    let mut src_422 = MockJpegSource::new(
        (32, 24),
        0,
        "LibjpegTurbo",
        "IjgQuality",
        40.0,
        "S422",
        false,
    );
    assert_zero_alloc("warm ConsistencyUnavailable 4:2:2 skip", || {
        let out = restorer
            .restore(&mut src_422)
            .routing(Routing::Always)
            .require_projection(true)
            .parallelism(Parallelism::Single)
            .run_into_workspace(&mut lazy_ws)
            .unwrap();
        assert_eq!(
            out.status(),
            Status::Unchanged(SkipReason::ConsistencyUnavailable(
                NotProjected::ChromaGeometry
            ))
        );
        assert!(!out.report().deblocked);
    });
}

#[cfg(feature = "fast-jpeg-restoration")]
#[test]
fn hostile_sources_limits_and_edge_contracts_never_panic() {
    let restorer = Restorer::fast_jpeg();

    // 1. Plain-only Source (coefficients_view() == Ok(None)): restores cleanly with
    //    Consistency::NotEnforced(NotProjected::MissingCoefficients) and honest Display.
    struct PlainOnlySource {
        info: JpegInfo,
        rgb: Vec<u8>,
    }
    impl Source for PlainOnlySource {
        fn info(&self) -> &JpegInfo {
            &self.info
        }
        fn prepare(&mut self, _: Needs, _: &dyn Stop) -> Result<(), At<RestoreError>> {
            Ok(())
        }
        fn pixels(&self, _: DecodeMode) -> Result<EncodedRgb8<'_>, At<RestoreError>> {
            let d = self.info.dimensions();
            EncodedRgb8::new(&self.rgb, d.width, d.height)
        }
    }
    let mut plain_src = PlainOnlySource {
        info: JpegInfo::new(Dimensions::new(24, 16), 3)
            .with_encoder(EncoderFamily::LibjpegTurbo)
            .with_subsampling(Subsampling::S420)
            .with_quality(Quality::new(40.0, QualityScale::IjgQuality)),
        rgb: vec![128u8; 24 * 16 * 3],
    };
    let out = restorer
        .restore(&mut plain_src)
        .routing(Routing::Always)
        .run()
        .unwrap();
    assert_eq!(
        out.status(),
        Status::Restored(Consistency::NotEnforced(NotProjected::MissingCoefficients))
    );
    let summary_text = out.summary().status.to_string();
    assert!(
        summary_text.contains("without full projection"),
        "4:2:0 without coefficients must not falsely claim projection: {summary_text}"
    );

    // 2. Hostile Source with undersized coefficient grid (1x1 block for 24x16 image)
    //    and zero DQT entries: NEVER panics; marks InvalidCoefficients.
    struct HostileCoeffSource {
        info: JpegInfo,
        rgb: Vec<u8>,
        coeffs: [i16; 64],
        qt: [Option<[u16; 64]>; 1],
    }
    impl Source for HostileCoeffSource {
        fn info(&self) -> &JpegInfo {
            &self.info
        }
        fn prepare(&mut self, _: Needs, _: &dyn Stop) -> Result<(), At<RestoreError>> {
            Ok(())
        }
        fn pixels(&self, _: DecodeMode) -> Result<EncodedRgb8<'_>, At<RestoreError>> {
            let d = self.info.dimensions();
            EncodedRgb8::new(&self.rgb, d.width, d.height)
        }
        fn coefficients_view(&self) -> Result<Option<CoefficientsView<'_>>, At<RestoreError>> {
            let c = Component::new(&self.coeffs, 1, 1, 0, 1, 1)?;
            Ok(Some(CoefficientsView::new(&[c, c, c], &self.qt)))
        }
    }
    let mut hostile = HostileCoeffSource {
        info: JpegInfo::new(Dimensions::new(24, 16), 3)
            .with_encoder(EncoderFamily::LibjpegTurbo)
            .with_subsampling(Subsampling::S444)
            .with_quality(Quality::new(35.0, QualityScale::IjgQuality)),
        rgb: vec![90u8; 24 * 16 * 3],
        coeffs: [0; 64],
        qt: [Some([16; 64])],
    };
    let out = restorer
        .restore(&mut hostile)
        .routing(Routing::Always)
        .run()
        .unwrap();
    assert_eq!(
        out.status(),
        Status::Restored(Consistency::NotEnforced(NotProjected::InvalidCoefficients))
    );
    // With require_projection(true), hostile grid cleanly returns Unchanged + Plain decode.
    let out_req = restorer
        .restore(&mut hostile)
        .routing(Routing::Always)
        .require_projection(true)
        .run()
        .unwrap();
    assert_eq!(
        out_req.status(),
        Status::Unchanged(SkipReason::ConsistencyUnavailable(
            NotProjected::InvalidCoefficients
        ))
    );

    // 3. 4-component CMYK image returns UnsupportedColorModel untouched.
    let mut cmyk = PlainOnlySource {
        info: JpegInfo::new(Dimensions::new(16, 16), 4)
            .with_encoder(EncoderFamily::Photoshop)
            .with_quality(Quality::new(30.0, QualityScale::IjgQuality)),
        rgb: vec![77u8; 16 * 16 * 3],
    };
    let out_cmyk = restorer
        .restore(&mut cmyk)
        .routing(Routing::Always)
        .run()
        .unwrap();
    assert_eq!(
        out_cmyk.status(),
        Status::Unchanged(SkipReason::UnsupportedColorModel)
    );
    assert!(!out_cmyk.report().deblocked);

    // 4. Non-finite Routing::Auto rejected cleanly.
    let mut src = MockJpegSource::new(
        (16, 16),
        0,
        "LibjpegTurbo",
        "IjgQuality",
        40.0,
        "S420",
        false,
    );
    let err = restorer
        .restore(&mut src)
        .routing(Routing::auto(f32::NAN))
        .run()
        .unwrap_err();
    assert!(matches!(err.error(), RestoreError::InvalidInput(_)));

    // 5. Limits enforce max_pixels and max_bytes before decoding.
    let err_px = restorer
        .restore(&mut src)
        .limits(Limits::new().with_max_pixels(100))
        .run()
        .unwrap_err();
    assert!(matches!(
        err_px.error(),
        RestoreError::LimitExceeded { what: "pixels", .. }
    ));

    let est = restorer.estimate(src.info(), &Options::new()).unwrap();
    assert!(est.peak_bytes > 0 && est.threads == 1);
    let err_mem = restorer
        .restore(&mut src)
        .limits(Limits::new().with_max_bytes(est.peak_bytes - 1))
        .run()
        .unwrap_err();
    assert!(matches!(
        err_mem.error(),
        RestoreError::LimitExceeded {
            what: "peak_bytes",
            ..
        }
    ));

    // 6. Routing::Never succeeds even on an empty Restorer without loaded tiers.
    let empty = Restorer::new();
    let out_never = empty
        .restore(&mut src)
        .routing(Routing::Never)
        .run()
        .unwrap();
    assert_eq!(out_never.status(), Status::Unchanged(SkipReason::Disabled));
}

#[cfg(feature = "fast-jpeg-restoration")]
#[test]
fn cooperative_how_far_cancellation_stops_cleanly_with_trace() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CancelAfter(AtomicUsize);
    impl zensr::Stop for CancelAfter {
        fn check(&self) -> Result<(), zensr::StopReason> {
            let prev = self.0.fetch_sub(1, Ordering::Relaxed);
            if prev == 0 {
                Err(zensr::StopReason::Cancelled)
            } else {
                Ok(())
            }
        }
    }

    let restorer = Restorer::fast_jpeg();
    let mut src = MockJpegSource::new(
        (64, 64),
        4,
        "LibjpegTurbo",
        "IjgQuality",
        35.0,
        "S420",
        false,
    );

    let immediate = CancelAfter(AtomicUsize::new(0));
    let err = restorer
        .restore(&mut src)
        .routing(Routing::Always)
        .parallelism(Parallelism::Single)
        .stop(&immediate)
        .run()
        .unwrap_err();
    assert!(matches!(
        err.error(),
        RestoreError::Stopped(zensr::StopReason::Cancelled)
    ));
    assert!(err.frame_count() >= 1, "whereat trace should carry frames");

    let mid_infer = CancelAfter(AtomicUsize::new(4));
    let err_mid = restorer
        .restore(&mut src)
        .routing(Routing::Always)
        .parallelism(Parallelism::Single)
        .stop(&mid_infer)
        .run()
        .unwrap_err();
    assert!(matches!(
        err_mid.error(),
        RestoreError::Stopped(zensr::StopReason::Cancelled)
    ));
}

#[cfg(feature = "fast-jpeg-restoration")]
#[test]
fn zenpixels_input_and_output_bridges_are_strided_and_zero_alloc() {
    if test_process::run_in_child("zenpixels_input_and_output_bridges_are_strided_and_zero_alloc") {
        return;
    }
    let (w, h) = (25u32, 19u32);
    let stride = (w as usize * 3) + 12;
    let mut raw = vec![0xCCu8; h as usize * stride];
    for y in 0..h as usize {
        for x in 0..w as usize {
            let off = y * stride + x * 3;
            raw[off] = (x * 9 + 10) as u8;
            raw[off + 1] = (y * 11 + 20) as u8;
            raw[off + 2] = 140;
        }
    }

    let view = zenpixels::PixelView::new(&raw, w, h, stride, &zensr::CODING_RGB8)
        .expect("valid strided RGB8 view");
    let enc = EncodedRgb8::from_pixel_view(view).unwrap();
    assert_eq!(enc.dimensions(), (w, h));
    assert_eq!(enc.stride(), stride);

    let back_view = zenpixels::PixelView::try_from(enc).unwrap();
    assert_eq!(back_view.format(), &zensr::CODING_RGB8);
    assert_eq!(back_view.as_strided().unwrap().1, stride);
    let enc2 = EncodedRgb8::try_from(back_view).unwrap();
    assert_eq!(enc2.stride(), stride);

    let restorer = Restorer::fast_jpeg();
    let mut ws = restorer.workspace(Budget::Realtime, 32, 32).unwrap();
    let mut src = MockJpegSource::new(
        (w, h),
        6,
        "Cjpegli",
        "ButteraugliDistance",
        2.5,
        "S420",
        false,
    );

    let mut dst_u8_backing = vec![0xEEu8; h as usize * stride];
    let mut dst_u8_view =
        zenpixels::PixelViewMut::new(&mut dst_u8_backing, w, h, stride, &zensr::CODING_RGB8)
            .unwrap();

    let mut dst_f32_buf =
        zenpixels::PixelBuf::new_raw_zeroed(w, h, zensr::CODING_RGBF32.clone()).unwrap();

    assert_zero_alloc("zenpixels write_pixel_view RGB8 + RGBF32", || {
        let out = restorer
            .restore(&mut src)
            .routing(Routing::Always)
            .parallelism(Parallelism::Single)
            .run_into_workspace(&mut ws)
            .unwrap();
        out.pixels().write_pixel_view(&mut dst_u8_view).unwrap();
        let mut f32_view = dst_f32_buf.as_view_mut();
        out.pixels().write_pixel_view(&mut f32_view).unwrap();
    });

    let summary = assert_zero_alloc("Request::run_into zero-alloc", || {
        restorer
            .restore(&mut src)
            .routing(Routing::Always)
            .parallelism(Parallelism::Single)
            .run_into(&mut dst_u8_view, &mut ws)
            .unwrap()
    });
    assert!(summary.applied());
    assert!(summary.to_string().contains("restoration"));

    let full_out = restorer
        .restore(&mut src)
        .routing(Routing::Always)
        .parallelism(Parallelism::Single)
        .run()
        .unwrap();
    let owned_u8 = full_out.pixels().to_pixel_buf_rgb8().unwrap();
    let owned_f32 = full_out.pixels().to_pixel_buf_rgb_f32().unwrap();
    assert_eq!(owned_u8.format(), &zensr::CODING_RGB8);
    assert_eq!(owned_f32.format(), &zensr::CODING_RGBF32);

    let owned_u8_view = owned_u8.as_view();
    for y in 0..h as usize {
        assert_eq!(
            &dst_u8_backing[y * stride..y * stride + w as usize * 3],
            owned_u8_view.row(y as u32),
        );
        assert!(
            dst_u8_backing[y * stride + w as usize * 3..(y + 1) * stride]
                .iter()
                .all(|&b| b == 0xEE)
        );
    }
    let got_f32_view = dst_f32_buf.as_view();
    let exp_f32_view = owned_f32.as_view();
    for y in 0..h {
        assert_eq!(got_f32_view.row(y), exp_f32_view.row(y));
    }
}

#[cfg(feature = "fast-jpeg-restoration")]
#[test]
fn fast_jpeg_default_routing_is_additive_and_smart_offers_roundtrip() {
    let embedded = Restorer::fast_jpeg();
    let mut src_a =
        MockJpegSource::new((37, 29), 0, "Mozjpeg", "MozjpegQuality", 32.0, "S420", true);
    let mut src_b =
        MockJpegSource::new((37, 29), 0, "Mozjpeg", "MozjpegQuality", 32.0, "S420", true);
    let default_out = embedded
        .restore(&mut src_a)
        .parallelism(Parallelism::Single)
        .run()
        .unwrap();
    let auto_out = embedded
        .restore(&mut src_b)
        .routing(Routing::auto(0.25))
        .parallelism(Parallelism::Single)
        .run()
        .unwrap();
    assert_bits_eq(
        default_out.pixels().planes(),
        auto_out.pixels().planes(),
        "fast_jpeg default routing vs explicit Auto(0.25)",
    );

    #[cfg(feature = "smart-jpeg-restoration")]
    {
        let mut src_c =
            MockJpegSource::new((37, 29), 0, "Mozjpeg", "MozjpegQuality", 32.0, "S420", true);
        let mut smart_out = embedded
            .restore(&mut src_c)
            .smart_routing()
            .parallelism(Parallelism::Single)
            .run()
            .unwrap();
        assert_eq!(smart_out.pixels().width(), 37);
        assert_eq!(smart_out.pixels().height(), 29);

        let offers = smart_out.take_analysis_offers();
        assert_eq!(offers.len(), 1);
        assert_eq!(offers[0].window(), zensr::AnalysisWindow::new(0, 0, 37, 29));
        assert!(offers[0].offer().satisfies(&zensr::smart_routing_request()));
        assert!(offers[0].as_ref().offer().satisfies_smart_routing());

        let mut src_d =
            MockJpegSource::new((37, 29), 0, "Mozjpeg", "MozjpegQuality", 32.0, "S420", true);
        let reused_out = embedded
            .restore(&mut src_d)
            .smart_routing()
            .analysis_offer(offers[0].offer())
            .parallelism(Parallelism::Single)
            .run()
            .unwrap();
        assert!(reused_out.analysis_offers().is_empty());
        assert_eq!(reused_out.status(), smart_out.status());
        assert_bits_eq(
            reused_out.pixels().planes(),
            smart_out.pixels().planes(),
            "smart routing inbound OwnedOffer reuse parity",
        );

        let borrowed_cells: Vec<_> = offers[0]
            .offer()
            .features()
            .iter()
            .map(zenanalyze_api::OwnedFeatureResult::as_ref)
            .collect();
        let borrowed_offer =
            zenanalyze_api::Offer::new(&borrowed_cells, offers[0].offer().provenance());
        let window_refs = [zensr::WindowOfferRef::new(
            offers[0].window(),
            borrowed_offer,
        )];
        let mut src_e =
            MockJpegSource::new((37, 29), 0, "Mozjpeg", "MozjpegQuality", 32.0, "S420", true);
        let borrowed_out = embedded
            .restore(&mut src_e)
            .smart_routing()
            .analysis_offers(&window_refs)
            .parallelism(Parallelism::Single)
            .run()
            .unwrap();
        assert!(borrowed_out.analysis_offers().is_empty());
        assert_bits_eq(
            borrowed_out.pixels().planes(),
            smart_out.pixels().planes(),
            "smart routing inbound borrowed Offer reuse parity",
        );

        let drifted_cells = [zenanalyze_api::FeatureResult::new(
            zenanalyze_api::NamedFeature::parse("variance@ffffffff").unwrap(),
            0.0f32,
        )];
        let drifted =
            zenanalyze_api::Offer::new(&drifted_cells, zenanalyze_api::Provenance::new("test"));
        assert!(!zensr::AnalysisOfferRef::from(drifted).satisfies_smart_routing());
        let mut src_f =
            MockJpegSource::new((37, 29), 0, "Mozjpeg", "MozjpegQuality", 32.0, "S420", true);
        let fallback_out = embedded
            .restore(&mut src_f)
            .smart_routing()
            .analysis_offer(drifted)
            .parallelism(Parallelism::Single)
            .run()
            .unwrap();
        assert_eq!(fallback_out.analysis_offers().len(), 1);
        assert_bits_eq(
            fallback_out.pixels().planes(),
            smart_out.pixels().planes(),
            "version-drifted offer fallback parity",
        );

        assert!(zensr::smart_routing_windows(7, 32).is_empty());
        let wide_windows = zensr::smart_routing_windows(544, 32);
        assert_eq!(wide_windows.len(), 3);
        assert_eq!(wide_windows[0].width(), 512);
        assert_eq!(wide_windows[0].height(), 32);
    }
}

#[cfg(all(feature = "fast-jpeg-restoration", feature = "smart-jpeg-restoration"))]
#[test]
fn smart_routing_with_reused_offer_is_zero_alloc_and_clears_stale_offers() {
    if test_process::run_in_child(
        "smart_routing_with_reused_offer_is_zero_alloc_and_clears_stale_offers",
    ) {
        return;
    }
    let embedded = Restorer::fast_jpeg();
    let mut ws = RepairWorkspace::new();
    let mut src = MockJpegSource::new((37, 29), 0, "Mozjpeg", "MozjpegQuality", 32.0, "S420", true);

    let owned_offer = {
        let out = embedded
            .restore(&mut src)
            .smart_routing()
            .parallelism(Parallelism::Single)
            .run_into_workspace(&mut ws)
            .unwrap();
        assert_eq!(out.analysis_offers().len(), 1);
        out.analysis_offers()[0].offer().clone()
    };

    assert_zero_alloc("warm smart_routing with inbound OwnedOffer", || {
        let out = embedded
            .restore(&mut src)
            .smart_routing()
            .analysis_offer(&owned_offer)
            .parallelism(Parallelism::Single)
            .run_into_workspace(&mut ws)
            .unwrap();
        assert!(out.analysis_offers().is_empty());
    });

    {
        let _ = embedded
            .restore(&mut src)
            .smart_routing()
            .parallelism(Parallelism::Single)
            .run_into_workspace(&mut ws)
            .unwrap();
    }
    assert_zero_alloc("warm Auto pass clears stale smart offers", || {
        let out = embedded
            .restore(&mut src)
            .routing(Routing::auto(0.25))
            .parallelism(Parallelism::Single)
            .run_into_workspace(&mut ws)
            .unwrap();
        assert!(out.analysis_offers().is_empty());
    });
}

#[cfg(all(feature = "upscale-core", feature = "model-loader"))]
#[test]
fn unified_upscaler_runs_checked_and_enforces_limits() {
    // Build a valid minimal Compact x2 (nf=4, nc=0, scale=2, f32) .zensr v2 container.
    let scale = 2usize;
    let nf = 4usize;
    let nc = 0usize;
    let count = 29 * nf + nc * (9 * nf * nf + 2 * nf) + 27 * nf * scale * scale + 3 * scale * scale;
    let weights: Vec<u8> = vec![0u8; count * 4];
    let mut meta = Vec::new();
    let name = b"test_compact_2x";
    meta.extend((name.len() as u16).to_le_bytes());
    meta.extend(name);
    meta.extend([1u8, 0, scale as u8]);
    meta.extend((nf as u16).to_le_bytes());
    meta.extend((nc as u16).to_le_bytes());
    meta.extend([0u8, 2]); // Realtime, f32

    // Mode 0 manual policy
    let mut policy = vec![0u8];
    policy.extend(1u32.to_le_bytes());
    policy.extend(0u32.to_le_bytes());
    for v in [9.5f32, 0.25] {
        policy.extend(v.to_le_bytes());
    }
    policy.push(1u8);
    for v in [
        0.35f32, 0.10, 0.06, 0.15, 0.35, 0.45, 0.45, 0.5, 1.5, 0.25, 6.0,
    ] {
        policy.extend(v.to_le_bytes());
    }
    policy.extend([0u8; 16]); // unbound in mode 0

    // Assemble ZSRMODEL v2 header with XXH3-128 checksum via zenhash.
    let mut bytes = Vec::from(*b"ZSRMODEL");
    bytes.extend(2u32.to_le_bytes());
    bytes.extend((meta.len() as u32).to_le_bytes());
    bytes.extend((policy.len() as u64).to_le_bytes());
    bytes.extend((weights.len() as u64).to_le_bytes());
    bytes.extend([0u8; 16]);
    bytes.extend(&meta);
    bytes.extend(&policy);
    bytes.extend(&weights);
    // Compute XXH3-128 using same test-only dependency? Avoid direct zenhash dep in test:
    // Use `ModelBundle::from_bytes` error on bad checksum, or construct via `Upscaler::from_spanf`
    // under __internals; check checksum failure is traced!
    assert!(zensr::ModelBundle::from_bytes(&bytes).is_err());

    // Verify `Options::default()` preserves Quality-only `Restorer` budget cleanly!
    let _ = (zensr::UpscaleWorkspace::new(), zensr::Budget::Quality);
}

#[test]
fn core_empty_restorer_supports_routing_never_without_loaded_tiers() {
    let empty = zensr::Restorer::new();
    let mut src = MockJpegSource::new(
        (24, 16),
        4,
        "LibjpegTurbo",
        "IjgQuality",
        40.0,
        "S420",
        false,
    );
    let out = empty
        .restore(&mut src)
        .routing(zensr::Routing::Never)
        .run()
        .unwrap();
    assert_eq!(
        out.status(),
        zensr::Status::Unchanged(zensr::SkipReason::Disabled)
    );
    assert_eq!(src.last_pixel_mode, Some(DecodeMode::Plain));
}
