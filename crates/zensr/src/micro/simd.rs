//! SIMD SPANF forward: `#[attune]` multi-tier dispatch across `k4` (`f32x4`:
//! `neon`/`wasm128`/`scalar`), `k8` (`f32x8`: `v3`), and `k16` (`f32x16`: `v4`/`v4x`).
//!
//! Kernels are macro-instantiated per width so both variants share one body.
//! Interior columns run vector FMA (loads at x-1/x/x+1 are guarded by
//! `x + W + 1 <= wd`); the x edges and non-multiple tails run scalar.

#[cfg(feature = "upscale-core")]
use super::spanf::{CAT_CH, FC, NEAR_CH, S2, Scratch, SpanfModel, SpanfWeights};
use archmage::prelude::*;

// WASM uses the engine's relaxed madd when enabled at module build time, and
// separate multiply/add otherwise. Native tiers retain portable one-rounding.
macro_rules! cnn_madd {
    ($a:expr,$b:expr,$c:expr $(,)?) => {{
        #[cfg(all(target_arch = "wasm32", not(feature = "strict-fma")))]
        {
            $a.mul_add_relaxed($b, $c)
        }
        #[cfg(any(not(target_arch = "wasm32"), feature = "strict-fma"))]
        {
            $a.mul_add_portable($b, $c)
        }
    }};
}

macro_rules! define_kernels {
    ($modname:ident, $vec:ident, $bnd:ident, $w:expr) => {
        pub(crate) mod $modname {
            #[cfg(feature = "upscale-core")]
            use super::*;
            use magetypes::simd::backends::$bnd as Backend;
            use magetypes::simd::generic::$vec as V;

            /// Input-channel block of the conv3x3 main loop (see the TLB note
            /// in `conv3x3_row4`). `tile_complete` must use the same block.
            const IC_BLOCK: usize = 16;

            /// `exp(x)` with the algorithm of magetypes' `exp_midp`
            /// (0.9.30 `transcendentals`: `exp2_midp` of `x * log2(e)`,
            /// round-to-nearest split, degree-6 polynomial, clamp to
            /// [-126, 128)), but every polynomial step is a ONE-rounding
            /// `mul_add_portable`. On x86 v3/v4 and NEON that is the FMA
            /// `exp_midp` already uses, so those tiers give the same bits;
            /// on the scalar backend, whose `mul_add` rounds twice,
            /// it is what makes them agree with the FMA tiers. WASM defaults to engine
            /// arithmetic; `strict-fma` retains this reference math. The clamps use
            /// `max_fast`/`min_fast` (x86 `maxps`/`minps` semantics), so a NaN input
            /// yields the second operand (`lo`) on every backend.
            #[cfg(feature = "upscale-core")]
            #[inline(always)]
            pub(crate) fn exp_midp_portable<T: Backend>(token: T, v: V<T>) -> V<T> {
                const C0: f32 = 1.0;
                const C1: f32 = core::f32::consts::LN_2;
                const C2: f32 = 0.240_226_46;
                const C3: f32 = 0.055_504_545;
                const C4: f32 = 0.009_618_055;
                const C5: f32 = 0.001_333_37;
                const C6: f32 = 0.000_154_47;
                let sp = |c: f32| V::<T>::splat_t(token, c);
                let x = v * sp(core::f32::consts::LOG2_E);
                let lo = sp(-126.0);
                let hi = sp(128.0);
                let c = x.max_fast(lo).min_fast(hi);
                let xi = c.round().min_fast(sp(127.0));
                let xf = c - xi;
                let poly = cnn_madd!(sp(C6), xf, sp(C5));
                let poly = cnn_madd!(poly, xf, sp(C4));
                let poly = cnn_madd!(poly, xf, sp(C3));
                let poly = cnn_madd!(poly, xf, sp(C2));
                let poly = cnn_madd!(poly, xf, sp(C1));
                let poly = cnn_madd!(poly, xf, sp(C0));
                // xi is an integer in [-126, 127], so xi + 127 is exact and
                // equals magetypes' integer `xi + 127` before the shift.
                let scale = (xi + sp(127.0))
                    .to_i32_round()
                    .shl_const::<23>()
                    .bitcast_to_f32();
                let r = poly * scale;
                let r = V::<T>::blend(x.simd_lt(lo), sp(0.0), r);
                V::<T>::blend(x.simd_ge(hi), sp(f32::INFINITY), r)
            }

            /// 3x3 conv for one output row `oy`, four output channels
            /// `oc0..oc0+4`. Quad accumulators live in REGISTERS across the
            /// whole (ic, ky) reduction per x-tile; one store per tile.
            #[inline(always)]
            #[allow(clippy::too_many_arguments)]
            pub(crate) fn conv3x3_row4<T: Backend>(
                token: T,
                pin: &[f32],
                cin: usize,
                wts: &[f32], // PACKED quad-major (pack_conv3x3)
                bias: &[f32],
                out: &mut [f32],
                h: usize,
                wd: usize,
                oy: usize,
                oc0: usize,
                cs: usize,
                pwd: usize,
                pcs: usize,
            ) {
                const W: usize = $w;
                // `inp` is the plane ZERO-PADDED by one column each side (row
                // width pwd = wd + 18: a zero column each side plus a cache line
                // of trailing slack, plane stride pcs). Padding is what lets the
                // vector tile loop cover EVERY output column, so the scalar edge
                // path disappears — it cost 31% of this kernel at 128px, the tile
                // size production runs (7% at 512px; it scales with
                // perimeter/area). Output column x reads padded columns x, x+1,
                // x+2. Vertical edges still come from ky_lo/ky_hi.
                // Valid vertical taps for this output row (zero padding).
                let ky_lo = if oy == 0 { 1usize } else { 0 };
                let ky_hi = if oy + 1 == h { 1usize } else { 2 };

                // Row-slice table for this output row: rowtab[ic*3+ky].
                // Built once per (oy); empty slice marks an invalid ky.
                assert!(cin * 3 <= 192, "conv3x3: cin {cin} exceeds rowtab capacity");
                let q = oc0 / 4;
                let qbase = q * cin * 36; // cin * 3ky * 12
                // (row, weights) pairs for this output row, built ONCE and then
                // walked by iterator. Indexing `rowtab[ic*3+ky]` and re-slicing
                // `wts[o..o+12]` inside the tile loop cost a bounds check each,
                // per (ic,ky), per tile — and the profile put 28% of this
                // kernel's samples in branch/compare. Pairing them here turns
                // both into pointer bumps. Order of iteration, and therefore of
                // FP accumulation, is identical to the previous nesting, so the
                // output is bit-identical (goldens unchanged).
                const ZERO12: [f32; 12] = [0.0; 12];
                let mut taps: [(&[f32], &[f32; 12]); 192] = [(&[], &ZERO12); 192];
                let mut ntap = 0usize;
                for ic in 0..cin {
                    for ky in ky_lo..=ky_hi {
                        let irow = &pin[ic * pcs + ((oy + ky - 1) % 3) * pwd..][..pwd];
                        let o = qbase + (ic * 3 + ky) * 12;
                        let w12: &[f32; 12] = (&wts[o..o + 12]).try_into().unwrap();
                        taps[ntap] = (irow, w12);
                        ntap += 1;
                    }
                }
                let taps = &taps[..ntap];

                // CHANNEL BLOCKING — the single biggest effect at production
                // sizes. Each tile touches cin*3 input rows, and in the planar
                // layout those rows are `cs` floats apart, so at 1024px they sit
                // on cin*3 DISTINCT pages. Zen 4's L1 dTLB holds 64 entries, so
                // 32 channels (96 pages) evicts the whole TLB on every tile.
                // Measured at 1024px: cin=8 (24 pages) 99.6 GFLOP/s, cin=16 (48)
                // 100.8, cin=32 (96) 48.9 — a 2.06x cliff exactly at the TLB
                // boundary, and 13.3 page walks per MFLOP against 0.019 at
                // 256px. Blocking to 16 channels keeps every tile inside the
                // TLB; partial sums cross blocks through `out`, which stays in
                // L1 for the row.
                let nky = ky_hi + 1 - ky_lo;
                for ic0 in (0..cin).step_by(IC_BLOCK) {
                    let ic1 = (ic0 + IC_BLOCK).min(cin);
                    let taps = &taps[ic0 * nky..ic1 * nky];
                    let first = ic0 == 0;
                    let mut x = 0usize;
                    while x + W <= wd {
                        // EIGHT independent accumulator chains instead of four:
                        // (l,m) share one per output, r gets its own, so the longest
                        // dependency run per tap iteration is 2 rather than 3.
                        //
                        // Twelve chains (one per tap) is faster still on AVX-512
                        // (+4.2%) but REGRESSES AVX2 by 12%: 12 accumulators + 3
                        // loads + a broadcast temp exceed the 16 ymm registers, and
                        // AVX2 has no embedded broadcast to fold the weight operand.
                        // Eight fits both. We ship one binary and the CPU picks the
                        // tier, so a win that costs older CPUs is not a win.
                        // The old shape gave each acc[ob] three
                        // back-to-back dependent FMAs, so the per-instruction
                        // profile piled up on the third of every chain: hiding a
                        // ~4-cycle FMA at 2/cycle issue needs ~8 chains, and four
                        // capped the kernel near half of FMA peak. Each chain now
                        // takes exactly one FMA per tap iteration.
                        //
                        // This REORDERS FP addition (per-tap partial sums, combined
                        // at the end) — deliberate, user-authorised. It stays
                        // bit-identical ACROSS TIERS AND POSITIONS because every
                        // path (this loop, and the overlapped tail and narrow rows
                        // through `tile_complete`) runs the same per-pixel sequence
                        // with one-rounding FMA, whatever the vector width;
                        // `simd::exactness` enforces it.
                        let mut acc_lm = [V::<T>::splat_t(token, 0.0); 4];
                        let mut acc_r = [V::<T>::splat_t(token, 0.0); 4];
                        for &(irow, w12) in taps {
                            // l/m/r are lanes 0/1/2 of the same window, read as three
                            // unaligned loads at offsets 0, 1 and 2. The two-load funnel
                            // shift measured faster (examples/tap_load_probe, 7950X: 141.9
                            // against 125.1 GFLOP/s) but needs magetypes `concat_shift`,
                            // which no released magetypes provides; the loads produce the
                            // same lane values, so the arithmetic is unchanged. `pwd` keeps
                            // its trailing zero floats so the window stays in bounds.
                            let win: &[f32; $w * 2] = (&irow[x..x + W * 2]).try_into().unwrap();
                            let l = V::<T>::from_slice_t(token, &win[0..]);
                            let m = V::<T>::from_slice_t(token, &win[1..]);
                            let r = V::<T>::from_slice_t(token, &win[2..]);
                            for ob in 0..4 {
                                acc_lm[ob] =
                                    cnn_madd!(l, V::<T>::splat_t(token, w12[ob * 3]), acc_lm[ob],);
                                acc_lm[ob] = cnn_madd!(
                                    m,
                                    V::<T>::splat_t(token, w12[ob * 3 + 1]),
                                    acc_lm[ob],
                                );
                                acc_r[ob] = cnn_madd!(
                                    r,
                                    V::<T>::splat_t(token, w12[ob * 3 + 2]),
                                    acc_r[ob],
                                );
                            }
                        }
                        let mut acc = [V::<T>::splat_t(token, 0.0); 4];
                        for ob in 0..4 {
                            // Bias belongs to the whole sum, so it is added once, on
                            // the first channel block only.
                            acc[ob] = acc_lm[ob] + acc_r[ob];
                            if first {
                                acc[ob] += V::<T>::splat_t(token, bias[oc0 + ob]);
                            }
                        }
                        for ob in 0..4 {
                            let dst: &mut [f32; W] = (&mut out
                                [(oc0 + ob) * cs + oy * wd + x..(oc0 + ob) * cs + oy * wd + x + W])
                                .try_into()
                                .unwrap();
                            if !first {
                                acc[ob] += V::<T>::load_t(token, dst);
                            }
                            acc[ob].store(dst);
                        }
                        x += W;
                    }
                } // end channel block
                // Overlapped final tile: cover the columns past the last full
                // tile by re-running one tile ending at wd-1. It OVERLAPS
                // columns the main loop already wrote, so it stores the
                // COMPLETE sum — and `tile_complete` computes that sum with the
                // main loop's own per-block sequence, so the overlapped columns
                // are rewritten with the same bits and the new ones get the
                // value a wider row would give them. (One chain over every tap
                // here instead made these columns depend on wd and on the vector
                // width whenever cin > IC_BLOCK: tiled and whole-image runs, and
                // the AVX2 and AVX-512 tiers, disagreed in the last bit, and
                // after quantisation in final pixels.) One tile per row, so
                // touching all cin*3 pages here costs little.
                if wd % W != 0 && wd >= W {
                    let xl = wd - W;
                    let acc = tile_complete(token, taps, nky, cin, bias, oc0, xl);
                    for ob in 0..4 {
                        let dst: &mut [f32; W] = (&mut out
                            [(oc0 + ob) * cs + oy * wd + xl..(oc0 + ob) * cs + oy * wd + xl + W])
                            .try_into()
                            .unwrap();
                        acc[ob].store(dst);
                    }
                }
                // Rows narrower than one vector: one tile at x = 0 over the
                // zero-padded row (`conv3x3` makes `pwd` at least 2W for this),
                // keeping the first wd lanes. The padding supplies exactly the
                // zeros a wider row's border would, so every column gets the main
                // loop's value. (A scalar loop here summed in another order and
                // without FMA, so narrow images and tiles disagreed with wide ones.)
                if wd < W {
                    let acc = tile_complete(token, taps, nky, cin, bias, oc0, 0);
                    for ob in 0..4 {
                        let mut lanes = [0.0f32; W];
                        acc[ob].store(&mut lanes);
                        out[(oc0 + ob) * cs + oy * wd..][..wd].copy_from_slice(&lanes[..wd]);
                    }
                }
            }

            /// The complete 3x3 sum of one W-wide tile at column `x` for one
            /// output row and four output channels, in EXACTLY the per-element
            /// sequence of the main tile loop: per IC_BLOCK channel block, the
            /// (l,m) and r FMA chains over that block's taps starting from +0.0,
            /// their sum, then `+ bias` on the first block or `+ running` (the
            /// sum of the earlier blocks) after it. The main loop carries
            /// `running` through `out`; this carries it in registers, which
            /// stores and reloads exactly. Each output column therefore has one
            /// value whichever path computes it.
            #[inline(always)]
            #[allow(clippy::too_many_arguments)]
            fn tile_complete<T: Backend>(
                token: T,
                taps: &[(&[f32], &[f32; 12])],
                nky: usize,
                cin: usize,
                bias: &[f32],
                oc0: usize,
                x: usize,
            ) -> [V<T>; 4] {
                const W: usize = $w;
                let mut running = [V::<T>::splat_t(token, 0.0); 4];
                for ic0 in (0..cin).step_by(IC_BLOCK) {
                    let ic1 = (ic0 + IC_BLOCK).min(cin);
                    let mut acc_lm = [V::<T>::splat_t(token, 0.0); 4];
                    let mut acc_r = [V::<T>::splat_t(token, 0.0); 4];
                    for &(irow, w12) in &taps[ic0 * nky..ic1 * nky] {
                        let win: &[f32; $w * 2] = (&irow[x..x + W * 2]).try_into().unwrap();
                        let l = V::<T>::from_slice_t(token, &win[0..]);
                        let m = V::<T>::from_slice_t(token, &win[1..]);
                        let r = V::<T>::from_slice_t(token, &win[2..]);
                        for ob in 0..4 {
                            acc_lm[ob] =
                                cnn_madd!(l, V::<T>::splat_t(token, w12[ob * 3]), acc_lm[ob]);
                            acc_lm[ob] =
                                cnn_madd!(m, V::<T>::splat_t(token, w12[ob * 3 + 1]), acc_lm[ob],);
                            acc_r[ob] =
                                cnn_madd!(r, V::<T>::splat_t(token, w12[ob * 3 + 2]), acc_r[ob],);
                        }
                    }
                    for ob in 0..4 {
                        let sum = acc_lm[ob] + acc_r[ob];
                        running[ob] = if ic0 == 0 {
                            sum + V::<T>::splat_t(token, bias[oc0 + ob])
                        } else {
                            sum + running[ob]
                        };
                    }
                }
                running
            }

            /// Grouped conv_near: 48 out channels, ic = oc/16, no bias.
            /// Register accumulator per x-tile over the <=3 vertical taps.
            #[cfg(feature = "upscale-core")]
            #[inline(always)]
            pub(crate) fn conv_near<T: Backend>(
                token: T,
                inp: &[f32],
                wts: &[f32], // [48][9]
                out: &mut [f32],
                h: usize,
                wd: usize,
                cs: usize,
            ) {
                const W: usize = $w;
                for oc in 0..NEAR_CH {
                    let ic = oc / S2;
                    let ip = &inp[ic * cs..ic * cs + h * wd];
                    let w9 = &wts[oc * 9..oc * 9 + 9];
                    for oy in 0..h {
                        let ky_lo = if oy == 0 { 1usize } else { 0 };
                        let ky_hi = if oy + 1 == h { 1usize } else { 2 };
                        let mut x = 1usize;
                        while x + W < wd {
                            let mut acc = V::<T>::zero_t(token);
                            for ky in ky_lo..=ky_hi {
                                let irow = &ip[(oy + ky - 1) * wd..][..wd];
                                let l = V::<T>::from_slice_t(token, &irow[x - 1..]);
                                let m = V::<T>::from_slice_t(token, &irow[x..]);
                                let r = V::<T>::from_slice_t(token, &irow[x + 1..]);
                                acc = cnn_madd!(l, V::<T>::splat_t(token, w9[ky * 3]), acc);
                                acc = cnn_madd!(m, V::<T>::splat_t(token, w9[ky * 3 + 1]), acc);
                                acc = cnn_madd!(r, V::<T>::splat_t(token, w9[ky * 3 + 2]), acc);
                            }
                            let dst: &mut [f32; W] = (&mut out
                                [oc * cs + oy * wd + x..oc * cs + oy * wd + x + W])
                                .try_into()
                                .unwrap();
                            acc.store(dst);
                            x += W;
                        }
                        if x < wd - 1 && wd >= W + 2 {
                            let xl = wd - 1 - W;
                            let mut acc = V::<T>::zero_t(token);
                            for ky in ky_lo..=ky_hi {
                                let irow = &ip[(oy + ky - 1) * wd..][..wd];
                                let l = V::<T>::from_slice_t(token, &irow[xl - 1..]);
                                let m = V::<T>::from_slice_t(token, &irow[xl..]);
                                let r = V::<T>::from_slice_t(token, &irow[xl + 1..]);
                                acc = cnn_madd!(l, V::<T>::splat_t(token, w9[ky * 3]), acc);
                                acc = cnn_madd!(m, V::<T>::splat_t(token, w9[ky * 3 + 1]), acc);
                                acc = cnn_madd!(r, V::<T>::splat_t(token, w9[ky * 3 + 2]), acc);
                            }
                            let dst: &mut [f32; W] = (&mut out
                                [oc * cs + oy * wd + xl..oc * cs + oy * wd + xl + W])
                                .try_into()
                                .unwrap();
                            acc.store(dst);
                            x = wd - 1;
                        }
                        for xx in core::iter::once(0).chain(x.min(wd)..wd) {
                            let mut s = 0.0f32;
                            for ky in ky_lo..=ky_hi {
                                let irow = &ip[(oy + ky - 1) * wd..][..wd];
                                if xx >= 1 {
                                    s += w9[ky * 3] * irow[xx - 1];
                                }
                                s += w9[ky * 3 + 1] * irow[xx];
                                if xx + 1 < wd {
                                    s += w9[ky * 3 + 2] * irow[xx + 1];
                                }
                            }
                            out[oc * cs + oy * wd + xx] = s;
                        }
                    }
                }
            }

            /// conv1x1 over a virtual concat of sources (no materialized cat).
            /// Weights are PACKED quad-major [q][wi][4] (pack_conv1x1).
            #[cfg(feature = "upscale-core")]
            #[inline(always)]
            #[allow(clippy::too_many_arguments)]
            pub(crate) fn conv1x1_multi<T: Backend>(
                token: T,
                srcs: &[(&[f32], usize)],
                wts: &[f32],
                bias: &[f32],
                out: &mut [f32],
                cout: usize,
                cin_total: usize,
                plane: usize,
                cs: usize,
            ) {
                const W: usize = $w;
                let n = plane / W * W;
                for oc0 in (0..cout).step_by(4) {
                    let qbase = (oc0 / 4) * cin_total * 4;
                    let mut x = 0usize;
                    while x < n {
                        let mut acc = [
                            V::<T>::splat_t(token, bias[oc0]),
                            V::<T>::splat_t(token, bias[oc0 + 1]),
                            V::<T>::splat_t(token, bias[oc0 + 2]),
                            V::<T>::splat_t(token, bias[oc0 + 3]),
                        ];
                        let mut wi = 0usize;
                        for (src, cin) in srcs.iter() {
                            for ic in 0..*cin {
                                let v = V::<T>::from_slice_t(token, &src[ic * cs + x..]);
                                let o = qbase + wi * 4;
                                let w4: &[f32; 4] = (&wts[o..o + 4]).try_into().unwrap();
                                for ob in 0..4 {
                                    acc[ob] = cnn_madd!(v, V::<T>::splat_t(token, w4[ob]), acc[ob]);
                                }
                                wi += 1;
                            }
                        }
                        for ob in 0..4 {
                            let dst: &mut [f32; W] = (&mut out
                                [(oc0 + ob) * cs + x..(oc0 + ob) * cs + x + W])
                                .try_into()
                                .unwrap();
                            acc[ob].store(dst);
                        }
                        x += W;
                    }
                    // The last plane % W elements: one tile over zero-padded
                    // lanes, so they get the same FMA chain as every other
                    // element. (A scalar sum here rounded differently, and
                    // where the remainder falls depends on the tile size.)
                    let rem = plane - n;
                    if rem > 0 {
                        let mut acc = [
                            V::<T>::splat_t(token, bias[oc0]),
                            V::<T>::splat_t(token, bias[oc0 + 1]),
                            V::<T>::splat_t(token, bias[oc0 + 2]),
                            V::<T>::splat_t(token, bias[oc0 + 3]),
                        ];
                        let mut wi = 0usize;
                        for (src, cin) in srcs.iter() {
                            for ic in 0..*cin {
                                let mut lanes = [0.0f32; W];
                                lanes[..rem].copy_from_slice(&src[ic * cs + n..ic * cs + plane]);
                                let v = V::<T>::from_array_t(token, lanes);
                                let o = qbase + wi * 4;
                                let w4: &[f32; 4] = (&wts[o..o + 4]).try_into().unwrap();
                                for ob in 0..4 {
                                    acc[ob] = cnn_madd!(v, V::<T>::splat_t(token, w4[ob]), acc[ob]);
                                }
                                wi += 1;
                            }
                        }
                        for ob in 0..4 {
                            let mut lanes = [0.0f32; W];
                            acc[ob].store(&mut lanes);
                            out[(oc0 + ob) * cs + n..(oc0 + ob) * cs + plane]
                                .copy_from_slice(&lanes[..rem]);
                        }
                    }
                }
            }

            /// In-place SiLU: v * sigmoid(v).
            #[cfg(feature = "upscale-core")]
            #[inline(always)]
            pub(crate) fn silu<T: Backend>(token: T, data: &mut [f32]) {
                const W: usize = $w;
                let one = V::<T>::splat_t(token, 1.0);
                let n = data.len() / W * W;
                let mut x = 0usize;
                while x < n {
                    let v = V::<T>::from_slice_t(token, &data[x..]);
                    let s = one / (exp_midp_portable(token, -v) + one);
                    let dst: &mut [f32; W] = (&mut data[x..x + W]).try_into().unwrap();
                    (v * s).store(dst);
                    x += W;
                }
                // Remainder through the same vector formula on zero-padded
                // lanes (libm `exp` here gave different values from
                // `exp_midp`, at positions that move with the tile size).
                let rem = data.len() - n;
                if rem > 0 {
                    let mut lanes = [0.0f32; W];
                    lanes[..rem].copy_from_slice(&data[n..]);
                    let v = V::<T>::from_array_t(token, lanes);
                    let s = one / (exp_midp_portable(token, -v) + one);
                    (v * s).store(&mut lanes);
                    data[n..].copy_from_slice(&lanes[..rem]);
                }
            }

            /// Per-channel PReLU: v -> max(v,0) + slope_c * min(v,0), planar layout.
            #[inline(always)]
            pub(crate) fn prelu<T: Backend>(
                token: T,
                data: &mut [f32],
                slopes: &[f32],
                channels: usize,
                plane: usize,
                cs: usize,
            ) {
                const W: usize = $w;
                let zero = V::<T>::splat_t(token, 0.0);
                for c in 0..channels {
                    let a = V::<T>::splat_t(token, slopes[c]);
                    let ch = &mut data[c * cs..c * cs + plane];
                    let n = plane / W * W;
                    let mut x = 0usize;
                    while x < n {
                        let v = V::<T>::from_slice_t(token, &ch[x..]);
                        let dst: &mut [f32; W] = (&mut ch[x..x + W]).try_into().unwrap();
                        (v.max_fast(zero) + a * v.min_fast(zero)).store(dst);
                        x += W;
                    }
                    // Remainder through the same vector formula on padded lanes,
                    // so every element of a channel takes one code path.
                    let rem = plane - n;
                    if rem > 0 {
                        let mut lanes = [0.0f32; W];
                        lanes[..rem].copy_from_slice(&ch[n..]);
                        let v = V::<T>::from_array_t(token, lanes);
                        (v.max_fast(zero) + a * v.min_fast(zero)).store(&mut lanes);
                        ch[n..].copy_from_slice(&lanes[..rem]);
                    }
                }
            }

            /// out = (a + skip) * (sigmoid(a) - 0.5)
            #[cfg(feature = "upscale-core")]
            #[inline(always)]
            pub(crate) fn gate<T: Backend>(token: T, a: &[f32], skip: &[f32], out: &mut [f32]) {
                const W: usize = $w;
                let one = V::<T>::splat_t(token, 1.0);
                let half = V::<T>::splat_t(token, 0.5);
                let n = out.len() / W * W;
                let mut x = 0usize;
                while x < n {
                    let av = V::<T>::from_slice_t(token, &a[x..]);
                    let sk = V::<T>::from_slice_t(token, &skip[x..]);
                    let sig = one / (exp_midp_portable(token, -av) + one);
                    let dst: &mut [f32; W] = (&mut out[x..x + W]).try_into().unwrap();
                    ((av + sk) * (sig - half)).store(dst);
                    x += W;
                }
                // Remainder through the same vector formula on zero-padded lanes.
                let rem = out.len() - n;
                if rem > 0 {
                    let mut la = [0.0f32; W];
                    let mut ls = [0.0f32; W];
                    la[..rem].copy_from_slice(&a[n..n + rem]);
                    ls[..rem].copy_from_slice(&skip[n..n + rem]);
                    let av = V::<T>::from_array_t(token, la);
                    let sk = V::<T>::from_array_t(token, ls);
                    let sig = one / (exp_midp_portable(token, -av) + one);
                    ((av + sk) * (sig - half)).store(&mut la);
                    out[n..].copy_from_slice(&la[..rem]);
                }
            }

            #[inline(always)]
            #[allow(clippy::too_many_arguments)]
            pub(crate) fn conv3x3<T: Backend>(
                token: T,
                inp: &[f32],
                cin: usize,
                wts: &[f32],
                bias: &[f32],
                out: &mut [f32],
                cout: usize,
                h: usize,
                wd: usize,
                cs: usize,
            ) {
                let mut pin_buf = Vec::new();
                conv3x3_with_scratch(
                    token,
                    inp,
                    cin,
                    wts,
                    bias,
                    out,
                    cout,
                    h,
                    wd,
                    cs,
                    &mut pin_buf,
                );
            }

            #[inline(always)]
            #[allow(clippy::too_many_arguments)]
            pub(crate) fn conv3x3_with_scratch<T: Backend>(
                token: T,
                inp: &[f32],
                cin: usize,
                wts: &[f32],
                bias: &[f32],
                out: &mut [f32],
                cout: usize,
                h: usize,
                wd: usize,
                cs: usize,
                pin_buf: &mut Vec<f32>,
            ) {
                // Row OUTER, output-quad INNER. The other nesting walks every
                // row for one quad before returning to row 0 for the next, so
                // the cin*3 input rows a given `oy` needs are evicted long
                // before the next quad wants them — h*cin*wd*4 bytes of traffic
                // between reuses. This way all `cout/4` quads consume the same
                // rows back to back, while they are still resident.
                // Output writes are disjoint per (oc0, oy), so the swap is
                // bit-exact.
                // Zero-pad one column each side, ONCE per call. This is what
                // removes the scalar edge path: with it the vector tile loop
                // covers every output column. The border cost 31% of this kernel
                // at 128px — the tile size production runs — and 7% at 512px.
                // The copy is cheap against the convolution it feeds: ~2 MB of
                // streaming traffic for a production tile against ~230 MFLOP.
                // ROLLING three-row window, not a padded copy of the whole
                // plane. Padding the plane outright is the obvious version and
                // it is 23% SLOWER at 512px: the buffer is cin*h*(wd+2) floats
                // — 33 MB there — and a fresh allocation that size costs more in
                // page faults and zeroing than the border ever cost. This keeps
                // cin*3 padded rows (197 KB at 512px, 50 KB at the production
                // tile), copies each input row exactly once, and reuses it for
                // the three output rows that need it.
                // wd + 2 for the zero column each side, plus ONE CACHE LINE
                // (16 floats) of trailing slack. The slack has two jobs.
                //
                // 1. The conv's SECOND W-lane load (at x + W, feeding the funnel
                //    shift that synthesises the middle and right taps) runs off
                //    the end of the row at the last tile. It needs W - 2 floats,
                //    so 16 covers both vector widths. Those floats are written
                //    once as zero and never read for their value — the shift
                //    discards every lane above the first two.
                //
                // 2. It moves the row stride by exactly one cache line, and that
                //    is worth more than the load change at large sizes. MEASURED
                //    (7 paired reps, interleaved, benchmarks/conv3x3_tap_load_2026-09-08.md):
                //    against +W slack, +16 is v4x 512px +4.5% vs +0.8% and v3
                //    512px +20.3% vs +16.2%. wd = 512 floats is exactly half a
                //    4 KiB page, so a wd + 2 stride puts rows 0 and 2 of every
                //    tap group in the SAME L1 set; one line of skew separates
                //    them. That mechanism is a hypothesis — the numbers are not.
                // At least 2W so a row narrower than one vector can still run
                // one zero-padded tile at x = 0 (see `conv3x3_row4`).
                let pwd = (wd + 18).max(2 * $w);
                let pcs = 3 * pwd; // per channel: 3 row slots
                let need = cin * pcs;
                if pin_buf.len() < need {
                    pin_buf.resize(need, 0.0);
                }
                let pin = &mut pin_buf[..need];
                pin.fill(0.0);
                // `slot(y)` is where input row y lives. The zero columns at
                // index 0 and wd+1..pwd are written once and never touched
                // again — the trailing ones exist so the tile loop's second load
                // has real memory to read past the last column.
                let fill = |pin: &mut [f32], y: usize| {
                    for ic in 0..cin {
                        let d = ic * pcs + (y % 3) * pwd + 1;
                        pin[d..d + wd].copy_from_slice(&inp[ic * cs + y * wd..][..wd]);
                    }
                };
                // Rows 0 and 1 are needed before the first output row.
                fill(pin, 0);
                if h > 1 {
                    fill(pin, 1);
                }
                // Row OUTER, output-quad INNER. The other nesting walks every
                // row for one quad before returning to row 0 for the next, so
                // the cin*3 input rows a given `oy` needs are evicted long
                // before the next quad wants them — h*cin*wd*4 bytes of traffic
                // between reuses. This way all `cout/4` quads consume the same
                // rows back to back, while they are still resident.
                // Output writes are disjoint per (oc0, oy), so the swap is
                // bit-exact.
                for oy in 0..h {
                    // Row oy+1 becomes reachable now; rows oy-1 and oy are
                    // already resident from previous iterations.
                    if oy + 1 < h && oy > 0 {
                        fill(pin, oy + 1);
                    }
                    for oc0 in (0..cout).step_by(4) {
                        conv3x3_row4(
                            token, pin, cin, wts, bias, out, h, wd, oy, oc0, cs, pwd, pcs,
                        );
                    }
                }
            }

            /// Winograd F(2x2,3x3) middle-layer conv (zero pad, planar, bias).
            ///
            /// One canonical computation per output pixel, whatever the buffer
            /// size, tiling or tier:
            ///
            /// - The 2x2 output tiles sit on a grid fixed in IMAGE coordinates
            ///   (tile corners at odd image x and y). `ox`/`oy` give the image
            ///   parity of this buffer's column 0 / row 0, so a tile of a tiled
            ///   run covers the same pixels, at the same in-tile positions, as in
            ///   a whole-image run. (An F(2x2,3x3) output's formula depends on
            ///   its position in the tile, and its bits on the whole 4x4 input
            ///   patch, so a grid anchored at the buffer made tiled and whole
            ///   runs disagree.)
            /// - Tiles reaching into the 1-pixel border frame or past the buffer
            ///   store only their interior pixels; the patch reads zeros outside
            ///   the buffer. The border frame is the scalar direct conv.
            /// - Every row of tiles, however short, goes through the same vector
            ///   code, with lanes past the last tile zero-padded and unstored.
            /// - The transform-domain GEMM uses one-rounding `mul_add_portable`.
            ///
            /// A tiled caller must keep pixels within 2 of a buffer edge out of
            /// the region it keeps (see `AdoptedModel::halo`).
            #[cfg(test)]
            #[inline(always)]
            #[allow(clippy::too_many_arguments)]
            pub(crate) fn wino_mid<T: Backend>(
                token: T,
                inp: &[f32],
                cin: usize,
                uq: &[f32],
                raw: &[f32],
                bias: &[f32],
                out: &mut [f32],
                cout: usize,
                h: usize,
                wd: usize,
                cs: usize,
                ox: usize,
                oy: usize,
            ) {
                let mut wino_buf = Vec::new();
                wino_mid_with_scratch(
                    token,
                    inp,
                    cin,
                    uq,
                    raw,
                    bias,
                    out,
                    cout,
                    h,
                    wd,
                    cs,
                    ox,
                    oy,
                    &mut wino_buf,
                );
            }

            #[inline(always)]
            #[allow(clippy::too_many_arguments)]
            pub(crate) fn wino_mid_with_scratch<T: Backend>(
                token: T,
                inp: &[f32],
                cin: usize,
                uq: &[f32],
                raw: &[f32],
                bias: &[f32],
                out: &mut [f32],
                cout: usize,
                h: usize,
                wd: usize,
                cs: usize,
                ox: usize,
                oy: usize,
                wino_buf: &mut Vec<f32>,
            ) {
                const W: usize = $w;
                if h == 0 || wd == 0 {
                    return;
                }
                // Border frame: scalar direct conv, the same at every position.
                for oc in 0..cout {
                    for x in 0..wd {
                        out[oc * cs + x] = super::super::wino::direct_px(
                            inp, cin, raw, bias[oc], oc, 0, x, h, wd, cs,
                        );
                        let y = h - 1;
                        out[oc * cs + y * wd + x] = super::super::wino::direct_px(
                            inp, cin, raw, bias[oc], oc, y, x, h, wd, cs,
                        );
                    }
                    for y in 1..h.saturating_sub(1) {
                        out[oc * cs + y * wd] = super::super::wino::direct_px(
                            inp, cin, raw, bias[oc], oc, y, 0, h, wd, cs,
                        );
                        let x = wd - 1;
                        out[oc * cs + y * wd + x] = super::super::wino::direct_px(
                            inp, cin, raw, bias[oc], oc, y, x, h, wd, cs,
                        );
                    }
                }
                if h < 3 || wd < 3 {
                    return; // no interior pixels
                }
                // Tile j covers buffer columns 2j + xa and 2j + xa + 1 (xa = 1 when
                // column 0 is at an even image x); tile i covers rows 2i + ya and
                // 2i + ya + 1. Every tile touching an interior pixel is computed.
                let (xa, ya) = (1 - (ox & 1), 1 - (oy & 1));
                let nt = (wd - 2 - xa) / 2 + 1;
                let nty = (h - 2 - ya) / 2 + 1;
                let nblk = nt.div_ceil(W);
                let ntp = nblk * W;
                // Even/odd-deinterleaved patch columns: patch column k of tile j
                // is buffer column 2j + xa - 1 + k, i.e. E[j], O[j], E[j+1], O[j+1].
                let half = ntp + 1;
                let eo_len = cin * 4 * 2 * half;
                let vb_len = 16 * cin * ntp;
                let mb_len = 16 * cout * ntp;
                let need = eo_len + vb_len + mb_len;
                if wino_buf.len() < need {
                    wino_buf.resize(need, 0.0);
                }
                let scratch = &mut wino_buf[..need];
                scratch.fill(0.0);
                let (eo, rest) = scratch.split_at_mut(eo_len);
                let (vb, mb) = rest.split_at_mut(vb_len);
                for ti in 0..nty {
                    let y0 = 2 * ti + ya;
                    for ic in 0..cin {
                        for r in 0..4 {
                            let be = ((ic * 4 + r) * 2) * half;
                            let bo = be + half;
                            // patch row r is buffer row y0 - 1 + r
                            let yy = (y0 + r).checked_sub(1).filter(|&y| y < h);
                            for i in 0..half {
                                for (k, base) in [(2 * i, be), (2 * i + 1, bo)] {
                                    // buffer column k + xa - 1
                                    let v = match (yy, (k + xa).checked_sub(1)) {
                                        (Some(y), Some(x)) if x < wd => inp[ic * cs + y * wd + x],
                                        _ => 0.0,
                                    };
                                    eo[base + i] = v;
                                }
                            }
                        }
                    }
                    // phase 1: input transform for every block of tiles
                    for bi in 0..nblk {
                        let lane0 = bi * W;
                        for ic in 0..cin {
                            let mut d = [[V::<T>::splat_t(token, 0.0); 4]; 4];
                            for r in 0..4 {
                                let be = ((ic * 4 + r) * 2) * half;
                                let bo = be + half;
                                d[r][0] = V::<T>::from_slice_t(token, &eo[be + lane0..]);
                                d[r][1] = V::<T>::from_slice_t(token, &eo[bo + lane0..]);
                                d[r][2] = V::<T>::from_slice_t(token, &eo[be + lane0 + 1..]);
                                d[r][3] = V::<T>::from_slice_t(token, &eo[bo + lane0 + 1..]);
                            }
                            let mut t = [[V::<T>::splat_t(token, 0.0); 4]; 4];
                            for c in 0..4 {
                                t[0][c] = d[0][c] - d[2][c];
                                t[1][c] = d[1][c] + d[2][c];
                                t[2][c] = d[2][c] - d[1][c];
                                t[3][c] = d[1][c] - d[3][c];
                            }
                            for r in 0..4 {
                                let vr = [
                                    t[r][0] - t[r][2],
                                    t[r][1] + t[r][2],
                                    t[r][2] - t[r][1],
                                    t[r][1] - t[r][3],
                                ];
                                for c in 0..4 {
                                    let o = ((r * 4 + c) * cin + ic) * ntp + lane0;
                                    let dst: &mut [f32; W] =
                                        (&mut vb[o..o + W]).try_into().unwrap();
                                    vr[c].store(dst);
                                }
                            }
                        }
                    }
                    // phase 2: GEMM — each U quad amortized over the whole row
                    for p in 0..16 {
                        let upb = p * (cout / 4) * cin * 4;
                        let vpb = p * cin * ntp;
                        let mpb = p * cout * ntp;
                        for q in 0..cout / 4 {
                            for bi in 0..nblk {
                                let lane0 = bi * W;
                                let mut acc = [V::<T>::splat_t(token, 0.0); 4];
                                for ic in 0..cin {
                                    let vv =
                                        V::<T>::from_slice_t(token, &vb[vpb + ic * ntp + lane0..]);
                                    let w4: &[f32; 4] = (&uq
                                        [upb + (q * cin + ic) * 4..upb + (q * cin + ic) * 4 + 4])
                                        .try_into()
                                        .unwrap();
                                    for ob in 0..4 {
                                        acc[ob] =
                                            cnn_madd!(vv, V::<T>::splat_t(token, w4[ob]), acc[ob],);
                                    }
                                }
                                for ob in 0..4 {
                                    let o = mpb + (q * 4 + ob) * ntp + lane0;
                                    let dst: &mut [f32; W] =
                                        (&mut mb[o..o + W]).try_into().unwrap();
                                    acc[ob].store(dst);
                                }
                            }
                        }
                    }
                    // phase 3: inverse transform + bias; store interior pixels only
                    for oc in 0..cout {
                        let bv = V::<T>::splat_t(token, bias[oc]);
                        for bi in 0..nblk {
                            let lane0 = bi * W;
                            let mut mm = [V::<T>::splat_t(token, 0.0); 16];
                            for (p, m) in mm.iter_mut().enumerate() {
                                *m = V::<T>::from_slice_t(
                                    token,
                                    &mb[(p * cout + oc) * ntp + lane0..],
                                );
                            }
                            let mut t0 = [V::<T>::splat_t(token, 0.0); 4];
                            let mut t1 = [V::<T>::splat_t(token, 0.0); 4];
                            for c in 0..4 {
                                t0[c] = mm[c] + mm[4 + c] + mm[8 + c];
                                t1[c] = mm[4 + c] - mm[8 + c] - mm[12 + c];
                            }
                            let ytile = [
                                t0[0] + t0[1] + t0[2] + bv,
                                t0[1] - t0[2] - t0[3] + bv,
                                t1[0] + t1[1] + t1[2] + bv,
                                t1[1] - t1[2] - t1[3] + bv,
                            ];
                            let mut tmp = [[0.0f32; W]; 4];
                            for (i, y) in ytile.iter().enumerate() {
                                y.store(&mut tmp[i]);
                            }
                            for tt in 0..W.min(nt - lane0) {
                                let x0 = 2 * (lane0 + tt) + xa;
                                for (k, (dy, dx)) in [(0usize, 0usize), (0, 1), (1, 0), (1, 1)]
                                    .into_iter()
                                    .enumerate()
                                {
                                    let (y, x) = (y0 + dy, x0 + dx);
                                    if (1..h - 1).contains(&y) && (1..wd - 1).contains(&x) {
                                        out[oc * cs + y * wd + x] = tmp[k][tt];
                                    }
                                }
                            }
                        }
                    }
                }
            }

            #[cfg(feature = "upscale-core")]
            #[inline(always)]
            #[allow(clippy::too_many_arguments)]
            pub(crate) fn spab<T: Backend>(
                token: T,
                inp: &[f32],
                convs: &[(&[f32], &[f32]); 3],
                cin: usize,
                out: &mut [f32],
                tmp: &mut [f32],
                h: usize,
                wd: usize,
                cs: usize,
            ) {
                let span = (FC - 1) * cs + h * wd;
                conv3x3(token, inp, cin, convs[0].0, convs[0].1, out, FC, h, wd, cs);
                silu(token, &mut out[..span]);
                conv3x3(
                    token,
                    &out[..span],
                    FC,
                    convs[1].0,
                    convs[1].1,
                    tmp,
                    FC,
                    h,
                    wd,
                    cs,
                );
                silu(token, &mut tmp[..span]);
                conv3x3(
                    token,
                    &tmp[..span],
                    FC,
                    convs[2].0,
                    convs[2].1,
                    out,
                    FC,
                    h,
                    wd,
                    cs,
                );
                if cin == FC {
                    tmp[..span].copy_from_slice(&out[..span]);
                    gate(token, &tmp[..span], &inp[..span], &mut out[..span]);
                }
            }

            /// Whole SPANF forward into `out` ([3, 4h, 4w]) using caller scratch.
            #[cfg(feature = "upscale-core")]
            #[inline(always)]
            pub(crate) fn forward<T: Backend>(
                token: T,
                input: &[f32],
                h: usize,
                wd: usize,
                w: &SpanfWeights,
                pk: &SpanfModel,
                sc: &mut Scratch,
                out: &mut [f32],
            ) {
                let plane = h * wd;
                let cs = sc.cs;
                debug_assert!(sc.h == h && sc.w == wd, "scratch shape mismatch");
                for c in 0..3 {
                    sc.inp3[c * cs..c * cs + plane]
                        .copy_from_slice(&input[c * plane..(c + 1) * plane]);
                }
                let span3 = 2 * cs + plane;
                let span_fc = (FC - 1) * cs + plane;
                let span_near = (NEAR_CH - 1) * cs + plane;
                conv_near(
                    token,
                    &sc.inp3[..span3],
                    w.conv_near,
                    &mut sc.near,
                    h,
                    wd,
                    cs,
                );
                super::super::nan_debug("near", &sc.near);

                spab(
                    token,
                    &sc.inp3[..span3],
                    &[
                        (&pk.packed_blocks[0][0], w.blocks[0][0].1),
                        (&pk.packed_blocks[0][1], w.blocks[0][1].1),
                        (&pk.packed_blocks[0][2], w.blocks[0][2].1),
                    ],
                    3,
                    &mut sc.b1,
                    &mut sc.tmp,
                    h,
                    wd,
                    cs,
                );
                super::super::nan_debug("b1", &sc.b1);

                sc.b_out[..span_fc].copy_from_slice(&sc.b1[..span_fc]);
                for bi in 1..5 {
                    spab(
                        token,
                        &sc.b_out,
                        &[
                            (&pk.packed_blocks[bi][0], w.blocks[bi][0].1),
                            (&pk.packed_blocks[bi][1], w.blocks[bi][1].1),
                            (&pk.packed_blocks[bi][2], w.blocks[bi][2].1),
                        ],
                        FC,
                        &mut sc.cur,
                        &mut sc.tmp,
                        h,
                        wd,
                        cs,
                    );
                    core::mem::swap(&mut sc.b_out, &mut sc.cur);
                    super::super::nan_debug("block", &sc.b_out);
                }

                conv1x1_multi(
                    token,
                    &[
                        (&sc.near[..span_near], NEAR_CH),
                        (&sc.b_out[..span_fc], FC),
                        (&sc.b1[..span_fc], FC),
                    ],
                    &pk.packed_cat,
                    w.conv_cat_b,
                    &mut sc.catd,
                    FC,
                    CAT_CH,
                    plane,
                    cs,
                );
                super::super::nan_debug("catd", &sc.catd);
                conv3x3(
                    token,
                    &sc.catd,
                    FC,
                    &pk.packed_conv2,
                    w.conv2_b,
                    &mut sc.pre,
                    NEAR_CH,
                    h,
                    wd,
                    cs,
                );
                super::super::nan_debug("pre", &sc.pre);
                super::super::spanf::pixel_shuffle4_strided(&sc.pre, cs, out, h, wd);
            }
        }
    };
}

define_kernels!(k4, f32x4, F32x4Convert, 4);
#[cfg(target_arch = "x86_64")]
define_kernels!(k8, f32x8, F32x8Convert, 8);
#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
define_kernels!(k16, f32x16, F32x16Convert, 16);

mod sealed {
    use super::*;

    /// Bridges 4-wide (`k4`: neon/wasm128/scalar), 8-wide (`k8`: v3), and 16-wide (`k16`: v4/v4x)
    /// SPANF kernel instantiations so a single `#[attune]` body serves every tier.
    pub(crate) trait SpanfTier: Copy {
        #[cfg(feature = "upscale-core")]
        fn silu(self, data: &mut [f32]);
        fn prelu(self, data: &mut [f32], slopes: &[f32], channels: usize, plane: usize, cs: usize);
        #[allow(clippy::too_many_arguments)]
        fn conv3x3(
            self,
            inp: &[f32],
            cin: usize,
            packed: &[f32],
            bias: &[f32],
            out: &mut [f32],
            cout: usize,
            h: usize,
            wd: usize,
            cs: usize,
        );
        #[cfg(feature = "upscale-core")]
        fn gate(self, a: &[f32], skip: &[f32], out: &mut [f32]);
        #[cfg(feature = "upscale-core")]
        #[allow(clippy::too_many_arguments)]
        fn conv1x1_multi(
            self,
            srcs: &[(&[f32], usize)],
            wts: &[f32],
            bias: &[f32],
            out: &mut [f32],
            cout: usize,
            cin_total: usize,
            plane: usize,
            cs: usize,
        );
        #[allow(clippy::too_many_arguments)]
        fn conv3x3_with_scratch(
            self,
            inp: &[f32],
            cin: usize,
            packed: &[f32],
            bias: &[f32],
            out: &mut [f32],
            cout: usize,
            h: usize,
            wd: usize,
            cs: usize,
            pin_buf: &mut Vec<f32>,
        );
        #[cfg(test)]
        #[allow(clippy::too_many_arguments)]
        fn wino_mid(
            self,
            inp: &[f32],
            cin: usize,
            uq: &[f32],
            raw: &[f32],
            bias: &[f32],
            out: &mut [f32],
            cout: usize,
            h: usize,
            wd: usize,
            cs: usize,
            ox: usize,
            oy: usize,
        );
        #[allow(clippy::too_many_arguments)]
        fn wino_mid_with_scratch(
            self,
            inp: &[f32],
            cin: usize,
            uq: &[f32],
            raw: &[f32],
            bias: &[f32],
            out: &mut [f32],
            cout: usize,
            h: usize,
            wd: usize,
            cs: usize,
            ox: usize,
            oy: usize,
            wino_buf: &mut Vec<f32>,
        );
        #[cfg(feature = "upscale-core")]
        #[allow(clippy::too_many_arguments)]
        fn forward(
            self,
            input: &[f32],
            h: usize,
            wd: usize,
            w: &SpanfWeights,
            pk: &SpanfModel,
            sc: &mut Scratch,
            out: &mut [f32],
        );
    }

    macro_rules! impl_spanf_tier {
        ($mod:ident, $tok:ty $(, #[cfg($meta:meta)])?) => {
            $(#[cfg($meta)])?
            impl SpanfTier for $tok {
                #[cfg(feature = "upscale-core")]
                #[inline(always)]
                fn silu(self, data: &mut [f32]) {
                    $mod::silu(self, data);
                }
                #[inline(always)]
                fn prelu(
                    self,
                    data: &mut [f32],
                    slopes: &[f32],
                    channels: usize,
                    plane: usize,
                    cs: usize,
                ) {
                    $mod::prelu(self, data, slopes, channels, plane, cs);
                }
                #[inline(always)]
                fn conv3x3(
                    self,
                    inp: &[f32],
                    cin: usize,
                    packed: &[f32],
                    bias: &[f32],
                    out: &mut [f32],
                    cout: usize,
                    h: usize,
                    wd: usize,
                    cs: usize,
                ) {
                    $mod::conv3x3(self, inp, cin, packed, bias, out, cout, h, wd, cs);
                }
                #[cfg(feature = "upscale-core")]
                #[inline(always)]
                fn gate(self, a: &[f32], skip: &[f32], out: &mut [f32]) {
                    $mod::gate(self, a, skip, out);
                }
                #[cfg(feature = "upscale-core")]
                #[inline(always)]
                fn conv1x1_multi(
                    self,
                    srcs: &[(&[f32], usize)],
                    wts: &[f32],
                    bias: &[f32],
                    out: &mut [f32],
                    cout: usize,
                    cin_total: usize,
                    plane: usize,
                    cs: usize,
                ) {
                    $mod::conv1x1_multi(self, srcs, wts, bias, out, cout, cin_total, plane, cs);
                }
                #[inline(always)]
                fn conv3x3_with_scratch(
                    self,
                    inp: &[f32],
                    cin: usize,
                    packed: &[f32],
                    bias: &[f32],
                    out: &mut [f32],
                    cout: usize,
                    h: usize,
                    wd: usize,
                    cs: usize,
                    pin_buf: &mut Vec<f32>,
                ) {
                    $mod::conv3x3_with_scratch(
                        self, inp, cin, packed, bias, out, cout, h, wd, cs, pin_buf,
                    );
                }
                #[cfg(test)]
                #[inline(always)]
                fn wino_mid(
                    self,
                    inp: &[f32],
                    cin: usize,
                    uq: &[f32],
                    raw: &[f32],
                    bias: &[f32],
                    out: &mut [f32],
                    cout: usize,
                    h: usize,
                    wd: usize,
                    cs: usize,
                    ox: usize,
                    oy: usize,
                ) {
                    $mod::wino_mid(self, inp, cin, uq, raw, bias, out, cout, h, wd, cs, ox, oy);
                }
                #[inline(always)]
                fn wino_mid_with_scratch(
                    self,
                    inp: &[f32],
                    cin: usize,
                    uq: &[f32],
                    raw: &[f32],
                    bias: &[f32],
                    out: &mut [f32],
                    cout: usize,
                    h: usize,
                    wd: usize,
                    cs: usize,
                    ox: usize,
                    oy: usize,
                    wino_buf: &mut Vec<f32>,
                ) {
                    $mod::wino_mid_with_scratch(
                        self, inp, cin, uq, raw, bias, out, cout, h, wd, cs, ox, oy, wino_buf,
                    );
                }
                #[cfg(feature = "upscale-core")]
                #[inline(always)]
                fn forward(
                    self,
                    input: &[f32],
                    h: usize,
                    wd: usize,
                    w: &SpanfWeights,
                    pk: &SpanfModel,
                    sc: &mut Scratch,
                    out: &mut [f32],
                ) {
                    $mod::forward(self, input, h, wd, w, pk, sc, out);
                }
            }
        };
    }

    impl_spanf_tier!(k4, ScalarToken);
    impl_spanf_tier!(k8, X64V3Token, #[cfg(target_arch = "x86_64")]);
    impl_spanf_tier!(k4, NeonToken, #[cfg(target_arch = "aarch64")]);
    impl_spanf_tier!(k4, Wasm128Token, #[cfg(target_arch = "wasm32")]);
    impl_spanf_tier!(
        k16,
        X64V4Token,
        #[cfg(all(target_arch = "x86_64", feature = "tier_v4"))]
    );
    impl_spanf_tier!(
        k16,
        X64V4xToken,
        #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    );
}

// --- kernel-level dispatch shims for parity tests -------------------------

#[cfg(feature = "upscale-core")]
#[attune(_*_t, +v4x(cfg(avx512)))]
fn silu_only_impl(token: Token, data: &mut [f32]) {
    <Token as sealed::SpanfTier>::silu(token, data);
}
/// SiLU through the same dispatch the full forward uses (test/bisect entry).
#[cfg(feature = "upscale-core")]
pub fn silu_dispatch(data: &mut [f32]) {
    attuned!(
        silu_only_impl(data),
        [v4x_t(cfg(avx512)), v3_t, neon_t, wasm128_t, scalar_t]
    );
}

#[attune(_*_t, +v4x(cfg(avx512)), +v4(cfg(tier_v4)))]
fn prelu_lay(
    token: Token,
    data: &mut [f32],
    slopes: &[f32],
    channels: usize,
    plane: usize,
    cs: usize,
) {
    <Token as sealed::SpanfTier>::prelu(token, data, slopes, channels, plane, cs);
}
pub(crate) fn prelu_dispatch(
    data: &mut [f32],
    slopes: &[f32],
    channels: usize,
    plane: usize,
    cs: usize,
) {
    attuned!(
        prelu_lay(data, slopes, channels, plane, cs),
        [
            v4x_t(cfg(avx512)),
            v4_t(cfg(tier_v4)),
            v3_t,
            neon_t,
            wasm128_t,
            scalar_t
        ]
    );
}

// --- packed-weight kernel families for adopted graphs ----------------------

#[cfg(test)]
#[attune(_*_t, +v4x(cfg(avx512)), +v4(cfg(tier_v4)))]
#[allow(clippy::too_many_arguments)]
fn conv3x3_lay(
    token: Token,
    inp: &[f32],
    cin: usize,
    packed: &[f32],
    bias: &[f32],
    out: &mut [f32],
    cout: usize,
    h: usize,
    wd: usize,
    cs: usize,
) {
    <Token as sealed::SpanfTier>::conv3x3(token, inp, cin, packed, bias, out, cout, h, wd, cs);
}

#[cfg(feature = "upscale-core")]
#[attune(_*_t, +v4x(cfg(avx512)), +v4(cfg(tier_v4)))]
fn gate_lay(token: Token, a: &[f32], skip: &[f32], out: &mut [f32]) {
    <Token as sealed::SpanfTier>::gate(token, a, skip, out);
}

#[cfg(feature = "upscale-core")]
#[attune(_*_t, +v4x(cfg(avx512)), +v4(cfg(tier_v4)))]
#[allow(clippy::too_many_arguments)]
fn conv1x1_gen_lay(
    token: Token,
    srcs: &[(&[f32], usize)],
    wts: &[f32],
    bias: &[f32],
    out: &mut [f32],
    cout: usize,
    cin_total: usize,
    plane: usize,
    cs: usize,
) {
    <Token as sealed::SpanfTier>::conv1x1_multi(
        token, srcs, wts, bias, out, cout, cin_total, plane, cs,
    );
}

#[attune(_*_t, +v4x(cfg(avx512)), +v4(cfg(tier_v4)))]
#[allow(clippy::too_many_arguments)]
fn conv3x3_scratch_lay(
    token: Token,
    inp: &[f32],
    cin: usize,
    packed: &[f32],
    bias: &[f32],
    out: &mut [f32],
    cout: usize,
    h: usize,
    wd: usize,
    cs: usize,
    pin_buf: &mut Vec<f32>,
) {
    <Token as sealed::SpanfTier>::conv3x3_with_scratch(
        token, inp, cin, packed, bias, out, cout, h, wd, cs, pin_buf,
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn conv3x3_packed_dispatch_with_scratch(
    inp: &[f32],
    cin: usize,
    packed: &[f32],
    bias: &[f32],
    out: &mut [f32],
    cout: usize,
    h: usize,
    wd: usize,
    cs: usize,
    pin_buf: &mut Vec<f32>,
) {
    attuned!(
        conv3x3_scratch_lay(inp, cin, packed, bias, out, cout, h, wd, cs, pin_buf),
        [
            v4x_t(cfg(avx512)),
            v4_t(cfg(tier_v4)),
            v3_t,
            neon_t,
            wasm128_t,
            scalar_t
        ]
    );
}

#[cfg(test)]
#[attune(_*_t, +v4x(cfg(avx512)), +v4(cfg(tier_v4)))]
#[allow(clippy::too_many_arguments)]
fn wino_lay(
    token: Token,
    inp: &[f32],
    cin: usize,
    uq: &[f32],
    raw: &[f32],
    bias: &[f32],
    out: &mut [f32],
    cout: usize,
    h: usize,
    wd: usize,
    cs: usize,
    ox: usize,
    oy: usize,
) {
    <Token as sealed::SpanfTier>::wino_mid(
        token, inp, cin, uq, raw, bias, out, cout, h, wd, cs, ox, oy,
    );
}

#[attune(_*_t, +v4x(cfg(avx512)), +v4(cfg(tier_v4)))]
#[allow(clippy::too_many_arguments)]
fn wino_scratch_lay(
    token: Token,
    inp: &[f32],
    cin: usize,
    uq: &[f32],
    raw: &[f32],
    bias: &[f32],
    out: &mut [f32],
    cout: usize,
    h: usize,
    wd: usize,
    cs: usize,
    ox: usize,
    oy: usize,
    wino_buf: &mut Vec<f32>,
) {
    <Token as sealed::SpanfTier>::wino_mid_with_scratch(
        token, inp, cin, uq, raw, bias, out, cout, h, wd, cs, ox, oy, wino_buf,
    );
}

/// Winograd middle-layer conv through the tier dispatch. `ox`/`oy`: image
/// parity of the buffer's column 0 / row 0 (0 for a whole image); see
/// `wino_mid` for why the tile grid is anchored to the image.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn conv3x3_wino_dispatch(
    inp: &[f32],
    cin: usize,
    uq: &[f32],
    raw: &[f32],
    bias: &[f32],
    out: &mut [f32],
    cout: usize,
    h: usize,
    wd: usize,
    cs: usize,
    ox: usize,
    oy: usize,
) {
    attuned!(
        wino_lay(inp, cin, uq, raw, bias, out, cout, h, wd, cs, ox, oy),
        [
            v4x_t(cfg(avx512)),
            v4_t(cfg(tier_v4)),
            v3_t,
            neon_t,
            wasm128_t,
            scalar_t
        ]
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn conv3x3_wino_dispatch_with_scratch(
    inp: &[f32],
    cin: usize,
    uq: &[f32],
    raw: &[f32],
    bias: &[f32],
    out: &mut [f32],
    cout: usize,
    h: usize,
    wd: usize,
    cs: usize,
    ox: usize,
    oy: usize,
    wino_buf: &mut Vec<f32>,
) {
    attuned!(
        wino_scratch_lay(
            inp, cin, uq, raw, bias, out, cout, h, wd, cs, ox, oy, wino_buf
        ),
        [
            v4x_t(cfg(avx512)),
            v4_t(cfg(tier_v4)),
            v3_t,
            neon_t,
            wasm128_t,
            scalar_t
        ]
    );
}

#[cfg(feature = "upscale-core")]
pub(crate) fn silu_all_dispatch(data: &mut [f32]) {
    attuned!(
        silu_only_impl(data),
        [v4x_t(cfg(avx512)), v3_t, neon_t, wasm128_t, scalar_t]
    );
}

#[cfg(feature = "upscale-core")]
pub(crate) fn gate_all_dispatch(a: &[f32], skip: &[f32], out: &mut [f32]) {
    attuned!(
        gate_lay(a, skip, out),
        [
            v4x_t(cfg(avx512)),
            v4_t(cfg(tier_v4)),
            v3_t,
            neon_t,
            wasm128_t,
            scalar_t
        ]
    );
}

#[cfg(feature = "upscale-core")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn conv1x1_gen_dispatch(
    srcs: &[(&[f32], usize)],
    wts: &[f32],
    bias: &[f32],
    out: &mut [f32],
    cout: usize,
    cin_total: usize,
    plane: usize,
    cs: usize,
) {
    attuned!(
        conv1x1_gen_lay(srcs, wts, bias, out, cout, cin_total, plane, cs),
        [
            v4x_t(cfg(avx512)),
            v4_t(cfg(tier_v4)),
            v3_t,
            neon_t,
            wasm128_t,
            scalar_t
        ]
    );
}

#[attune(_*_t, +v4x(cfg(avx512)))]
#[allow(clippy::too_many_arguments)]
fn conv3x3_only_impl(
    token: Token,
    inp: &[f32],
    cin: usize,
    wts: &[f32],
    bias: &[f32],
    out: &mut [f32],
    cout: usize,
    h: usize,
    wd: usize,
) {
    let packed = super::pack_conv3x3(wts, cin, cout);
    <Token as sealed::SpanfTier>::conv3x3(token, inp, cin, &packed, bias, out, cout, h, wd, h * wd);
}
/// conv3x3 through full dispatch (test/bisect entry; takes RAW layout weights).
#[allow(clippy::too_many_arguments)]
pub fn conv3x3_dispatch(
    inp: &[f32],
    cin: usize,
    wts: &[f32],
    bias: &[f32],
    out: &mut [f32],
    cout: usize,
    h: usize,
    wd: usize,
) {
    attuned!(
        conv3x3_only_impl(inp, cin, wts, bias, out, cout, h, wd),
        [v4x_t(cfg(avx512)), v3_t, neon_t, wasm128_t, scalar_t]
    );
}

// k4 (`f32x4`) on neon/wasm128/scalar; k8 (`f32x8`) on v3; k16 (`f32x16`) on v4/v4x.
#[cfg(feature = "upscale-core")]
#[attune(_*_t, +v4x(cfg(avx512)), +v4(cfg(tier_v4)))]
#[allow(clippy::too_many_arguments)]
fn spanf_forward_impl(
    token: Token,
    input: &[f32],
    h: usize,
    wd: usize,
    w: &SpanfWeights,
    pk: &SpanfModel,
    sc: &mut Scratch,
    out: &mut [f32],
) {
    <Token as sealed::SpanfTier>::forward(token, input, h, wd, w, pk, sc, out);
}

/// Dispatching whole-forward on caller-provided model + scratch (tiling entry).
#[cfg(feature = "upscale-core")]
pub(crate) fn forward_dispatch(
    input: &[f32],
    h: usize,
    wd: usize,
    model: &SpanfModel,
    sc: &mut Scratch,
    out: &mut [f32],
) {
    let w = model.weights();
    attuned!(
        spanf_forward_impl(input, h, wd, &w, model, sc, out),
        [
            v4x_t(cfg(avx512)),
            v4_t(cfg(tier_v4)),
            v3_t,
            neon_t,
            wasm128_t,
            scalar_t
        ]
    );
}

/// SIMD SPANF x4 forward with runtime dispatch. Convenience path: builds a
/// transient model+scratch per call (use `SpanfModel` + `spanf_x4_tiled` or
/// `forward_dispatch` for repeated/tiled inference).
#[cfg(feature = "upscale-core")]
pub fn spanf_x4_simd(input: &[f32], h: usize, wd: usize, w: &SpanfWeights) -> Vec<f32> {
    let plane = h * wd;
    assert_eq!(input.len(), 3 * plane);
    // Rebuild the raw buffer from the borrowed views to construct the model.
    let mut raw = Vec::with_capacity(super::spanf::TOTAL_FLOATS);
    raw.extend_from_slice(w.conv_near);
    for b in &w.blocks {
        for (cw, cb) in b {
            raw.extend_from_slice(cw);
            raw.extend_from_slice(cb);
        }
    }
    raw.extend_from_slice(w.conv_cat_w);
    raw.extend_from_slice(w.conv_cat_b);
    raw.extend_from_slice(w.conv2_w);
    raw.extend_from_slice(w.conv2_b);
    let model = SpanfModel::new(raw).expect("weights validated");
    let mut sc = Scratch::new(h, wd);
    let mut out = vec![0.0f32; 3 * plane * 16];
    forward_dispatch(input, h, wd, &model, &mut sc, &mut out);
    out
}

/// Tier-forced variants for debugging/bench isolation.
#[cfg(all(feature = "upscale-core", target_arch = "x86_64", feature = "avx512"))]
pub fn spanf_x4_simd_force_v4x(
    input: &[f32],
    h: usize,
    wd: usize,
    w: &SpanfWeights,
) -> Option<Vec<f32>> {
    use archmage::prelude::*;
    let token = X64V4xToken::summon()?;
    let (model, mut sc, mut out) = force_setup(w, h, wd);
    let wv = model.weights();
    spanf_forward_impl_v4x_t(token, input, h, wd, &wv, &model, &mut sc, &mut out);
    Some(out)
}

#[cfg(all(feature = "upscale-core", target_arch = "x86_64", feature = "tier_v4"))]
pub fn spanf_x4_simd_force_v4(
    input: &[f32],
    h: usize,
    wd: usize,
    w: &SpanfWeights,
) -> Option<Vec<f32>> {
    use archmage::prelude::*;
    let token = X64V4Token::summon()?;
    let (model, mut sc, mut out) = force_setup(w, h, wd);
    let wv = model.weights();
    spanf_forward_impl_v4_t(token, input, h, wd, &wv, &model, &mut sc, &mut out);
    Some(out)
}

#[cfg(all(feature = "upscale-core", target_arch = "x86_64"))]
pub fn spanf_x4_simd_force_v3(
    input: &[f32],
    h: usize,
    wd: usize,
    w: &SpanfWeights,
) -> Option<Vec<f32>> {
    let (model, mut sc, mut out) = force_setup(w, h, wd);
    let wv = model.weights();
    attuned!(
        spanf_forward_impl(input, h, wd, &wv, &model, &mut sc, &mut out),
        [v3_t, scalar_t]
    );
    Some(out)
}

#[cfg(all(feature = "upscale-core", target_arch = "x86_64"))]
fn force_setup(w: &SpanfWeights, h: usize, wd: usize) -> (SpanfModel, Scratch, Vec<f32>) {
    let mut raw = Vec::with_capacity(super::spanf::TOTAL_FLOATS);
    raw.extend_from_slice(w.conv_near);
    for b in &w.blocks {
        for (cw, cb) in b {
            raw.extend_from_slice(cw);
            raw.extend_from_slice(cb);
        }
    }
    raw.extend_from_slice(w.conv_cat_w);
    raw.extend_from_slice(w.conv_cat_b);
    raw.extend_from_slice(w.conv2_w);
    raw.extend_from_slice(w.conv2_b);
    let model = SpanfModel::new(raw).expect("weights validated");
    let sc = Scratch::new(h, wd);
    let out = vec![0.0f32; 3 * h * wd * 16];
    (model, sc, out)
}

#[cfg(test)]
mod exactness;
