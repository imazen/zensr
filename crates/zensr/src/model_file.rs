//! Versioned, weight-bound runtime model containers (`.zensr` files).
//!
//! Codec-independent loader matching `docs/MODEL_CONTAINER.md` and
//! `tools/model_container.py`. Validates container integrity (SHA-256),
//! weight/metadata binding, parameter bounds, and feature-schema hash before
//! unpacking weights into [`AdoptedModel`].

use crate::api::{Budget, Content, Restorer};
use crate::source::JpegInfo;
use crate::{AdoptedModel, GuardConfig, ModelSpace, ProjectionConfig, RestoreError};
use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::Path;
use std::sync::Arc;
use whereat::{At, at};

const MAGIC: &[u8; 8] = b"ZSRMODEL";
const LIMIT: usize = 64 * 1024 * 1024;
const HEADER: usize = 64;

fn model_err(msg: impl Into<String>) -> At<RestoreError> {
    at!(RestoreError::Model(msg.into()))
}

/// A model, its input colour space, and its weight-bound runtime policy.
///
/// Loading validates the entire file before unpacking weights. The CPU-dispatched
/// model kernels pack weights once; reuse the loaded [`ModelBundle`] or the
/// [`Restorer`] produced by [`ModelBundle::into_restorer`].
pub struct ModelBundle {
    name: String,
    model: AdoptedModel,
    budget: Budget,
    pub(crate) policy: Arc<RuntimePolicy>,
}

impl ModelBundle {
    /// Load an entire `.zensr` container from memory. Unknown versions,
    /// mismatched calibration, malformed or non-finite data, and unsupported
    /// feature identities return a traced [`RestoreError::Model`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, At<RestoreError>> {
        if bytes.len() < HEADER || bytes.len() > LIMIT || &bytes[..8] != MAGIC {
            return Err(model_err("invalid model container header or size"));
        }
        let mut header = Reader(&bytes[8..32]);
        if header.u32()? != 1 {
            return Err(model_err("unsupported model container version"));
        }
        let meta_len = header.u32()? as usize;
        let policy_len =
            usize::try_from(header.u64()?).map_err(|_| model_err("policy size overflow"))?;
        let weights_len =
            usize::try_from(header.u64()?).map_err(|_| model_err("weights size overflow"))?;
        let total = HEADER
            .checked_add(meta_len)
            .and_then(|n| n.checked_add(policy_len))
            .and_then(|n| n.checked_add(weights_len));
        if total != Some(bytes.len()) || meta_len > 4096 || policy_len > 64 * 1024 {
            return Err(model_err("invalid model container section lengths"));
        }
        let mut digest = Sha256::new();
        digest.update(&bytes[..32]);
        digest.update(&bytes[HEADER..]);
        if digest.finalize().as_slice() != &bytes[32..HEADER] {
            return Err(model_err("model container checksum mismatch"));
        }
        let (meta_bytes, rest) = bytes[HEADER..].split_at(meta_len);
        let (policy_bytes, weights) = rest.split_at(policy_len);
        let mut meta = Reader(meta_bytes);
        let name = meta.string(256)?;
        let arch = meta.u8()?;
        let space = meta.u8()?;
        let scale = meta.u8()? as usize;
        let nf = meta.u16()? as usize;
        let nc = meta.u16()? as usize;
        let budget = match meta.u8()? {
            0 => Budget::Realtime,
            1 => Budget::Quality,
            _ => return Err(model_err("invalid model budget")),
        };
        let encoding = meta.u8()?;
        meta.end()?;
        if !matches!(scale, 1 | 2 | 4) || nf == 0 || nf > 256 || nc > 128 || space > 1 {
            return Err(model_err("unsupported model geometry or colour space"));
        }
        let word = match encoding {
            1 => 2,
            2 => 4,
            _ => return Err(model_err("unknown weight encoding")),
        };
        if !weights_len.is_multiple_of(word) {
            return Err(model_err("partial weight value"));
        }
        let count = match arch {
            1 if (4..=64).contains(&nf) && nf.is_multiple_of(4) => {
                29 * nf + nc * (9 * nf * nf + 2 * nf) + 27 * nf * scale * scale + 3 * scale * scale
            }
            1 => return Err(model_err("unsupported Compact channel geometry")),
            2 if nf == 48 && nc == 6 && scale != 1 => {
                28 * nf
                    + 19 * (9 * nf * nf + nf)
                    + 4 * nf * nf
                    + nf
                    + 27 * nf * scale * scale
                    + 3 * scale * scale
            }
            2 => return Err(model_err("Span48 requires nf=48, nc=6 and scale=2 or 4")),
            _ => return Err(model_err("unknown model architecture")),
        };
        if count.checked_mul(word) != Some(weights_len) {
            return Err(model_err("weights do not match model geometry"));
        }
        let policy = RuntimePolicy::read(policy_bytes, meta_bytes, weights)?;
        let raw = if encoding == 1 {
            zensr_micro::decode_all_f16(weights)
        } else {
            weights
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect()
        };
        if !raw.iter().all(|v| v.is_finite()) {
            return Err(model_err("non-finite model weights"));
        }
        let mut model = if arch == 1 {
            AdoptedModel::load_compact(&raw, nf, nc, scale).map_err(model_err)?
        } else {
            AdoptedModel::load_span48(&raw, scale).map_err(model_err)?
        };
        if space == 1 {
            model.set_space(ModelSpace::Ycbcr);
        }
        Ok(Self {
            name,
            model,
            budget,
            policy: Arc::new(policy),
        })
    }

    /// Read a bounded `.zensr` file from disk; applies the same validation as
    /// [`ModelBundle::from_bytes`].
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, At<RestoreError>> {
        let file = std::fs::File::open(path).map_err(|e| model_err(format!("open model: {e}")))?;
        let size = file
            .metadata()
            .map_err(|e| model_err(format!("model metadata: {e}")))?
            .len();
        if size > LIMIT as u64 {
            return Err(model_err("model file exceeds size limit"));
        }
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(size as usize)
            .map_err(|_| model_err("model allocation failed"))?;
        file.take(LIMIT as u64 + 1)
            .read_to_end(&mut bytes)
            .map_err(|e| model_err(format!("read model: {e}")))?;
        Self::from_bytes(&bytes)
    }

    /// The artifact's human-readable model name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The compute tier declared in the container metadata.
    #[must_use]
    pub fn budget(&self) -> Budget {
        self.budget
    }

    /// The loaded CPU-dispatched model, also usable for separate ×2/×4 SR.
    #[must_use]
    pub fn model(&self) -> &AdoptedModel {
        &self.model
    }

    /// Construct a reusable JPEG [`Restorer`] carrying this file's model and
    /// weight-bound policy. JPEG restoration requires a ×1 model. Manual
    /// (uncalibrated, mode 0) containers require an explicit `Routing::Always`
    /// or `Routing::Never` request.
    pub fn into_restorer(self) -> Result<Restorer, At<RestoreError>> {
        if self.model.scale != 1 {
            return Err(model_err("JPEG restoration requires a x1 model"));
        }
        Ok(Restorer::from_bundle(self.model, self.budget, self.policy))
    }
}

pub(crate) struct RuntimePolicy {
    pub mode: u8,
    pub tile: usize,
    pub deblock_max_quality: f32,
    pub guard: GuardConfig,
    slack: [f32; 6],
    pub min_gain: f32,
    pub conservative_margin: f32,
    pub graphic_threshold: f32,
    pub gates: [f32; 6],
    pub curves: [Vec<(f32, f32)>; 14],
    #[cfg_attr(not(feature = "chooser"), allow(dead_code))]
    pub router: Option<Router>,
}

#[cfg_attr(not(feature = "chooser"), allow(dead_code))]
pub(crate) struct Router {
    pub mean: [f64; 37],
    pub scale: [f64; 37],
    pub gain: [f64; 47],
    pub risk: [f64; 47],
    pub gain_bias: f64,
    pub risk_bias: f64,
    pub penalty: f64,
    pub threshold: f64,
    pub categories: [Vec<String>; 3],
}

impl RuntimePolicy {
    fn read(bytes: &[u8], metadata: &[u8], weights: &[u8]) -> Result<Self, At<RestoreError>> {
        let mut r = Reader(bytes);
        let mode = r.u8()?;
        if mode > 2 || r.u32()? != 1 {
            return Err(model_err("unsupported runtime pipeline"));
        }
        let tile = r.u32()? as usize;
        let deblock_max_quality = r.f32()?;
        let mut guard = GuardConfig::default();
        guard.residual_clamp = r.f32()?;
        guard.texture_gate = match r.u8()? {
            0 => false,
            1 => true,
            _ => return Err(model_err("invalid guard flag")),
        };
        guard.texture_alpha_min = r.f32()?;
        guard.texture_k = r.f32()?;
        guard.roundtrip_mae_max = r.f32()?;
        let slack = r.f32s::<6>()?;
        let min_gain = r.f32()?;
        let conservative_margin = r.f32()?;
        if tile > 4096
            || !(0.0..=100.0).contains(&deblock_max_quality)
            || guard.residual_clamp < 0.0
            || !(0.0..=1.0).contains(&guard.texture_alpha_min)
            || guard.texture_k <= 0.0
            || guard.roundtrip_mae_max <= 0.0
            || slack.iter().any(|v| *v < 0.0)
            || conservative_margin < 0.0
        {
            return Err(model_err("invalid runtime policy bounds"));
        }
        let bound: [u8; 32] = r.take(32)?.try_into().unwrap();
        let mut model_identity = Sha256::new();
        model_identity.update(metadata);
        model_identity.update(weights);
        if mode != 0 && bound.as_slice() != model_identity.finalize().as_slice() {
            return Err(model_err(
                "routing calibration belongs to different model metadata or weights",
            ));
        }
        let mut graphic_threshold = 0.0;
        let mut gates = [0.; 6];
        let mut curves: [Vec<(f32, f32)>; 14] = std::array::from_fn(|_| Vec::new());
        if mode != 0 {
            graphic_threshold = r.f32()?;
            gates = r.f32s()?;
            if !(0.0..=1.0).contains(&graphic_threshold) || gates.iter().any(|v| *v < 0.0) {
                return Err(model_err("invalid calibrated gate"));
            }
            for curve in &mut curves {
                let count = r.u16()? as usize;
                if !(2..=256).contains(&count) {
                    return Err(model_err("invalid gain curve size"));
                }
                for _ in 0..count {
                    curve.push((r.f32()?, r.f32()?));
                }
                if curve.windows(2).any(|w| w[0].0 >= w[1].0) {
                    return Err(model_err("unsorted gain curve"));
                }
            }
        }
        let router = if mode == 1 {
            if !cfg!(feature = "chooser") {
                return Err(model_err("model router requires chooser support"));
            }
            let schema = r.take(32)?;
            #[cfg(feature = "chooser")]
            if schema != Sha256::digest(include_bytes!("decoded_router_features.rs")).as_slice() {
                return Err(model_err("unsupported decoded feature schema"));
            }
            #[cfg(not(feature = "chooser"))]
            let _ = schema;
            let mean = r.f64s()?;
            let scale = r.f64s::<37>()?;
            let gain = r.f64s()?;
            let risk = r.f64s()?;
            let gain_bias = r.f64()?;
            let risk_bias = r.f64()?;
            let penalty = r.f64()?;
            let threshold = r.f64()?;
            let mut categories: [Vec<String>; 3] = std::array::from_fn(|_| Vec::new());
            for group in &mut categories {
                let count = r.u8()?;
                if count == 0 || count > 32 {
                    return Err(model_err("invalid router category count"));
                }
                for _ in 0..count {
                    group.push(r.string(128)?);
                }
                for (i, value) in group.iter().enumerate() {
                    if group[..i].contains(value) {
                        return Err(model_err("duplicate router category"));
                    }
                }
            }
            if categories.iter().map(Vec::len).sum::<usize>() != 10
                || scale.iter().any(|v| *v <= 0.0)
                || penalty < 0.0
            {
                return Err(model_err("invalid router dimensions or scale"));
            }
            Some(Router {
                mean,
                scale,
                gain,
                risk,
                gain_bias,
                risk_bias,
                penalty,
                threshold,
                categories,
            })
        } else {
            None
        };
        r.end()?;
        Ok(Self {
            mode,
            tile,
            deblock_max_quality,
            guard,
            slack,
            min_gain,
            conservative_margin,
            graphic_threshold,
            gates,
            curves,
            router,
        })
    }

    pub fn projection(&self, probe: &JpegInfo) -> ProjectionConfig {
        let family = probe.encoder.as_str();
        let relative = if family.starts_with("Cjpegli") {
            self.slack[2]
        } else if family == "Mozjpeg" {
            self.slack[1]
        } else if crate::is_round_to_nearest_family(family) {
            self.slack[0]
        } else {
            self.slack[3]
        };
        let absolute = if family.starts_with("Cjpegli") {
            self.slack[4]
        } else {
            self.slack[5]
        };
        ProjectionConfig::with_slack_q(relative).with_slack_abs(absolute)
    }

    pub fn gain(&self, probe: &JpegInfo, content: Option<Content>) -> f32 {
        crate::api::estimate_gain_with_curves(
            probe,
            content,
            std::array::from_fn(|i| self.curves[i].as_slice()),
        )
    }
}

struct Reader<'a>(&'a [u8]);
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], At<RestoreError>> {
        let (value, rest) = self
            .0
            .split_at_checked(n)
            .ok_or_else(|| model_err("truncated model container"))?;
        self.0 = rest;
        Ok(value)
    }
    fn u8(&mut self) -> Result<u8, At<RestoreError>> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16, At<RestoreError>> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32, At<RestoreError>> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, At<RestoreError>> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32, At<RestoreError>> {
        let value = f32::from_bits(self.u32()?);
        value
            .is_finite()
            .then_some(value)
            .ok_or_else(|| model_err("non-finite policy value"))
    }
    fn f64(&mut self) -> Result<f64, At<RestoreError>> {
        let value = f64::from_bits(self.u64()?);
        value
            .is_finite()
            .then_some(value)
            .ok_or_else(|| model_err("non-finite router value"))
    }
    fn f32s<const N: usize>(&mut self) -> Result<[f32; N], At<RestoreError>> {
        let mut a = [0.; N];
        for v in &mut a {
            *v = self.f32()?;
        }
        Ok(a)
    }
    fn f64s<const N: usize>(&mut self) -> Result<[f64; N], At<RestoreError>> {
        let mut a = [0.; N];
        for v in &mut a {
            *v = self.f64()?;
        }
        Ok(a)
    }
    fn string(&mut self, limit: usize) -> Result<String, At<RestoreError>> {
        let n = self.u16()? as usize;
        if n == 0 || n > limit {
            return Err(model_err("invalid model string length"));
        }
        let s = std::str::from_utf8(self.take(n)?).map_err(|_| model_err("invalid model UTF-8"))?;
        if s.contains('\0') {
            return Err(model_err("model strings cannot contain NUL"));
        }
        Ok(s.to_owned())
    }
    fn end(self) -> Result<(), At<RestoreError>> {
        if self.0.is_empty() {
            Ok(())
        } else {
            Err(model_err("unexpected model section bytes"))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calibration as c;

    #[cfg(feature = "chooser")]
    mod candidate {
        include!("decoded_router_candidate.rs");
    }

    fn string(out: &mut Vec<u8>, value: &str) {
        out.extend((value.len() as u16).to_le_bytes());
        out.extend(value.as_bytes());
    }
    fn f32s(out: &mut Vec<u8>, values: &[f32]) {
        for v in values {
            out.extend(v.to_le_bytes());
        }
    }
    #[cfg(feature = "chooser")]
    fn f64s(out: &mut Vec<u8>, values: &[f64]) {
        for v in values {
            out.extend(v.to_le_bytes());
        }
    }
    fn checksum(bytes: &mut [u8]) {
        let mut hash = Sha256::new();
        hash.update(&bytes[..32]);
        hash.update(&bytes[64..]);
        bytes[32..64].copy_from_slice(&hash.finalize());
    }
    fn seal(metadata: &[u8], policy: &[u8], weights: &[u8]) -> Vec<u8> {
        let mut bytes = Vec::from(*MAGIC);
        bytes.extend(1u32.to_le_bytes());
        bytes.extend((metadata.len() as u32).to_le_bytes());
        bytes.extend((policy.len() as u64).to_le_bytes());
        bytes.extend((weights.len() as u64).to_le_bytes());
        bytes.extend([0; 32]);
        bytes.extend(metadata);
        bytes.extend(policy);
        bytes.extend(weights);
        checksum(&mut bytes);
        bytes
    }

    fn canon4_bytes(mode: u8) -> Vec<u8> {
        let weights = include_bytes!("../../../models/adopted/dejpeg_rt24i_canon4/weights_f16.raw");
        let mut meta = Vec::new();
        string(&mut meta, "dejpeg_rt24i_canon4");
        meta.extend([1, 0, 1]);
        meta.extend(24u16.to_le_bytes());
        meta.extend(8u16.to_le_bytes());
        meta.extend([0, 1]);
        let mut policy = vec![mode];
        policy.extend(1u32.to_le_bytes());
        policy.extend(0u32.to_le_bytes());
        f32s(&mut policy, &[9.5, 0.25]);
        policy.push(1);
        f32s(
            &mut policy,
            &[
                0.35, 0.10, 0.06, 0.15, 0.35, 0.45, 0.45, 0.5, 1.5, 0.25, 6.0,
            ],
        );
        let mut identity = Sha256::new();
        identity.update(&meta);
        identity.update(weights);
        policy.extend_from_slice(&identity.finalize());
        if mode != 0 {
            f32s(
                &mut policy,
                &[
                    c::GRAPHIC_ZERO_AC_THRESHOLD,
                    c::GATE_IJG_420,
                    c::GATE_IJG_444,
                    c::GATE_MOZJPEG_420,
                    c::GATE_MOZJPEG_444,
                    c::GATE_DISTANCE_420,
                    c::GATE_DISTANCE_444,
                ],
            );
            for curve in [
                c::G420,
                c::GRAPHIC420,
                c::PHOTO420,
                c::G444,
                c::GRAPHIC444,
                c::PHOTO444,
                c::DIST420,
                c::GRAPHIC_DIST420,
                c::PHOTO_DIST420,
                c::DIST444,
                c::GRAPHIC_DIST444,
                c::PHOTO_DIST444,
                c::AQ_OFF_DELTA_420,
                c::AQ_OFF_DELTA_444,
            ] {
                policy.extend((curve.len() as u16).to_le_bytes());
                for &(x, y) in curve {
                    f32s(&mut policy, &[x, y]);
                }
            }
        }
        #[cfg(feature = "chooser")]
        if mode == 1 {
            policy.extend_from_slice(&Sha256::digest(include_bytes!(
                "decoded_router_features.rs"
            )));
            f64s(&mut policy, &candidate::MEAN);
            f64s(&mut policy, &candidate::SCALE);
            f64s(&mut policy, &candidate::GAIN);
            f64s(&mut policy, &candidate::RISK);
            f64s(
                &mut policy,
                &[
                    candidate::GAIN_BIAS,
                    candidate::RISK_BIAS,
                    candidate::PENALTY,
                    candidate::THRESHOLD,
                ],
            );
            for group in candidate::CATEGORIES {
                policy.push(group.len() as u8);
                for value in group {
                    string(&mut policy, value);
                }
            }
        }
        seal(&meta, &policy, weights)
    }

    #[test]
    fn loads_valid_containers_and_rejects_corruption() {
        for mode in [0u8, 2u8] {
            let bytes = canon4_bytes(mode);
            let bundle = ModelBundle::from_bytes(&bytes).expect("valid container");
            assert_eq!(bundle.name(), "dejpeg_rt24i_canon4");
            assert_eq!(bundle.budget(), Budget::Realtime);
            assert_eq!(bundle.model().scale, 1);
            let _restorer = bundle.into_restorer().expect("x1 restorer");
        }
        #[cfg(feature = "chooser")]
        {
            let bytes = canon4_bytes(1);
            let bundle = ModelBundle::from_bytes(&bytes).expect("mode-1 decoded router container");
            let _restorer = bundle.into_restorer().expect("x1 restorer");
        }

        let original = canon4_bytes(2);
        assert!(ModelBundle::from_bytes(&original[..32]).is_err());

        let mut bad_crc = original.clone();
        *bad_crc.last_mut().unwrap() ^= 1;
        let err = ModelBundle::from_bytes(&bad_crc).err().unwrap();
        assert!(err.error().to_string().contains("checksum"));

        checksum(&mut bad_crc);
        let err = ModelBundle::from_bytes(&bad_crc).err().unwrap();
        assert!(err.error().to_string().contains("calibration belongs"));
    }
}
