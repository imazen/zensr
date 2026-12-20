// Frozen pixel-definition identities shared by both routing models.
pub(super) const PIXELS: [(&str, &str); 24] = [
    ("edge_slope_stdev", "edge_slope_stdev@26b91590"),
    ("patch_fraction_fast", "patch_fraction_fast@526fdb8d"),
    ("aq_map_std", "aq_map_std@402c39e6"),
    ("variance", "variance@80ff5f88"),
    ("colourfulness", "colourfulness@496a317d"),
    ("laplacian_variance", "laplacian_variance@fe10b2cb"),
    ("variance_spread", "variance_spread@335e4624"),
    ("distinct_color_bins", "distinct_color_bins@e7ee9971"),
    ("palette_density", "palette_density@a14af0e6"),
    ("luma_histogram_entropy", "luma_histogram_entropy@aca3ee10"),
    ("luma_kurtosis", "luma_kurtosis@9d7690e4"),
    ("skin_tone_fraction", "skin_tone_fraction@6b3d9c3c"),
    (
        "chroma_luma_covariance_cb",
        "chroma_luma_covariance_cb@2402fd58",
    ),
    (
        "chroma_luma_covariance_cr",
        "chroma_luma_covariance_cr@40dd28ba",
    ),
    ("cr_peak_sharpness", "cr_peak_sharpness@bd31738c"),
    (
        "orientation_energy_ratio",
        "orientation_energy_ratio@89977571",
    ),
    ("aq_map_p90", "aq_map_p90@52e25d0f"),
    ("noise_floor_y_p25", "noise_floor_y_p25@7b28efc3"),
    ("noise_floor_y_p90", "noise_floor_y_p90@3db1cf5d"),
    ("noise_floor_uv_p50", "noise_floor_uv_p50@a2de52ef"),
    ("noise_floor_uv_p75", "noise_floor_uv_p75@4bb92b00"),
    ("noise_floor_uv_p90", "noise_floor_uv_p90@ff61a813"),
    ("quant_survival_y", "quant_survival_y@ec0af9b0"),
    ("xyb444_color_loss", "xyb444_color_loss@83cf01b0"),
];

/// Canonical XXH3-128 digest of the ordered qualified pixel feature names
/// (`"<name>@<hex8>\n"` per entry). Independent of Rust source formatting or
/// comments so `.zensr` v2 containers stay valid across reformats.
#[cfg(feature = "model-loader")]
pub(crate) fn canonical_schema_digest() -> [u8; 16] {
    let mut h = zenhash::Xxh3::new();
    for &(_, qualified) in &PIXELS {
        h.update(qualified.as_bytes());
        h.update(b"\n");
    }
    h.digest128().to_le_bytes()
}
