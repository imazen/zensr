//! The codec authenticates metadata; zensr retains the calibrated policy.
use crate::source::JpegInfo;
pub(crate) fn is_recorded(probe: &JpegInfo) -> bool {
    probe.is_recorded()
}
