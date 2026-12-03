//! Run a test that touches process-wide state in its own libtest invocation.

use std::ffi::OsStr;
use std::process::Command;

const CHILD_TEST: &str = "ZENSR_ISOLATED_TEST";

/// Returns true after the child has run the test successfully. In the child,
/// returns false so the caller runs the original assertions.
pub(super) fn run_in_child(test_name: &str) -> bool {
    if let Some(child_test) = std::env::var_os(CHILD_TEST) {
        assert_eq!(child_test, OsStr::new(test_name));
        return false;
    }

    // With one exact match and one harness thread, other tests cannot observe
    // or interfere with this test's process-wide state.
    let output = Command::new(std::env::current_exe().expect("locate test executable"))
        .args([
            "--exact",
            test_name,
            "--test-threads=1",
            "--format=pretty",
            "--color=never",
        ])
        .env(CHILD_TEST, test_name)
        .output()
        .expect("run isolated test");

    let stdout = String::from_utf8_lossy(&output.stdout);
    let passed = format!("test {test_name} ... ok");
    // An unmatched exact filter can exit successfully with zero tests run.
    assert!(
        output.status.success() && stdout.lines().any(|line| line == passed),
        "isolated test {test_name} failed ({})\n{stdout}\n{}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    true
}
