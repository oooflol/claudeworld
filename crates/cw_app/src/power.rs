//! Keeps the simulation at full speed when the window is not in front.

/// Tells macOS that this process is doing user-requested work, for as long as the returned value
/// is alive.
///
/// Without this, App Nap demotes the whole process to the efficiency cores shortly after the
/// window leaves the front, and a simulation tick takes more than 10× longer. Idle system sleep
/// stays allowed.
#[cfg(target_os = "macos")]
pub fn keep_full_speed() -> impl Sized {
    use objc2_foundation::{NSActivityOptions, NSProcessInfo, NSString};

    NSProcessInfo::processInfo().beginActivityWithOptions_reason(
        NSActivityOptions::UserInitiatedAllowingIdleSystemSleep,
        &NSString::from_str("Running the world simulation"),
    )
}

/// Does nothing on platforms without App Nap.
#[cfg(not(target_os = "macos"))]
pub fn keep_full_speed() -> impl Sized {}
