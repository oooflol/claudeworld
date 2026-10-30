//! Claudeworld application entry point: window, main loop and debug overlay.

mod app;
mod stats;

use anyhow::Result;
use tracing_subscriber::EnvFilter;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

// egui_wgpu warns that it prefers a non-sRGB surface format; the spec asks for sRGB.
const DEFAULT_LOG_FILTER: &str = "info,wgpu_core=warn,wgpu_hal=warn,naga=warn,egui_wgpu=error";

fn init_tracing() {
    let filter =
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(DEFAULT_LOG_FILTER));
    let registry = tracing_subscriber::registry()
        .with(filter)
        .with(tracing_subscriber::fmt::layer());
    #[cfg(feature = "tracy")]
    let registry = registry.with(tracing_tracy::TracyLayer::default());
    registry.init();
}

fn main() -> Result<()> {
    init_tracing();
    let smoke_test = std::env::args().skip(1).any(|a| a == "--smoke-test");
    app::run(smoke_test)
}
