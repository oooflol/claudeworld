//! GPU ray-marched rendering of a [`cw_voxel::VoxelWorld`]: brick-pool upload, hierarchical DDA
//! primary rays, sun shadows, smooth per-face ambient occlusion, debug views and GPU timing.

pub mod dynamic;
pub mod error;
pub mod far;
pub mod layout;
pub mod micro;
pub mod renderer;
pub mod shader_files;
pub mod shaders;
pub mod smoke;
pub mod timing;
pub mod uniforms;
pub mod uploader;
pub mod water;

pub use dynamic::{DynamicBox, MAX_DYNAMIC_BOXES};
pub use error::RenderError;
pub use far::FarTerrainData;
pub use renderer::{CameraView, GBufferReadback, RenderSettings, Renderer, ViewMode, taa_jitter};
pub use shader_files::{ShaderFiles, ShaderReloadError};
pub use smoke::{OverlayKind, SMOKE_SLOTS, SmokeGrid, SmokeOverlay, SmokeSpecies};
pub use timing::GpuTimings;
pub use uniforms::{MAX_POINT_LIGHTS, PointLight};
pub use uploader::{SyncStats, UploadReport, WindowConfig, WorldUploader};
pub use water::{SedimentBuffers, SoilBuffers, WaterGrid, WaterState, sediment_scatter_m_per_bu};
