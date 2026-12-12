//! Live reload of the material table and the voxel shaders (the lab's `Reload` action).

use super::{Renderer, make_compute};
use crate::error::RenderError;
use crate::shader_files::{ShaderFiles, ShaderReloadError};
use cw_data::MaterialRegistry;

impl Renderer {
    /// Re-uploads the material table from `registry` without touching the world or the
    /// pipelines. The materials must keep their ids (the world stores ids); the caller checks that.
    pub fn reload_materials(
        &mut self,
        queue: &wgpu::Queue,
        registry: &MaterialRegistry,
    ) -> Result<(), RenderError> {
        self.uploader.reload_materials(queue, registry)
    }

    /// Rebuilds the primary, far terrain, shadow and lighting pipelines from `files`.
    ///
    /// The sources are validated with naga first and the pipelines are built inside a device
    /// error scope; on any error the running pipelines are kept and the error is returned, so a
    /// bad shader never panics or stops the app. Other passes (water blocks, smoke, taa, boxes)
    /// keep their embedded source.
    pub fn reload_shaders(
        &mut self,
        device: &wgpu::Device,
        files: &ShaderFiles,
    ) -> Result<(), ShaderReloadError> {
        files.validate()?;
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let l = &self.layouts;
        let sources = [
            ("primary rays", files.primary(), &l.primary, None),
            ("far terrain", files.far(), &l.far, None),
            ("sun shadows", files.shadow(), &l.shadow, None),
            (
                "lighting",
                files.lighting(),
                &l.lighting,
                Some(self.water.light_layout()),
            ),
        ];
        let [primary, far, shadow, lighting] = sources.map(|(label, source, g1, g2)| {
            make_compute(device, &self.scene_bgl, label, source, g1, g2)
        });
        if let Some(error) = pollster::block_on(scope.pop()) {
            return Err(ShaderReloadError::Pipeline {
                pass: "voxel",
                message: error.to_string(),
            });
        }
        self.primary_pipeline = primary;
        self.far_pipeline = far;
        self.shadow_pipeline = shadow;
        self.lighting_pipeline = lighting;
        self.reset_history();
        Ok(())
    }
}
