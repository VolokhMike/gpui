gpui_renderer_wgpu: `App::set_shader_cache_directory` now also works on Linux
with Vulkan. What the driver compiled for a pipeline is kept in the directory
and used at the next start, unless the driver, the GPU or the program changed.
