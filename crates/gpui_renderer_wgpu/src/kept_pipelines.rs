//! Keeps what the driver compiled for the pipelines of a device between runs. On phones, drivers leave this to the app.
//!
//! The file can only save time: whatever is wrong with it or with the directory, the pipelines are compiled again.

use std::{
    fs::File,
    hash::{DefaultHasher, Hash, Hasher},
    io::Read,
    path::{Path, PathBuf},
    sync::mpsc,
    thread::JoinHandle,
    time::Duration,
};

use anyhow::{Context, Result};
use parking_lot::Mutex;

/// Has to change with the content of the file.
const FORMAT: u32 = 1;
const FILE: &str = "pipelines";
/// The driver only ever adds to its data, so above this it starts again from nothing.
const MAX_BYTES: u64 = 16 << 20;
/// The file is written when no pipeline was compiled for this long.
const QUIET: Duration = Duration::from_secs(if cfg!(test) { 0 } else { 3 });

static LOCATION: Mutex<Option<Location>> = Mutex::new(None);

/// Keeps compiled pipelines in `directory` between runs, for all devices that are opened after this call. What another
/// `version` of the app left there isn't used. The directory is created if it is missing. It has to belong to the user
/// alone and be used for nothing else.
pub fn set_shader_cache_directory(directory: PathBuf, version: String) {
    *LOCATION.lock() = Some(Location { directory, version });
}

#[derive(Clone)]
struct Location {
    directory: PathBuf,
    version: String,
}

/// The pipelines of one device. Dropping this ends the thread that writes them, so that it can't release the GPU after
/// the connection to the display is closed.
pub(crate) struct KeptPipelines {
    cache: wgpu::PipelineCache,
    compiled: Option<mpsc::Sender<()>>,
    writer: Option<JoinHandle<()>>,
}

impl KeptPipelines {
    /// Returns `None` if the app gave no directory for them or the driver can't hand them out.
    pub(crate) fn open(device: &wgpu::Device, adapter: &wgpu::AdapterInfo) -> Option<Self> {
        let location = LOCATION.lock().clone()?;
        if !device.features().contains(wgpu::Features::PIPELINE_CACHE) {
            return None;
        }
        Self::open_in(location, device, adapter)
            .inspect_err(|error| log::warn!("compiled pipelines aren't kept: {error:#}"))
            .ok()
    }

    fn open_in(
        location: Location,
        device: &wgpu::Device,
        adapter: &wgpu::AdapterInfo,
    ) -> Result<Self> {
        let file = PipelineFile::new(location, adapter)?;
        let data = file.read();
        // SAFETY: the data comes from `get_data`: the checksum of the file fits, and only the user can write there.
        // wgpu and the driver check on their own that it was made for this device and driver.
        let cache = unsafe {
            device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
                label: Some("kept_pipelines"),
                data: data.as_deref(),
                fallback: true,
            })
        };
        let (compiled, news) = mpsc::channel();
        let writer = std::thread::Builder::new()
            .name("gpui pipeline file".to_owned())
            .spawn({
                let cache = cache.clone();
                move || file.follow(&cache, data, &news)
            })
            .context("starting the thread that writes them")?;
        Ok(Self {
            cache,
            compiled: Some(compiled),
            writer: Some(writer),
        })
    }

    /// Returns what a new pipeline is looked up in and added to. The file is written some time after the last call.
    pub(crate) fn for_new_pipeline(&self) -> &wgpu::PipelineCache {
        if let Some(compiled) = &self.compiled {
            _ = compiled.send(());
        }
        &self.cache
    }
}

impl Drop for KeptPipelines {
    fn drop(&mut self) {
        self.compiled = None;
        if let Some(writer) = self.writer.take()
            && writer.join().is_err()
        {
            log::warn!("writing compiled pipelines panicked");
        }
    }
}

struct PipelineFile {
    path: PathBuf,
    /// Stands for the driver, the GPU and the version of the app.
    origin: u64,
}

impl PipelineFile {
    fn new(location: Location, adapter: &wgpu::AdapterInfo) -> Result<Self> {
        let Location { directory, version } = location;
        create_private(&directory)?;
        // A hasher from another version of Rust may give another number, and then the pipelines are compiled once more.
        let mut hasher = DefaultHasher::new();
        (FORMAT, version, adapter.vendor, adapter.device).hash(&mut hasher);
        (&adapter.name, &adapter.driver, &adapter.driver_info).hash(&mut hasher);
        Ok(Self {
            path: directory.join(FILE),
            origin: hasher.finish(),
        })
    }

    fn read(&self) -> Option<Vec<u8>> {
        let mut content = Vec::new();
        File::open(&self.path)
            .ok()?
            .take(MAX_BYTES + 1)
            .read_to_end(&mut content)
            .ok()?;
        if content.len() as u64 > MAX_BYTES {
            return None;
        }
        let (expected, data) = content.split_first_chunk()?;
        (self.checksum(data) == *expected).then(|| data.to_vec())
    }

    fn write(&self, data: &[u8]) -> std::io::Result<()> {
        let content = [&self.checksum(data), data].concat();
        if content.len() as u64 > MAX_BYTES {
            return std::fs::remove_file(&self.path);
        }
        // The app can be ended at any time, so the file appears under its name all at once.
        let unfinished = self.path.with_extension("new");
        std::fs::write(&unfinished, content)?;
        std::fs::rename(unfinished, &self.path)
    }

    /// Writes the file whenever new pipelines were compiled, until the sender is dropped.
    fn follow(
        &self,
        cache: &wgpu::PipelineCache,
        mut written: Option<Vec<u8>>,
        news: &mpsc::Receiver<()>,
    ) {
        while news.recv().is_ok() {
            loop {
                match news.recv_timeout(QUIET) {
                    Ok(()) => {}
                    Err(mpsc::RecvTimeoutError::Timeout) => break,
                    Err(mpsc::RecvTimeoutError::Disconnected) => return,
                }
            }
            let data = cache.get_data();
            if data == written {
                continue;
            }
            if let Some(data) = &data
                && let Err(error) = self.write(data)
            {
                log::warn!("compiled pipelines aren't kept: {error}");
            }
            written = data;
        }
    }

    fn checksum(&self, data: &[u8]) -> [u8; 8] {
        let mut hasher = DefaultHasher::new();
        (self.origin, data).hash(&mut hasher);
        hasher.finish().to_le_bytes()
    }
}

/// Where others can write, they could have the graphics driver run their code in this process.
fn create_private(directory: &Path) -> Result<()> {
    let mut builder = std::fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::{DirBuilderExt, MetadataExt};

        builder
            .mode(0o700)
            .create(directory)
            .context("creating the directory")?;
        let found = std::fs::symlink_metadata(directory)?;
        anyhow::ensure!(
            found.is_dir()
                && found.mode() & 0o022 == 0
                && found.uid() == std::fs::metadata("/proc/self")?.uid(),
            "the directory isn't the user's own"
        );
        Ok(())
    }
    #[cfg(not(unix))]
    builder.create(directory).context("creating the directory")
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use crate::WgpuContext;

    struct TestDirectory(PathBuf);

    impl TestDirectory {
        fn new(test: &str) -> Self {
            Self(std::env::temp_dir().join(format!("gpui-{test}-{}", std::process::id())))
        }

        fn location(&self, version: &str) -> Location {
            Location {
                directory: self.0.clone(),
                version: version.to_owned(),
            }
        }
    }

    impl Drop for TestDirectory {
        fn drop(&mut self) {
            _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn compile(device: &wgpu::Device, kept: &KeptPipelines) {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl("@compute @workgroup_size(1) fn main() {}".into()),
        });
        _ = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: Some(kept.for_new_pipeline()),
        });
    }

    fn wait_for(mut done: impl FnMut() -> bool) {
        for _ in 0..500 {
            if done() {
                return;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        panic!("the file wasn't written");
    }

    #[test]
    fn compiled_pipelines_are_there_in_the_next_run() -> Result<()> {
        let (context, _) = WgpuContext::new_headless()?;
        let adapter = context.adapter.get_info();
        if !context
            .device
            .features()
            .contains(wgpu::Features::PIPELINE_CACHE)
        {
            return Ok(());
        }
        let directory = TestDirectory::new("kept-pipelines");
        let open = || KeptPipelines::open_in(directory.location("1"), &context.device, &adapter);
        let file = PipelineFile::new(directory.location("1"), &adapter)?;

        let first = open()?;
        assert!(file.read().is_none());
        compile(&context.device, &first);
        let compiled = first.cache.get_data();
        assert!(compiled.is_some());
        wait_for(|| file.read() == compiled);
        drop(first);

        let second = open()?;
        assert_eq!(second.cache.get_data(), compiled);
        Ok(())
    }

    #[test]
    fn only_an_intact_file_of_the_same_origin_is_used() -> Result<()> {
        let directory = TestDirectory::new("pipeline-file");
        let (context, _) = WgpuContext::new_headless()?;
        let adapter = context.adapter.get_info();
        let file = PipelineFile::new(directory.location("1"), &adapter)?;
        file.write(b"compiled")?;
        assert_eq!(file.read().as_deref(), Some(b"compiled".as_slice()));

        let other_driver = wgpu::AdapterInfo {
            driver_info: "another".to_owned(),
            ..adapter.clone()
        };
        let other_gpu = wgpu::AdapterInfo {
            device: adapter.device + 1,
            ..adapter.clone()
        };
        for (version, adapter) in [("2", &adapter), ("1", &other_driver), ("1", &other_gpu)] {
            let other = PipelineFile::new(directory.location(version), adapter)?;
            assert!(other.read().is_none());
        }

        let intact = std::fs::read(&file.path)?;
        let mut flipped = intact.clone();
        flipped[12] ^= 1;
        for damaged in [&flipped[..], &intact[..intact.len() - 1], &intact[..3], &[]] {
            std::fs::write(&file.path, damaged)?;
            assert!(file.read().is_none());
        }
        Ok(())
    }

    #[test]
    fn the_file_starts_again_when_it_gets_too_large() -> Result<()> {
        let directory = TestDirectory::new("large-pipeline-file");
        let (context, _) = WgpuContext::new_headless()?;
        let file = PipelineFile::new(directory.location("1"), &context.adapter.get_info())?;
        file.write(b"compiled")?;
        file.write(&vec![0; MAX_BYTES as usize])?;
        assert!(!file.path.exists());
        std::fs::write(&file.path, vec![0; MAX_BYTES as usize + 1])?;
        assert!(file.read().is_none());
        Ok(())
    }

    #[test]
    fn a_directory_that_others_can_write_to_is_refused() -> Result<()> {
        use std::os::unix::fs::PermissionsExt;

        let directory = TestDirectory::new("shared-directory");
        create_private(&directory.0)?;
        std::fs::set_permissions(&directory.0, std::fs::Permissions::from_mode(0o770))?;
        assert!(create_private(&directory.0).is_err());
        Ok(())
    }
}
