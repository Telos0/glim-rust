//! The GPU, and one address space for everything that lives there for a while.

use std::ops::Range;
use std::sync::{Arc, Mutex, Weak};

use cubecl::bytes::Bytes;
use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::gaussian::Gaussian;
use crate::vgicp::Job;

/// 16 bytes, the unit in which GPU memory is divided and the most that a GPU loads at once. The
/// type says nothing about the content, which may be integers or floats.
pub(crate) type Cell = Vector<u32, Const<4>>;
pub(crate) const CELL_BYTES: u64 = 16;

/// 64 MiB, about 30 frames of a lidar with their voxelmaps.
const BLOCK_CELLS: u32 = 4 << 20;

/// Work items of a workgroup ("cube") in all kernels.
pub(crate) const UNITS: u32 = 128;

/// A connection to the first NVIDIA GPU. Clones refer to the same connection.
///
/// It can be used by several threads. All work goes through one queue on the GPU, in the order in
/// which it was submitted.
#[derive(Clone)]
pub struct Gpu(Arc<Inner>);

struct Inner {
    client: Client,
    blocks: Mutex<Vec<Weak<Block>>>,
    /// Factors that were started and wait for the rest of their batch.
    pub(crate) queue: Mutex<Vec<Job>>,
}

impl Gpu {
    /// # Panics
    /// If there is no NVIDIA GPU.
    #[expect(clippy::new_without_default, reason = "opens a device")]
    pub fn new() -> Self {
        let mut client = cubecl::Device::cuda(0).expect("an NVIDIA GPU").client();
        // By default every CPU thread has its own CUDA stream, and CubeCL would not notice that one
        // thread reads a part of a block that another thread is still writing.
        let stream = client.empty(CELL_BYTES as usize).stream;
        // SAFETY: a single stream executes everything in the order of submission.
        unsafe { client.set_stream(stream) };
        Self(Arc::new(Inner {
            client,
            blocks: Mutex::default(),
            queue: Mutex::default(),
        }))
    }

    pub(crate) fn client(&self) -> &Client {
        &self.0.client
    }

    pub(crate) fn queue(&self) -> &Mutex<Vec<Job>> {
        &self.0.queue
    }

    pub(crate) fn is_same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    /// Reserves a range of cells, which contain garbage. It is returned when the region is dropped.
    pub(crate) fn allocate(&self, len: u32) -> Region {
        let mut blocks = self.0.blocks.lock().unwrap();
        blocks.retain(|block| block.strong_count() > 0);
        let existing = blocks.iter().filter_map(Weak::upgrade);
        let found = existing.filter_map(|block| block.reserve(len)).next();
        found.unwrap_or_else(|| {
            let block_len = len.max(BLOCK_CELLS);
            let block = Arc::new(Block {
                memory: self.client().empty(block_len as usize * 16),
                len: block_len,
                used: Mutex::default(),
            });
            blocks.push(Arc::downgrade(&block));
            block.reserve(len).expect("the block is empty")
        })
    }
}

/// A large piece of GPU memory that is shared by many point clouds and voxelmaps.
///
/// A kernel can only access the few buffers that are bound to it. With the data of many factors in
/// one buffer, one launch can compute them all. C++ has a buffer for every array and launches a
/// kernel for every factor.
struct Block {
    memory: Handle,
    len: u32,
    /// The occupied ranges in ascending order.
    used: Mutex<Vec<Range<u32>>>,
}

impl Block {
    /// Takes the first gap that is large enough.
    fn reserve(self: Arc<Self>, len: u32) -> Option<Region> {
        let mut used = self.used.lock().unwrap();
        let ends = std::iter::once(0).chain(used.iter().map(|range| range.end));
        let next_starts = used.iter().map(|range| range.start);
        let mut gaps = ends.zip(next_starts.chain([self.len])).enumerate();
        let (i, (start, _)) = gaps.find(|(_, (start, end))| end - start >= len)?;
        let cells = start..start + len;
        used.insert(i, cells.clone());
        drop(used);
        Some(Region { block: self, cells })
    }
}

/// A part of a [`Block`].
pub(crate) struct Region {
    block: Arc<Block>,
    cells: Range<u32>,
}

impl Region {
    /// Index of the first cell inside of [`Self::memory`].
    pub(crate) fn start(&self) -> u32 {
        self.cells.start
    }

    /// The whole block, as a kernel argument.
    pub(crate) fn memory(&self) -> BufferArg {
        buffer(&self.block.memory, self.block.len as usize)
    }

    /// Equal for regions that can be reached through the same [`Self::memory`].
    pub(crate) fn block_id(&self) -> usize {
        Arc::as_ptr(&self.block).addr()
    }

    /// This region as a buffer of its own, to copy it from or to the CPU.
    pub(crate) fn handle(&self) -> Handle {
        let end = self.block.len - self.cells.end;
        let memory = self.block.memory.clone();
        memory
            .offset_start(u64::from(self.cells.start) * CELL_BYTES)
            .offset_end(u64::from(end) * CELL_BYTES)
    }

    pub(crate) fn write(&self, gpu: &Gpu, data: Vec<Gaussian>) {
        gpu.client().write(&self.handle(), Bytes::from_elems(data));
    }
}

impl Drop for Region {
    /// Kernels that still use the region were submitted earlier than anything that will overwrite it.
    fn drop(&mut self) {
        let mut used = self.block.used.lock().unwrap();
        used.retain(|range| range.start != self.cells.start);
    }
}

/// A buffer with `len` elements as a kernel argument.
pub(crate) fn buffer(handle: &Handle, len: usize) -> BufferArg {
    // SAFETY: the length is only information for the kernel. The unchecked kernels of this crate do
    // not use it and stay inside of the buffers on their own.
    unsafe { BufferArg::from_raw_parts(handle.clone(), len) }
}

/// Enough cubes for `n` work items.
pub(crate) fn cubes(n: u32) -> CubeCount {
    CubeCount::Static(n.div_ceil(UNITS), 1, 1)
}
