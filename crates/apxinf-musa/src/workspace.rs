//! Persistent device arena and the prepare/run session a captured graph is
//! recorded against.
//!
//! The arena is a port of `apxinf-cuda/src/workspace.rs`: 256-byte alignment
//! and reused views that are **never cleared**.
//!
//! The session is the contract `apxinf-cuda-new/src/workspace.rs` defines,
//! because PI0.5's `model_runner` is written against it. `prepare` traverses
//! the model once outside capture, allocating arena slices and recording every
//! GEMM and attention shape whose first use binds vendor state; `run` replays
//! that traversal and refuses a shape the prepare pass never reached. That is
//! what makes a captured graph a record of a known traversal rather than of
//! whatever the second pass happened to do.

use std::any::Any;
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::{Arc, Mutex};

use apxinf_core::{Error, Result};

use crate::buffer::MusaBuffer;
use crate::context::MusaContext;
use crate::error::musa_error;

const WORKSPACE_ALIGNMENT: usize = 256;

/// Prefix shared by every allocator exhaustion error.
///
/// The PI0.5 capacity ladder retries on this message, so the bump and pool
/// allocators must produce the same text; [`is_workspace_exhaustion`] is the
/// one place that recognizes it.
pub const WORKSPACE_EXHAUSTED: &str = "static inference workspace exhausted";

/// State of the pooled allocator.
///
/// A lease returns its extent when the last tensor reading the slice drops, so
/// the offset no longer has to grow for the whole traversal. `generation` is
/// what makes a lease from an earlier traversal inert: `reset` bumps it, and a
/// stale drop only skips reinsertion.
#[derive(Default)]
struct WorkspaceState {
    generation: u64,
    active_allocations: usize,
    live_requested_bytes: usize,
    peak_requested_bytes: usize,
    high_water_bytes: usize,
    free_blocks: BTreeMap<usize, usize>,
}

/// One slice of the arena, returned to the free list when its last tensor drops.
struct WorkspaceLease {
    state: Arc<Mutex<WorkspaceState>>,
    _storage: MusaBuffer,
    start: usize,
    extent: usize,
    requested_bytes: usize,
    generation: u64,
}

impl Drop for WorkspaceLease {
    fn drop(&mut self) {
        let Ok(mut state) = self.state.lock() else {
            return;
        };
        release_extent(
            &mut state,
            self.generation,
            self.start,
            self.extent,
            self.requested_bytes,
        );
    }
}

enum Allocator {
    /// The proven monotonic allocator: one offset, never reused.
    Bump { offset: Cell<usize> },
    /// Smallest-fitting free list; slices return when their tensors drop.
    Pool { state: Arc<Mutex<WorkspaceState>> },
}
const W4_SCRATCH_LIMIT: usize = 134_217_728;

/// Bound the diagnostic decoded matrix without changing arena accounting.
fn w4_scratch_bytes(n: usize, k: usize) -> Result<usize> {
    n.checked_mul(k)
        .and_then(|elements| elements.checked_mul(2))
        .filter(|bytes| *bytes > 0 && *bytes <= W4_SCRATCH_LIMIT)
        .ok_or_else(|| Error::Other("W4 scratch size exceeds the 128 MiB bound".into()))
}

/// The owner token and stream generation must both remain unchanged.
/// This pure check does not itself bind or allocate a session.
fn check_w4_binding(bound: Option<(u64, u64)>, current: (u64, u64)) -> Result<()> {
    if bound.is_some_and(|identity| identity != current) {
        return Err(Error::Other("W4 scratch context/stream generation mismatch".into()));
    }
    Ok(())
}


/// Persistent device arena used by a fixed-shape graph.
pub struct GraphWorkspace {
    storage: MusaBuffer,
    allocator: Allocator,
    w4_scratch: Option<(MusaBuffer, (u64, u64))>,
    /// How many decode slots the scratch holds: two while the ping-pong
    /// pipeline is on, one otherwise.
    w4_slots: usize,
}

impl GraphWorkspace {
    pub fn new(capacity_bytes: usize, device: usize) -> Result<Self> {
        Self::build(capacity_bytes, device, workspace_pool_enabled())
    }

    fn build(capacity_bytes: usize, device: usize, pooled: bool) -> Result<Self> {
        if capacity_bytes == 0 {
            return Err(Error::Other(
                "static inference workspace capacity must be non-zero".into(),
            ));
        }
        // The pool allocates in 256-byte extents. Reserve the rounded size so a
        // request whose aligned extent equals the capacity it was handed fits.
        let capacity_bytes = align_extent_with_slack(capacity_bytes, 0)?;
        let storage = MusaBuffer::alloc(capacity_bytes, device).map_err(musa_error)?;
        let allocator = if pooled {
            Allocator::Pool {
                state: Arc::new(Mutex::new(WorkspaceState {
                    free_blocks: BTreeMap::from([(0, capacity_bytes)]),
                    ..WorkspaceState::default()
                })),
            }
        } else {
            Allocator::Bump {
                offset: Cell::new(0),
            }
        };
        Ok(Self { storage, allocator, w4_scratch: None, w4_slots: 1 })
    }

    /// Test-only constructor that picks the allocator without the process-wide
    /// `APXINF_MUSA_WORKSPACE_POOL` knob (which is read once).
    #[cfg(test)]
    fn new_with_allocator(capacity_bytes: usize, device: usize, pooled: bool) -> Result<Self> {
        Self::build(capacity_bytes, device, pooled)
    }

    pub fn capacity(&self) -> usize {
        self.storage.len()
    }

    /// Requested-byte high-water of the last traversal: the furthest byte any
    /// slice asked for. It excludes the per-allocation alignment and slack, so
    /// it is a usage diagnostic, not a reservation size; on the bump path it is
    /// also the final offset.
    pub fn used(&self) -> usize {
        match &self.allocator {
            Allocator::Bump { offset } => offset.get(),
            Allocator::Pool { state } => lock_state(state)
                .map(|state| state.high_water_bytes)
                .unwrap_or(0),
        }
    }

    /// Peak bytes live at one instant. Equal to `used()` on the bump path.
    pub fn peak_used(&self) -> usize {
        match &self.allocator {
            Allocator::Bump { offset } => offset.get(),
            Allocator::Pool { state } => lock_state(state)
                .map(|state| state.peak_requested_bytes)
                .unwrap_or(0),
        }
    }

    pub fn pooling(&self) -> bool {
        matches!(self.allocator, Allocator::Pool { .. })
    }

    fn reset(&self) -> Result<()> {
        match &self.allocator {
            Allocator::Bump { offset } => {
                offset.set(0);
                Ok(())
            }
            Allocator::Pool { state } => {
                let mut state = lock_state(state)?;
                state.generation = state
                    .generation
                    .checked_add(1)
                    .ok_or_else(|| Error::Other("workspace generation overflow".into()))?;
                state.active_allocations = 0;
                state.live_requested_bytes = 0;
                state.peak_requested_bytes = 0;
                state.high_water_bytes = 0;
                state.free_blocks.clear();
                state.free_blocks.insert(0, self.storage.len());
                Ok(())
            }
        }
    }

    fn allocate(&self, bytes: usize, device: usize) -> Result<MusaBuffer> {
        if device != self.storage.device() {
            return Err(Error::Other(format!(
                "static inference workspace is on MUSA {}, but operation targets MUSA {device}",
                self.storage.device()
            )));
        }
        match &self.allocator {
            Allocator::Bump { offset } => self.allocate_bump(offset, bytes),
            Allocator::Pool { state } => self.allocate_pool(state, bytes),
        }
    }

    fn allocate_bump(&self, offset: &Cell<usize>, bytes: usize) -> Result<MusaBuffer> {
        let start = offset
            .get()
            .checked_add(WORKSPACE_ALIGNMENT - 1)
            .ok_or_else(|| Error::Other("static inference workspace offset overflow".into()))?
            & !(WORKSPACE_ALIGNMENT - 1);
        // Diagnostic slack between arena allocations. The driver hands out
        // separate, non-adjacent blocks, so a kernel that writes slightly past
        // the end of its buffer lands in unused memory; the arena packs
        // allocations back to back, where the same overrun clobbers the next
        // one. If a slack makes a failure go away, that is the shape of it.
        let slack = workspace_slack();
        let end = start
            .checked_add(bytes)
            .and_then(|value| value.checked_add(slack))
            .ok_or_else(|| Error::Other("static inference workspace size overflow".into()))?;
        if end > self.storage.len() {
            return Err(exhaustion_error(end, self.storage.len()));
        }
        offset.set(end);
        self.storage.view(start, bytes).map_err(musa_error)
    }

    fn allocate_pool(
        &self,
        state: &Arc<Mutex<WorkspaceState>>,
        bytes: usize,
    ) -> Result<MusaBuffer> {
        let extent = align_extent(bytes)?;
        let mut guard = lock_state(state)?;
        let start = take_free_block(&mut guard.free_blocks, extent)
            .ok_or_else(|| exhaustion_error(extent, self.storage.len()))?;
        guard.active_allocations = guard
            .active_allocations
            .checked_add(1)
            .ok_or_else(|| Error::Other("workspace active allocation overflow".into()))?;
        guard.live_requested_bytes = guard
            .live_requested_bytes
            .checked_add(bytes)
            .ok_or_else(|| Error::Other("workspace live byte overflow".into()))?;
        let allocation_end = start
            .checked_add(bytes)
            .ok_or_else(|| Error::Other("workspace high-water overflow".into()))?;
        guard.high_water_bytes = guard.high_water_bytes.max(allocation_end);
        guard.peak_requested_bytes = guard.peak_requested_bytes.max(guard.live_requested_bytes);
        let lease = Arc::new(WorkspaceLease {
            state: Arc::clone(state),
            _storage: self.storage.clone(),
            start,
            extent,
            requested_bytes: bytes,
            generation: guard.generation,
        });
        drop(guard);
        self.storage
            .view_with_owner(start, bytes, lease)
            .map_err(musa_error)
    }
}

fn lock_state(
    state: &Arc<Mutex<WorkspaceState>>,
) -> Result<std::sync::MutexGuard<'_, WorkspaceState>> {
    state
        .lock()
        .map_err(|_| Error::Other("static inference workspace state mutex is poisoned".into()))
}

/// The requested extent rounded up to the arena alignment, slack included.
fn align_extent(bytes: usize) -> Result<usize> {
    align_extent_with_slack(bytes, workspace_slack())
}

fn align_extent_with_slack(bytes: usize, slack: usize) -> Result<usize> {
    let requested = bytes
        .checked_add(slack)
        .ok_or_else(|| Error::Other("static inference workspace size overflow".into()))?;
    if requested == 0 {
        return Ok(0);
    }
    requested
        .checked_add(WORKSPACE_ALIGNMENT - 1)
        .map(|end| end & !(WORKSPACE_ALIGNMENT - 1))
        .ok_or_else(|| Error::Other("static inference workspace extent overflow".into()))
}

/// Smallest block that fits, split so the remainder stays available.
fn take_free_block(free_blocks: &mut BTreeMap<usize, usize>, extent: usize) -> Option<usize> {
    let mut selected = None;
    for (start, block_extent) in free_blocks.iter() {
        if *block_extent >= extent
            && selected.is_none_or(|(_, selected_extent)| *block_extent < selected_extent)
        {
            selected = Some((*start, *block_extent));
        }
    }
    let (start, block_extent) = selected?;
    free_blocks.remove(&start);
    if block_extent > extent {
        free_blocks.insert(start + extent, block_extent - extent);
    }
    Some(start)
}

fn merge_adjacent_free_blocks(free_blocks: &mut BTreeMap<usize, usize>) {
    let mut merged = BTreeMap::new();
    for (&start, &extent) in free_blocks.iter() {
        if let Some((&last_start, &last_extent)) = merged.last_key_value() {
            if last_start + last_extent == start {
                *merged.get_mut(&last_start).expect("last key exists") = last_extent + extent;
                continue;
            }
        }
        merged.insert(start, extent);
    }
    *free_blocks = merged;
}

/// Return one extent, unless the traversal that allocated it has already ended.
fn release_extent(
    state: &mut WorkspaceState,
    generation: u64,
    start: usize,
    extent: usize,
    requested_bytes: usize,
) {
    if state.generation != generation || state.active_allocations == 0 {
        return;
    }
    state.active_allocations -= 1;
    state.live_requested_bytes = state.live_requested_bytes.saturating_sub(requested_bytes);
    if extent != 0 {
        state.free_blocks.entry(start).or_insert(extent);
        merge_adjacent_free_blocks(&mut state.free_blocks);
    }
}

/// The pooled allocator reuses slices whose tensors have dropped; `=0` restores
/// the proven monotonic allocator without a rebuild.
pub fn workspace_pool_enabled() -> bool {
    static POOL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *POOL.get_or_init(|| {
        std::env::var("APXINF_MUSA_WORKSPACE_POOL")
            .map(|value| value != "0")
            .unwrap_or(true)
    })
}

/// Whether `error` is an allocator exhaustion error, the only failure the PI0.5
/// capacity ladder retries.
pub fn is_workspace_exhaustion(error: &Error) -> bool {
    error.to_string().contains(WORKSPACE_EXHAUSTED)
}

fn exhaustion_error(need: usize, capacity: usize) -> Error {
    Error::Other(format!(
        "{WORKSPACE_EXHAUSTED}: need {need} bytes, capacity is {capacity} bytes"
    ))
}

struct ExecutionSessionInner {
    workspace: GraphWorkspace,
    pooled_stream: Cell<Option<*mut std::ffi::c_void>>,
    /// GEMM and attention shapes the prepare traversal touched, in first-use
    /// order. A `run` traversal must stay inside this set; see [`note_shape`].
    ///
    /// A `Vec` rather than a `HashSet`: the order is part of the contract (it is
    /// what [`ExecutionSession::prepared_shapes`] hands back and what the tests
    /// assert), and a traversal touches tens of shapes, so the linear scan
    /// costs nothing next to the hash it replaces.
    prepared_shapes: RefCell<Vec<OperationShape>>,
}

impl ExecutionSessionInner {
    fn allocate(&self, bytes: usize, ctx: &MusaContext) -> Result<MusaBuffer> {
        if self.workspace.pooling() {
            let stream = ctx.stream().handle();
            match self.pooled_stream.get() {
                Some(bound) if bound != stream => {
                    return Err(Error::Other(
                        "pooled MUSA workspace requires one stream per traversal".into(),
                    ));
                }
                Some(_) => {}
                None => self.pooled_stream.set(Some(stream)),
            }
        }
        self.workspace.allocate(bytes, ctx.device_id())
    }
}

/// Owns the arena and the prepared shape set for one eager/capture/replay
/// session.
///
/// Only operators whose first use binds vendor state appear in the set;
/// stateless operators launch directly and are not recorded.
#[derive(Clone)]
pub struct ExecutionSession {
    inner: Rc<ExecutionSessionInner>,
}

impl ExecutionSession {
    pub fn new(workspace: GraphWorkspace) -> Self {
        Self {
            inner: Rc::new(ExecutionSessionInner {
                workspace,
                pooled_stream: Cell::new(None),
                prepared_shapes: RefCell::new(Vec::new()),
            }),
        }
    }

    pub fn with_capacity(capacity_bytes: usize, device: usize) -> Result<Self> {
        GraphWorkspace::new(capacity_bytes, device).map(Self::new)
    }

    /// Explicit diagnostic allocation, separate from the traversal bump arena.
    pub fn with_w4_capacity(capacity_bytes: usize, ctx: &MusaContext) -> Result<Self> {
        if is_capturing() { return Err(Error::Other("W4 scratch allocation during capture refused".into())); }
        // Two slots cost nothing extra: the 128 MiB they add comes out of the
        // arena headroom that `graph_workspace_bytes_w4a16` reserves.
        let slots = if w4_pipeline_enabled() { 2 } else { 1 };
        let mut workspace = GraphWorkspace::new(capacity_bytes, ctx.device_id())?;
        workspace.w4_scratch = Some((
            MusaBuffer::alloc(slots * W4_SCRATCH_LIMIT, ctx.device_id()).map_err(musa_error)?,
            ctx.scratch_identity(),
        ));
        workspace.w4_slots = slots;
        Ok(Self::new(workspace))
    }

    pub(crate) fn w4_buffer(&self, ctx: &MusaContext, n: usize, k: usize) -> Result<MusaBuffer> {
        let bytes = w4_scratch_bytes(n,k)?;
        let (storage, identity) = self.inner.workspace.w4_scratch.as_ref().ok_or_else(|| Error::Other("W4 scratch was not prepared".into()))?;
        check_w4_binding(Some(*identity),ctx.scratch_identity())?;
        if storage.device()!=ctx.device_id() { return Err(Error::Other("W4 scratch device mismatch".into())); }
        storage.view(0,bytes).map_err(musa_error)
    }

    /// Diagnostic route is default-off and allocates before preparation/capture.
    pub fn with_context_capacity(capacity_bytes: usize, ctx: &MusaContext, eligible: bool) -> Result<Self> {
        if eligible { Self::with_w4_capacity(capacity_bytes,ctx) }
        else { Self::with_capacity(capacity_bytes,ctx.device_id()) }
    }

    pub fn w4_scratch_capacity(&self) -> usize {
        self.inner.workspace.w4_scratch.as_ref().map_or(0, |(buffer,_)| buffer.len())
    }

    pub fn workspace(&self) -> &GraphWorkspace {
        &self.inner.workspace
    }

    /// Traverse the real execution once before graph capture.
    ///
    /// This allocates deterministic arena slices, prepares native resources and
    /// records the shapes whose provider state now exists. Stateless operators
    /// execute directly and are not recorded.
    pub fn prepare<T>(&self, operation: impl FnOnce() -> Result<T>) -> Result<T> {
        prepare_with_session(self, operation)
    }

    /// Execute a traversal using resources installed by [`Self::prepare`].
    ///
    /// During graph capture this rejects a shape outside the prepared set
    /// instead of creating plans or tuning candidates inside the capture.
    pub fn run<T>(&self, operation: impl FnOnce() -> Result<T>) -> Result<T> {
        with_session(self, operation)
    }

    /// GEMM and attention shapes the prepare traversal touched, in first-use
    /// order.
    ///
    /// This is the list a captured graph is a record of. Its purpose is to be
    /// inspectable: covering it is what lets capture succeed, and a shape
    /// outside it fails [`Self::run`] with the shape named.
    pub fn prepared_shapes(&self) -> Vec<OperationShape> {
        self.inner.prepared_shapes.borrow().clone()
    }
}

/// A GEMM or attention shape whose first use binds vendor state.
///
/// muDNN builds a descriptor per `(m, n, k)` and per `(batch, heads, tokens,
/// dim)` and refuses to do so inside capture, because a captured graph bakes
/// the pointers it recorded. Every other path warms per stream instead of per
/// shape, so the set below is deliberately *logical* — the shape the model
/// means — rather than a mirror of one vendor's key: the prepare traversal that
/// covers it covers whichever provider a capture-time dispatch picks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OperationShape {
    /// `[m, k] @ [k, n]`: rows, output columns, contraction.
    Gemm { m: usize, n: usize, k: usize },
    /// `queries` rows of `heads` x `head_dim` over a `keys`-row K/V cache.
    Attention {
        queries: usize,
        keys: usize,
        heads: usize,
        head_dim: usize,
    },
}

impl std::fmt::Display for OperationShape {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Gemm { m, n, k } => write!(formatter, "GEMM m={m} n={n} k={k}"),
            Self::Attention {
                queries,
                keys,
                heads,
                head_dim,
            } => write!(
                formatter,
                "attention {queries} queries over {keys} keys, {heads} heads of {head_dim}"
            ),
        }
    }
}

thread_local! {
    static ACTIVE_SESSION: Cell<*const ExecutionSessionInner> = const { Cell::new(std::ptr::null()) };
    static PREPARING: Cell<bool> = const { Cell::new(false) };
    static CAPTURE_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static CAPTURED_RESOURCES: RefCell<Vec<Rc<dyn Any>>> = const { RefCell::new(Vec::new()) };
}

struct ActiveSessionGuard {
    session: *const ExecutionSessionInner,
    preparing: bool,
}

impl Drop for ActiveSessionGuard {
    fn drop(&mut self) {
        ACTIVE_SESSION.with(|active| active.set(self.session));
        PREPARING.with(|preparing| preparing.set(self.preparing));
    }
}

fn with_session_phase<T>(
    session: &ExecutionSession,
    prepare: bool,
    operation: impl FnOnce() -> Result<T>,
) -> Result<T> {
    ACTIVE_SESSION.with(|active| {
        if !active.get().is_null() {
            return Err(Error::Other(
                "nested execution sessions are not supported".into(),
            ));
        }
        // The reset happens only once the call is accepted. Resetting before
        // the check would leave the *outer* traversal allocating from the
        // bottom of an arena it is already part-way through — two live outputs
        // aliasing one range, and nothing to say so.
        session.inner.workspace.reset()?;
        session.inner.pooled_stream.set(None);
        if prepare {
            session.inner.prepared_shapes.borrow_mut().clear();
        }
        let previous = active.replace(Rc::as_ptr(&session.inner));
        let previous_preparing = PREPARING.with(|preparing| preparing.replace(prepare));
        let _guard = ActiveSessionGuard {
            session: previous,
            preparing: previous_preparing,
        };
        retain_resource(&session.inner);
        operation()
    })
}

pub(crate) fn prepare_with_session<T>(
    session: &ExecutionSession,
    operation: impl FnOnce() -> Result<T>,
) -> Result<T> {
    with_session_phase(session, true, operation)
}

pub(crate) fn with_session<T>(
    session: &ExecutionSession,
    operation: impl FnOnce() -> Result<T>,
) -> Result<T> {
    with_session_phase(session, false, operation)
}

pub(crate) fn begin_capture_retention() {
    CAPTURED_RESOURCES.with(|resources| resources.borrow_mut().clear());
    CAPTURE_ACTIVE.with(|active| active.set(true));
}

pub(crate) fn end_capture_retention() -> Vec<Rc<dyn Any>> {
    CAPTURE_ACTIVE.with(|active| active.set(false));
    CAPTURED_RESOURCES.with(|resources| std::mem::take(&mut *resources.borrow_mut()))
}

pub(crate) fn is_capturing() -> bool {
    CAPTURE_ACTIVE.with(Cell::get)
}

/// Record one GEMM or attention shape a traversal reached.
///
/// A prepare traversal records; a `run` traversal requires, and a shape the
/// prepare pass never saw is refused by name. Capture is where that matters:
/// muDNN answers a first-touch shape inside capture with its own status and a
/// paragraph, and this is the same refusal stated where the shape is known.
pub(crate) fn note_shape(shape: OperationShape) -> Result<()> {
    ACTIVE_SESSION.with(|active| {
        let inner = active.get();
        if inner.is_null() {
            return Ok(());
        }
        let inner = unsafe { &*inner };
        let mut shapes = inner.prepared_shapes.borrow_mut();
        if PREPARING.with(Cell::get) {
            if !shapes.contains(&shape) {
                shapes.push(shape);
            }
            return Ok(());
        }
        if shapes.contains(&shape) {
            return Ok(());
        }
        Err(Error::Other(format!(
            "MUSA execution session reached {shape}, which the prepare traversal never ran. \
             A captured graph can only bake shapes whose provider state already exists, so \
             every shape has to be warmed on the same stream before capture begins"
        )))
    })
}

/// Keep a prepared resource alive for as long as the captured graph lives.
fn retain_resource<T: Any>(resource: &Rc<T>) {
    if !is_capturing() {
        return;
    }
    let resource: Rc<dyn Any> = resource.clone();
    CAPTURED_RESOURCES.with(|resources| {
        let mut resources = resources.borrow_mut();
        if !resources.iter().any(|stored| Rc::ptr_eq(stored, &resource)) {
            resources.push(resource);
        }
    });
}

/// Diagnostic slack, read once: this is on the arena-allocation path.
fn workspace_slack() -> usize {
    static SLACK: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *SLACK.get_or_init(|| {
        std::env::var("APXINF_MUSA_WORKSPACE_SLACK")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(0)
    })
}

/// Which filler, if any, the workspace-less path applies to an operator output.
///
/// The workspace path already makes the case: [`GraphWorkspace::allocate`]
/// returns a reused view into its arena and never clears it, so every consumer
/// of `output_buffer` already tolerates dirty memory. The fallback cleared
/// anyway, and it is not cheap — the CUDA backend measured one Qwen-Drive VQA
/// inference on Orin issuing 33,545 memsets covering 41GB.
///
/// **Measured on M1000, and the clearing is not needed.** One PI0.5 inference
/// issues 3,523 memsets per pass. Filling those buffers with 0xFF instead —
/// NaN at every float width, so a read-before-write propagates into the output
/// — leaves the result **bit-identical**, end to end and at every stage: the
/// same cosine 0.9998294115066528 as the zeroed run. The clearing cost 213 ms
/// of a 1,081 ms pass, and the memsets cost more than their own device time:
/// without them the GEMM operators run 345 ms instead of 564 ms per pass
/// without a line of GEMM code changing, because a 21 us memset between two
/// GEMMs drains the queue and empties the caches in between.
///
/// So the default is `Dirty`. `=poison` is the check above: it turns "nothing
/// read uninitialized memory" from something a clean run merely fails to
/// disprove into something a run actively convicts.
#[derive(Clone, Copy, PartialEq)]
enum OutputFill {
    Dirty,
    Poison,
}

fn output_fill() -> OutputFill {
    static FILL: std::sync::OnceLock<OutputFill> = std::sync::OnceLock::new();
    *FILL.get_or_init(
        || match std::env::var("APXINF_MUSA_OUTPUT_FILL").as_deref() {
            Ok("poison") => OutputFill::Poison,
            _ => OutputFill::Dirty,
        },
    )
}

/// Session-aware allocation for direct-launch operators. During an execution
/// session it sub-allocates deterministically from the session arena; an eager
/// call owns a driver allocation on the context's stream.
pub(crate) fn output_buffer(ctx: &MusaContext, bytes: usize) -> Result<MusaBuffer> {
    ACTIVE_SESSION.with(|active| {
        let inner = active.get();
        if inner.is_null() {
            // On the context's stream, so these are the blocks the reuse cache
            // may hand back: an operator output is written by a kernel on that
            // stream and read by the next one on the same stream, so a recycled
            // block is ordered behind whatever last used it.
            match output_fill() {
                OutputFill::Dirty => MusaBuffer::alloc_on(ctx, bytes).map_err(musa_error),
                OutputFill::Poison => {
                    MusaBuffer::alloc_filled_on(ctx, bytes, 0xFF).map_err(musa_error)
                }
            }
        } else {
            unsafe { &*inner }.allocate(bytes, ctx)
        }
    })
}

/// Like [`output_buffer`], but cleared.
///
/// A fresh driver allocation is not zero either, but the workspace hands back a
/// reused arena view, so a caller that needs zeros has to say so. Used for the
/// padded tails that a model's prep kernels leave untouched.
pub(crate) fn output_buffer_zeroed(ctx: &MusaContext, bytes: usize) -> Result<MusaBuffer> {
    ACTIVE_SESSION.with(|active| {
        let inner = active.get();
        if inner.is_null() {
            MusaBuffer::alloc_zeros_async(bytes, ctx.device_id(), ctx.stream()).map_err(musa_error)
        } else {
            let buffer = unsafe { &*inner }.allocate(bytes, ctx)?;
            buffer
                .memset_async(0, bytes, ctx.stream())
                .map_err(musa_error)?;
            Ok(buffer)
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use apxinf_core::DType;

    #[test]
    #[ignore = "needs a MUSA device"]
    fn a_pooled_traversal_rejects_allocations_on_another_stream() -> Result<()> {
        let first = MusaContext::new(0)?;
        let second = MusaContext::new(0)?;
        let session = ExecutionSession::new(GraphWorkspace::new_with_allocator(1024, 0, true)?);
        session.prepare(|| {
            drop(output_buffer(&first, 256)?);
            assert!(output_buffer(&second, 256).is_err());
            assert!(output_buffer_zeroed(&second, 256).is_err());
            drop(output_buffer(&first, 256)?);
            Ok(())
        })
    }

    /// A refused nested traversal must not touch the arena the outer one is
    /// still allocating from.
    ///
    /// The nested call is built by hand because nothing in the model layer is
    /// supposed to nest — that is what the guard is for, and this asserts that
    /// the refusal is *inert*. It used to zero the offset before it checked, so
    /// the outer traversal's next allocation restarted at the bottom of an
    /// arena it was half-way through: two live outputs, one range, nothing said.
    #[test]
    #[ignore = "needs a MUSA device"]
    fn a_refused_nested_traversal_leaves_the_outer_arena_alone() {
        let ctx = MusaContext::new(0).expect("MUSA device 0");
        let device = ctx.device_id();
        let session = ExecutionSession::with_capacity(1 << 20, device).expect("session");

        let (used, message) = session
            .prepare(|| {
                session
                    .workspace()
                    .allocate(1024, device)
                    .expect("outer allocation");
                assert_eq!(session.workspace().used(), 1024);

                let nested = session.run(|| Ok(()));
                let message = nested
                    .expect_err("a nested traversal must be refused")
                    .to_string();

                Ok((session.workspace().used(), message))
            })
            .expect("the outer traversal");

        assert!(
            message.contains("nested execution sessions"),
            "unhelpful refusal: {message}"
        );
        assert_eq!(
            used, 1024,
            "the refused call reset the arena the outer traversal was allocating from"
        );
    }

    /// A shape the prepare traversal never ran is refused by name, before it
    /// can reach a provider that would answer with a status of its own.
    ///
    /// The list `prepare` leaves behind is what capture is a record of, so it
    /// is also the acceptance surface: first-use order, deduplicated, and
    /// replaced — not extended — by the next prepare.
    #[test]
    fn a_shape_outside_the_prepare_traversal_is_refused() {
        let workspace = GraphWorkspace::new(1 << 20, 0).expect("host arena");
        let session = ExecutionSession::new(workspace);
        let gemm = OperationShape::Gemm { m: 8, n: 32, k: 16 };
        let narrower = OperationShape::Gemm { m: 4, n: 32, k: 16 };
        let attention = OperationShape::Attention {
            queries: 16,
            keys: 24,
            heads: 8,
            head_dim: 256,
        };

        session
            .prepare(|| {
                note_shape(gemm)?;
                note_shape(attention)?;
                note_shape(gemm)
            })
            .expect("prepare");
        assert_eq!(
            session.prepared_shapes(),
            vec![gemm, attention],
            "the list is first-use order with repeats folded"
        );

        session
            .run(|| {
                note_shape(gemm)?;
                note_shape(attention)
            })
            .expect("a traversal the prepare pass covered");

        let refused = session
            .run(|| note_shape(narrower))
            .expect_err("a shape prepare never ran must be refused");
        let message = refused.to_string();
        assert!(
            message.contains("GEMM m=4 n=32 k=16"),
            "the refusal must name the shape: {message}"
        );
        assert!(
            message.contains("prepare traversal"),
            "the refusal must name what was missing: {message}"
        );

        session
            .prepare(|| note_shape(narrower))
            .expect("a new prepare pass");
        assert_eq!(
            session.prepared_shapes(),
            vec![narrower],
            "a prepare pass replaces the list rather than extending it"
        );
    }

    /// Capture is what makes retention matter: a resource prepared for the
    /// recorded traversal has to outlive the graph, and nothing prepared
    /// outside capture is held.
    #[test]
    fn capture_retention_brackets_the_recorded_traversal() {
        assert!(!is_capturing());
        let outside: Rc<u32> = Rc::new(1);
        retain_resource(&outside);

        begin_capture_retention();
        assert!(is_capturing());
        let inside: Rc<u32> = Rc::new(2);
        retain_resource(&inside);
        retain_resource(&inside);
        let retained = end_capture_retention();

        assert!(!is_capturing());
        assert_eq!(
            retained.len(),
            1,
            "only what was prepared under capture is kept, and only once"
        );
        assert!(Rc::ptr_eq(
            &retained[0]
                .clone()
                .downcast::<u32>()
                .expect("the retained u32"),
            &inside
        ));
    }

    /// An allocation outside a session is a driver allocation; it must not
    /// consume arena a later traversal would reuse.
    #[test]
    fn an_allocation_outside_a_session_leaves_the_arena_alone() {
        let ctx = MusaContext::new(0).expect("MUSA device 0");
        let shape = apxinf_core::Shape::new(vec![4, 8]);
        let session = ExecutionSession::with_capacity(1 << 20, ctx.device_id()).expect("session");

        session
            .prepare(|| ctx.allocate_output(shape.clone(), DType::BF16).map(|_| ()))
            .expect("a prepared traversal");
        let inside = session.workspace().used();
        assert!(
            inside > 0,
            "the session must have taken arena for the output"
        );

        ctx.allocate_output(shape, DType::BF16)
            .expect("an eager output");
        ctx.synchronize().expect("synchronize");
        assert_eq!(
            session.workspace().used(),
            inside,
            "an allocation outside a session consumed session arena"
        );
    }

    #[test]
    fn align_extent_rounds_up_including_slack() {
        assert_eq!(align_extent_with_slack(0, 0).expect("zero"), 0);
        assert_eq!(
            align_extent_with_slack(1, 0).expect("one"),
            WORKSPACE_ALIGNMENT
        );
        assert_eq!(
            align_extent_with_slack(WORKSPACE_ALIGNMENT, 0).expect("aligned"),
            WORKSPACE_ALIGNMENT
        );
        assert_eq!(
            align_extent_with_slack(WORKSPACE_ALIGNMENT + 1, 0).expect("one past"),
            2 * WORKSPACE_ALIGNMENT
        );
        assert_eq!(
            align_extent_with_slack(1, WORKSPACE_ALIGNMENT).expect("slack"),
            2 * WORKSPACE_ALIGNMENT,
            "slack is part of the extent, not an afterthought"
        );
    }

    #[test]
    fn take_free_block_prefers_the_smallest_fit_and_splits() {
        let mut blocks = BTreeMap::from([(0usize, 1024usize), (4096, 512)]);
        assert_eq!(
            take_free_block(&mut blocks, 256),
            Some(4096),
            "the 512-byte block is the smallest that fits"
        );
        assert_eq!(blocks.get(&4352), Some(&256), "the remainder stays free");
        assert_eq!(take_free_block(&mut blocks, 2000), None);
        assert_eq!(take_free_block(&mut blocks, 1024), Some(0));
        assert_eq!(blocks.get(&1024), None, "an exact fit leaves no remainder");
    }

    #[test]
    fn merge_adjacent_free_blocks_coalesces_on_both_sides() {
        let mut blocks = BTreeMap::from([(0usize, 256usize), (256, 512), (768, 128), (1024, 64)]);
        merge_adjacent_free_blocks(&mut blocks);
        assert_eq!(
            blocks,
            BTreeMap::from([(0, 896), (1024, 64)]),
            "0..256, 256..768 and 768..896 are one block; 1024 stays separate"
        );
        merge_adjacent_free_blocks(&mut blocks);
        assert_eq!(
            blocks,
            BTreeMap::from([(0, 896), (1024, 64)]),
            "a second pass is a no-op"
        );
    }

    #[test]
    fn release_extent_ignores_a_stale_generation() {
        let mut state = WorkspaceState {
            generation: 2,
            active_allocations: 1,
            live_requested_bytes: 100,
            ..WorkspaceState::default()
        };
        release_extent(&mut state, 1, 0, 256, 100);
        assert_eq!(
            state.active_allocations, 1,
            "a stale lease must not decrement"
        );
        assert!(state.free_blocks.is_empty(), "a stale lease must not free");
        release_extent(&mut state, 2, 0, 256, 100);
        assert_eq!(state.active_allocations, 0);
        assert_eq!(state.live_requested_bytes, 0);
        assert_eq!(state.free_blocks.get(&0), Some(&256));
    }

    #[test]
    fn exhaustion_errors_are_recognized_by_the_ladder_predicate() {
        let exhaustion = exhaustion_error(1024, 512);
        assert!(is_workspace_exhaustion(&exhaustion));
        assert!(
            exhaustion.to_string().starts_with(WORKSPACE_EXHAUSTED),
            "both allocators must share the ladder's prefix: {exhaustion}"
        );
        assert!(!is_workspace_exhaustion(&Error::Other(
            "static inference workspace is on MUSA 1".into()
        )));
    }

    #[test]
    #[ignore = "needs a MUSA device"]
    fn a_dropped_lease_is_reused() {
        let ctx = MusaContext::new(0).expect("MUSA device 0");
        let device = ctx.device_id();
        let session = ExecutionSession::with_capacity(1 << 20, device).expect("session");
        session
            .prepare(|| {
                let workspace = session.workspace();
                assert!(workspace.pooling(), "the default allocator is pooled");
                let first = workspace.allocate(1024, device).expect("first");
                let first_pointer = first.address().ptr();
                let mark = workspace.used();
                drop(first);
                let second = workspace.allocate(1024, device).expect("second");
                assert_eq!(
                    second.address().ptr(),
                    first_pointer,
                    "the dropped slice was not reused"
                );
                assert_eq!(workspace.used(), mark, "reuse moved the high-water mark");
                Ok(())
            })
            .expect("traversal");
    }

    #[test]
    #[ignore = "needs a MUSA device"]
    fn prepare_and_run_allocate_identical_addresses() {
        let ctx = MusaContext::new(0).expect("MUSA device 0");
        let device = ctx.device_id();
        let session = ExecutionSession::with_capacity(1 << 20, device).expect("session");

        fn sequence(session: &ExecutionSession, device: usize) -> Result<(Vec<usize>, usize)> {
            let workspace = session.workspace();
            let first = workspace.allocate(1024, device)?;
            let second = workspace.allocate(2048, device)?;
            let mut addresses = vec![
                first.address().ptr() as usize,
                second.address().ptr() as usize,
            ];
            drop(first);
            let third = workspace.allocate(512, device)?;
            addresses.push(third.address().ptr() as usize);
            drop((second, third));
            Ok((addresses, workspace.used()))
        }

        let prepared = session
            .prepare(|| sequence(&session, device))
            .expect("prepare");
        let replayed = session.run(|| sequence(&session, device)).expect("run");
        assert_eq!(
            prepared, replayed,
            "prepare and run allocated different addresses"
        );
    }

    #[test]
    #[ignore = "needs a MUSA device"]
    fn a_stale_lease_after_reset_is_inert() {
        let ctx = MusaContext::new(0).expect("MUSA device 0");
        let device = ctx.device_id();
        let session = ExecutionSession::with_capacity(1 << 20, device).expect("session");
        let held = session
            .prepare(|| session.workspace().allocate(1024, device))
            .expect("the first traversal");
        // The stale extent must stay out of the new free list: if it were
        // reinserted, the arena would be split and this whole-capacity
        // allocation would have to fail.
        session
            .prepare(|| {
                drop(held);
                session.workspace().allocate(1 << 20, device).map(|_| ())
            })
            .expect("the stale lease must not fragment the pool");
    }

    #[test]
    #[ignore = "needs a MUSA device"]
    fn exhaustion_names_the_workspace() {
        let ctx = MusaContext::new(0).expect("MUSA device 0");
        let device = ctx.device_id();
        let session = ExecutionSession::with_capacity(1 << 20, device).expect("session");
        let error = session
            .prepare(|| {
                let whole = session.workspace().allocate(1 << 20, device)?;
                drop(whole); // Return it, then ask for one byte more than exists.
                session
                    .workspace()
                    .allocate((1 << 20) + 1, device)
                    .map(|_| ())
            })
            .expect_err("an over-capacity allocation must be refused");
        assert!(
            error
                .to_string()
                .contains("static inference workspace exhausted"),
            "unhelpful refusal: {error}"
        );
    }

    #[test]
    #[ignore = "needs a MUSA device"]
    fn the_bump_path_never_reuses_a_dropped_slice() {
        let ctx = MusaContext::new(0).expect("MUSA device 0");
        let device = ctx.device_id();
        let workspace =
            GraphWorkspace::new_with_allocator(1 << 20, device, false).expect("workspace");
        let session = ExecutionSession::new(workspace);
        session
            .prepare(|| {
                let workspace = session.workspace();
                assert!(!workspace.pooling());
                let first = workspace.allocate(1024, device).expect("first");
                let first_pointer = first.address().ptr();
                drop(first);
                let second = workspace.allocate(1024, device).expect("second");
                assert_ne!(
                    second.address().ptr(),
                    first_pointer,
                    "the bump path reused a dropped slice"
                );
                Ok(())
            })
            .expect("traversal");
    }

    #[test]
    #[ignore = "needs a MUSA device"]
    fn an_unaligned_capacity_admits_its_aligned_extent() {
        let ctx = MusaContext::new(0).expect("MUSA device 0");
        let device = ctx.device_id();
        for pooled in [true, false] {
            // 1025 rounds to 1280; the request's aligned extent is 1280.
            let workspace =
                GraphWorkspace::new_with_allocator(1025, device, pooled).expect("workspace");
            assert_eq!(workspace.capacity(), 1280);
            workspace
                .allocate(1025, device)
                .expect("a request equal to the aligned capacity");
            drop(workspace);

            let workspace =
                GraphWorkspace::new_with_allocator(1025, device, pooled).expect("workspace");
            workspace
                .allocate(1280, device)
                .expect("the rounded capacity");
        }
    }
}

#[cfg(test)]
mod w4_scratch_contract_tests {
    use super::*;
    #[test]
    fn w4_scratch_capacity_and_binding() {
        assert_eq!(w4_scratch_bytes(32768, 2048).unwrap(), 134217728);
        assert_eq!(w4_scratch_bytes(2048, 16384).unwrap(), 67108864);
        assert!(w4_scratch_bytes(usize::MAX, 2).is_err());
        assert!(w4_scratch_bytes(32768, 4096).is_err());
        assert!(check_w4_binding(Some((1,2)), (1,2)).is_ok());
        assert!(check_w4_binding(Some((1,2)), (2,2)).is_err());
        assert!(check_w4_binding(Some((1,2)), (1,3)).is_err());
        assert!(check_w4_binding(None, (1,2)).is_ok());
    }
}

#[cfg(all(test, apxinf_musa_available))]
mod w4_real_scratch_tests {
    use super::*;
    #[test]
    #[ignore = "requires a physical MUSA device"]
    fn physical_w4_graph_retains_scratch_and_rejects_replacement() {
        use apxinf_core::Graph;
        use std::sync::Arc;
        let ctx = Arc::new(MusaContext::new(0).unwrap());
        let session = ExecutionSession::with_w4_capacity(256, &ctx).unwrap();
        let weak = Rc::downgrade(&session.inner);
        let a = MusaBuffer::alloc(128,0).unwrap();
        let b = MusaBuffer::alloc(128,0).unwrap();
        let output = MusaBuffer::alloc(128,0).unwrap();
        b.copy_from_host(&0x4040u16.to_le_bytes().repeat(64)).unwrap();
        let launch = || -> Result<()> {
            let scratch = session.w4_buffer(&ctx,32,2)?;
            unsafe {
                crate::ffi::check_runtime(crate::ffi::custom::apxinf_musa_euler_update_bf16(a.ptr(),b.ptr(),scratch.ptr(),64,1.,ctx.stream().handle())).map_err(musa_error)?;
                crate::ffi::check_runtime(crate::ffi::custom::apxinf_musa_euler_update_bf16(scratch.ptr(),b.ptr(),output.ptr(),64,1.,ctx.stream().handle())).map_err(musa_error)?;
            }
            Ok(())
        };
        session.prepare(&launch).unwrap();
        let graph = crate::graph::capture(ctx.clone(),||session.run(&launch)).unwrap();
        drop(session);
        assert!(weak.upgrade().is_some());
        for value in [2f32,7.,-1.] {
            ctx.synchronize().unwrap();
            a.copy_from_host(&((value.to_bits()>>16) as u16).to_le_bytes().repeat(64)).unwrap();
            graph.replay().unwrap();ctx.synchronize().unwrap();
            let mut bytes=vec![0;128];output.copy_to_host(&mut bytes).unwrap();
            assert_eq!(bytes,(((value+6.).to_bits()>>16) as u16).to_le_bytes().repeat(64));
        }
        ctx.replace_stream().unwrap();
        assert!(graph.replay().is_err());
        drop(graph);
        assert!(weak.upgrade().is_none());
    }
    // Exercise the adapted production decode ABI and real native GEMM, not
    // the original TileLang diagnostic. Sparse BF16 A permits an independent
    // exact FP32 reference for every output without a host multi-billion GEMM.
    #[test]
    #[ignore = "requires a physical MUSA device"]
    fn physical_w4_native_pair_random_bytes_and_changing_graph() {
        use apxinf_core::{DType, Graph, Shape};
        use half::bf16;
        use std::sync::Arc;
        for (n,k) in [(32768usize,2048usize),(2048,16384)] {
            let m=522usize;
            let ctx=Arc::new(MusaContext::new(0).unwrap());
            let session=ExecutionSession::with_w4_capacity(256,&ctx).unwrap();
            let weak=Rc::downgrade(&session.inner);
            let a=MusaBuffer::alloc(m*k*2,0).unwrap();
            let b=MusaBuffer::alloc(n*k/2,0).unwrap();
            let scales=MusaBuffer::alloc(n*k/16*2,0).unwrap();
            let out=MusaBuffer::alloc(m*n*2,0).unwrap();
            let aa=a.as_tensor(Shape::new(vec![m,k]),DType::BF16).unwrap();
            let ss=scales.as_tensor(Shape::new(vec![n,k/16]),DType::BF16).unwrap();
            let cc=out.as_tensor(Shape::new(vec![m,n]),DType::BF16).unwrap();
            let launch=|| -> Result<()> {
                let mut output=cc.clone();
                crate::ops::w4a16::linear(&ctx,&aa,crate::ops::w4a16::W4A16WeightView {
                    packed:&b,scales:&ss,k,n,group_size:16,
                },&mut output)
            };
            let mut graph=None;
            let mut owner=Some(session.clone());
            // Drop every outer session owner after capture below. The graph
            // must keep its own session and the shared scratch alive.
            drop(session);
            for phase in 0..3usize {
                ctx.synchronize().unwrap();
                let mut state=0x12345678u32.wrapping_add(phase as u32*999);
                let mut packed=vec![0u8;n*k/2];
                for byte in &mut packed {
                    state^=state<<13;state^=state>>17;state^=state<<5;
                    *byte=(state>>8) as u8;
                }
                let scale_values:Vec<bf16>=(0..n*k/16).map(|i| {
                    if (i+phase)%19==0 {bf16::ZERO}
                    else {bf16::from_f32(((i*7+phase*11)%31+1) as f32/1024.)}
                }).collect();
                let scale_bytes:Vec<u8>=scale_values.iter().flat_map(|x|x.to_bits().to_le_bytes()).collect();
                let mut activation=vec![bf16::ZERO;m*k];
                for row in 0..m {
                    for t in 0..4 {
                        let col=(row*13+phase*29+t*37)%k;
                        activation[row*k+col]=bf16::from_f32([1.,-0.5,0.25,-1.][t]);
                    }
                }
                let activation_bytes:Vec<u8>=activation.iter().flat_map(|x|x.to_bits().to_le_bytes()).collect();
                a.copy_from_host(&activation_bytes).unwrap();
                b.copy_from_host(&packed).unwrap();
                scales.copy_from_host(&scale_bytes).unwrap();
                let decoded=|j:usize,col:usize| -> bf16 {
                    let nib=(packed[j*k/2+col/2]>>((col%2)*4))&15;
                    let q=if nib>=8 {nib as i32-16} else {nib as i32};
                    bf16::from_f32(q as f32*scale_values[j*(k/16)+col/16].to_f32())
                };
                if phase==0 {
                    let sess=owner.as_ref().unwrap();
                    sess.prepare(&launch).unwrap();ctx.synchronize().unwrap();
                    let scratch=sess.w4_buffer(&ctx,n,k).unwrap();
                    let mut bytes=vec![0u8;n*k*2];scratch.copy_to_host(&mut bytes).unwrap();
                    for col in 0..k { for j in 0..n {
                        let index=(col*n+j)*2;
                        assert_eq!(u16::from_le_bytes([bytes[index],bytes[index+1]]),decoded(j,col).to_bits(),"KN decode ({j},{col})");
                    }}
                    drop(scratch);
                    graph=Some(crate::graph::capture(ctx.clone(),||sess.run(&launch)).unwrap());
                    owner.take();
                    assert!(weak.upgrade().is_some());
                }
                graph.as_ref().unwrap().replay().unwrap();ctx.synchronize().unwrap();
                let mut bytes=vec![0u8;m*n*2];out.copy_to_host(&mut bytes).unwrap();
                let mut max_error=0f32;
                for row in 0..m { for j in 0..n {
                    let mut sum=0f32;
                    for t in 0..4 {
                        let col=(row*13+phase*29+t*37)%k;
                        sum+=activation[row*k+col].to_f32()*decoded(j,col).to_f32();
                    }
                    let expected=bf16::from_f32(sum).to_f32();
                    let index=(row*n+j)*2;
                    let actual=bf16::from_bits(u16::from_le_bytes([bytes[index],bytes[index+1]])).to_f32();
                    let delta=(actual-expected).abs();max_error=max_error.max(delta);
                    assert!(actual.is_finite() && delta<=0.002+0.02*expected.abs(),"pair ({row},{j}) phase{phase}: {actual} vs {expected}");
                }}
                eprintln!("native pair {m}x{n}x{k} phase={phase} max_error={max_error}; changed A/packed/scales PASS");
            }
            ctx.replace_stream().unwrap();
            assert!(graph.as_ref().unwrap().replay().is_err());
            drop(graph);
            assert!(weak.upgrade().is_none());
        }
    }
    #[test]
    #[ignore = "requires a physical MUSA device"]
    fn physical_ineligible_session_has_no_w4_allocation() {
        let ctx=MusaContext::new(0).unwrap();
        let plain=ExecutionSession::with_context_capacity(256,&ctx,false).unwrap();
        assert_eq!(plain.w4_scratch_capacity(),0);
        assert!(plain.w4_buffer(&ctx,2048,16384).is_err());
        let eligible=ExecutionSession::with_context_capacity(256,&ctx,true).unwrap();
        assert_eq!(eligible.w4_scratch_capacity(),W4_SCRATCH_LIMIT);
        assert_eq!(plain.workspace().capacity(),256);
    }
    #[test]
    #[ignore = "requires a physical MUSA device"]
    fn physical_w4_scratch_reuses_and_rejects_other_stream() {
        let ctx = MusaContext::new(0).unwrap();
        let other = MusaContext::new(0).unwrap();
        let session = ExecutionSession::with_w4_capacity(256, &ctx).unwrap();
        let first = session.w4_buffer(&ctx, 32768, 2048).unwrap();
        let second = session.w4_buffer(&ctx, 2048, 16384).unwrap();
        assert_eq!(first.ptr(), second.ptr());
        assert_eq!(session.workspace().used(), 0);
        assert_eq!(first.len(), 134217728);
        assert!(session.w4_buffer(&other, 2048, 16384).is_err());
        ctx.replace_stream().unwrap();
        assert!(session.w4_buffer(&ctx, 2048, 16384).is_err());
    }
}

/// Ping-pong decode: the second stream decodes the next weight of the
/// traversal while the current GEMM runs.
pub(crate) fn w4_pipeline_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("APXINF_W4_PIPE").as_deref() == Ok("1"))
}

/// How many decode slots the prepared session carved out (0 without a session).
pub(crate) fn w4_scratch_slots() -> usize {
    ACTIVE_SESSION.with(|active| {
        let inner = active.get();
        if inner.is_null() { return 0; }
        unsafe { &*inner }.workspace.w4_slots
    })
}

/// The decode scratch for one slot of the ping-pong pair.
pub(crate) fn w4_session_buffer_slot(ctx: &MusaContext,n: usize,k: usize,slot: usize) -> Result<MusaBuffer> {
    ACTIVE_SESSION.with(|active| {
        let inner=active.get();
        if inner.is_null() { return Err(Error::Other("W4 native pair requires prepared session scratch".into())); }
        let workspace=&unsafe { &*inner }.workspace;
        let (storage,identity)=workspace.w4_scratch.as_ref().ok_or_else(||Error::Other("W4 scratch was not allocated before capture".into()))?;
        check_w4_binding(Some(*identity),ctx.scratch_identity())?;
        if storage.device()!=ctx.device_id() { return Err(Error::Other("W4 scratch device mismatch".into())); }
        if slot>=workspace.w4_slots { return Err(Error::Other("W4 scratch slot out of range".into())); }
        let bytes=w4_scratch_bytes(n,k)?;
        let offset=slot*W4_SCRATCH_LIMIT;
        if offset+bytes>storage.len() { return Err(Error::Other("W4 scratch slot out of range".into())); }
        storage.view(offset,bytes).map_err(musa_error)
    })
}

pub(crate) fn w4_session_buffer(ctx: &MusaContext,n: usize,k: usize) -> Result<MusaBuffer> {
    ACTIVE_SESSION.with(|active| {
        let inner=active.get();
        if inner.is_null() { return Err(Error::Other("W4 native pair requires prepared session scratch".into())); }
        let workspace=&unsafe { &*inner }.workspace;
        let (storage,identity)=workspace.w4_scratch.as_ref().ok_or_else(||Error::Other("W4 scratch was not allocated before capture".into()))?;
        check_w4_binding(Some(*identity),ctx.scratch_identity())?;
        if storage.device()!=ctx.device_id() { return Err(Error::Other("W4 scratch device mismatch".into())); }
        storage.view(0,w4_scratch_bytes(n,k)?).map_err(musa_error)
    })
}
