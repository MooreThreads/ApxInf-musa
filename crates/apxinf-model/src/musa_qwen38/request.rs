//! Request position ledger for eager hybrid execution.
use apxinf_core::{Error, Result};

/// A begun token or prompt span remains pending until its complete traversal succeeds.
/// Reset the layer caches as well before resetting this ledger.
pub struct RequestState {
    capacity: usize,
    position: usize,
    pending: usize,
}
impl RequestState {
    pub fn new(capacity: usize) -> Result<Self> {
        if capacity == 0 { return Err(Error::Other("request capacity must be positive".into())); }
        Ok(Self { capacity, position: 0, pending: 0 })
    }
    pub fn position(&self) -> usize { self.position }
    pub fn begin(&mut self, position: usize) -> Result<()> {
        self.begin_span(position,1)
    }
    /// Reserve one complete batched traversal before any layer state mutates.
    pub fn begin_span(&mut self,position:usize,tokens:usize)->Result<()> {
        if self.pending!=0 || position!=self.position || tokens==0 || position.checked_add(tokens).filter(|&end|end<=self.capacity).is_none() {
            return Err(Error::Other("request is interrupted, out of order, or exhausted; reset required after execution failure".into()));
        }
        self.pending=tokens;
        Ok(())
    }
    /// Call only after all layers and the output head have succeeded.
    pub fn complete(&mut self) -> Result<()> {
        if self.pending==0 { return Err(Error::Other("no pending token traversal".into())); }
        self.position += self.pending;
        self.pending = 0;
        Ok(())
    }
    pub(super) fn discard_pending(&mut self) {
        self.pending = 0;
    }
    pub fn reset(&mut self) { self.position = 0; self.pending = 0; }
}
