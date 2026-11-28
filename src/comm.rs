//! GUPS communication surface over openshmem-rs — this crate's only
//! communication dependency.
//!
//! openshmem owns everything this file used to hold: the PMIx bootstrap
//! (worker-address / heap-rkey / heap-base exchange), the UCX
//! context/worker/endpoint plumbing, the symmetric-heap table segment
//! (`AllocMode::Allocate`, i.e. `UCP_MEM_MAP_ALLOCATE |
//! UCP_MEM_MAP_SYMMETRIC_RKEY`, selected by
//! `SHMEM_SYMMETRIC_HEAP_ALLOCATE=ucx` which `main` sets before `init()`),
//! and the UCC-backed collectives. What remains here is the GUPS table — a
//! symmetric-heap allocation addressed by byte offset — plus thin wrappers
//! for the two collectives the benchmark uses.
//!
//! There is deliberately no progress entry point: under the OpenSHMEM
//! progress model every library call drives its own completion (the old
//! per-1024-iteration worker drain in `main` is deleted).

use openshmem::coll;
use openshmem::error::Result;
use openshmem::init::my_pe;
use openshmem::rma;
use openshmem::symheap::{self, SymPtr};

/// This PE's segment of the global table, allocated from the symmetric heap.
pub struct Table {
    ptr: SymPtr,
    /// Byte offset of the table from the symmetric heap base. Identical on
    /// every PE, so `peer heap base + offset + index * 8` addresses a peer's
    /// slot — exactly the `remote_table_addrs[peer] + offset * 8` shape the
    /// pre-port CommCtx carried, now computed inside openshmem's RMA layer.
    offset: usize,
    /// Process-local write pointer into the (UCX-allocated) segment, for
    /// direct local init/verify XORs.
    local: *mut u64,
    len: usize,
}

impl Table {
    /// Allocate a `len`-word table segment from the symmetric heap.
    ///
    /// Requires `openshmem::init()` to have completed. Fails with
    /// `Error::Usage("symmetric heap exhausted")` when the heap (sized at
    /// init from `SHMEM_SYMMETRIC_SIZE`) cannot hold the table.
    pub fn alloc(len: usize) -> Result<Table> {
        let bytes = len * std::mem::size_of::<u64>();
        let ptr = symheap::malloc(bytes)?;
        let offset = ptr.offset_from(symheap::heap_base()?)?;
        let local = symheap::malloc_local_ptr(ptr)? as *mut u64;
        Ok(Table {
            ptr,
            offset,
            local,
            len,
        })
    }

    /// The local table as a mutable slice, for direct init/verify access.
    pub fn as_mut_slice(&mut self) -> &mut [u64] {
        // SAFETY: `local` was validated against the registered symmetric
        // heap by `malloc_local_ptr` and stays valid while the library
        // state lives; `len` words were allocated in `alloc`.
        unsafe { std::slice::from_raw_parts_mut(self.local, self.len) }
    }

    /// Atomically XOR `datum` into PE `pe`'s table slot `index` (remote peer;
    /// local updates go through `as_mut_slice` instead).
    ///
    /// Keeps the pre-port per-update completion semantics: the endpoint is
    /// flushed (`quiet_pe`) before returning, so no update can land after a
    /// later barrier completes while verification reads the table. Batching
    /// the flush is a follow-up, not a semantic change.
    ///
    /// The AMO uses the post-semantics family (`atomic_xor_post`). Note the
    /// honest completion story (ucx-rs #234): BOTH families local-complete
    /// inside libucp before returning (`ucp_atomic_post` runs its own
    /// `ucp_rma_wait` since UCX 1.13), and for BOTH the `quiet_pe` below is
    /// the remote completion — SHMEM's lower bound for non-fetch AMOs.
    /// What `post` removes relative to strict `atomic_xor` is the
    /// above-UCX request and the `complete_amo` completion spin, not a
    /// network round trip. The caller-visible contract is unchanged:
    /// `xor_remote` still flushes before returning, so no update can land
    /// after a later barrier completes while verification reads the table.
    pub fn xor_remote(&self, pe: usize, index: usize, datum: u64) {
        let byte_offset = self.offset + index * std::mem::size_of::<u64>();
        if let Err(error) = rma::atomic_xor_post::<u64>(pe, byte_offset, datum) {
            eprintln!("atomic XOR failed on PE {pe} index {index}: {error}");
            return;
        }
        if let Err(error) = rma::quiet_pe(pe) {
            eprintln!("completion flush failed on PE {pe}: {error}");
        }
    }
    /// Atomically add `value` into PE `pe`'s table slot `index` (remote peer).
    ///
    /// Same completion semantics as [`Table::xor_remote`] — post-semantics
    /// AMO (local completion in-call; remote completion at the `quiet_pe`).
    pub fn add_remote(&self, pe: usize, index: usize, value: u64) {
        let byte_offset = self.offset + index * std::mem::size_of::<u64>();
        if let Err(error) = rma::atomic_add_post::<u64>(pe, byte_offset, value) {
            eprintln!("atomic add failed on PE {pe} index {index}: {error}");
            return;
        }
        if let Err(error) = rma::quiet_pe(pe) {
            eprintln!("completion flush failed on PE {pe}: {error}");
        }
    }
}

impl Drop for Table {
    fn drop(&mut self) {
        // Best-effort: `free` only fails after `finalize` (state cleared),
        // where the OS reclaims the segment anyway.
        if let Err(error) = symheap::free(self.ptr) {
            eprintln!("symmetric free failed: {error}");
        }
    }
}

/// Barrier across all PEs (UCC barrier through openshmem's collectives).
pub fn barrier() {
    coll::barrier().expect("OpenSHMEM barrier");
}

/// Rooted SUM reduction of a single u64 onto PE 0 — the verification error
/// total. Only PE 0's return value is meaningful; other PEs get 0.
///
/// Deviation from the port plan (documented in the PR body). The plan
/// called for `coll::reduce::<u64>(Sum, ..)`, but the reduction-op enum
/// comes from the UCC crate, which openshmem does not re-export, so with
/// openshmem as the ONLY dependency gups-rs cannot name the `Sum` variant
/// and `coll::reduce` is out of reach.
/// The protocol instead: every NON-root PE atomically adds its value into
/// PE 0's `slot` (a symmetric scratch allocation) and flushes; after the
/// barrier the slot therefore holds the non-root sum, and the root ADDS ITS
/// OWN value to the read — it never atomic-adds into the slot, which would
/// race with its local read.
pub fn reduce_sum_to_root(slot: &Table, value: u64) -> u64 {
    let root = 0;
    // Ensure PE 0's slot is zeroed (callers zero it at allocation) before
    // any PE adds into it.
    barrier();
    if my_pe().expect("my_pe") as usize != root {
        slot.add_remote(root, 0, value);
    }
    // Adds are complete (`add_remote` flushes), so PE 0 reads the slot and
    // adds its OWN contribution: the root never atomic-adds into the slot
    // (that would race with its own local read), so its value must be
    // summed here. Without this the verification total silently counts
    // only the non-root PEs' errors.
    barrier();
    if my_pe().expect("my_pe") as usize == root {
        // SAFETY: the slot's local pointer was validated against the
        // registered symmetric heap by `malloc_local_ptr` and stays valid
        // while the library state lives; slot 0 was allocated by the caller.
        unsafe {
            let local = symheap::malloc_local_ptr(slot.ptr).expect("local pointer") as *mut u64;
            local.read() + value
        }
    } else {
        0
    }
}

// ── Tests ──

#[cfg(test)]
mod tests {
    use super::*;

    use openshmem::error::Error;
    use openshmem::init::{my_pe, n_pes};

    /// Initialize the OpenSHMEM session for DVM tests.
    ///
    /// Tests run sequentially in one process (`--test-threads=1` under
    /// prterun), and `init` is once-per-process: the first test initializes,
    /// the rest reuse the live session. Never finalized here — re-init after
    /// finalize is unsupported.
    fn shmem_or_live() {
        match openshmem::init::init() {
            Ok(()) => {}
            // Another test already initialized this process; reuse it.
            Err(Error::AlreadyInitialized) => {}
            // Any other failure is fatal: falling through would turn
            // every subsequent my_pe()/n_pes() call into a confusing
            // not-initialized error instead of the real one.
            Err(e) => panic!("openshmem init failed: {e:?}"),
        }
    }

    /// openshmem init works under a launcher and reports valid rank/size.
    ///
    /// #[ignore] — requires a PMIx launcher (prterun) for multi-process
    /// bootstrap, e.g.
    /// `SHMEM_SYMMETRIC_HEAP_ALLOCATE=ucx prterun -np 2 <test binary> -- --ignored --test-threads=1`.
    #[test]
    #[ignore = "requires a PMIx launcher (prterun) for multi-process bootstrap"]
    fn test_create_multiprocess() {
        shmem_or_live();

        let rank = my_pe().expect("my_pe") as usize;
        let size = n_pes().expect("n_pes");
        assert!(rank < size, "rank {rank} must be less than size {size}");
        assert!(size > 0, "size must be positive");
    }

    /// A remote atomic XOR lands in the peer's table slot.
    ///
    /// #[ignore] — requires a PMIx launcher (prterun) with
    /// `SHMEM_SYMMETRIC_HEAP_ALLOCATE=ucx` exported (UCX-allocated shared
    /// segments are what make cross-process atomics reachable on no-RDMA
    /// hosts).
    #[test]
    #[ignore = "requires a PMIx launcher (prterun) with SHMEM_SYMMETRIC_HEAP_ALLOCATE=ucx"]
    fn test_atomic_xor_remote() {
        shmem_or_live();

        let rank = my_pe().expect("my_pe") as usize;
        let size = n_pes().expect("n_pes");
        let mut table = Table::alloc(1).expect("table allocation");
        table.as_mut_slice().fill(0);
        // Every PE must finish its fill before any peer XORs into its
        // slot — otherwise an early incoming XOR is wiped by the local
        // fill and the assert below flakes.
        barrier();

        if size > 1 {
            let peer = (rank + 1) % size;
            table.xor_remote(peer, 0, 0xDEADBEEF);
            // Complete the exchange so the slot this PE received was written.
            barrier();
            let observed = table.as_mut_slice()[0];
            assert_eq!(
                observed, 0xDEADBEEF,
                "remote XOR must land in the peer's slot"
            );
        }
    }

    /// barrier() completes without panicking across all processes.
    ///
    /// #[ignore] — requires a PMIx launcher (prterun) for multi-process setup.
    #[test]
    #[ignore = "requires a PMIx launcher (prterun) for multi-process setup"]
    fn test_barrier_multiprocess() {
        shmem_or_live();

        barrier();
    }

    /// The rooted SUM reduction lands the total on PE 0.
    ///
    /// #[ignore] — requires a PMIx launcher (prterun) for multi-process setup.
    #[test]
    #[ignore = "requires a PMIx launcher (prterun) for multi-process setup"]
    fn test_allreduce_u64_multiprocess() {
        shmem_or_live();

        let rank = my_pe().expect("my_pe") as u64;
        let size = n_pes().expect("n_pes") as u64;
        let mut slot = Table::alloc(1).expect("reduce slot");
        slot.as_mut_slice()[0] = 0;

        // Each rank contributes rank + 1 (NONZERO on the root too, so the
        // test actually proves the root sums its own contribution).
        let result = reduce_sum_to_root(&slot, rank + 1);
        if rank == 0 {
            let expected: u64 = (0..size).map(|r| r + 1).sum();
            assert_eq!(
                result, expected,
                "rooted SUM should equal the sum of (rank + 1) across all ranks"
            );
        } else {
            assert_eq!(result, 0, "non-root PEs have no defined total");
        }
    }

    /// The table allocation reports the requested shape and a usable local
    /// pointer (the array-size invariants the pre-port CommCtx carried).
    ///
    /// #[ignore] — requires a PMIx launcher (prterun) for multi-process setup.
    #[test]
    #[ignore = "requires a PMIx launcher (prterun) for multi-process setup"]
    fn test_commctx_array_sizes() {
        shmem_or_live();

        let words = 1024usize;
        let mut table = Table::alloc(words).expect("table allocation");
        assert_eq!(
            table.as_mut_slice().len(),
            words,
            "local slice length mismatch"
        );
        assert_eq!(
            table.offset % std::mem::size_of::<u64>(),
            0,
            "table offset must be word-aligned"
        );
    }
}
