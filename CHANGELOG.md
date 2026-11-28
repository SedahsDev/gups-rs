# Changelog

## 0.1.0

- Path dep fix: `ucx-sys` → `../ucx-rs`
- Portable `.cargo` config (no machine rpaths)
- Initial README / LICENSE

## Unreleased

- openshmem-rs is the sole communication dependency (`ucx-sys`, `pmix`,
  `ucc`, `libc` direct deps dropped; the `ucc` cargo feature is gone).
- `src/oob.rs` deleted (openshmem ships a hardened PMIx OOB for UCC).
- `src/comm.rs` rewritten (~780 → ~230 lines incl. tests): the table is a
  symmetric-heap allocation (`AllocMode::Allocate` via
  `SHMEM_SYMMETRIC_HEAP_ALLOCATE=ucx`, set by `main` before init);
  remote updates are `rma::atomic_xor::<u64>` + `rma::quiet_pe`; barrier
  and the verification reduction rides `coll::barrier` plus a rooted sum (symmetric scratch slot + `atomic_add` to PE 0 — see PR body).
- `src/main.rs` probe block replaced by `openshmem::init()` / `my_pe` /
  `n_pes`; the per-1024-iteration progress drain is deleted (OpenSHMEM
  progress model — every call self-progresses).
