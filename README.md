# gups-rs

Rust port of the **GUPS** (Giga Updates Per Second / Global Update Performance) benchmark.

**openshmem-rs is the only communication dependency.** It owns the PMIx
bootstrap, the UCX context/worker/endpoint/rkey plumbing, the symmetric heap
(the GUPS table is a `UCP_MEM_MAP_ALLOCATE | UCP_MEM_MAP_SYMMETRIC_RKEY`
segment selected by `SHMEM_SYMMETRIC_HEAP_ALLOCATE=ucx`, which `main` sets
before `openshmem::init()`), and the UCC-backed collectives. `ucx-sys`,
`pmix`, and `ucc` are consumed transitively through openshmem-rs and never
named from this crate.

## Modes

| Mode | Command | Notes |
|------|---------|-------|
| Multi-process | `prterun -np N ./gups-rs` | openshmem RMA atomic XOR on the symmetric-heap table; collectives via openshmem |

The benchmark is multi-process only: it exits with an error unless
`PMIX_RANK` is set (PMIx launcher such as `prterun`).

## Symmetric heap sizing

`openshmem::init()` creates the symmetric heap from the environment before
any PE identity exists. `main` therefore sets, before `init()`:

- `SHMEM_SYMMETRIC_HEAP_ALLOCATE=ucx` — required: the table must live in a
  UCX-allocated shared segment so peers on no-RDMA hosts can reach it
  through sysv/posix (a private-heap registration fails cross-process
  there).
- `SHMEM_SYMMETRIC_SIZE` — sized for the table using the per-PE worst case
  of two PEs (exact at `-np 2`, an `N/2` over-reservation above that;
  untouched pages are not committed). Export it yourself to override, e.g.
  `SHMEM_SYMMETRIC_SIZE=$((TABLE_WORDS / N * 8 + 1048576))`.

## Build

```bash
export PMIX_PREFIX=/path/to/pmix-or-prrte
export UCX_PREFIX=/path/to/ucx      # UCX >= 1.19
export UCC_PREFIX=/path/to/ucc      # UCC 1.9.0
export LD_LIBRARY_PATH=$PMIX_PREFIX/lib:$UCX_PREFIX/lib:$UCC_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}

cargo build --release
```

The sibling checkouts (`../openshmem-rs`, `../ucx-rs`, `../pmix-rs`,
`../ucc-rs`) must sit next to this repo — openshmem-rs path-depends on the
binding crates. Collectives (UCC) are always on: the `collectives` feature is
part of the openshmem dependency.

## Usage

```text
gups-rs [options]
  -t, --table-size SIZE    Table size as power of 2 (default: auto, half of RAM)
  -u, --updates COUNT      Number of updates (default: 4x table size)
  -h, --help               Show help
```

```bash
# Multi-process (example)
prterun -np 2 ./target/release/gups-rs -t 24
```

## Layout

- `src/main.rs` — CLI, symmetric-heap environment, orchestration
- `src/rng.rs` — LFSR
- `src/table.rs` — table + updates
- `src/comm.rs` — GUPS table over the openshmem symmetric heap + collective veneer
- `src/verify.rs` — verification

## License

BSD-style (see `LICENSE`). See [`REVIEW.md`](./REVIEW.md).
