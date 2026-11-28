//! GUPS (Giga UPdates per Second) Benchmark in Rust
//!
//! Replicates the HPC Challenge GUPS benchmark on top of **openshmem-rs**,
//! the crate's only communication dependency. Remote table updates are UCX
//! RMA atomic XORs issued through openshmem's symmetric heap; barriers and
//! the verification reduction ride openshmem's UCC-backed collectives.
//!
//! ## Requirements
//!
//! This benchmark is **multi-process only**. It bootstraps through PMIx, so
//! it must be launched under a PMIx job launcher such as `prterun`. There
//! is no local/single-process mode: remote table updates require a
//! transport that supports remote atomics. Running the binary outside a
//! launcher exits with an error rather than silently benchmarking a local
//! path.
//!
//! The table must live in a **UCX-allocated symmetric-heap segment**
//! (`SHMEM_SYMMETRIC_HEAP_ALLOCATE=ucx`) so peers reach it cross-process on
//! no-RDMA hosts via sysv/posix shared memory; `main` sets this itself
//! before `openshmem::init()`, together with `SHMEM_SYMMETRIC_SIZE` sized
//! for the table (per-PE worst case of two PEs — export
//! `SHMEM_SYMMETRIC_SIZE` yourself to override the reservation).
//!
//! ## Usage
//! ```text
//! prterun -np 2 ./gups-rs
//! ```

mod comm;
mod rng;
mod table;
mod verify;

use std::env;
use std::process;
use std::time::Instant;

use openshmem::init::{my_pe, n_pes};
use rng::{lfsr_step, starts};
use table::{apply_update, init_table};

fn print_usage() {
    eprintln!("Usage: gups-rs [options]");
    eprintln!("  -t, --table-size SIZE    Table size as power of 2 (default: auto, half of RAM)");
    eprintln!("  -u, --updates COUNT      Number of updates (default: 4x table size)");
    eprintln!("  -h, --help               Show help");
}

fn is_power_of_two(n: u64) -> bool {
    n > 0 && (n & (n - 1)) == 0
}

fn log2_floor(n: u64) -> u64 {
    n.trailing_zeros() as u64
}

fn get_total_ram_pages() -> u64 {
    let content = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    for line in content.lines() {
        if line.starts_with("MemTotal:") {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() >= 2
                && let Ok(kb) = parts[1].parse::<u64>()
            {
                return (kb * 1024) / 8;
            }
        }
    }
    (1_000_000_000u64) / 8
}

fn auto_table_size(num_procs: u64) -> u64 {
    let total_elements = get_total_ram_pages();
    let half = total_elements / 2 / num_procs * num_procs;
    let mut size = 1u64;
    while size * 2 <= half {
        size *= 2;
    }
    size
}

/// Extra symmetric-heap room on top of the table, in bytes.
const HEAP_SLACK_BYTES: u64 = 1024 * 1024;

/// Size the symmetric heap for the table, before `openshmem::init()` creates
/// it from `SHMEM_SYMMETRIC_SIZE`.
///
/// The heap is created inside `init()`, before any PE identity exists, and
/// every PE must reserve the same capacity. The table needs
/// `table_size / n_pes * 8` bytes per PE; `n_pes` is not knowable pre-init
/// (PMIx job size is only published after connect), so the reservation uses
/// the per-PE worst case of two PEs — exact at `prterun -np 2`, and an
/// `n_pes / 2` over-reservation above that (untouched pages are not
/// committed). A user-provided `SHMEM_SYMMETRIC_SIZE` always wins.
fn reserve_symmetric_heap(table_size_log: Option<u64>) {
    let table_size = match table_size_log {
        Some(log) => 1u64 << log,
        None => auto_table_size(2),
    };
    let per_pe_worst_case = table_size / 2 * std::mem::size_of::<u64>() as u64;
    let heap_bytes = per_pe_worst_case + HEAP_SLACK_BYTES;
    // SAFETY: single-threaded main before any library state exists.
    unsafe {
        env::set_var(openshmem::symheap::SYMMETRIC_HEAP_ALLOCATE_ENV, "ucx");
        if env::var_os("SHMEM_SYMMETRIC_SIZE").is_none() {
            env::set_var("SHMEM_SYMMETRIC_SIZE", heap_bytes.to_string());
        }
    }
}

/// Multi-process mode: remote table updates via openshmem RMA atomic XOR.
/// PE identity and job size come from openshmem (PMIx under the hood).
fn run_multi(table_size_log: Option<u64>, num_updates_arg: Option<u64>) {
    openshmem::init::init().unwrap_or_else(|error| {
        eprintln!("openshmem init failed: {error:?}");
        eprintln!(
            "gups-rs is multi-process only and must run under a PMIx launcher, \
             e.g. prterun -np 2 ./gups-rs"
        );
        process::exit(1);
    });

    let rank = my_pe().expect("my_pe") as usize;
    let size = n_pes().expect("n_pes");

    if size == 1 {
        eprintln!("OpenSHMEM job size is 1 — nothing to do in multi-process mode.");
        process::exit(1);
    }

    if !is_power_of_two(size as u64) {
        if rank == 0 {
            eprintln!("Number of processes must be a power of 2");
        }
        process::exit(1);
    }

    let log_num_procs = log2_floor(size as u64);

    let table_size = match table_size_log {
        Some(log) => 1u64 << log,
        None => auto_table_size(size as u64),
    };

    let local_table_size = table_size / size as u64;
    let log_table_size = log2_floor(table_size);
    let log_table_local = log_table_size - log_num_procs;
    let global_start = local_table_size * rank as u64;

    let default_updates = 4 * table_size;
    let num_updates: u64 = num_updates_arg.unwrap_or(default_updates);
    let proc_num_updates: i64 = (num_updates / size as u64) as i64;

    // The table is a symmetric-heap allocation (UCX-allocated shared segment
    // under SHMEM_SYMMETRIC_HEAP_ALLOCATE=ucx), so peers reach it via RMA
    // atomics and this PE addresses its own words directly.
    let table_bytes = local_table_size as usize * std::mem::size_of::<u64>();
    let mut table = comm::Table::alloc(local_table_size as usize).unwrap_or_else(|error| {
        eprintln!("symmetric table allocation of {table_bytes} bytes failed: {error}");
        eprintln!(
            "The symmetric heap is sized at init from SHMEM_SYMMETRIC_SIZE; \
             export a larger value (or pass -t) before prterun."
        );
        process::exit(1);
    });
    init_table(table.as_mut_slice(), global_start);

    // Symmetric scratch slot for the rooted verification-error reduction
    // (allocated in the same order on every PE, so the offsets match).
    let mut reduce_slot = comm::Table::alloc(1).unwrap_or_else(|error| {
        eprintln!("symmetric reduce-slot allocation failed: {error}");
        process::exit(1);
    });
    reduce_slot.as_mut_slice()[0] = 0;

    if rank == 0 {
        println!("Running on {} processors (PowerofTwo)", size);
        println!(
            "Total Main table size = 2^{} = {} words",
            log_table_size, table_size
        );
        println!(
            "PE Main table size = 2^{} = {} words/PE",
            log_table_local, local_table_size
        );
        println!(
            "Default number of updates (RECOMMENDED) = {}",
            default_updates
        );
    }

    // Barrier to ensure all connections and heap exchanges are ready
    comm::barrier();

    // WARMUP PHASE (fix for issue #10 and #13):
    // Perform a warmup set of updates before the timed loop to:
    // 1. Avoid first-touch / registration cost contaminating results
    // 2. Allow lazy connection setup to complete
    // 3. Warm up CPU caches and frequency scaling
    let warmup_iterations = std::cmp::min(num_updates / 10, 1000);
    if rank == 0 {
        eprintln!(
            "[gups-rs] WARMUP: performing {} warmup updates...",
            warmup_iterations
        );
    }
    let mut warmup_ran = starts(4 * global_start) as i64;
    let local_mask = local_table_size - 1;
    let proc_mask = size as i64 - 1;

    for _iteration in 0..warmup_iterations {
        warmup_ran = lfsr_step(warmup_ran);
        let remote_proc = ((warmup_ran >> log_table_local) & proc_mask) as usize;
        let datum = warmup_ran as u64;

        if remote_proc == rank {
            apply_update(table.as_mut_slice(), datum, local_mask);
        } else {
            let target_offset = (datum & local_mask) as usize;
            table.xor_remote(remote_proc, target_offset, datum);
        }
    }
    // Barrier to ensure warmup completes
    comm::barrier();
    if rank == 0 {
        eprintln!("[gups-rs] WARMUP: done");
    }

    // Initialize RNG for timed phase
    let mut ran = starts(4 * global_start) as i64;

    // Timed update phase. No periodic progress drain: under the OpenSHMEM
    // progress model every library call drives its own completion, so
    // nothing is left outstanding between iterations.
    let start = Instant::now();
    eprintln!(
        "[gups-rs] STEP: update loop start, {} iters",
        proc_num_updates
    );

    for _iteration in 0..proc_num_updates {
        ran = lfsr_step(ran);
        let remote_proc = ((ran >> log_table_local) & proc_mask) as usize;
        let datum = ran as u64;

        if remote_proc == rank {
            // Local update — direct XOR
            apply_update(table.as_mut_slice(), datum, local_mask);
        } else {
            // Remote update — RMA atomic XOR on peer's table
            let target_offset = (datum & local_mask) as usize;
            table.xor_remote(remote_proc, target_offset, datum);
        }
    }

    eprintln!("[gups-rs] STEP: update loop done");

    let elapsed = start.elapsed();
    let real_time = elapsed.as_secs_f64();

    // Barrier before reporting
    comm::barrier();

    if rank == 0 {
        let gups = (num_updates as f64 * 1e-9) / real_time;
        let gups_per_pe = gups / size as f64;

        println!("Real time used = {:.6} seconds", real_time);
        println!("{:.9} Billion(10^9) Updates    per second [GUP/s]", gups);
        println!(
            "{:.9} Billion(10^9) Updates/PE per second [GUP/s]",
            gups_per_pe
        );
    }

    // Verification phase
    comm::barrier();

    let verify_start = Instant::now();
    let errors = verify::verify_table(
        table.as_mut_slice(),
        local_table_size,
        global_start,
        size as u64,
        log_num_procs,
        log_table_size,
        proc_num_updates,
        rank as u64,
    );
    let verify_elapsed = Instant::now().duration_since(verify_start).as_secs_f64();

    // Collect total errors on PE 0 (rooted SUM; see comm::reduce_sum_to_root).
    let total_errors: u64 = comm::reduce_sum_to_root(&reduce_slot, errors);

    comm::barrier();

    if rank == 0 {
        let status = if total_errors as f64 <= 0.01 * table_size as f64 {
            "passed"
        } else {
            "failed"
        };

        println!(
            "Verification:  Real time used = {:.6} seconds",
            verify_elapsed
        );
        println!(
            "Found {} errors in {} locations ({}).",
            total_errors, table_size, status
        );
    }

    drop(table);
    drop(reduce_slot);
    let _ = openshmem::init::finalize();
}

fn main() {
    let args: Vec<String> = env::args().collect();

    let mut table_size_log: Option<u64> = None;
    let mut num_updates_arg: Option<u64> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-t" | "--table-size" => {
                i += 1;
                if i < args.len() {
                    table_size_log = Some(args[i].parse().unwrap_or_else(|_| {
                        eprintln!("Invalid table size: {}", args[i]);
                        process::exit(1);
                    }));
                }
            }
            "-u" | "--updates" => {
                i += 1;
                if i < args.len() {
                    num_updates_arg = Some(args[i].parse().unwrap_or_else(|_| {
                        eprintln!("Invalid update count: {}", args[i]);
                        process::exit(1);
                    }));
                }
            }
            "-h" | "--help" => {
                print_usage();
                process::exit(0);
            }
            other => {
                eprintln!("Unknown option: {}", other);
                print_usage();
                process::exit(1);
            }
        }
        i += 1;
    }

    // Multi-process only: there is no local fallback. If we are not under a PMIx
    // launcher, fail loudly instead of silently benchmarking a local path.
    if env::var("PMIX_RANK").is_err() {
        eprintln!("gups-rs must be launched under a PMIx launcher (e.g. prterun -np 2 ./gups-rs).");
        eprintln!("PMIX_RANK is not set, so no job rank could be determined.");
        process::exit(1);
    }

    reserve_symmetric_heap(table_size_log);
    run_multi(table_size_log, num_updates_arg);
}
