//! inkling-rt library: the pieces of the serving process. `main.rs` is the command-line driver.
pub mod arena;
pub mod cuda;
pub mod engine;
pub mod fwd;
pub mod tf;
pub mod kernels;
#[cfg(feature = "joint-fp8")]
mod joint_kv_scan;
pub mod kv;
pub mod kvrun;
pub mod kvtest;
pub mod mem;
pub mod loader;
pub mod model;
// task engine-start-time: start-time quantized weights stored once in the workspace
pub mod quant_cache;
pub mod safetensors;
pub mod session;
pub mod session_image;
pub mod util;
pub mod width_ctl;
#[cfg(feature = "dspark")]
pub mod dspark_readout;
pub mod residency;
pub mod oracle;
#[cfg(feature = "dspark")]
pub mod dspark_context;
#[cfg(feature = "dspark")]
pub mod dspark_query;
#[cfg(feature = "dspark")]
pub mod dspark_verify;
#[cfg(feature = "dspark")]
pub mod dflash2;
#[cfg(feature = "dspark")]
pub mod spec_loop;
// task copy-proposer-e2e: suffix-match copy proposal (one-hot q through the existing verifier)
pub mod copy_prop;
#[cfg(feature = "far-repair")]
pub mod far_repair;
pub mod prefill_far4;
