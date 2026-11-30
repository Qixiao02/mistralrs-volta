#[path = "gguf_v100/support.rs"]
mod support;

use clap::Parser;
use sha2::{Digest, Sha256};
use std::{fs::File, io::Write, path::PathBuf};

#[derive(Parser)]
struct Args {
    #[arg(long)]
    smoke: bool,
    #[arg(long)]
    benchmark: bool,
    #[arg(long)]
    q8_raw: Option<PathBuf>,
    #[arg(long, default_value_t = 2560)]
    n: usize,
    #[arg(long, default_value_t = 640)]
    k: usize,
    #[arg(long)]
    output: PathBuf,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let mut output = File::create_new(&args.output)?;
    let mut checks = support::validate(args.smoke)?;
    let mut raw_sha256 = None;
    if let Some(path) = args.q8_raw {
        let bytes = std::fs::read(path)?;
        raw_sha256 = Some(format!("{:x}", Sha256::digest(&bytes)));
        checks.extend(support::validate_raw(&bytes, args.n, args.k)?);
    }
    support::validate_streams_and_graphs()?;
    let benchmarks = if args.benchmark {
        let mut reports = support::benchmark(false)?;
        reports.extend(support::benchmark(true)?);
        reports
    } else {
        Vec::new()
    };
    serde_json::to_writer_pretty(
        &mut output,
        &serde_json::json!({
            "backend":"SM70", "precision":"F16 operands, FP32 accumulation, F16 output", "checks":checks,
            "retained_resource_graph_replays":66, "multi_stream_iterations":16, "raw_weight_sha256":raw_sha256,
            "benchmarks":benchmarks, "iterations":support::ITERATIONS, "abba_pairs":support::PAIRS,
            "full_model_inference":false,
        }),
    )?;
    writeln!(output)?;
    Ok(())
}
