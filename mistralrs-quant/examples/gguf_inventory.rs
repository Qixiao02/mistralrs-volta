use std::{
    fs::File,
    io::{BufWriter, Read, Write},
    num::NonZeroUsize,
    path::PathBuf,
};

use clap::Parser;
use mistralrs_quant::{
    inspect_gguf_archive, inspect_gguf_header, GgufArchive, GgufHeader, GgufInventoryOptions,
};
use serde::Serialize;
use sha2::{Digest, Sha256};

const HASH_BUFFER_BYTES: usize = 1024 * 1024;

#[derive(Parser)]
#[command(about = "Audit GGUF formats and candidate TP cuts without loading a model or CUDA")]
struct Args {
    #[arg(required = true)]
    files: Vec<PathBuf>,
    #[arg(long, default_value = "4")]
    tp_size: NonZeroUsize,
    #[arg(long, default_value_t = 4, conflicts_with = "header_only")]
    q8_sample_blocks: usize,
    #[arg(long, conflicts_with = "header_only")]
    sha256: bool,
    #[arg(long)]
    header_only: bool,
    #[arg(long)]
    output: Option<PathBuf>,
}

#[derive(Serialize)]
struct FileManifest {
    file: String,
    bytes: usize,
    sha256: Option<String>,
    version: String,
    endian: String,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    if let Some(output) = &args.output {
        if output.exists() {
            return Err(format!("output already exists: {}", output.display()).into());
        }
    }
    if args.header_only {
        if args.files.len() != 1 {
            return Err("header-only mode accepts exactly one captured prefix per report".into());
        }
        let bytes = std::fs::read(&args.files[0])?;
        let header = GgufHeader::parse(&bytes)?;
        let inventory = inspect_gguf_header(
            &header,
            GgufInventoryOptions {
                tp_size: args.tp_size.get(),
                q8_sample_blocks: 0,
            },
        )?;
        let report = serde_json::json!({
            "header_file": args.files[0].file_name().unwrap_or_default().to_string_lossy(),
            "captured_prefix_bytes": bytes.len(),
            "header_end": header.header_end(),
            "tensor_data_offset": header.tensor_data_offset()?,
            "captured_prefix_sha256": format!("{:x}", Sha256::digest(&bytes)),
            "weight_data_verified": false,
            "inventory": inventory,
        });
        return write_report(&report, args.output);
    }
    let archive = GgufArchive::open(&args.files)?;
    let inventory = inspect_gguf_archive(
        &archive,
        GgufInventoryOptions {
            tp_size: args.tp_size.get(),
            q8_sample_blocks: args.q8_sample_blocks,
        },
    )?;
    let mut files = Vec::new();
    for shard in archive.shards() {
        let sha256 = if args.sha256 {
            let mut file = File::open(shard.path())?;
            let mut buffer = vec![0; HASH_BUFFER_BYTES];
            let mut hash = Sha256::new();
            loop {
                let bytes = file.read(&mut buffer)?;
                if bytes == 0 {
                    break;
                }
                hash.update(&buffer[..bytes]);
            }
            Some(format!("{:x}", hash.finalize()))
        } else {
            None
        };
        files.push(FileManifest {
            file: shard
                .path()
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned(),
            bytes: shard.file_len(),
            sha256,
            version: format!("{:?}", shard.version()),
            endian: format!("{:?}", shard.endian()),
        });
    }
    let report = serde_json::json!({"files": files, "inventory": inventory});
    write_report(&report, args.output)
}

fn write_report(
    report: &serde_json::Value,
    output: Option<PathBuf>,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut writer: Box<dyn Write> = match output {
        Some(output) => Box::new(BufWriter::new(File::create_new(output)?)),
        None => Box::new(BufWriter::new(std::io::stdout().lock())),
    };
    serde_json::to_writer_pretty(&mut writer, report)?;
    writeln!(writer)?;
    writer.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_distinguishes_headers_and_weight_checks() {
        assert!(Args::try_parse_from(["gguf_inventory", "model.gguf", "--tp-size", "0"]).is_err());
        assert!(
            Args::try_parse_from(["gguf_inventory", "prefix.header", "--header-only"])
                .unwrap()
                .header_only
        );
        assert!(Args::try_parse_from([
            "gguf_inventory",
            "prefix.header",
            "--header-only",
            "--sha256"
        ])
        .is_err());
        assert!(Args::try_parse_from([
            "gguf_inventory",
            "prefix.header",
            "--header-only",
            "--q8-sample-blocks",
            "4"
        ])
        .is_err());
    }

    #[test]
    fn report_output_does_not_replace_existing_data() {
        let directory = tempfile::tempdir().unwrap();
        let output = directory.path().join("inventory.json");
        std::fs::write(&output, "keep").unwrap();
        assert!(write_report(&serde_json::json!({}), Some(output.clone())).is_err());
        assert_eq!(std::fs::read_to_string(output).unwrap(), "keep");
    }
}
