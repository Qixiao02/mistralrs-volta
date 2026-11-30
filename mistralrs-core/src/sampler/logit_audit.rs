use std::{
    path::PathBuf,
    sync::{
        atomic::{AtomicU64, Ordering},
        OnceLock,
    },
};

use candle_core::{Error, Result};
use serde::Deserialize;
use sha2::{Digest, Sha256};

const DIRECTORY_ENV: &str = "MISTRALRS_V100_LOGIT_AUDIT_DIR";
const MAX_RECORDS_ENV: &str = "MISTRALRS_V100_LOGIT_AUDIT_MAX";
const TARGETS_FILE_ENV: &str = "MISTRALRS_V100_LOGIT_AUDIT_TARGETS_FILE";
const DEFAULT_MAX_RECORDS: u64 = 32;
const HISTORY_TAIL_TOKENS: usize = 16;

struct Audit {
    directory: PathBuf,
    max_records: u64,
    counter: AtomicU64,
    rank: usize,
    pid: u32,
    targets_file: Option<PathBuf>,
}

#[derive(Deserialize)]
struct Targets {
    prompt_token_ids_sha256: String,
    token_ids: Vec<u32>,
}

struct RowIdentity<'a> {
    prompt_len: usize,
    counter: u64,
    prompt_hash: &'a str,
    forced_token: Option<u32>,
}

impl Audit {
    fn from_env() -> std::result::Result<Option<Self>, String> {
        let Some(directory) = std::env::var_os(DIRECTORY_ENV).filter(|value| !value.is_empty())
        else {
            return Ok(None);
        };
        let max_records = match std::env::var(MAX_RECORDS_ENV) {
            Ok(value) => value
                .parse::<u64>()
                .map_err(|error| format!("invalid {MAX_RECORDS_ENV}: {error}"))?,
            Err(std::env::VarError::NotPresent) => DEFAULT_MAX_RECORDS,
            Err(error) => return Err(format!("invalid {MAX_RECORDS_ENV}: {error}")),
        };
        Ok(Some(Self {
            directory: directory.into(),
            max_records,
            counter: AtomicU64::new(0),
            rank: crate::distributed::tensor_parallel_rank(),
            pid: std::process::id(),
            targets_file: std::env::var_os(TARGETS_FILE_ENV).map(PathBuf::from),
        }))
    }

    fn forced_token(
        &self,
        prompt_hash: &str,
        generated: usize,
        vocab: usize,
    ) -> Result<Option<u32>> {
        let Some(path) = self.targets_file.as_ref() else {
            return Ok(None);
        };
        let data = std::fs::read(path).map_err(|error| {
            Error::msg(format!(
                "cannot read {TARGETS_FILE_ENV} {}: {error}",
                path.display()
            ))
        })?;
        let targets = serde_json::from_slice::<Option<Targets>>(&data).map_err(|error| {
            Error::msg(format!(
                "invalid {TARGETS_FILE_ENV} {}: {error}",
                path.display()
            ))
        })?;
        let Some(targets) = targets else {
            return Ok(None);
        };
        if targets.prompt_token_ids_sha256 != prompt_hash {
            candle_core::bail!(
                "{TARGETS_FILE_ENV} prompt hash mismatch: expected {}, got {prompt_hash}",
                targets.prompt_token_ids_sha256
            );
        }
        let token = targets.token_ids.get(generated).copied().ok_or_else(|| {
            Error::msg(format!(
                "{TARGETS_FILE_ENV} has no token for generated index {generated}"
            ))
        })?;
        if token as usize >= vocab {
            candle_core::bail!("{TARGETS_FILE_ENV} token {token} exceeds vocabulary {vocab}");
        }
        Ok(Some(token))
    }

    fn record(&self, logits: &mut [f32], context: &[u32], prompt_len: usize) -> Result<()> {
        let counter = self.counter.fetch_add(1, Ordering::Relaxed);
        if counter >= self.max_records && self.targets_file.is_none() {
            return Ok(());
        }
        let prompt_hash = token_hash(&context[..prompt_len.min(context.len())]);
        let forced_token = self.forced_token(
            &prompt_hash,
            context.len().saturating_sub(prompt_len),
            logits.len(),
        )?;
        if counter < self.max_records {
            self.write(
                logits,
                context,
                RowIdentity {
                    prompt_len,
                    counter,
                    prompt_hash: &prompt_hash,
                    forced_token,
                },
            )?;
        }
        if let Some(token) = forced_token {
            logits.fill(f32::NEG_INFINITY);
            logits[token as usize] = 0.0;
        }
        Ok(())
    }

    fn write(&self, logits: &[f32], context: &[u32], identity: RowIdentity<'_>) -> Result<()> {
        let RowIdentity {
            prompt_len,
            counter,
            prompt_hash,
            forced_token,
        } = identity;
        std::fs::create_dir_all(&self.directory).map_err(Error::wrap)?;
        let stem = format!("rank{}-pid{}-sample{counter:06}", self.rank, self.pid);
        let data_file = format!("{stem}.f32");
        let data = logits
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        let metadata = serde_json::json!({
            "schema_version": 1,
            "stage": "cpu_sampler_input_before_penalties",
            "dtype": "F32_LE",
            "rank": self.rank,
            "pid": self.pid,
            "counter": counter,
            "vocab": logits.len(),
            "context_len": context.len(),
            "prompt_len": prompt_len,
            "generated_tokens": context.len().saturating_sub(prompt_len),
            "history_sha256_u32le": token_hash(context),
            "prompt_sha256_u32le": prompt_hash,
            "history_tail_tokens": &context[context.len().saturating_sub(HISTORY_TAIL_TOKENS)..],
            "nonfinite_logits": logits.iter().filter(|value| !value.is_finite()).count(),
            "data_file": data_file,
            "data_bytes": data.len(),
            "data_sha256": format!("{:x}", Sha256::digest(&data)),
            "forced_token_id": forced_token,
        });
        use std::io::Write;

        let mut output =
            std::fs::File::create_new(self.directory.join(&data_file)).map_err(Error::wrap)?;
        output.write_all(&data).map_err(Error::wrap)?;
        let output = std::fs::File::create_new(self.directory.join(format!("{stem}.json")))
            .map_err(Error::wrap)?;
        serde_json::to_writer(output, &metadata).map_err(Error::wrap)
    }
}

fn token_hash(tokens: &[u32]) -> String {
    let mut hash = Sha256::new();
    for token in tokens {
        hash.update(token.to_le_bytes());
    }
    format!("{:x}", hash.finalize())
}

pub(super) fn record(logits: &mut [f32], context: &[u32], prompt_len: usize) -> Result<()> {
    static AUDIT: OnceLock<std::result::Result<Option<Audit>, String>> = OnceLock::new();
    match AUDIT.get_or_init(Audit::from_env) {
        Ok(Some(audit)) => audit.record(logits, context, prompt_len),
        Ok(None) => Ok(()),
        Err(error) => Err(Error::msg(error.clone())),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Barrier};

    use super::*;

    #[test]
    fn concurrent_limit_keeps_one_complete_record() -> Result<()> {
        const THREADS: usize = 8;
        let directory = tempfile::tempdir().map_err(Error::wrap)?;
        let audit = Arc::new(Audit {
            directory: directory.path().join("records"),
            max_records: 1,
            counter: AtomicU64::new(0),
            rank: 3,
            pid: std::process::id(),
            targets_file: None,
        });
        let barrier = Arc::new(Barrier::new(THREADS));
        let threads = (0..THREADS)
            .map(|index| {
                let audit = audit.clone();
                let barrier = barrier.clone();
                std::thread::spawn(move || {
                    barrier.wait();
                    audit.record(&mut [index as f32, -0.0], &[11, 23, index as u32], 2)
                })
            })
            .collect::<Vec<_>>();
        for thread in threads {
            thread.join().expect("audit thread panicked")?;
        }
        let files = std::fs::read_dir(&audit.directory)
            .map_err(Error::wrap)?
            .collect::<std::io::Result<Vec<_>>>()
            .map_err(Error::wrap)?;
        assert_eq!(files.len(), 2);
        let metadata_path = files
            .iter()
            .map(|entry| entry.path())
            .find(|path| {
                path.extension()
                    .is_some_and(|extension| extension == "json")
            })
            .unwrap();
        let metadata: serde_json::Value =
            serde_json::from_slice(&std::fs::read(metadata_path).map_err(Error::wrap)?)
                .map_err(Error::wrap)?;
        assert_eq!(metadata["counter"], 0);
        assert_eq!(metadata["rank"], 3);
        assert_eq!(metadata["vocab"], 2);
        assert_eq!(metadata["prompt_len"], 2);
        assert_eq!(metadata["context_len"], 3);
        assert_eq!(metadata["generated_tokens"], 1);
        let data = std::fs::read(
            audit
                .directory
                .join(metadata["data_file"].as_str().unwrap()),
        )
        .map_err(Error::wrap)?;
        let winner = metadata["history_tail_tokens"][2].as_u64().unwrap() as usize;
        assert!(winner < THREADS);
        assert_eq!(&data[..4], &(winner as f32).to_le_bytes());
        assert_eq!(&data[4..], &(-0.0f32).to_le_bytes());
        assert_eq!(
            metadata["data_sha256"],
            format!("{:x}", Sha256::digest(data))
        );
        std::fs::remove_dir_all(&audit.directory).map_err(Error::wrap)?;
        audit.record(&mut [1.0], &[1], 1)?;
        assert!(!audit.directory.exists());
        Ok(())
    }

    #[test]
    fn targets_are_reread_and_raw_logits_precede_forcing() -> Result<()> {
        let directory = tempfile::tempdir().map_err(Error::wrap)?;
        let targets = directory.path().join("targets.json");
        let audit = Audit {
            directory: directory.path().join("records"),
            max_records: 1,
            counter: AtomicU64::new(0),
            rank: 0,
            pid: std::process::id(),
            targets_file: Some(targets.clone()),
        };
        let prompt = [11, 23];
        let payload = |token_ids: &[u32]| {
            serde_json::to_vec(&serde_json::json!({
                "prompt_token_ids_sha256": token_hash(&prompt),
                "token_ids": token_ids,
            }))
            .map_err(Error::wrap)
        };
        std::fs::write(&targets, payload(&[1, 2])?).map_err(Error::wrap)?;
        let original = [-3.0f32, 1.0, 2.0];
        let mut logits = original;
        audit.record(&mut logits, &prompt, prompt.len())?;
        assert_eq!(logits, [f32::NEG_INFINITY, 0.0, f32::NEG_INFINITY]);
        let stem = format!("rank0-pid{}-sample000000", std::process::id());
        let data =
            std::fs::read(audit.directory.join(format!("{stem}.f32"))).map_err(Error::wrap)?;
        assert_eq!(
            data,
            original
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>()
        );
        let metadata: serde_json::Value = serde_json::from_slice(
            &std::fs::read(audit.directory.join(format!("{stem}.json"))).map_err(Error::wrap)?,
        )
        .map_err(Error::wrap)?;
        assert_eq!(metadata["forced_token_id"], 1);

        std::fs::write(&targets, payload(&[2, 0])?).map_err(Error::wrap)?;
        let mut logits = original;
        audit.record(&mut logits, &[11, 23, 1], prompt.len())?;
        assert_eq!(logits, [0.0, f32::NEG_INFINITY, f32::NEG_INFINITY]);
        assert_eq!(
            std::fs::read_dir(&audit.directory)
                .map_err(Error::wrap)?
                .count(),
            2
        );
        std::fs::write(&targets, b"null").map_err(Error::wrap)?;
        let mut logits = original;
        audit.record(&mut logits, &prompt, prompt.len())?;
        assert_eq!(logits, original);

        std::fs::write(&targets, payload(&[original.len() as u32])?).map_err(Error::wrap)?;
        assert!(audit.record(&mut logits, &prompt, prompt.len()).is_err());
        assert_eq!(logits, original);
        std::fs::write(&targets, payload(&[1])?).map_err(Error::wrap)?;
        assert!(audit
            .record(&mut logits, &[11, 23, 1], prompt.len())
            .is_err());
        assert!(audit.record(&mut logits, &[12, 23], prompt.len()).is_err());
        assert_eq!(logits, original);
        Ok(())
    }
}
