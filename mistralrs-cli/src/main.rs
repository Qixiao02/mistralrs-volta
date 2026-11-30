//! mistralrs-cli - Clean command-line interface for mistral.rs
//!
//! A new CLI design with:
//! - Orthogonal flags (format, adapter, modality are independent)
//! - Unified PagedAttention configuration
//! - Logical argument grouping
//! - Config-file-first support

mod args;
mod commands;
mod config;
#[cfg(test)]
mod docgen;
mod ui;

use anyhow::Result;
use clap::{CommandFactory, Parser};
use clap_complete::generate;

use args::{resolve_model_type, resolve_quantize_model_type, CacheCommand, Cli, Command};
use commands::{
    run_bench, run_cache_delete, run_cache_list, run_doctor, run_from_config, run_interactive,
    run_login, run_quantize, run_server, run_tune, run_uninstall, run_update, run_uqff,
    BenchRunConfig,
};
use mistralrs_core::{initialize_mistralrs_logging, LogVerbosity};

// Tensor ops allocate fresh output buffers constantly; mimalloc removes the page-fault
// churn that dominates small-model CPU inference with the system allocator.
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[tokio::main]
async fn main() -> Result<()> {
    candle_core::utils::init_global_threadpool();
    let cli = Cli::parse();
    // Tensor-parallel workers re-run this binary with the same arguments, so they pick the same mode.
    #[cfg(feature = "v100")]
    if let Some(mode) = cli.global.v100 {
        mistralrs_core::set_v100_enabled(mode == args::V100Mode::On);
    }
    // Workers re-run the same arguments too, so every rank of a stage knows which layers are its own.
    if let Some(stage) = cli.global.pipeline_stage.clone() {
        if let Err(other) = mistralrs_core::set_pipeline_stage(stage) {
            anyhow::bail!("the pipeline stage was already set to something other than {other}");
        }
    }
    // Workers re-run the same arguments, so every rank loads the same share of the model.
    if let Some(options) = cli.global.deepseek41.clone() {
        if let Err(other) = mistralrs_core::set_deepseek41_options(options) {
            anyhow::bail!(
                "the DeepSeek-V4.1 options were already set to something other than {other}"
            );
        }
    }
    if let Some(options) = cli.global.glm5_next.clone() {
        if let Err(other) = mistralrs_core::set_glm5_next_options(options) {
            anyhow::bail!("the GLM-5.3 options were already set to something other than {other}");
        }
    }
    init_tracing(cli.global.verbose);

    match cli.command {
        Command::Serve {
            model_type,
            default_model,
            server,
            runtime,
            agent_options,
            sandbox,
        } => {
            let model_type = resolve_model_type(model_type, default_model)?;
            run_server(
                model_type,
                server,
                runtime,
                agent_options,
                sandbox,
                cli.global,
            )
            .await?;
        }

        Command::Run {
            model_type,
            default_model,
            runtime,
            agent_options,
            sandbox,
            thinking,
            reasoning_effort,
            input,
            image,
            video,
            audio,
            adapter,
        } => {
            let model_type = resolve_model_type(model_type, default_model)?;
            run_interactive(
                model_type,
                runtime,
                agent_options,
                sandbox,
                cli.global,
                thinking,
                reasoning_effort,
                input,
                image,
                video,
                audio,
                adapter,
            )
            .await?;
        }

        Command::Completions { shell } => {
            let mut cmd = Cli::command();
            let name = cmd.get_name().to_string();
            generate(shell, &mut cmd, name, &mut std::io::stdout());
        }

        Command::Quantize {
            model_type,
            default_quantize,
        } => {
            let model_type = resolve_quantize_model_type(model_type, default_quantize)?;
            run_quantize(model_type, cli.global).await?;
        }

        Command::Uqff { command } => {
            run_uqff(command, cli.global).await?;
        }

        Command::FromConfig { file } => {
            run_from_config(file).await?;
        }

        Command::Update { tag } => {
            run_update(tag)?;
        }

        Command::Uninstall { yes } => {
            run_uninstall(yes)?;
        }

        Command::Doctor { json } => {
            run_doctor(json)?;
        }

        Command::Tune {
            model_type,
            default_model,
            profile,
            json,
            emit_config,
        } => {
            let model_type = resolve_model_type(model_type, default_model)?;
            run_tune(model_type, cli.global, profile, json, emit_config).await?;
        }

        Command::Login { token } => {
            run_login(token)?;
        }

        Command::Cache { cmd } => match cmd {
            CacheCommand::List => run_cache_list()?,
            CacheCommand::Delete { model_id } => run_cache_delete(&model_id)?,
        },

        Command::Bench {
            model_type,
            default_model,
            runtime,
            adapter,
            prompt_len,
            gen_len,
            depth,
            iterations,
            warmup,
        } => {
            let model_type = resolve_model_type(model_type, default_model)?;
            run_bench(
                model_type,
                runtime,
                cli.global,
                BenchRunConfig {
                    prompt_lens: prompt_len,
                    gen_len,
                    depths: depth,
                    iterations,
                    warmup,
                    adapter,
                },
            )
            .await?;
        }
    }

    Ok(())
}

fn init_tracing(verbose: u8) {
    initialize_mistralrs_logging(LogVerbosity::from_count(verbose));
}
