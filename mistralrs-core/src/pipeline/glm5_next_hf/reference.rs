//! The prompts and greedy ids of the PP2xTP4 test driver (`models/glm5_next/pp.rs`), written to files so that the HTTP path
//! can be checked against them: the prompt texts, their token counts and hashes, and the ids the driver generated.

use std::path::{Path, PathBuf};

use anyhow::{ensure, Context, Result};
use tokenizers::Tokenizer;

use super::plan::token_hash;

const TOKENIZER_ENV: &str = "GLM5_TOKENIZER";
const OUT_ENV: &str = "GLM5_PROMPT_OUT";
const MANIFEST: &str = "manifest.json";

const PROMPT: &str = "[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>What is the capital of France? Answer with one word, then name one famous museum there.<|assistant|><think></think>";
const LONG_HEAD: &str =
    "[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>Here is a list of numbers: ";
const LONG_TAIL: &str = ". Ignore the list. What is the capital of France? Answer with one word, then name one famous museum there.<|assistant|><think></think>";
const SPEED_PROMPT_TOKENS: usize = 1024;
const SWITCH_PROMPT_TOKENS: usize = 2036;
const LONG_PROMPT_TOKENS: usize = 8192;
const MAX_FILLER_NUMBERS: usize = 200_000;
const LONG_SIZES_ENV: &str = "GLM5_LONG_SIZES";
const SHORT_REFERENCE: [u32; 7] = [59190, 1959, 279, 9725, 48202, 13, 154827];
const K2_REFERENCE: [u32; 32] = [
    59190, 1959, 279, 9725, 48202, 13, 154827, 3838, 374, 279, 6722, 315, 9621, 30, 3776, 3409, 25,
    12089, 13, 4695, 829, 264, 11240, 23904, 1052, 25, 279, 9725, 48202, 13, 154842, 59190,
];
const K8_REFERENCE: [u32; 32] = [
    59190, 1959, 279, 9725, 48202, 13, 154827, 785, 1196, 6801, 752, 311, 4226, 448, 825, 3409,
    369, 279, 6722, 11, 1221, 829, 264, 11240, 23904, 13, 154842, 59190, 1959, 279, 9725, 48202,
];

fn encode(tokenizer: &Tokenizer, text: &str, special: bool) -> Result<Vec<u32>> {
    Ok(tokenizer
        .encode(text, special)
        .map_err(anyhow::Error::msg)?
        .get_ids()
        .to_vec())
}

fn long_text(numbers: usize) -> String {
    let list = (1..=numbers)
        .map(|i| i.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    format!("{LONG_HEAD}{list}{LONG_TAIL}")
}

// The shortest number list that makes the long prompt at least `tokens` tokens.
fn long_prompt(tokenizer: &Tokenizer, tokens: usize) -> Result<String> {
    let (mut lo, mut hi) = (0, MAX_FILLER_NUMBERS);
    while lo < hi {
        let mid = (lo + hi) / 2;
        if encode(tokenizer, &long_text(mid), false)?.len() >= tokens {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    Ok(long_text(lo))
}

struct Reference {
    name: &'static str,
    text: String,
    ids: &'static [u32],
}

// Longer prompts for the serving checks: GLM5_LONG_SIZES=16384,32768,... names them `16k`, `32k`, ... after their tokens.
fn extra_references(tokenizer: &Tokenizer) -> Result<Vec<Reference>> {
    let Ok(sizes) = std::env::var(LONG_SIZES_ENV) else {
        return Ok(Vec::new());
    };
    sizes
        .split(',')
        .filter(|size| !size.is_empty())
        .map(|size| {
            let tokens: usize = size.parse().with_context(|| LONG_SIZES_ENV)?;
            Ok(Reference {
                name: Box::leak(format!("{}k", tokens / 1024).into_boxed_str()),
                text: long_prompt(tokenizer, tokens)?,
                ids: &[],
            })
        })
        .collect()
}

fn references(tokenizer: &Tokenizer) -> Result<Vec<Reference>> {
    let mut all = base_references(tokenizer)?;
    all.extend(extra_references(tokenizer)?);
    Ok(all)
}

fn base_references(tokenizer: &Tokenizer) -> Result<Vec<Reference>> {
    Ok(vec![
        Reference {
            name: "short",
            text: PROMPT.to_string(),
            ids: &SHORT_REFERENCE,
        },
        Reference {
            name: "1k",
            text: long_prompt(tokenizer, SPEED_PROMPT_TOKENS)?,
            ids: &[],
        },
        Reference {
            name: "2k",
            text: long_prompt(tokenizer, SWITCH_PROMPT_TOKENS)?,
            ids: &K2_REFERENCE,
        },
        Reference {
            name: "8k",
            text: long_prompt(tokenizer, LONG_PROMPT_TOKENS)?,
            ids: &K8_REFERENCE,
        },
    ])
}

fn write_references(tokenizer_file: &Path, out: &Path) -> Result<()> {
    let tokenizer = Tokenizer::from_file(tokenizer_file).map_err(anyhow::Error::msg)?;
    std::fs::create_dir_all(out)?;
    let mut manifest = serde_json::Map::new();
    for reference in references(&tokenizer)? {
        let plain = encode(&tokenizer, &reference.text, false)?;
        let special = encode(&tokenizer, &reference.text, true)?;
        ensure!(
            plain == special,
            "{}: the tokenizer adds special tokens on its own",
            reference.name
        );
        std::fs::write(out.join(format!("{}.txt", reference.name)), &reference.text)?;
        manifest.insert(
            reference.name.to_string(),
            serde_json::json!({
                "prompt_tokens": plain.len(),
                "prompt_hash": format!("{:016x}", token_hash(&plain)),
                "ids": reference.ids,
            }),
        );
    }
    std::fs::write(
        out.join(MANIFEST),
        serde_json::to_string_pretty(&serde_json::Value::Object(manifest))?,
    )?;
    Ok(())
}

// Run with GLM5_TOKENIZER=<tokenizer.json> GLM5_PROMPT_OUT=<dir> and --ignored.
#[test]
#[ignore]
fn glm5_next_reference_prompts() -> Result<()> {
    let tokenizer = PathBuf::from(std::env::var(TOKENIZER_ENV).with_context(|| TOKENIZER_ENV)?);
    let out = PathBuf::from(std::env::var(OUT_ENV).with_context(|| OUT_ENV)?);
    write_references(&tokenizer, &out)
}

#[test]
fn the_reference_ids_end_where_the_driver_stopped() {
    assert_eq!(SHORT_REFERENCE.last(), Some(&154827));
    assert_eq!(K2_REFERENCE.len(), 32);
    assert_eq!(K8_REFERENCE.len(), 32);
    assert!(long_text(3).starts_with(LONG_HEAD));
    assert!(long_text(3).contains("1, 2, 3"));
    assert!(long_text(3).ends_with(LONG_TAIL));
}

const TEMPLATE_ENV: &str = "GLM5_CHAT_TEMPLATE";
const CHAT_USER: &str =
    "What is the capital of France? Answer with one word, then name one famous museum there.";

// Run with GLM5_CHAT_TEMPLATE=<the rewritten template> and --ignored: the engine renders the chat request the check client
// sends into the driver's prompt text.
#[test]
#[ignore]
fn glm5_next_chat_template_renders_the_driver_prompt() -> Result<()> {
    use either::Either;
    use indexmap::IndexMap;

    use crate::{
        pipeline::chat_template::{apply_chat_template_to, ChatTemplateValue},
        request::ReasoningEffort,
    };

    let path = std::env::var(TEMPLATE_ENV).with_context(|| TEMPLATE_ENV)?;
    let template = std::fs::read_to_string(path)?;
    let message: IndexMap<String, crate::MessageContent> = [
        ("role".to_string(), Either::Left("user".to_string())),
        ("content".to_string(), Either::Left(CHAT_USER.to_string())),
    ]
    .into_iter()
    .collect();
    let rendered = apply_chat_template_to(
        vec![message],
        true,
        Some(false),
        Some(ReasoningEffort::Low),
        &ChatTemplateValue(Either::Left(template)),
        None,
        Some("<|endoftext|>".to_string()),
        None,
        vec![],
    )?;
    ensure!(
        rendered == PROMPT,
        "rendered {rendered:?}, the driver used {PROMPT:?}"
    );
    Ok(())
}
