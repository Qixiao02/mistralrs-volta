//! Image placeholder expansion (as `prepare_vl_inputs` does it) and the per-position masks for the language model.

use candle_core::{bail, Result};

use super::image_processor::{ImageTokenKind, TokenLayout};

/// `image_token_id` of the official config.
pub const IMAGE_TOKEN_ID: u32 = 129_264;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageSpan {
    pub start: usize,
    pub layout: TokenLayout,
}

impl ImageSpan {
    pub fn end(&self) -> usize {
        self.start + self.layout.n_tokens()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpandedPrompt {
    pub tokens: Vec<u32>,
    pub spans: Vec<ImageSpan>,
}

impl ExpandedPrompt {
    /// Kind of every position, `None` for text.
    pub fn token_kinds(&self) -> Vec<Option<ImageTokenKind>> {
        let mut kinds = vec![None; self.tokens.len()];
        for span in &self.spans {
            for (offset, kind) in span.layout.kinds().enumerate() {
                kinds[span.start + offset] = Some(kind);
            }
        }
        kinds
    }

    /// True inside any image span, delimiters included. These positions use the image routing bias and take no Engram
    /// n-gram or contribution.
    pub fn image_mask(&self) -> Vec<bool> {
        let mut mask = vec![false; self.tokens.len()];
        for span in &self.spans {
            mask[span.start..span.end()].fill(true);
        }
        mask
    }

    /// Image spans are encoded and written once, with the first prefill chunk.
    pub fn check_first_chunk(&self, chunk_len: usize) -> Result<()> {
        for span in &self.spans {
            if span.end() > chunk_len {
                bail!(
                    "image span {}..{} does not fit the first prefill chunk of {chunk_len} tokens",
                    span.start,
                    span.end()
                );
            }
        }
        Ok(())
    }
}

/// Replaces each `image_token_id` in `tokens` with its image span; `layouts` are in placeholder order.
pub fn expand_image_placeholders(
    tokens: &[u32],
    image_token_id: u32,
    layouts: &[TokenLayout],
) -> Result<ExpandedPrompt> {
    let placeholders = tokens.iter().filter(|t| **t == image_token_id).count();
    if placeholders != layouts.len() {
        bail!(
            "found {placeholders} image tokens but got {} images",
            layouts.len()
        );
    }
    let mut expanded = Vec::with_capacity(tokens.len());
    let mut spans = Vec::with_capacity(layouts.len());
    let mut layouts = layouts.iter();
    for &token in tokens {
        if token != image_token_id {
            expanded.push(token);
            continue;
        }
        let layout = *layouts.next().expect("placeholder count checked");
        spans.push(ImageSpan {
            start: expanded.len(),
            layout,
        });
        expanded.resize(expanded.len() + layout.n_tokens(), image_token_id);
    }
    Ok(ExpandedPrompt {
        tokens: expanded,
        spans,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEXT_A: u32 = 11;
    const TEXT_B: u32 = 22;

    #[test]
    fn placeholders_expand_in_order() {
        let layouts = [
            TokenLayout { rows: 1, cols: 2 },
            TokenLayout { rows: 2, cols: 1 },
        ];
        let prompt = [TEXT_A, IMAGE_TOKEN_ID, TEXT_B, IMAGE_TOKEN_ID, TEXT_A];
        let out = expand_image_placeholders(&prompt, IMAGE_TOKEN_ID, &layouts).unwrap();
        // 1 text + 5 + 1 text + 6 + 1 text
        assert_eq!(out.tokens.len(), 14);
        assert_eq!(
            out.spans,
            [
                ImageSpan {
                    start: 1,
                    layout: layouts[0]
                },
                ImageSpan {
                    start: 7,
                    layout: layouts[1]
                }
            ]
        );
        let mask = out.image_mask();
        assert_eq!(mask.iter().filter(|m| **m).count(), 11);
        assert!(!mask[0] && !mask[6] && !mask[13]);
        let kinds = out.token_kinds();
        assert_eq!(kinds[0], None);
        assert_eq!(kinds[1], Some(ImageTokenKind::Start));
        assert_eq!(kinds[4], Some(ImageTokenKind::NewLine));
        assert_eq!(kinds[5], Some(ImageTokenKind::End));
        assert_eq!(kinds[12], Some(ImageTokenKind::End));
        assert!(out.spans.iter().all(|s| out.tokens[s.start..s.end()]
            .iter()
            .all(|t| *t == IMAGE_TOKEN_ID)));
    }

    #[test]
    fn placeholder_and_image_counts_must_agree() {
        let layout = TokenLayout { rows: 1, cols: 1 };
        assert!(expand_image_placeholders(&[IMAGE_TOKEN_ID], IMAGE_TOKEN_ID, &[]).is_err());
        assert!(expand_image_placeholders(&[TEXT_A], IMAGE_TOKEN_ID, &[layout]).is_err());
        let text_only = expand_image_placeholders(&[TEXT_A, TEXT_B], IMAGE_TOKEN_ID, &[]).unwrap();
        assert!(text_only.spans.is_empty());
        assert!(text_only.image_mask().iter().all(|m| !m));
    }

    #[test]
    fn spans_must_fit_the_first_chunk() {
        let layout = TokenLayout { rows: 2, cols: 2 };
        let out = expand_image_placeholders(&[TEXT_A, IMAGE_TOKEN_ID], IMAGE_TOKEN_ID, &[layout])
            .unwrap();
        assert_eq!(out.spans[0].end(), 1 + layout.n_tokens());
        assert!(out.check_first_chunk(out.tokens.len()).is_ok());
        assert!(out.check_first_chunk(out.tokens.len() - 1).is_err());
    }
}
