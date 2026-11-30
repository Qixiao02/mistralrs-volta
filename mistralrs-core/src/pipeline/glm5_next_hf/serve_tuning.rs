//! Switches of the GLM-5.3 serving path, given in the same `key=value,...` spec as the loader options.

use std::{fmt, num::NonZeroUsize, str::FromStr};

pub use crate::models::glm5_next::pld::{PldMode, PLD_KEY};
use crate::models::glm5_next::tuning::TuningPreset;

pub const LOOKAHEAD_KEY: &str = "lookahead";
pub const STATE_REUSE_KEY: &str = "state_reuse";
pub const RESERVE_KEY: &str = "reserve";
pub const GROW_KEY: &str = "grow";
pub const PROMPT_IDS_KEY: &str = "prompt_ids";

pub const SERVE_TUNING_KEYS: [&str; 6] = [
    LOOKAHEAD_KEY,
    STATE_REUSE_KEY,
    RESERVE_KEY,
    GROW_KEY,
    PROMPT_IDS_KEY,
    PLD_KEY,
];

/// Generation positions reserved for a request that names no `max_tokens`.
pub const DEFAULT_RESERVE_TOKENS: usize = 4096;
/// Generation positions reserved when dynamic state growth is unavailable and no explicit `reserve=` was set.
pub const DRAFTER_DEFAULT_RESERVE_TOKENS: usize = 65_536;

const ON: &str = "on";
const OFF: &str = "off";
const RESERVE_MAX: &str = "max";
const PROMPT_IDS_LOCAL: &str = "local";
const PROMPT_IDS_REPLICATED: &str = "replicated";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Glm5NextSwitch {
    #[default]
    On,
    Off,
}

impl Glm5NextSwitch {
    pub const fn is_on(self) -> bool {
        matches!(self, Self::On)
    }

    fn parse(key: &'static str, raw: &str) -> Result<Self, String> {
        match raw.trim() {
            ON => Ok(Self::On),
            OFF => Ok(Self::Off),
            other => Err(format!(
                "GLM-5.3 option `{key}` takes on or off, got `{other}`"
            )),
        }
    }
}

impl fmt::Display for Glm5NextSwitch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(if self.is_on() { ON } else { OFF })
    }
}

/// KV positions a request that names no `max_tokens` reserves for its generation when it is admitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Glm5NextReserve {
    /// Everything up to the model length, so the state never has to grow.
    Max,
    /// This many positions past the prompt; the state grows when the generation outruns them.
    Tokens(NonZeroUsize),
}

impl Default for Glm5NextReserve {
    fn default() -> Self {
        Self::Tokens(NonZeroUsize::new(DEFAULT_RESERVE_TOKENS).expect("the default is positive"))
    }
}

impl FromStr for Glm5NextReserve {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim() {
            RESERVE_MAX => Ok(Self::Max),
            other => other
                .parse::<usize>()
                .ok()
                .and_then(NonZeroUsize::new)
                .map(Self::Tokens)
                .ok_or_else(|| {
                    format!(
                        "GLM-5.3 option `{RESERVE_KEY}` takes max or a positive number of positions, got `{other}`"
                    )
                }),
        }
    }
}

impl fmt::Display for Glm5NextReserve {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Max => f.write_str(RESERVE_MAX),
            Self::Tokens(tokens) => write!(f, "{tokens}"),
        }
    }
}

/// Which ranks of the model render and tokenize a request's prompt.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Glm5NextPromptIds {
    /// Every rank, each when the step that admits the request reaches it.
    Local,
    /// The first rank only; it sends the tokens to its workers and to the next stage.
    #[default]
    Replicated,
}

impl FromStr for Glm5NextPromptIds {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim() {
            PROMPT_IDS_LOCAL => Ok(Self::Local),
            PROMPT_IDS_REPLICATED => Ok(Self::Replicated),
            other => Err(format!(
                "GLM-5.3 option `{PROMPT_IDS_KEY}` takes local or replicated, got `{other}`"
            )),
        }
    }
}

impl fmt::Display for Glm5NextPromptIds {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Local => PROMPT_IDS_LOCAL,
            Self::Replicated => PROMPT_IDS_REPLICATED,
        })
    }
}

/// The serving switches of one process; every process of the model must hold the same value.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Glm5NextServeTuning {
    /// The first stage runs a prompt's next chunk behind a decode step instead of idling until the step is sampled.
    pub lookahead: Glm5NextSwitch,
    /// A finished sequence's state and decode graphs go to the next sequence that fits them.
    pub state_reuse: Glm5NextSwitch,
    pub reserve: Glm5NextReserve,
    /// A state that runs out of reserved positions takes more from the pool instead of ending the sequence.
    pub grow: Glm5NextSwitch,
    pub prompt_ids: Glm5NextPromptIds,
    pub pld: PldMode,
}

impl Glm5NextServeTuning {
    pub const BASELINE: Self = Self {
        lookahead: Glm5NextSwitch::Off,
        state_reuse: Glm5NextSwitch::Off,
        reserve: Glm5NextReserve::Max,
        grow: Glm5NextSwitch::Off,
        prompt_ids: Glm5NextPromptIds::Local,
        pld: PldMode::Off,
    };

    /// The canonical name of `key` if it is one of the serving keys.
    pub fn key(key: &str) -> Option<&'static str> {
        SERVE_TUNING_KEYS.into_iter().find(|known| *known == key)
    }

    pub fn preset(preset: TuningPreset) -> Self {
        match preset {
            TuningPreset::Default => Self::default(),
            TuningPreset::Baseline => Self::BASELINE,
        }
    }

    pub fn with_ungrowable_floor(mut self) -> Self {
        if let Glm5NextReserve::Tokens(tokens) = self.reserve {
            if tokens.get() == DEFAULT_RESERVE_TOKENS {
                self.reserve = Glm5NextReserve::Tokens(
                    NonZeroUsize::new(DRAFTER_DEFAULT_RESERVE_TOKENS)
                        .expect("the floor is positive"),
                );
            }
        }
        self
    }

    pub fn apply(&mut self, key: &str, value: &str) -> Result<(), String> {
        match key {
            LOOKAHEAD_KEY => self.lookahead = Glm5NextSwitch::parse(LOOKAHEAD_KEY, value)?,
            STATE_REUSE_KEY => self.state_reuse = Glm5NextSwitch::parse(STATE_REUSE_KEY, value)?,
            RESERVE_KEY => self.reserve = value.parse()?,
            GROW_KEY => self.grow = Glm5NextSwitch::parse(GROW_KEY, value)?,
            PROMPT_IDS_KEY => self.prompt_ids = value.parse()?,
            PLD_KEY => self.pld = value.parse()?,
            other => return Err(format!("unknown GLM-5.3 serving key `{other}`")),
        }
        Ok(())
    }
}

impl fmt::Display for Glm5NextServeTuning {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{LOOKAHEAD_KEY}={},{STATE_REUSE_KEY}={},{RESERVE_KEY}={},{GROW_KEY}={},{PROMPT_IDS_KEY}={},{PLD_KEY}={}",
            self.lookahead, self.state_reuse, self.reserve, self.grow, self.prompt_ids, self.pld
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parsed(pairs: &[(&str, &str)]) -> Result<Glm5NextServeTuning, String> {
        let mut tuning = Glm5NextServeTuning::default();
        for (key, value) in pairs {
            tuning.apply(key, value)?;
        }
        Ok(tuning)
    }

    #[test]
    fn the_defaults_look_ahead_reuse_states_and_reserve_a_bounded_generation() {
        let tuning = Glm5NextServeTuning::default();
        assert!(tuning.lookahead.is_on());
        assert!(tuning.state_reuse.is_on());
        assert!(tuning.grow.is_on());
        assert_eq!(tuning.prompt_ids, Glm5NextPromptIds::Replicated);
        assert_eq!(tuning.pld, PldMode::Auto);
        assert_eq!(
            tuning.reserve,
            Glm5NextReserve::Tokens(NonZeroUsize::new(DEFAULT_RESERVE_TOKENS).unwrap())
        );
    }

    #[test]
    fn every_key_applies_and_prints_back() {
        let tuning = parsed(&[
            (LOOKAHEAD_KEY, "off"),
            (STATE_REUSE_KEY, "off"),
            (RESERVE_KEY, "max"),
            (GROW_KEY, "off"),
            (PROMPT_IDS_KEY, "local"),
            (PLD_KEY, "off"),
        ])
        .unwrap();
        assert_eq!(tuning, Glm5NextServeTuning::BASELINE);
        assert_eq!(
            tuning.to_string(),
            "lookahead=off,state_reuse=off,reserve=max,grow=off,prompt_ids=local,pld=off"
        );
        assert_eq!(
            Glm5NextServeTuning::default().to_string(),
            "lookahead=on,state_reuse=on,reserve=4096,grow=on,prompt_ids=replicated,pld=auto"
        );
        let local = parsed(&[(PROMPT_IDS_KEY, "local"), (PLD_KEY, "on")]).unwrap();
        assert_eq!(local.prompt_ids, Glm5NextPromptIds::Local);
        assert_eq!(local.pld, PldMode::On);
        assert!(local.to_string().ends_with("prompt_ids=local,pld=on"));
        assert_eq!(
            parsed(&[(RESERVE_KEY, "16384")]).unwrap().reserve,
            Glm5NextReserve::Tokens(NonZeroUsize::new(16_384).unwrap())
        );
    }

    #[test]
    fn bad_values_are_named() {
        assert_eq!(
            parsed(&[(LOOKAHEAD_KEY, "yes")]),
            Err("GLM-5.3 option `lookahead` takes on or off, got `yes`".to_string())
        );
        assert_eq!(
            parsed(&[(RESERVE_KEY, "0")]),
            Err(
                "GLM-5.3 option `reserve` takes max or a positive number of positions, got `0`"
                    .to_string()
            )
        );
        assert_eq!(
            parsed(&[(PROMPT_IDS_KEY, "on")]),
            Err("GLM-5.3 option `prompt_ids` takes local or replicated, got `on`".to_string())
        );
        assert_eq!(
            parsed(&[(PLD_KEY, "yes")]),
            Err("GLM-5.3 option `pld` takes auto, on or off, got `yes`".to_string())
        );
        assert_eq!(
            parsed(&[("depth", "2")]),
            Err("unknown GLM-5.3 serving key `depth`".to_string())
        );
    }

    #[test]
    fn keys_and_presets_resolve() {
        for key in SERVE_TUNING_KEYS {
            assert_eq!(Glm5NextServeTuning::key(key), Some(key));
        }
        assert_eq!(Glm5NextServeTuning::key("rows"), None);
        assert_eq!(
            Glm5NextServeTuning::preset(TuningPreset::Baseline),
            Glm5NextServeTuning::BASELINE
        );
        assert_eq!(
            Glm5NextServeTuning::preset(TuningPreset::Default),
            Glm5NextServeTuning::default()
        );
    }

    #[test]
    fn ungrowable_floor_raises_default_reserve_and_preserves_explicit_values() {
        let raised = Glm5NextServeTuning::default().with_ungrowable_floor();
        assert_eq!(
            raised.reserve,
            Glm5NextReserve::Tokens(NonZeroUsize::new(DRAFTER_DEFAULT_RESERVE_TOKENS).unwrap())
        );

        let explicit = parsed(&[(RESERVE_KEY, "8192")])
            .unwrap()
            .with_ungrowable_floor();
        assert_eq!(
            explicit.reserve,
            Glm5NextReserve::Tokens(NonZeroUsize::new(8192).unwrap())
        );

        let max = Glm5NextServeTuning::BASELINE.with_ungrowable_floor();
        assert_eq!(max.reserve, Glm5NextReserve::Max);
    }
}
