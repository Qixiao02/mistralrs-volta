use std::fmt;
use std::ops::Range;
use std::str::FromStr;

use thiserror::Error;

pub const DEFAULT_SESSION: &str = "default";
const MAX_SESSION_LEN: usize = 32;
const SPLIT_SEPARATOR: char = ':';
const SESSION_SEPARATOR: char = '@';
const COUNT_SEPARATOR: char = '/';
const BOUNDARY_SEPARATOR: char = ',';

#[derive(Debug, Error, PartialEq, Eq)]
pub enum StageParseError {
    #[error("pipeline stage `{0}` must look like INDEX/COUNT[:BOUNDARY,...][@SESSION]")]
    Shape(String),
    #[error("pipeline stage count must be at least 2, got {0}")]
    Count(usize),
    #[error("pipeline stage index {index} is outside 0..{count}")]
    Index { index: usize, count: usize },
    #[error("pipeline split needs {expected} boundaries for {count} stages, got {got}")]
    BoundaryCount {
        count: usize,
        expected: usize,
        got: usize,
    },
    #[error("pipeline boundaries must be positive and strictly increasing, got {0:?}")]
    BoundaryOrder(Vec<usize>),
    #[error("pipeline session `{0}` must be 1 to 32 characters of [A-Za-z0-9_-]")]
    Session(String),
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum SplitError {
    #[error("model has {layers} layers, fewer than the {count} pipeline stages")]
    TooFewLayers { layers: usize, count: usize },
    #[error("pipeline boundary {boundary} is outside 1..{layers}")]
    BoundaryOutside { boundary: usize, layers: usize },
}

/// Names every socket, handle and shared file of one deployment, so concurrent deployments on a host do not collide.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SessionName(String);

impl SessionName {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Default for SessionName {
    fn default() -> Self {
        Self(DEFAULT_SESSION.to_string())
    }
}

impl FromStr for SessionName {
    type Err = StageParseError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        let valid = !raw.is_empty()
            && raw.len() <= MAX_SESSION_LEN
            && raw
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-');
        valid
            .then(|| Self(raw.to_string()))
            .ok_or_else(|| StageParseError::Session(raw.to_string()))
    }
}

impl fmt::Display for SessionName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Where the layer ranges of consecutive stages meet.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LayerSplit {
    /// Layers divided as evenly as possible, earlier stages taking the remainder.
    Even,
    /// First layer of stages 1..count, strictly increasing.
    Boundaries(Vec<usize>),
}

/// One process group's place in a pipeline of independent tensor-parallel groups.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PipelineStage {
    index: usize,
    count: usize,
    split: LayerSplit,
    session: SessionName,
}

impl PipelineStage {
    pub fn new(
        index: usize,
        count: usize,
        split: LayerSplit,
        session: SessionName,
    ) -> Result<Self, StageParseError> {
        if count < 2 {
            return Err(StageParseError::Count(count));
        }
        if index >= count {
            return Err(StageParseError::Index { index, count });
        }
        if let LayerSplit::Boundaries(boundaries) = &split {
            if boundaries.len() != count - 1 {
                return Err(StageParseError::BoundaryCount {
                    count,
                    expected: count - 1,
                    got: boundaries.len(),
                });
            }
            let ordered = boundaries.first().is_none_or(|first| *first > 0)
                && boundaries.windows(2).all(|pair| pair[0] < pair[1]);
            if !ordered {
                return Err(StageParseError::BoundaryOrder(boundaries.clone()));
            }
        }
        Ok(Self {
            index,
            count,
            split,
            session,
        })
    }

    pub fn index(&self) -> usize {
        self.index
    }

    pub fn count(&self) -> usize {
        self.count
    }

    pub fn session(&self) -> &SessionName {
        &self.session
    }

    pub fn split(&self) -> &LayerSplit {
        &self.split
    }

    pub fn is_first(&self) -> bool {
        self.index == 0
    }

    pub fn is_last(&self) -> bool {
        self.index + 1 == self.count
    }

    pub fn upstream(&self) -> Option<usize> {
        self.index.checked_sub(1)
    }

    pub fn downstream(&self) -> Option<usize> {
        (!self.is_last()).then_some(self.index + 1)
    }

    /// Layers of `stage` in a model with `num_layers` layers.
    pub fn layers_of(&self, stage: usize, num_layers: usize) -> Result<Range<usize>, SplitError> {
        if num_layers < self.count {
            return Err(SplitError::TooFewLayers {
                layers: num_layers,
                count: self.count,
            });
        }
        let (start, end) = match &self.split {
            LayerSplit::Even => {
                let base = num_layers / self.count;
                let extra = num_layers % self.count;
                let start = stage * base + stage.min(extra);
                (start, start + base + usize::from(stage < extra))
            }
            LayerSplit::Boundaries(boundaries) => {
                if let Some(&boundary) = boundaries.iter().find(|&&b| b >= num_layers) {
                    return Err(SplitError::BoundaryOutside {
                        boundary,
                        layers: num_layers,
                    });
                }
                let start = stage.checked_sub(1).map_or(0, |i| boundaries[i]);
                let end = boundaries.get(stage).copied().unwrap_or(num_layers);
                (start, end)
            }
        };
        Ok(start..end)
    }

    /// This stage's layers; every other layer has no weights and no KV cache here.
    pub fn layers(&self, num_layers: usize) -> Result<Range<usize>, SplitError> {
        self.layers_of(self.index, num_layers)
    }

    /// The stage `layer` belongs to.
    pub fn stage_of_layer(&self, layer: usize, num_layers: usize) -> Result<usize, SplitError> {
        for stage in 0..self.count {
            if self.layers_of(stage, num_layers)?.contains(&layer) {
                return Ok(stage);
            }
        }
        Err(SplitError::BoundaryOutside {
            boundary: layer,
            layers: num_layers,
        })
    }
}

impl FromStr for PipelineStage {
    type Err = StageParseError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        let shape = || StageParseError::Shape(raw.to_string());
        let (rest, session) = match raw.split_once(SESSION_SEPARATOR) {
            Some((rest, session)) => (rest, session.parse()?),
            None => (raw, SessionName::default()),
        };
        let (position, split) = match rest.split_once(SPLIT_SEPARATOR) {
            Some((position, boundaries)) => {
                let boundaries = boundaries
                    .split(BOUNDARY_SEPARATOR)
                    .map(|b| b.parse::<usize>().map_err(|_| shape()))
                    .collect::<Result<Vec<_>, _>>()?;
                (position, LayerSplit::Boundaries(boundaries))
            }
            None => (rest, LayerSplit::Even),
        };
        let (index, count) = position.split_once(COUNT_SEPARATOR).ok_or_else(shape)?;
        let index = index.parse().map_err(|_| shape())?;
        let count = count.parse().map_err(|_| shape())?;
        Self::new(index, count, split, session)
    }
}

impl fmt::Display for PipelineStage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}{COUNT_SEPARATOR}{}", self.index, self.count)?;
        if let LayerSplit::Boundaries(boundaries) = &self.split {
            let joined = boundaries
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(&BOUNDARY_SEPARATOR.to_string());
            write!(f, "{SPLIT_SEPARATOR}{joined}")?;
        }
        write!(f, "{SESSION_SEPARATOR}{}", self.session)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stage(raw: &str) -> PipelineStage {
        raw.parse().unwrap()
    }

    #[test]
    fn parses_every_form_and_round_trips() {
        let plain = stage("0/2");
        assert_eq!((plain.index(), plain.count()), (0, 2));
        assert_eq!(plain.split(), &LayerSplit::Even);
        assert_eq!(plain.session().as_str(), DEFAULT_SESSION);
        assert_eq!(plain.to_string(), "0/2@default");

        let full = stage("1/3:12,26@dsv41");
        assert_eq!(full.split(), &LayerSplit::Boundaries(vec![12, 26]));
        assert_eq!(full.session().as_str(), "dsv41");
        assert_eq!(full.to_string().parse::<PipelineStage>().unwrap(), full);
        assert_eq!(stage("1/2@run-7").to_string(), "1/2@run-7");
    }

    #[test]
    fn rejects_malformed_specs() {
        for raw in [
            "", "1", "a/2", "1/b", "1/2/3", "1/2:x", "1/2:", "0/2@", "0/2@a b",
        ] {
            assert!(raw.parse::<PipelineStage>().is_err(), "{raw:?}");
        }
        assert_eq!(
            "0/1".parse::<PipelineStage>(),
            Err(StageParseError::Count(1))
        );
        assert_eq!(
            "2/2".parse::<PipelineStage>(),
            Err(StageParseError::Index { index: 2, count: 2 })
        );
        assert_eq!(
            "0/3:10".parse::<PipelineStage>(),
            Err(StageParseError::BoundaryCount {
                count: 3,
                expected: 2,
                got: 1
            })
        );
        assert!(matches!(
            "0/3:10,10".parse::<PipelineStage>(),
            Err(StageParseError::BoundaryOrder(_))
        ));
        assert!(matches!(
            "0/2:0".parse::<PipelineStage>(),
            Err(StageParseError::BoundaryOrder(_))
        ));
        let long = format!("0/2@{}", "a".repeat(MAX_SESSION_LEN + 1));
        assert!(matches!(
            long.parse::<PipelineStage>(),
            Err(StageParseError::Session(_))
        ));
    }

    #[test]
    fn even_split_gives_remainder_to_earlier_stages() {
        let ranges = |count: usize, layers: usize| -> Vec<_> {
            let stage =
                PipelineStage::new(0, count, LayerSplit::Even, SessionName::default()).unwrap();
            (0..count)
                .map(|s| stage.layers_of(s, layers).unwrap())
                .collect()
        };
        assert_eq!(ranges(2, 28), vec![0..14, 14..28]);
        assert_eq!(ranges(2, 40), vec![0..20, 20..40]);
        assert_eq!(ranges(3, 10), vec![0..4, 4..7, 7..10]);
        assert_eq!(ranges(4, 4), vec![0..1, 1..2, 2..3, 3..4]);
    }

    #[test]
    fn explicit_boundaries_split_where_asked() {
        let first = stage("0/2:20");
        assert_eq!(first.layers(40).unwrap(), 0..20);
        assert_eq!(stage("1/2:20").layers(40).unwrap(), 20..40);
        assert_eq!(stage("1/3:5,9").layers(12).unwrap(), 5..9);
        assert_eq!(
            first.layers(20),
            Err(SplitError::BoundaryOutside {
                boundary: 20,
                layers: 20
            })
        );
    }

    #[test]
    fn rejects_models_smaller_than_the_pipeline() {
        assert_eq!(
            stage("0/4").layers(3),
            Err(SplitError::TooFewLayers {
                layers: 3,
                count: 4
            })
        );
    }

    #[test]
    fn ranges_tile_the_model_and_find_their_owner() {
        let stage = stage("0/3:7,19");
        let total = 31;
        let mut covered = Vec::new();
        for s in 0..3 {
            covered.extend(stage.layers_of(s, total).unwrap());
        }
        assert_eq!(covered, (0..total).collect::<Vec<_>>());
        assert_eq!(stage.stage_of_layer(0, total).unwrap(), 0);
        assert_eq!(stage.stage_of_layer(6, total).unwrap(), 0);
        assert_eq!(stage.stage_of_layer(7, total).unwrap(), 1);
        assert_eq!(stage.stage_of_layer(30, total).unwrap(), 2);
        assert!(stage.stage_of_layer(31, total).is_err());
    }

    #[test]
    fn neighbours_follow_the_index() {
        let (first, middle, last) = (stage("0/3"), stage("1/3"), stage("2/3"));
        assert!(first.is_first() && !first.is_last());
        assert_eq!((first.upstream(), first.downstream()), (None, Some(1)));
        assert_eq!((middle.upstream(), middle.downstream()), (Some(0), Some(2)));
        assert!(last.is_last() && !last.is_first());
        assert_eq!((last.upstream(), last.downstream()), (Some(1), None));
    }
}
