use std::collections::{BTreeMap, BTreeSet};

use anyhow::{bail, ensure, Context, Result};

pub(in super::super) const LAYER_SLOTS_ENV: &str = "MISTRALRS_V100_DSV41_CACHE_LAYER_SLOTS";

pub(in super::super) struct LayerSlots(BTreeMap<usize, usize>);

#[derive(Debug)]
pub(in super::super) struct LayerBytes {
    pub layer: usize,
    pub default_slots: usize,
    pub selected_slots: usize,
    pub plane_bytes: [usize; 3],
    pub default_bytes: usize,
    pub selected_bytes: usize,
}

impl LayerSlots {
    pub(in super::super) fn parse(value: &str) -> Result<Self> {
        let mut slots = BTreeMap::new();
        for entry in value.split(',') {
            let (layer, count) = entry
                .split_once('=')
                .with_context(|| format!("{LAYER_SLOTS_ENV} needs layer=slots entries"))?;
            let layer = layer.trim().parse().context("invalid cache layer")?;
            let count = count.trim().parse().context("invalid cache slot count")?;
            ensure!(count > 0, "cache slot count must be positive");
            ensure!(
                slots.insert(layer, count).is_none(),
                "duplicate cache layer {layer}"
            );
        }
        Ok(Self(slots))
    }

    pub(in super::super) fn slots(
        &self,
        layer: usize,
        default: usize,
        bounds: std::ops::RangeInclusive<usize>,
    ) -> Result<usize> {
        let slots = self.0.get(&layer).copied().unwrap_or(default);
        ensure!(
            bounds.contains(&slots),
            "layer {layer} cache slots {slots} outside {bounds:?}"
        );
        Ok(slots)
    }

    pub(in super::super) fn validate(&self, layers: &[LayerBytes]) -> Result<(usize, usize)> {
        let available: BTreeSet<_> = layers.iter().map(|layer| layer.layer).collect();
        for layer in self.0.keys() {
            ensure!(
                available.contains(layer),
                "cache slot override names non-staged layer {layer}"
            );
        }
        let mut default = 0usize;
        let mut selected = 0usize;
        for layer in layers {
            default = default
                .checked_add(layer.default_bytes)
                .context("default cache byte budget overflow")?;
            selected = selected
                .checked_add(layer.selected_bytes)
                .context("selected cache byte budget overflow")?;
        }
        if selected > default {
            bail!("cache slot overrides need {selected} bytes, exceeding the original {default}-byte per-rank budget");
        }
        Ok((default, selected))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layer(
        layer: usize,
        default_slots: usize,
        selected_slots: usize,
        slot_bytes: usize,
    ) -> LayerBytes {
        LayerBytes {
            layer,
            default_slots,
            selected_slots,
            plane_bytes: [slot_bytes, 0, 0],
            default_bytes: default_slots * slot_bytes,
            selected_bytes: selected_slots * slot_bytes,
        }
    }

    #[test]
    fn parses_layer_quotas_without_changing_unspecified_layers() {
        let policy = LayerSlots::parse("30=48, 39 = 72").unwrap();
        assert_eq!(policy.slots(30, 60, 48..=512).unwrap(), 48);
        assert_eq!(policy.slots(31, 60, 48..=512).unwrap(), 60);
        assert_eq!(policy.slots(39, 60, 48..=512).unwrap(), 72);
        for value in ["", "30", "30=0", "30=48,30=60", "30=-1", "x=60", "30=48,"] {
            assert!(LayerSlots::parse(value).is_err(), "{value}");
        }
    }

    #[test]
    fn rejects_unsupported_layers_and_device_slot_bounds() {
        let policy = LayerSlots::parse("30=47").unwrap();
        assert!(policy.slots(30, 60, 48..=512).is_err());
        let policy = LayerSlots::parse("30=513").unwrap();
        assert!(policy.slots(30, 60, 48..=512).is_err());
        let policy = LayerSlots::parse("29=60").unwrap();
        assert!(policy.validate(&[layer(30, 60, 60, 10)]).is_err());
    }

    #[test]
    fn validates_bytes_instead_of_total_slot_count() {
        let policy = LayerSlots::parse("30=48,39=72").unwrap();
        assert!(policy
            .validate(&[layer(30, 60, 48, 10), layer(39, 60, 72, 20)])
            .is_err());
        let layers = [layer(30, 60, 48, 20), layer(39, 60, 72, 10)];
        assert_eq!(policy.validate(&layers).unwrap(), (1800, 1680));
    }

    #[test]
    fn rejects_byte_budget_overflow() {
        let policy = LayerSlots::parse("30=60").unwrap();
        let mut layers = [layer(30, 1, 1, 1), layer(31, 1, 1, 1)];
        layers[0].default_bytes = usize::MAX;
        assert!(policy.validate(&layers).is_err());
        layers[0].default_bytes = 1;
        layers[0].selected_bytes = usize::MAX;
        assert!(policy.validate(&layers).is_err());
    }
}
