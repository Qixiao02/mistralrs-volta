use std::sync::Arc;

use candle_core::{Device, Tensor};
use mistralrs_quant::Comm;

use super::link::with_links;
use super::pipeline_stage;

/// Every stage's scheduler must make the same admission and preemption choices, and those depend on the KV block
/// count each rank sized from its own free memory. Collective: every rank of every stage calls this, with the
/// group's smallest count; the result is the smallest count anywhere in the pipeline.
pub(crate) fn agree_blocks_across_stages(
    smallest_in_group: usize,
    group: Option<&Arc<Comm>>,
    device: &Device,
) -> anyhow::Result<usize> {
    if pipeline_stage().is_none() {
        return Ok(smallest_in_group);
    }
    let rank = group.map_or(0, |comm| comm.rank());
    let global = if rank == 0 {
        usize::try_from(with_links(|links| links.all_min(smallest_in_group as u64))?)?
    } else {
        0
    };
    let Some(comm) = group else {
        return Ok(global);
    };
    // rank 0 holds the pipeline-wide minimum; the others learn it from the first element
    let shared = mistralrs_quant::distributed::AllGather::new(comm, 0)
        .all_gather(&Tensor::new(&[i32::try_from(global)?], device)?)?
        .to_vec1::<i32>()?;
    Ok(usize::try_from(shared[0])?)
}
