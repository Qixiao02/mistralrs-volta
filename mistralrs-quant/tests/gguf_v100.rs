#[path = "../examples/gguf_v100/support.rs"]
#[allow(dead_code)]
mod support;

#[test]
fn q8_sm70_operator_contract() -> candle_core::Result<()> {
    assert!(!support::validate(false)?.is_empty());
    Ok(())
}

#[test]
fn q8_sm70_streams_and_retained_graph_resources() -> candle_core::Result<()> {
    support::validate_streams_and_graphs()
}
