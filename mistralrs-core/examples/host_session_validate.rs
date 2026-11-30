fn main() -> anyhow::Result<()> {
    #[cfg(feature = "host-session-validation")]
    {
        mistralrs_core::run_host_session_validation()
    }
    #[cfg(not(feature = "host-session-validation"))]
    anyhow::bail!("build with --features host-session-validation,v100,nccl")
}
