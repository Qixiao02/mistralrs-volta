use std::path::Path;

const SOURCES: [&str; 6] = [
    "kernels/v100/v100_gguf_q8.cu",
    "kernels/v100/v100_gguf_reference.cu",
    "kernels/v100/v100_gguf_iq.cu",
    "kernels/v100/v100_gguf_dsv41_moe.cu",
    "kernels/v100/v100_gguf_dsv41_dense.cu",
    "kernels/v100/v100_gguf_glm5_moe.cu",
];

pub fn build(
    out_dir: &Path,
    build_dir: &Path,
    header_hash: &str,
    target: &str,
) -> Result<(), String> {
    let mut builder = cudaforge::KernelBuilder::new()
        .out_dir(build_dir)
        .source_files(SOURCES)
        .watch(["kernels/v100"])
        .compute_cap(70)
        .arg("-std=c++17")
        .arg("-O3")
        .arg("--ftz=false")
        .arg("--prec-div=true")
        .arg("--prec-sqrt=true")
        .arg(header_hash);
    let archive = if target.contains("msvc") {
        builder = builder.arg("--compiler-options").arg("/Zc:preprocessor");
        out_dir.join("mistralrsggufv100.lib")
    } else {
        builder = builder.arg("--compiler-options").arg("-fPIC");
        out_dir.join("libmistralrsggufv100.a")
    };
    // The shared object cache does not track archives in each Cargo OUT_DIR.
    if archive.exists() {
        std::fs::remove_file(&archive).map_err(|error| error.to_string())?;
    }
    builder
        .build_lib(archive)
        .map_err(|error| error.to_string())?;
    println!("cargo:rustc-link-lib=mistralrsggufv100");
    Ok(())
}
