fn main() {
    if std::env::var_os("CARGO_FEATURE_METAL").is_none() {
        return;
    }

    println!("cargo:rerun-if-changed=src/backend/metal/native/shim.h");
    println!("cargo:rerun-if-changed=src/backend/metal/native/shim.m");

    cc::Build::new()
        .file("src/backend/metal/native/shim.m")
        .flag("-fobjc-arc")
        .compile("ironspark_metal_shim");

    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=MetalPerformanceShaders");
    println!("cargo:rustc-link-lib=framework=MetalPerformanceShadersGraph");
}
