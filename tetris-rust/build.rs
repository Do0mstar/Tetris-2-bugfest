// Die schlanke GNU-Toolchain von rustup bringt keine libimm32.a mit, die das Fensterpaket
// (miniquad) zum Linken braucht. Im Ordner link/ liegt eine Import-Bibliothek dafuer
// (aus dem Paket winapi-x86_64-pc-windows-gnu), damit keine Visual-Studio-Build-Tools noetig sind.
fn main() {
    let target = std::env::var("TARGET").unwrap_or_default();
    if target.ends_with("windows-gnu") {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("link");
        println!("cargo:rustc-link-search=native={}", dir.display());
    }
    println!("cargo:rerun-if-changed=build.rs");
}
