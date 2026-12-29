//! `include/glim.h` has to be the one that belongs to `src/lib.rs`. After a change:
//! ```text
//! UPDATE_HEADER=1 cargo test -p glim-ffi --test header
//! ```

use std::path::Path;

const TOP: &str = "\
/* The C interface of glim-rust. Generated from crates/ffi/src/lib.rs, do not edit.
 *
 * - Functions that return int32_t return GLIM_OK or another code of the list below. Negative ones are errors, and
 *   glim_last_error() has a message for them.
 * - Pointers must be valid for the call. Null is an error, unless it says otherwise.
 * - Calls with the same handle must not overlap. The work is done in threads of the library, which never call back.
 */";

#[test]
fn header_is_up_to_date() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut config = cbindgen::Config {
        language: cbindgen::Language::C,
        header: Some(TOP.into()),
        include_guard: Some("GLIM_H".into()),
        cpp_compat: true,
        documentation_style: cbindgen::DocumentationStyle::C,
        usize_is_size_t: true,
        ..Default::default()
    };
    config.function.args = cbindgen::Layout::Auto;
    let bindings = cbindgen::Builder::new()
        .with_src(root.join("src/lib.rs"))
        .with_config(config)
        .generate()
        .unwrap();
    let mut generated = Vec::new();
    bindings.write(&mut generated);
    let generated = String::from_utf8(generated).unwrap();

    let path = root.join("include/glim.h");
    if std::env::var_os("UPDATE_HEADER").is_some() {
        std::fs::write(&path, &generated).unwrap();
    }
    let header = std::fs::read_to_string(&path).unwrap_or_default();
    assert!(
        header == generated,
        "include/glim.h does not fit to src/lib.rs, see the top of tests/header.rs"
    );
}
