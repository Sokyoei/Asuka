use std::{path::PathBuf, sync::LazyLock};

pub mod logger;

pub use logger::init_logging;

pub fn asuka_root() -> PathBuf {
    return PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();
}

pub static ASUKA_ROOT: LazyLock<PathBuf> = LazyLock::new(asuka_root);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_asuka_root() {
        let root = asuka_root();
        assert!(root.join("Cargo.toml").is_file());
        assert_eq!(root, ASUKA_ROOT.as_path());
    }
}
