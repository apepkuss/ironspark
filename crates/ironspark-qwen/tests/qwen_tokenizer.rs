use std::fs;
use std::path::{Path, PathBuf};

use ironspark_qwen::tokenizer::QwenTokenizer;

#[test]
#[ignore = "requires local Qwen3.5-4B tokenizer under ~/.ironmlx/models"]
fn qwen35_tokenizer_encodes_decodes_text_and_resolves_eos_token_id() {
    let snapshot = qwen35_4b_snapshot_dir().expect("find local Qwen3.5-4B MLX snapshot");
    let tokenizer = QwenTokenizer::from_files(
        snapshot.join("tokenizer.json"),
        snapshot.join("tokenizer_config.json"),
    )
    .expect("load tokenizer");

    let token_ids = tokenizer.encode("Hello, ironspark").expect("encode text");
    assert!(!token_ids.is_empty());
    let decoded = tokenizer.decode(&token_ids).expect("decode text");
    assert!(
        decoded.contains("Hello") && decoded.contains("ironspark"),
        "unexpected decoded text: {decoded}"
    );
    assert!(tokenizer.eos_token_id().is_some());
}

fn qwen35_4b_snapshot_dir() -> Option<PathBuf> {
    let root = std::env::var_os("IRONSPARK_QWEN35_4B_MLX_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var_os("HOME").expect("HOME is set"))
                .join(".ironmlx/models/models--mlx-community--Qwen3.5-4B-MLX-4bit")
        });
    if root.join("tokenizer.json").is_file() && root.join("tokenizer_config.json").is_file() {
        return Some(root);
    }
    let snapshots = root.join("snapshots");
    let mut candidates = fs::read_dir(snapshots)
        .ok()?
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| is_qwen35_4b_snapshot(path))
        .collect::<Vec<_>>();
    candidates.sort();
    candidates.into_iter().next()
}

fn is_qwen35_4b_snapshot(path: &Path) -> bool {
    path.join("tokenizer.json").is_file() && path.join("tokenizer_config.json").is_file()
}
