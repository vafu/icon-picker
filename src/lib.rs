use std::{collections::BTreeMap, path::PathBuf};

use ndarray::{Array1, Array2};
use ort::session::Session;
use ort::value::Tensor;
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

pub const EMBEDDING_DIM: usize = 384;
pub const DATA_DIR: &str = "data";
pub const MODEL_PATH: &str = "model/model.onnx";
pub const NERD_GLYPHNAMES_PATH: &str = "nerd-glyphnames.json";

#[derive(Clone, Copy, Debug, Eq, PartialEq, clap::ValueEnum)]
pub enum IconFamily {
    Material,
    Nerd,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct IconEntry {
    pub icon: String,
    pub description: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub glyph: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct NerdGlyphEntry {
    #[serde(rename = "char")]
    pub glyph: Option<String>,
    pub code: Option<String>,
}

impl IconFamily {
    pub fn entries_file(self) -> &'static str {
        match self {
            Self::Material => "material-icons.json",
            Self::Nerd => "nerd-icons.json",
        }
    }

    pub fn legacy_entries_file(self) -> Option<&'static str> {
        match self {
            Self::Material => Some("icons.json"),
            Self::Nerd => None,
        }
    }

    pub fn embeddings_file(self) -> &'static str {
        match self {
            Self::Material => "material-embeddings.bin",
            Self::Nerd => "nerd-embeddings.bin",
        }
    }

    pub fn legacy_embeddings_file(self) -> Option<&'static str> {
        match self {
            Self::Material => Some("embeddings.bin"),
            Self::Nerd => None,
        }
    }
}

pub fn project_dir() -> PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).to_path_buf()
}

pub fn load_session() -> ort::Result<Session> {
    Session::builder()?.commit_from_file(project_dir().join(MODEL_PATH))
}

pub fn load_tokenizer() -> tokenizers::Result<Tokenizer> {
    Tokenizer::from_pretrained("BAAI/bge-small-en-v1.5", None)
}

pub fn embed_texts(
    session: &mut Session,
    tokenizer: &Tokenizer,
    texts: &[&str],
) -> Vec<Array1<f32>> {
    let mut results = Vec::with_capacity(texts.len());

    for text in texts {
        let encoding = tokenizer.encode(*text, true).unwrap();
        let ids = encoding.get_ids();
        let mask = encoding.get_attention_mask();
        let type_ids = encoding.get_type_ids();
        let len = ids.len();

        let input_ids = Tensor::from_array(
            Array2::from_shape_vec((1, len), ids.iter().map(|&x| x as i64).collect()).unwrap(),
        )
        .unwrap();
        let attention_mask = Tensor::from_array(
            Array2::from_shape_vec((1, len), mask.iter().map(|&x| x as i64).collect()).unwrap(),
        )
        .unwrap();
        let token_type_ids = Tensor::from_array(
            Array2::from_shape_vec((1, len), type_ids.iter().map(|&x| x as i64).collect()).unwrap(),
        )
        .unwrap();

        let outputs = session
            .run(ort::inputs! {
                "input_ids" => input_ids,
                "attention_mask" => attention_mask,
                "token_type_ids" => token_type_ids,
            })
            .unwrap();

        // CLS token embedding: output shape [1, seq_len, 384].
        let (_shape, data) = outputs[0].try_extract_tensor::<f32>().unwrap();
        let mut embedding = Array1::from_vec(data[..EMBEDDING_DIM].to_vec());

        let norm = embedding.dot(&embedding).sqrt();
        if norm > 0.0 {
            embedding /= norm;
        }

        results.push(embedding);
    }

    results
}

pub fn cosine_similarity(a: &Array1<f32>, b: &Array1<f32>) -> f32 {
    a.dot(b)
}

pub fn material_entries(codepoints: &str) -> Vec<IconEntry> {
    codepoints
        .lines()
        .filter_map(|line| line.split_whitespace().next())
        .map(|name| IconEntry {
            icon: name.to_owned(),
            description: humanize(name),
            glyph: None,
        })
        .collect()
}

pub fn nerd_entries(glyphnames: &str) -> Vec<IconEntry> {
    let glyphs: BTreeMap<String, NerdGlyphEntry> =
        serde_json::from_str(glyphnames).expect("parse nerd glyphnames");
    glyphs
        .into_iter()
        .filter(|(key, _)| key != "METADATA")
        .filter_map(|(key, entry)| {
            let glyph = entry.glyph.or_else(|| {
                entry
                    .code
                    .and_then(|code| u32::from_str_radix(&code, 16).ok())
                    .and_then(char::from_u32)
                    .map(|value| value.to_string())
            })?;
            let icon = format!("nf-{key}");
            Some(IconEntry {
                icon,
                description: nerd_description(&key),
                glyph: Some(glyph),
            })
        })
        .collect()
}

pub fn humanize(name: &str) -> String {
    name.replace(['_', '-'], " ")
}

fn nerd_description(key: &str) -> String {
    let (prefix, name) = key.split_once('-').unwrap_or(("", key));
    let mut parts = vec![humanize(name)];
    if let Some(context) = nerd_prefix_context(prefix) {
        parts.push(context.to_owned());
    }
    parts.push(alias_context(name));
    parts
        .into_iter()
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

fn nerd_prefix_context(prefix: &str) -> Option<&'static str> {
    match prefix {
        "cod" => Some("vscode codicon editor development"),
        "custom" => Some("custom folder file development"),
        "dev" => Some("devicon programming language development tool"),
        "fa" | "fae" | "fae2" => Some("font awesome brand symbol"),
        "iec" => Some("power electrical hardware"),
        "linux" => Some("linux distro operating system"),
        "md" => Some("material design icon application interface"),
        "oct" => Some("octicon github git development"),
        "ple" => Some("powerline prompt terminal"),
        "seti" => Some("seti file language development"),
        "weather" => Some("weather forecast climate"),
        _ => None,
    }
}

fn alias_context(name: &str) -> String {
    let mut aliases = Vec::new();
    let normalized = name.replace('-', "_");
    for token in normalized.split('_') {
        match token {
            "androidstudio" => aliases.extend(["android", "studio", "ide"]),
            "config" | "cog" | "settings" => aliases.extend(["configuration", "preferences"]),
            "github" => aliases.extend(["git", "repository", "pull request"]),
            "js" => aliases.push("javascript"),
            "md" => aliases.push("markdown"),
            "npm" => aliases.extend(["node", "javascript", "package"]),
            "oct" => aliases.push("octocat"),
            "rs" | "rust" => aliases.extend(["cargo", "crate", "rustlang"]),
            "slack" => aliases.extend(["chat", "communication", "work"]),
            "ts" => aliases.push("typescript"),
            _ => {}
        }
    }
    aliases.join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nerd_entries_prefix_keys_and_keep_glyphs() {
        let entries = nerd_entries(r#"{"dev-rust":{"char":"","code":"e7a8"}}"#);

        assert_eq!(entries[0].icon, "nf-dev-rust");
        assert_eq!(entries[0].glyph.as_deref(), Some(""));
        assert!(entries[0].description.contains("cargo"));
    }
}
