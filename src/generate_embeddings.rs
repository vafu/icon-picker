use icon_picker::*;
use std::fs;
use std::io::Write;
use std::path::Path;

fn main() {
    let base = project_dir();
    let codepoints = fs::read_to_string(base.join("codepoints.txt")).expect("codepoints.txt");
    let icons: Vec<&str> = codepoints
        .lines()
        .filter_map(|l| l.split_whitespace().next())
        .collect();

    println!("Loaded {} icons", icons.len());

    let mut session = load_session().expect("Failed to load ONNX model");
    let tokenizer = load_tokenizer().expect("Failed to load tokenizer");

    let descriptions: Vec<String> = icons.iter().map(|name| humanize(name)).collect();
    let desc_refs: Vec<&str> = descriptions.iter().map(|s| s.as_str()).collect();

    println!("Embedding icon descriptions...");
    let embeddings = embed_texts(&mut session, &tokenizer, &desc_refs);

    let data_dir = base.join(DATA_DIR);
    fs::create_dir_all(&data_dir).unwrap();

    // Save icons list
    let icons_json = serde_json::to_string(&icons).unwrap();
    fs::write(data_dir.join("icons.json"), icons_json).unwrap();

    // Save embeddings as flat f32 binary
    let mut file = fs::File::create(data_dir.join("embeddings.bin")).unwrap();
    for emb in &embeddings {
        for &val in emb.iter() {
            file.write_all(&val.to_le_bytes()).unwrap();
        }
    }

    println!(
        "Saved {} embeddings ({}x{}) to {}",
        embeddings.len(),
        embeddings.len(),
        EMBEDDING_DIM,
        data_dir.display()
    );
}
