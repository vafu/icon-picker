use icon_picker::*;
use std::fs;
use std::io::Write;

fn main() {
    let base = project_dir();
    let data_dir = base.join(DATA_DIR);
    fs::create_dir_all(&data_dir).unwrap();

    let mut session = load_session().expect("Failed to load ONNX model");
    let tokenizer = load_tokenizer().expect("Failed to load tokenizer");

    let codepoints = fs::read_to_string(base.join("codepoints.txt")).expect("codepoints.txt");
    generate_family(
        &mut session,
        &tokenizer,
        IconFamily::Material,
        material_entries(&codepoints),
    );

    let nerd_glyphnames =
        fs::read_to_string(base.join(NERD_GLYPHNAMES_PATH)).expect(NERD_GLYPHNAMES_PATH);
    generate_family(
        &mut session,
        &tokenizer,
        IconFamily::Nerd,
        nerd_entries(&nerd_glyphnames),
    );
}

fn generate_family(
    session: &mut ort::session::Session,
    tokenizer: &tokenizers::Tokenizer,
    family: IconFamily,
    entries: Vec<IconEntry>,
) {
    let base = project_dir();
    let data_dir = base.join(DATA_DIR);
    println!("Loaded {} {:?} icons", entries.len(), family);

    let descriptions: Vec<&str> = entries
        .iter()
        .map(|entry| entry.description.as_str())
        .collect();

    println!("Embedding {:?} icon descriptions...", family);
    let embeddings = embed_texts(session, tokenizer, &descriptions);

    fs::write(
        data_dir.join(family.entries_file()),
        serde_json::to_string(&entries).unwrap(),
    )
    .unwrap();

    let mut file = fs::File::create(data_dir.join(family.embeddings_file())).unwrap();
    for emb in &embeddings {
        for &val in emb.iter() {
            file.write_all(&val.to_le_bytes()).unwrap();
        }
    }
    drop(file);

    if family == IconFamily::Material {
        let icons: Vec<&str> = entries.iter().map(|entry| entry.icon.as_str()).collect();
        fs::write(
            data_dir.join("icons.json"),
            serde_json::to_string(&icons).unwrap(),
        )
        .unwrap();
        fs::copy(
            data_dir.join(family.embeddings_file()),
            data_dir.join("embeddings.bin"),
        )
        .unwrap();
    }

    println!(
        "Saved {} {:?} embeddings ({}x{}) to {}",
        embeddings.len(),
        family,
        embeddings.len(),
        EMBEDDING_DIM,
        data_dir.display()
    );
}
