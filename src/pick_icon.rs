use clap::Parser;
use icon_picker::*;
use ndarray::Array1;
use std::fs;
use std::path::PathBuf;

#[derive(Parser)]
#[command(about = "Pick a Material Symbols icon for a project")]
struct Args {
    /// Path to project directory
    project_path: Option<PathBuf>,

    /// Direct query string
    #[arg(short, long)]
    query: Option<String>,

    /// Number of results
    #[arg(short = 'n', long, default_value = "5")]
    top: usize,

    /// JSON output
    #[arg(long)]
    json: bool,
}

fn get_project_context(path: &PathBuf) -> String {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().replace('-', " ").replace('_', " "))
        .unwrap_or_default();

    let mut parts = vec![name];

    for doc in &["CLAUDE.md", "README.md"] {
        let doc_path = path.join(doc);
        if doc_path.exists() {
            if let Ok(text) = fs::read_to_string(&doc_path) {
                let lines: Vec<&str> = text
                    .lines()
                    .filter(|l| !l.trim().is_empty() && !l.trim().starts_with("```"))
                    .map(|l| l.trim().trim_start_matches('#').trim())
                    .take(5)
                    .collect();
                parts.push(lines.join(" "));
                break;
            }
        }
    }

    parts.join(" ")
}

fn main() {
    let args = Args::parse();

    if args.query.is_none() && args.project_path.is_none() {
        eprintln!("Provide either a project path or --query");
        std::process::exit(1);
    }

    let base = project_dir();
    let data_dir = base.join(DATA_DIR);

    // Load precomputed data
    let icons: Vec<String> =
        serde_json::from_str(&fs::read_to_string(data_dir.join("icons.json")).unwrap()).unwrap();
    let emb_bytes = fs::read(data_dir.join("embeddings.bin")).unwrap();
    let emb_floats: Vec<f32> = emb_bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let embeddings: Vec<Array1<f32>> = emb_floats
        .chunks_exact(EMBEDDING_DIM)
        .map(|chunk| Array1::from_vec(chunk.to_vec()))
        .collect();

    // Build query
    let query = if let Some(q) = &args.query {
        q.clone()
    } else {
        get_project_context(args.project_path.as_ref().unwrap())
    };

    // Embed query
    let mut session = load_session().expect("Failed to load ONNX model");
    let tokenizer = load_tokenizer().expect("Failed to load tokenizer");
    let query_emb = &embed_texts(&mut session, &tokenizer, &[&query])[0];

    // Find top matches
    let mut scores: Vec<(usize, f32)> = embeddings
        .iter()
        .enumerate()
        .map(|(i, emb)| (i, cosine_similarity(query_emb, emb)))
        .collect();
    scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    scores.truncate(args.top);

    if args.json {
        let results: Vec<serde_json::Value> = scores
            .iter()
            .map(|(i, s)| {
                serde_json::json!({
                    "icon": icons[*i],
                    "score": s,
                })
            })
            .collect();
        println!("{}", serde_json::to_string(&results).unwrap());
    } else {
        for (i, score) in &scores {
            println!("{:30} {:.4}", icons[*i], score);
        }
    }
}
