use clap::Parser;
use icon_picker::*;
use ndarray::Array1;
use serde_json::json;
use std::fs;
use std::path::PathBuf;

#[derive(Parser)]
#[command(about = "Pick an icon for a project or workspace")]
struct Args {
    /// Text string to include in query (repeatable)
    #[arg(short, long)]
    string: Vec<String>,

    /// File to read and include in query (repeatable, first 5 non-empty lines)
    #[arg(short, long)]
    file: Vec<PathBuf>,

    /// Icon family to search
    #[arg(long, value_enum, default_value = "material")]
    family: IconFamily,

    /// Number of results
    #[arg(short = 'n', long, default_value = "5")]
    top: usize,

    /// JSON output
    #[arg(long)]
    json: bool,
}

fn read_file_context(path: &PathBuf) -> String {
    let text = fs::read_to_string(path).unwrap_or_else(|e| {
        eprintln!("Warning: cannot read {}: {}", path.display(), e);
        String::new()
    });
    text.lines()
        .filter(|l| !l.trim().is_empty() && !l.trim().starts_with("```"))
        .map(|l| l.trim().trim_start_matches('#').trim())
        .take(5)
        .collect::<Vec<_>>()
        .join(" ")
}

fn main() {
    let args = Args::parse();

    if args.string.is_empty() && args.file.is_empty() {
        eprintln!("Provide at least one -s or -f argument");
        std::process::exit(1);
    }

    let mut queries: Vec<String> = args.string;
    for path in &args.file {
        let context = read_file_context(path);
        if !context.is_empty() {
            queries.push(context);
        }
    }

    let base = project_dir();
    let data_dir = base.join(DATA_DIR);
    let entries = load_entries(&data_dir, args.family);
    let embeddings = load_embeddings(&data_dir, args.family);

    let mut session = load_session().expect("Failed to load ONNX model");
    let tokenizer = load_tokenizer().expect("Failed to load tokenizer");
    let query_refs: Vec<&str> = queries.iter().map(|s| s.as_str()).collect();
    let query_embs = embed_texts(&mut session, &tokenizer, &query_refs);

    let mut best_scores: Vec<(usize, f32)> = embeddings
        .iter()
        .enumerate()
        .map(|(i, emb)| {
            let best = query_embs
                .iter()
                .map(|qe| cosine_similarity(qe, emb))
                .fold(f32::NEG_INFINITY, f32::max);
            (i, best)
        })
        .collect();
    best_scores.sort_by(|a, b| b.1.total_cmp(&a.1));
    best_scores.truncate(args.top);

    if args.json {
        let results: Vec<serde_json::Value> = best_scores
            .iter()
            .map(|(i, score)| {
                let entry = &entries[*i];
                let mut value = json!({
                    "icon": entry.icon,
                    "score": score,
                });
                if let Some(glyph) = &entry.glyph {
                    value["glyph"] = json!(glyph);
                }
                value
            })
            .collect();
        println!("{}", serde_json::to_string(&results).unwrap());
    } else {
        for (i, score) in &best_scores {
            let entry = &entries[*i];
            match &entry.glyph {
                Some(glyph) => println!("{:30} {} {:.4}", entry.icon, glyph, score),
                None => println!("{:30} {:.4}", entry.icon, score),
            }
        }
    }
}

fn load_entries(data_dir: &std::path::Path, family: IconFamily) -> Vec<IconEntry> {
    let path = data_dir.join(family.entries_file());
    if path.exists() {
        return serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap();
    }

    let legacy = family
        .legacy_entries_file()
        .map(|file| data_dir.join(file))
        .filter(|path| path.exists())
        .unwrap_or_else(|| path.clone());
    let icons: Vec<String> = serde_json::from_str(&fs::read_to_string(legacy).unwrap()).unwrap();
    icons
        .into_iter()
        .map(|icon| IconEntry {
            description: humanize(&icon),
            icon,
            glyph: None,
        })
        .collect()
}

fn load_embeddings(data_dir: &std::path::Path, family: IconFamily) -> Vec<Array1<f32>> {
    let path = data_dir.join(family.embeddings_file());
    let path = if path.exists() {
        path
    } else {
        family
            .legacy_embeddings_file()
            .map(|file| data_dir.join(file))
            .filter(|path| path.exists())
            .unwrap_or(path)
    };
    let emb_bytes = fs::read(path).unwrap();
    let emb_floats: Vec<f32> = emb_bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    emb_floats
        .chunks_exact(EMBEDDING_DIM)
        .map(|chunk| Array1::from_vec(chunk.to_vec()))
        .collect()
}
