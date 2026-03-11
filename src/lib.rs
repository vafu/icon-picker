use ndarray::{Array1, Array2};
use ort::session::Session;
use ort::value::Tensor;
use tokenizers::Tokenizer;

pub const EMBEDDING_DIM: usize = 384;
pub const DATA_DIR: &str = "data";
pub const MODEL_PATH: &str = "model/model.onnx";

pub fn project_dir() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).to_path_buf()
}

pub fn load_session() -> ort::Result<Session> {
    Session::builder()?.commit_from_file(project_dir().join(MODEL_PATH))
}

pub fn load_tokenizer() -> tokenizers::Result<Tokenizer> {
    Tokenizer::from_pretrained("BAAI/bge-small-en-v1.5", None)
}

pub fn embed_texts(session: &mut Session, tokenizer: &Tokenizer, texts: &[&str]) -> Vec<Array1<f32>> {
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
            Array2::from_shape_vec((1, len), type_ids.iter().map(|&x| x as i64).collect())
                .unwrap(),
        )
        .unwrap();

        let outputs = session
            .run(ort::inputs! {
                "input_ids" => input_ids,
                "attention_mask" => attention_mask,
                "token_type_ids" => token_type_ids,
            })
            .unwrap();

        // CLS token embedding: output shape [1, seq_len, 384]
        let (_shape, data) = outputs[0].try_extract_tensor::<f32>().unwrap();
        // CLS token is the first token — first EMBEDDING_DIM floats
        let mut embedding = Array1::from_vec(data[..EMBEDDING_DIM].to_vec());

        // L2 normalize
        let norm = embedding.dot(&embedding).sqrt();
        if norm > 0.0 {
            embedding /= norm;
        }

        results.push(embedding);
    }

    results
}

pub fn cosine_similarity(a: &Array1<f32>, b: &Array1<f32>) -> f32 {
    a.dot(b) // Both are already L2-normalized
}

pub fn humanize(name: &str) -> String {
    name.replace('_', " ")
}
