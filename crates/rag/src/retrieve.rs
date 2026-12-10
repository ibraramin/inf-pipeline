//! Hybrid retrieval: reciprocal rank fusion (RRF) of the FTS5 BM25 ranking
//! and the exact vector ranking (ADR 0004 point 3: dense top-50 + BM25
//! top-50, fused with RRF `k=60`).

use std::collections::{HashMap, HashSet};

use crate::store::{RagStore, StoreError};

/// Fuse several rankings into one RRF ranking.
///
/// Each ranking is a list of chunk ids, best first. A chunk's score is
/// `Σ 1 / (k + rank)` over the rankings it appears in, with 1-based ranks.
/// Within one ranking only the first occurrence of an id counts. Ordering is
/// deterministic: score descending, then chunk id ascending. `limit` is
/// applied after ordering.
pub fn rrf_fuse(rankings: &[Vec<i64>], k: usize, limit: usize) -> Vec<(i64, f64)> {
    let mut scores: HashMap<i64, f64> = HashMap::new();
    for ranking in rankings {
        let mut seen: HashSet<i64> = HashSet::new();
        for (index, id) in ranking.iter().enumerate() {
            if !seen.insert(*id) {
                continue;
            }
            let rank = index + 1;
            *scores.entry(*id).or_insert(0.0) += 1.0 / (k as f64 + rank as f64);
        }
    }
    let mut fused: Vec<(i64, f64)> = scores.into_iter().collect();
    fused.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    fused.truncate(limit);
    fused
}

/// One fused hybrid-search hit, with the chunk's ranks/scores in each source
/// ranking (when present there).
#[derive(Debug, Clone, PartialEq)]
pub struct HybridHit {
    pub chunk_id: i64,
    pub rrf_score: f64,
    pub fts_rank: Option<usize>,
    pub vector_rank: Option<usize>,
    pub vector_score: Option<f32>,
}

/// Hybrid search: FTS5 BM25 (`fts_limit` hits) plus exact vector search for
/// `embedding_model` (`vec_limit` hits), fused with RRF (`k=60`) and capped
/// at `limit` hits.
pub fn hybrid_search(
    store: &RagStore,
    query_text: &str,
    query_embedding: &[f32],
    embedding_model: &str,
    fts_limit: usize,
    vec_limit: usize,
    limit: usize,
) -> Result<Vec<HybridHit>, StoreError> {
    let fts = store.fts_search(query_text, fts_limit)?;
    let vectors = store.exact_vector_search(query_embedding, embedding_model, vec_limit)?;

    let fts_ranking: Vec<i64> = fts.iter().map(|(id, _)| *id).collect();
    let vector_ranking: Vec<i64> = vectors.iter().map(|(id, _)| *id).collect();
    let fused = rrf_fuse(&[fts_ranking, vector_ranking], 60, limit);

    let mut fts_ranks: HashMap<i64, usize> = HashMap::new();
    for (index, (id, _)) in fts.iter().enumerate() {
        fts_ranks.entry(*id).or_insert(index + 1);
    }
    let mut vector_ranks: HashMap<i64, usize> = HashMap::new();
    let mut vector_scores: HashMap<i64, f32> = HashMap::new();
    for (index, (id, score)) in vectors.iter().enumerate() {
        vector_ranks.entry(*id).or_insert(index + 1);
        vector_scores.entry(*id).or_insert(*score);
    }

    Ok(fused
        .into_iter()
        .map(|(chunk_id, rrf_score)| HybridHit {
            chunk_id,
            rrf_score,
            fts_rank: fts_ranks.get(&chunk_id).copied(),
            vector_rank: vector_ranks.get(&chunk_id).copied(),
            vector_score: vector_scores.get(&chunk_id).copied(),
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunk::ChunkDraft;
    use crate::store::RagStore;

    fn draft(text: &str) -> ChunkDraft {
        ChunkDraft {
            heading_path: String::new(),
            text: text.to_string(),
            contextual_text: text.to_string(),
        }
    }

    fn approx(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-12
    }

    #[test]
    fn rrf_tie_breaks_by_chunk_id_asc() {
        // Rankings [[1, 2], [2, 1]] at k=60: both ids score 1/61 + 1/62.
        let fused = rrf_fuse(&[vec![1, 2], vec![2, 1]], 60, 10);
        assert_eq!(fused.len(), 2);
        let expected = 1.0 / 61.0 + 1.0 / 62.0;
        assert_eq!(fused[0].0, 1, "tie must order by chunk id ascending");
        assert_eq!(fused[1].0, 2);
        assert!(approx(fused[0].1, expected), "{}", fused[0].1);
        assert!(approx(fused[1].1, expected), "{}", fused[1].1);

        // Limit applies after ordering.
        let limited = rrf_fuse(&[vec![1, 2], vec![2, 1]], 60, 1);
        assert_eq!(limited.len(), 1);
        assert_eq!(limited[0].0, 1);
    }

    #[test]
    fn rrf_dedupes_within_a_ranking() {
        // The second "1" in the first ranking must not add score or rank.
        let fused = rrf_fuse(&[vec![1, 1, 2], vec![2]], 60, 10);
        assert_eq!(fused.len(), 2);
        // id 2: rank 3 in ranking 1 (1/63) + rank 1 in ranking 2 (1/61).
        assert_eq!(fused[0].0, 2);
        assert!(
            approx(fused[0].1, 1.0 / 63.0 + 1.0 / 61.0),
            "{}",
            fused[0].1
        );
        // id 1: only its first occurrence counts (1/61).
        assert_eq!(fused[1].0, 1);
        assert!(approx(fused[1].1, 1.0 / 61.0), "{}", fused[1].1);
    }

    #[test]
    fn rrf_empty_rankings_yield_empty() {
        assert!(rrf_fuse(&[], 60, 10).is_empty());
        assert!(rrf_fuse(&[vec![], vec![]], 60, 10).is_empty());
        assert!(rrf_fuse(&[vec![1, 2]], 60, 0).is_empty());
    }

    /// Three chunks: A matches the query term and is nearest the query
    /// vector; B matches the term but its vector is under another model;
    /// C matches the term and has no embedding at all.
    fn hybrid_fixture() -> (RagStore, i64, i64, i64) {
        let store = RagStore::open_in_memory().unwrap();
        let doc_id = store
            .insert_document(
                "T",
                "t.txt",
                "txt",
                "sha",
                &[
                    draft("sourdough bread at home"),
                    draft("sourdough starter schedule"),
                    draft("sourdough crust scoring"),
                ],
            )
            .unwrap();
        let chunks = store.chunks_for_doc(doc_id).unwrap();
        store
            .set_embedding(chunks[0].id, "model-m", &[1.0, 0.0])
            .unwrap();
        store
            .set_embedding(chunks[1].id, "model-other", &[1.0, 0.0])
            .unwrap();
        (store, chunks[0].id, chunks[1].id, chunks[2].id)
    }

    #[test]
    fn hybrid_search_ranks_term_and_vector_match_first() {
        let (store, a, _b, _c) = hybrid_fixture();
        let hits = hybrid_search(&store, "sourdough", &[1.0, 0.0], "model-m", 50, 50, 8).unwrap();
        assert!(!hits.is_empty());
        assert_eq!(hits[0].chunk_id, a);
        assert_eq!(hits[0].vector_rank, Some(1));
        assert!(hits[0].fts_rank.is_some());
        let score = hits[0].vector_score.unwrap();
        assert!((score - 1.0).abs() < 1e-6, "{score}");
    }

    #[test]
    fn hybrid_search_model_filter_excludes_other_model_vectors() {
        let (store, _a, b, _c) = hybrid_fixture();
        let hits = hybrid_search(&store, "sourdough", &[1.0, 0.0], "model-m", 50, 50, 8).unwrap();
        let hit_b = hits.iter().find(|h| h.chunk_id == b).unwrap();
        // B's identical vector is stored under another model: no vector rank.
        assert_eq!(hit_b.vector_rank, None);
        assert_eq!(hit_b.vector_score, None);
        assert!(hit_b.fts_rank.is_some());
    }

    #[test]
    fn hybrid_search_fts_only_hit_returned_via_fusion() {
        let (store, _a, _b, c) = hybrid_fixture();
        let hits = hybrid_search(&store, "sourdough", &[1.0, 0.0], "model-m", 50, 50, 8).unwrap();
        let hit_c = hits.iter().find(|h| h.chunk_id == c).unwrap();
        assert!(hit_c.fts_rank.is_some());
        assert_eq!(hit_c.vector_rank, None);
        assert_eq!(hit_c.vector_score, None);
        assert!(hit_c.rrf_score > 0.0);
    }
}
