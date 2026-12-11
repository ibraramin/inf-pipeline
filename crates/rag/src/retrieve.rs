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
    /// Cross-encoder rerank score, set only by callers that rerank (the CLI
    /// `inf search --rerank-model` path); `hybrid_search` leaves it `None`.
    pub rerank_score: Option<f32>,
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
    hybrid_search_with_k(
        store,
        query_text,
        query_embedding,
        embedding_model,
        fts_limit,
        vec_limit,
        limit,
        60,
    )
}

/// Hybrid search with a caller-chosen RRF constant (`rag.rrf_k` in
/// `inf-config`); `hybrid_search` delegates here with the canonical 60.
// Mirrors the 7-arg hybrid_search; a params struct would churn every caller.
#[allow(clippy::too_many_arguments)]
pub fn hybrid_search_with_k(
    store: &RagStore,
    query_text: &str,
    query_embedding: &[f32],
    embedding_model: &str,
    fts_limit: usize,
    vec_limit: usize,
    limit: usize,
    rrf_k: u64,
) -> Result<Vec<HybridHit>, StoreError> {
    let fts = store.fts_search(query_text, fts_limit)?;
    let vectors = store.exact_vector_search(query_embedding, embedding_model, vec_limit)?;

    let fts_ranking: Vec<i64> = fts.iter().map(|(id, _)| *id).collect();
    let vector_ranking: Vec<i64> = vectors.iter().map(|(id, _)| *id).collect();
    let k = usize::try_from(rrf_k).unwrap_or(usize::MAX);
    let fused = rrf_fuse(&[fts_ranking, vector_ranking], k, limit);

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
            rerank_score: None,
        })
        .collect())
}

/// Maximal Marginal Relevance (MMR) greedy selection.
///
/// `candidates` are `(chunk_id, relevance_score, embedding)` triples; ids are
/// assumed unique. Relevance is normalised by dividing by the maximum
/// relevance in the set (`max <= 0` — including all-negative sets — makes
/// every normalised relevance 0; a non-finite relevance counts as 0).
///
/// Selection is greedy and fully deterministic:
///
/// - First pick: highest (normalised) relevance, ties broken by smaller
///   chunk id — regardless of `lambda`.
/// - Each subsequent pick maximises
///   `lambda * rel_norm - (1 - lambda) * max_cosine_to_selected`, with ties
///   broken by smaller chunk id.
///
/// Cosine is computed in `f64`; a zero-norm vector has similarity 0 to
/// everything (including itself). Vectors of differing lengths are compared
/// over their shared prefix (norms still span the full vectors).
///
/// `lambda = 1.0` is pure relevance order; `lambda = 0.0` is maximum
/// diversity after the first (most-relevant) pick. A `lambda` outside
/// `[0, 1]` is clamped (NaN counts as 1.0). Returns at most `limit` ids in
/// selection order. Panic-free on empty/zero inputs.
pub fn mmr_select(candidates: &[(i64, f64, Vec<f32>)], lambda: f64, limit: usize) -> Vec<i64> {
    if candidates.is_empty() || limit == 0 {
        return Vec::new();
    }
    let lambda = if lambda.is_nan() {
        1.0
    } else {
        lambda.clamp(0.0, 1.0)
    };

    let max_rel = candidates
        .iter()
        .map(|(_, rel, _)| if rel.is_finite() { *rel } else { 0.0 })
        .fold(f64::NEG_INFINITY, f64::max);
    let rel_norm = |rel: f64| -> f64 {
        if max_rel <= 0.0 || !rel.is_finite() {
            0.0
        } else {
            rel / max_rel
        }
    };

    let norms: Vec<f64> = candidates
        .iter()
        .map(|(_, _, v)| v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt())
        .collect();
    let cosine = |a: usize, b: usize| -> f64 {
        let (na, nb) = (norms[a], norms[b]);
        if na == 0.0 || nb == 0.0 || !na.is_finite() || !nb.is_finite() {
            return 0.0;
        }
        let dot: f64 = candidates[a]
            .2
            .iter()
            .zip(candidates[b].2.iter())
            .map(|(x, y)| f64::from(*x) * f64::from(*y))
            .sum();
        let sim = dot / (na * nb);
        if sim.is_finite() {
            sim
        } else {
            0.0
        }
    };

    let mut selected: Vec<usize> = Vec::new();
    let mut taken = vec![false; candidates.len()];
    while selected.len() < limit && selected.len() < candidates.len() {
        let mut best: Option<usize> = None;
        let mut best_score = f64::NEG_INFINITY;
        for (i, (id, rel, _)) in candidates.iter().enumerate() {
            if taken[i] {
                continue;
            }
            let score = if selected.is_empty() {
                rel_norm(*rel)
            } else {
                let max_sim = selected
                    .iter()
                    .map(|&s| cosine(i, s))
                    .fold(f64::NEG_INFINITY, f64::max);
                lambda * rel_norm(*rel) - (1.0 - lambda) * max_sim
            };
            let better = match best {
                None => true,
                Some(b) => score > best_score || (score == best_score && *id < candidates[b].0),
            };
            if better {
                best = Some(i);
                best_score = score;
            }
        }
        match best {
            Some(i) => {
                taken[i] = true;
                selected.push(i);
            }
            None => break,
        }
    }
    selected.iter().map(|&i| candidates[i].0).collect()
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
        assert_eq!(hits[0].rerank_score, None);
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

    #[test]
    fn hybrid_search_with_k_differs_from_default_k() {
        // Scores depend on k even when order does not: with k=60 the top hit
        // scores 1/(60+1)+1/(60+1); with k=1 it scores 1/2+1/2.
        let (store, a, _b, _c) = hybrid_fixture();
        let at60 = hybrid_search(&store, "sourdough", &[1.0, 0.0], "model-m", 50, 50, 8).unwrap();
        let at1 = hybrid_search_with_k(&store, "sourdough", &[1.0, 0.0], "model-m", 50, 50, 8, 1)
            .unwrap();
        let s60 = at60.iter().find(|h| h.chunk_id == a).unwrap().rrf_score;
        let s1 = at1.iter().find(|h| h.chunk_id == a).unwrap().rrf_score;
        assert!(s1 > s60, "k=1 score {s1} should exceed k=60 score {s60}");
        // A is vector rank 1; its FTS rank differs (BM25 over 3 near-identical
        // docs), so k=1 score is a sum of two 1/(1+rank) terms < 1.0.
        assert!(s1 > 0.5 && s1 < 1.0, "k=1 fused score: {s1}");
    }

    fn cand(id: i64, rel: f64, v: &[f32]) -> (i64, f64, Vec<f32>) {
        (id, rel, v.to_vec())
    }

    #[test]
    fn mmr_lambda_picks_diverse_second_when_relevance_close() {
        // (a) 1 and 2 are identical vectors; 3 is orthogonal. max_rel = 1.0.
        let candidates = vec![
            cand(1, 1.0, &[1.0, 0.0]),
            cand(2, 0.95, &[1.0, 0.0]),
            cand(3, 0.9, &[0.0, 1.0]),
        ];
        // First pick: 1 (rel 1.0).
        // Second, lambda=0.7:
        //   2: 0.7*0.95 - 0.3*cos([1,0],[1,0]) = 0.665 - 0.3*1 = 0.365
        //   3: 0.7*0.90 - 0.3*cos([0,1],[1,0]) = 0.63  - 0.3*0 = 0.63
        // So the diverse 3 wins second despite lower relevance.
        assert_eq!(mmr_select(&candidates, 0.7, 3), vec![1, 3, 2]);
    }

    #[test]
    fn mmr_lambda_one_is_pure_relevance_order() {
        // (b) lambda=1: score = rel_norm only, input order must not matter.
        let candidates = vec![
            cand(5, 0.5, &[1.0, 0.0]),
            cand(2, 0.9, &[1.0, 0.0]),
            cand(9, 0.9, &[0.0, 1.0]),
            cand(1, 0.1, &[1.0, 1.0]),
        ];
        // rel_norm (max 0.9): 2 and 9 tie at 1.0 -> smaller id 2 first.
        assert_eq!(mmr_select(&candidates, 1.0, 4), vec![2, 9, 5, 1]);
    }

    #[test]
    fn mmr_lambda_zero_is_max_diversity_after_first() {
        // (c) lambda=0: first = max relevance, then min max-cosine.
        let candidates = vec![
            cand(1, 1.0, &[1.0, 0.0]),
            cand(2, 0.99, &[1.0, 0.0]),
            cand(3, 0.1, &[0.0, 1.0]),
            cand(4, 0.5, &[-1.0, 0.0]),
        ];
        // First: 1. Scores (=-max_cos_to_selected):
        //   2: -cos([1,0],[1,0])  = -1
        //   3: -cos([0,1],[1,0])  = 0
        //   4: -cos([-1,0],[1,0]) = 1   -> second pick 4
        // Then (selected {1,4}): 3 has max_cos 0 -> 0; 2 has max_cos 1 -> -1.
        assert_eq!(mmr_select(&candidates, 0.0, 4), vec![1, 4, 3, 2]);
    }

    #[test]
    fn mmr_limit_truncation_and_empty() {
        // (d)
        let candidates = vec![
            cand(1, 1.0, &[1.0, 0.0]),
            cand(2, 0.95, &[1.0, 0.0]),
            cand(3, 0.9, &[0.0, 1.0]),
        ];
        assert_eq!(mmr_select(&candidates, 0.7, 1), vec![1]);
        assert_eq!(mmr_select(&candidates, 0.7, 2), vec![1, 3]);
        assert!(mmr_select(&candidates, 0.7, 0).is_empty());
        assert!(mmr_select(&[], 0.7, 5).is_empty());
        // Limit beyond candidate count returns all candidates.
        assert_eq!(mmr_select(&candidates, 0.7, 99), vec![1, 3, 2]);
    }

    #[test]
    fn mmr_zero_norm_embedding_has_zero_similarity() {
        // (e) Zero-norm vector: similarity 0 to everything, no panic.
        let candidates = vec![
            cand(1, 1.0, &[1.0, 0.0]),
            cand(2, 0.9, &[0.0, 0.0]),
            cand(3, 0.95, &[1.0, 0.0]),
        ];
        // First: 1. lambda=0.5:
        //   2: 0.5*0.9  - 0.5*0 (zero-norm sim) = 0.45
        //   3: 0.5*0.95 - 0.5*1 (identical)     = -0.025
        assert_eq!(mmr_select(&candidates, 0.5, 3), vec![1, 2, 3]);

        // Zero-norm candidate with the top relevance is picked first, and
        // every other candidate then has similarity 0 to it (pure rel_norm
        // ordering by lambda*rel_norm): 3 (0.5*0.9) before 1 (0.5*0.5).
        let top_zero = vec![
            cand(1, 0.5, &[1.0, 0.0]),
            cand(2, 1.0, &[0.0, 0.0]),
            cand(3, 0.9, &[1.0, 0.0]),
        ];
        assert_eq!(mmr_select(&top_zero, 0.5, 3), vec![2, 3, 1]);
    }

    #[test]
    fn mmr_ties_are_deterministic_by_smaller_id() {
        // (f) Equal relevance, identical vectors, shuffled input order.
        let forward = vec![
            cand(3, 1.0, &[1.0, 0.0]),
            cand(1, 1.0, &[1.0, 0.0]),
            cand(2, 1.0, &[1.0, 0.0]),
        ];
        let reversed: Vec<_> = forward.iter().rev().cloned().collect();
        // First: tie at rel_norm 1.0 -> id 1.
        // Then every score = 0.5*1 - 0.5*1 = 0 -> next smallest id each time.
        assert_eq!(mmr_select(&forward, 0.5, 3), vec![1, 2, 3]);
        assert_eq!(mmr_select(&reversed, 0.5, 3), vec![1, 2, 3]);
    }

    #[test]
    fn mmr_nonpositive_max_relevance_zeroes_relevance() {
        // max <= 0 -> all rel_norm 0. At lambda=1 every score is 0, so the
        // order is chunk-id ascending regardless of input order.
        let candidates = vec![
            cand(3, -1.0, &[1.0, 0.0]),
            cand(1, -5.0, &[0.0, 1.0]),
            cand(2, 0.0, &[1.0, 1.0]),
        ];
        assert_eq!(mmr_select(&candidates, 1.0, 3), vec![1, 2, 3]);
    }

    #[test]
    fn mmr_nan_lambda_behaves_as_one() {
        // (A3-i) NaN lambda is treated as 1.0: pure relevance order.
        // Same fixture as mmr_lambda_one_is_pure_relevance_order;
        // rel_norm (max 0.9): 2 and 9 tie at 1.0 -> smaller id 2 first,
        // then 9, then 5 (0.5/0.9), then 1 (0.1/0.9).
        let candidates = vec![
            cand(5, 0.5, &[1.0, 0.0]),
            cand(2, 0.9, &[1.0, 0.0]),
            cand(9, 0.9, &[0.0, 1.0]),
            cand(1, 0.1, &[1.0, 1.0]),
        ];
        assert_eq!(mmr_select(&candidates, f64::NAN, 4), vec![2, 9, 5, 1]);
        assert_eq!(
            mmr_select(&candidates, f64::NAN, 4),
            mmr_select(&candidates, 1.0, 4)
        );
    }

    #[test]
    fn mmr_differing_length_embeddings_use_prefix_cosine() {
        // (A3-ii) Cosine over the shared prefix with full-vector norms —
        // equivalent to zero-padding the shorter vector.
        //   cos([1,0], [1e-6,0,1])
        //     = (1*1e-6 + 0*0) / (|[1,0]| * |[1e-6,0,1]|)
        //     = 1e-6 / (1 * sqrt(1e-12 + 1)) ≈ 1e-6 (near-orthogonal).
        // max_rel = 1.0. First pick: 1 (rel 1.0). lambda=0.7:
        //   2: 0.7*0.95 - 0.3*cos([1,0],[1,0])        = 0.665 - 0.3    = 0.365
        //   3: 0.7*0.90 - 0.3*cos([1,0],[1e-6,0,1])   = 0.63 - 0.3e-6  ≈ 0.63
        // So the (near-)orthogonal 3 wins second; 2 last.
        let candidates = vec![
            cand(1, 1.0, &[1.0, 0.0]),
            cand(2, 0.95, &[1.0, 0.0]),
            cand(3, 0.9, &[1e-6, 0.0, 1.0]),
        ];
        assert_eq!(mmr_select(&candidates, 0.7, 3), vec![1, 3, 2]);
    }

    #[test]
    fn mmr_non_finite_relevance_counts_as_zero() {
        // (A3-iii) NaN and +inf relevance both count as 0 (max is taken
        // over finite values only: here 1.0 from id 4).
        // rel_norm: 4 -> 1.0, 1 -> 0.5, 2 -> 0, 3 -> 0.
        // lambda=1.0 (pure relevance): 4, 1, then the zero-relevance tie
        // 2 vs 3 broken by smaller id.
        let candidates = vec![
            cand(1, 0.5, &[1.0, 0.0]),
            cand(2, f64::NAN, &[1.0, 0.0]),
            cand(3, f64::INFINITY, &[0.0, 1.0]),
            cand(4, 1.0, &[1.0, 0.0]),
        ];
        assert_eq!(mmr_select(&candidates, 1.0, 4), vec![4, 1, 2, 3]);
    }
}
