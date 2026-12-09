//! Logit comparison and gate reporting for the llama.cpp parity harness.
//!
//! The P1 roadmap gates the dense Qwen3 runtime on cosine similarity of the
//! final-token logits (`>= 0.999`) and top-1 agreement over a prompt set
//! (`>= 4/5`). This module holds the arithmetic and the report aggregation;
//! file formats and process orchestration live in `scripts/parity.sh`.

use std::fmt;
use std::io;
use std::path::Path;
use std::sync::{Arc, Mutex};

/// P1 cosine threshold from `docs/plans/0001-roadmap.md`.
pub const P1_COSINE_MIN: f32 = 0.999;
/// P1 minimum number of top-1 agreements.
pub const P1_TOP1_MIN: usize = 4;

/// Comparison failure.
#[derive(Debug, Clone, PartialEq)]
pub enum ParityError {
    /// One of the inputs is empty.
    Empty,
    /// The inputs have different lengths.
    LengthMismatch {
        /// Length of the reference vector.
        reference: usize,
        /// Length of the candidate vector.
        candidate: usize,
    },
    /// A component is NaN or infinite.
    NonFinite {
        /// Index of the first offending component.
        index: usize,
    },
    /// A vector has zero norm, so cosine is undefined.
    ZeroNorm {
        /// Which side was degenerate (`"reference"` or `"candidate"`).
        side: &'static str,
    },
}

impl fmt::Display for ParityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => write!(f, "parity: empty input"),
            Self::LengthMismatch {
                reference,
                candidate,
            } => write!(
                f,
                "parity: length mismatch (reference {reference}, candidate {candidate})"
            ),
            Self::NonFinite { index } => {
                write!(f, "parity: non-finite component at index {index}")
            }
            Self::ZeroNorm { side } => write!(f, "parity: {side} vector has zero norm"),
        }
    }
}

impl std::error::Error for ParityError {}

/// Per-case comparison result.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Comparison {
    /// Cosine similarity of the two logit vectors.
    pub cosine: f32,
    /// Root-mean-square difference.
    pub rmse: f32,
    /// Largest absolute component difference.
    pub max_abs_diff: f32,
    /// Argmax token of the reference logits.
    pub reference_top1: u32,
    /// Argmax token of the candidate logits.
    pub candidate_top1: u32,
}

impl Comparison {
    /// Whether both sides picked the same next token.
    pub fn top1_match(&self) -> bool {
        self.reference_top1 == self.candidate_top1
    }
}

/// Validate equal length and finiteness before any arithmetic.
fn check(a: &[f32], b: &[f32]) -> Result<(), ParityError> {
    if a.is_empty() || b.is_empty() {
        return Err(ParityError::Empty);
    }
    if a.len() != b.len() {
        return Err(ParityError::LengthMismatch {
            reference: a.len(),
            candidate: b.len(),
        });
    }
    for (index, (x, y)) in a.iter().zip(b).enumerate() {
        if !x.is_finite() || !y.is_finite() {
            return Err(ParityError::NonFinite { index });
        }
    }
    Ok(())
}

/// Cosine similarity, accumulated in `f64` for stability.
pub fn cosine(a: &[f32], b: &[f32]) -> Result<f32, ParityError> {
    check(a, b)?;
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (x, y) in a.iter().zip(b) {
        let (x, y) = (f64::from(*x), f64::from(*y));
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if na == 0.0 {
        return Err(ParityError::ZeroNorm { side: "reference" });
    }
    if nb == 0.0 {
        return Err(ParityError::ZeroNorm { side: "candidate" });
    }
    Ok((dot / (na.sqrt() * nb.sqrt())) as f32)
}

/// Full comparison of reference and candidate logits.
pub fn compare(reference: &[f32], candidate: &[f32]) -> Result<Comparison, ParityError> {
    check(reference, candidate)?;
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut sq_diff = 0.0f64;
    let mut max_abs_diff = 0.0f32;
    for (x, y) in reference.iter().zip(candidate) {
        let (x, y) = (f64::from(*x), f64::from(*y));
        dot += x * y;
        na += x * x;
        nb += y * y;
        let diff = (x - y).abs();
        sq_diff += diff * diff;
        max_abs_diff = max_abs_diff.max(diff as f32);
    }
    if na == 0.0 {
        return Err(ParityError::ZeroNorm { side: "reference" });
    }
    if nb == 0.0 {
        return Err(ParityError::ZeroNorm { side: "candidate" });
    }
    let n = reference.len() as f64;
    Ok(Comparison {
        cosine: (dot / (na.sqrt() * nb.sqrt())) as f32,
        rmse: (sq_diff / n).sqrt() as f32,
        max_abs_diff,
        reference_top1: argmax(reference),
        candidate_top1: argmax(candidate),
    })
}

/// Index of the largest value (lowest index on ties).
pub fn argmax(values: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut best_value = f32::NEG_INFINITY;
    for (i, v) in values.iter().enumerate() {
        if *v > best_value {
            best_value = *v;
            best = i;
        }
    }
    best as u32
}

/// Top-`k` `(id, logit)` pairs, descending by logit.
pub fn top_k(logits: &[f32], k: usize) -> Vec<(u32, f32)> {
    let mut ranked: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, v)| (i as u32, *v))
        .collect();
    ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    ranked.truncate(k);
    ranked
}

/// One named case in a gate run.
#[derive(Debug, Clone, PartialEq)]
pub struct CaseResult {
    /// Case name (prompt label).
    pub name: String,
    /// Comparison for the final-token logits.
    pub comparison: Comparison,
}

/// Aggregated gate outcome.
#[derive(Debug, Clone, PartialEq)]
pub struct GateReport {
    /// Cosine floor applied to every case.
    pub cosine_min: f32,
    /// Minimum number of top-1 agreements.
    pub top1_min: usize,
    /// Case results in run order.
    pub cases: Vec<CaseResult>,
}

impl GateReport {
    /// New empty report with the given thresholds.
    pub fn new(cosine_min: f32, top1_min: usize) -> Self {
        Self {
            cosine_min,
            top1_min,
            cases: Vec::new(),
        }
    }

    /// Report with the P1 roadmap thresholds.
    pub fn p1() -> Self {
        Self::new(P1_COSINE_MIN, P1_TOP1_MIN)
    }

    /// Append one case.
    pub fn push(&mut self, name: impl Into<String>, comparison: Comparison) {
        self.cases.push(CaseResult {
            name: name.into(),
            comparison,
        });
    }

    /// Lowest cosine across all cases (1.0 for an empty report).
    pub fn min_cosine(&self) -> f32 {
        self.cases
            .iter()
            .map(|case| case.comparison.cosine)
            .fold(1.0f32, f32::min)
    }

    /// Number of cases whose top-1 token agrees.
    pub fn top1_matches(&self) -> usize {
        self.cases
            .iter()
            .filter(|case| case.comparison.top1_match())
            .count()
    }

    /// Whether every cosine clears the floor and enough top-1s agree.
    pub fn passes(&self) -> bool {
        !self.cases.is_empty()
            && self
                .cases
                .iter()
                .all(|case| case.comparison.cosine >= self.cosine_min)
            && self.top1_matches() >= self.top1_min
    }

    /// Human-readable multi-line summary, ending in `PASS` or `FAIL`.
    pub fn summary(&self) -> String {
        let mut out = String::new();
        for case in &self.cases {
            let c = &case.comparison;
            out.push_str(&format!(
                "{:<28} cosine {:.6}  rmse {:.5}  maxdiff {:.4}  top1 {} vs {}{}\n",
                case.name,
                c.cosine,
                c.rmse,
                c.max_abs_diff,
                c.reference_top1,
                c.candidate_top1,
                if c.top1_match() { "" } else { "  MISMATCH" }
            ));
        }
        out.push_str(&format!(
            "min cosine {:.6} (>= {:.3}), top-1 {}/{} (>= {}) -> {}\n",
            self.min_cosine(),
            self.cosine_min,
            self.top1_matches(),
            self.cases.len(),
            self.top1_min,
            if self.passes() { "PASS" } else { "FAIL" }
        ));
        out
    }
}

/// One named tensor record in an INFL v2 per-layer dump.
#[derive(Debug, Clone, PartialEq)]
pub struct InflRecord {
    /// Record (layer/tensor) name.
    pub name: String,
    /// Tensor shape, row-major; at least one dimension.
    pub shape: Vec<u32>,
    /// Row-major data; length must equal the product of `shape`.
    pub data: Vec<f32>,
}

/// Shared sink collecting [`InflRecord`]s for a later INFL v2 write.
pub type TraceSink = Arc<Mutex<Vec<InflRecord>>>;

/// Append one record to `sink`; a no-op when `sink` is `None`.
pub fn trace_push(sink: &Option<TraceSink>, name: &str, shape: Vec<u32>, data: Vec<f32>) {
    if let Some(sink) = sink {
        let mut guard = sink.lock().unwrap_or_else(|e| e.into_inner());
        guard.push(InflRecord {
            name: name.to_string(),
            shape,
            data,
        });
    }
}

fn infl_invalid(message: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn checked_dims_product(shape: &[u32]) -> io::Result<u32> {
    let mut product: u32 = 1;
    for &dim in shape {
        product = product.checked_mul(dim).ok_or_else(|| {
            infl_invalid(format!(
                "INFL v2: dims product overflow for shape {shape:?}"
            ))
        })?;
    }
    Ok(product)
}

/// Write `records` in INFL v2 format (see module docs / spec):
/// `"INFL"`, u32 version=2, u32 n_records, then per record u16 name_len +
/// name, u32 ndim + dims, u32 n_elems, f32[n_elems] row-major. All LE.
///
/// Every record is validated before anything is written.
pub fn write_infl_v2(path: &Path, records: &[InflRecord]) -> io::Result<()> {
    for record in records {
        if record.name.len() > usize::from(u16::MAX) {
            return Err(infl_invalid(format!(
                "INFL v2: record name too long ({} bytes): {:?}",
                record.name.len(),
                record.name
            )));
        }
        if record.shape.is_empty() {
            return Err(infl_invalid(format!(
                "INFL v2: record {:?} has ndim 0 (must be >= 1)",
                record.name
            )));
        }
        let expected = checked_dims_product(&record.shape)?;
        if record.data.len() != usize::try_from(expected).unwrap_or(usize::MAX) {
            return Err(infl_invalid(format!(
                "INFL v2: record {:?} data length {} != product of shape {:?} ({expected})",
                record.name,
                record.data.len(),
                record.shape
            )));
        }
    }
    if records.len() > usize::try_from(u32::MAX).unwrap_or(usize::MAX) {
        return Err(infl_invalid("INFL v2: too many records".to_string()));
    }
    let mut out: Vec<u8> = Vec::new();
    out.extend_from_slice(b"INFL");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(records.len() as u32).to_le_bytes());
    for record in records {
        out.extend_from_slice(&(record.name.len() as u16).to_le_bytes());
        out.extend_from_slice(record.name.as_bytes());
        out.extend_from_slice(&(record.shape.len() as u32).to_le_bytes());
        for &dim in &record.shape {
            out.extend_from_slice(&dim.to_le_bytes());
        }
        out.extend_from_slice(&(record.data.len() as u32).to_le_bytes());
        for value in &record.data {
            out.extend_from_slice(&value.to_le_bytes());
        }
    }
    std::fs::write(path, out)
}

fn read_exact<'a>(data: &'a [u8], offset: &mut usize, n: usize) -> io::Result<&'a [u8]> {
    let end = offset
        .checked_add(n)
        .ok_or_else(|| infl_invalid("INFL v2: truncated data (offset overflow)".to_string()))?;
    let slice = data.get(*offset..end).ok_or_else(|| {
        infl_invalid(format!(
            "INFL v2: truncated data (need {n} bytes at offset {}, file is {} bytes)",
            *offset,
            data.len()
        ))
    })?;
    *offset = end;
    Ok(slice)
}

fn read_u16(data: &[u8], offset: &mut usize) -> io::Result<u16> {
    let b = read_exact(data, offset, 2)?;
    Ok(u16::from_le_bytes([b[0], b[1]]))
}

fn read_u32(data: &[u8], offset: &mut usize) -> io::Result<u32> {
    let b = read_exact(data, offset, 4)?;
    Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

/// Read an INFL v2 file written by [`write_infl_v2`].
pub fn read_infl_v2(path: &Path) -> io::Result<Vec<InflRecord>> {
    let data = std::fs::read(path)?;
    let mut offset = 0usize;
    let magic = read_exact(&data, &mut offset, 4)?;
    if magic != b"INFL" {
        return Err(infl_invalid(format!(
            "INFL v2: bad magic {magic:?} (expected \"INFL\")"
        )));
    }
    let version = read_u32(&data, &mut offset)?;
    if version != 2 {
        return Err(infl_invalid(format!(
            "INFL v2: unsupported version {version}; INFL v1 has a different layout and is not readable by this reader"
        )));
    }
    let n_records = read_u32(&data, &mut offset)?;
    let mut records = Vec::new();
    for index in 0..n_records {
        let name_len = usize::from(read_u16(&data, &mut offset)?);
        let name_bytes = read_exact(&data, &mut offset, name_len)?;
        let name = String::from_utf8(name_bytes.to_vec()).map_err(|e| {
            infl_invalid(format!(
                "INFL v2: record {index} name is not valid UTF-8: {e}"
            ))
        })?;
        let ndim = read_u32(&data, &mut offset)?;
        if ndim == 0 {
            return Err(infl_invalid(format!(
                "INFL v2: record {index} ({name:?}) has ndim 0 (must be >= 1)"
            )));
        }
        let mut shape = Vec::new();
        for _ in 0..ndim {
            shape.push(read_u32(&data, &mut offset)?);
        }
        let n_elems = read_u32(&data, &mut offset)?;
        let expected = checked_dims_product(&shape).map_err(|e| {
            infl_invalid(format!(
                "INFL v2: record {index} ({name:?}): {}",
                e.get_ref()
                    .map(|m| m.to_string())
                    .unwrap_or_else(|| e.to_string())
            ))
        })?;
        if n_elems != expected {
            return Err(infl_invalid(format!(
                "INFL v2: record {index} ({name:?}) n_elems {n_elems} != product of shape {shape:?} ({expected})"
            )));
        }
        let mut values = Vec::new();
        for _ in 0..n_elems {
            let b = read_exact(&data, &mut offset, 4)?;
            values.push(f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
        }
        records.push(InflRecord {
            name,
            shape,
            data: values,
        });
    }
    if offset != data.len() {
        return Err(infl_invalid(format!(
            "INFL v2: {} trailing bytes after last record",
            data.len() - offset
        )));
    }
    Ok(records)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_vectors_have_unit_cosine() {
        let v = [0.5f32, -1.25, 3.0, 0.0];
        let c = compare(&v, &v).unwrap();
        assert!((c.cosine - 1.0).abs() < 1e-6);
        assert_eq!(c.rmse, 0.0);
        assert_eq!(c.max_abs_diff, 0.0);
        assert!(c.top1_match());
    }

    #[test]
    fn orthogonal_vectors_have_zero_cosine() {
        let c = compare(&[1.0, 0.0], &[0.0, 2.0]).unwrap();
        assert!(c.cosine.abs() < 1e-6);
    }

    #[test]
    fn opposite_vectors_have_negative_cosine() {
        let c = compare(&[1.0, 2.0], &[-1.0, -2.0]).unwrap();
        assert!((c.cosine + 1.0).abs() < 1e-6);
        assert!(!c.top1_match());
    }

    #[test]
    fn length_mismatch_is_rejected() {
        assert_eq!(
            cosine(&[1.0], &[1.0, 2.0]),
            Err(ParityError::LengthMismatch {
                reference: 1,
                candidate: 2
            })
        );
    }

    #[test]
    fn empty_input_is_rejected() {
        assert_eq!(cosine(&[], &[]), Err(ParityError::Empty));
    }

    #[test]
    fn non_finite_components_are_rejected() {
        assert_eq!(
            compare(&[1.0, f32::NAN], &[1.0, 2.0]),
            Err(ParityError::NonFinite { index: 1 })
        );
    }

    #[test]
    fn zero_norm_is_rejected() {
        assert_eq!(
            cosine(&[0.0, 0.0], &[1.0, 2.0]),
            Err(ParityError::ZeroNorm { side: "reference" })
        );
    }

    #[test]
    fn top_k_is_descending_and_truncated() {
        let ranked = top_k(&[0.1, 5.0, 2.0, 4.0], 2);
        assert_eq!(ranked.len(), 2);
        assert_eq!(ranked[0].0, 1);
        assert_eq!(ranked[1].0, 3);
    }

    #[test]
    fn gate_requires_every_cosine_and_enough_top1s() {
        let mut report = GateReport::p1();
        assert!(!report.passes(), "empty report cannot pass");
        for _ in 0..5 {
            report.push("ok", compare(&[1.0, 2.0], &[1.0, 2.0]).unwrap());
        }
        assert!(report.passes());
        // One bad cosine fails the gate even with all top-1s agreeing.
        let mut report = GateReport::p1();
        for _ in 0..4 {
            report.push("ok", compare(&[1.0, 2.0], &[1.0, 2.0]).unwrap());
        }
        report.push("bad", compare(&[1.0, 2.0], &[2.0, 1.0]).unwrap());
        assert!(!report.passes());
        assert_eq!(report.top1_matches(), 4);
        assert!(report.summary().ends_with("FAIL\n"));
    }

    fn temp_infl(tag: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("infl_v2_{tag}_{}.bin", std::process::id()))
    }

    #[test]
    fn infl_v2_roundtrip_two_records() {
        let records = vec![
            InflRecord {
                name: "layer_0".to_string(),
                shape: vec![3],
                data: vec![1.0, -2.5, 3.25],
            },
            InflRecord {
                name: "layer_1".to_string(),
                shape: vec![2, 2],
                data: vec![0.0, 1.5, -0.5, 4.0],
            },
        ];
        let path = temp_infl("roundtrip");
        let result = write_infl_v2(&path, &records)
            .and_then(|()| read_infl_v2(&path))
            .map_err(|e| e.to_string());
        let _ = std::fs::remove_file(&path);
        assert_eq!(result.unwrap(), records);
    }

    #[test]
    fn infl_v2_empty_records_roundtrip() {
        let path = temp_infl("empty");
        let result = write_infl_v2(&path, &[])
            .and_then(|()| read_infl_v2(&path))
            .map_err(|e| e.to_string());
        let _ = std::fs::remove_file(&path);
        assert_eq!(result.unwrap(), Vec::<InflRecord>::new());
    }

    #[test]
    fn infl_v2_reader_rejects_v1_header() {
        let path = temp_infl("v1");
        let mut bytes = b"INFL".to_vec();
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        let err = std::fs::write(&path, &bytes)
            .map_err(|e| e.to_string())
            .and_then(|()| read_infl_v2(&path).map(|_| ()).map_err(|e| e.to_string()))
            .unwrap_err();
        let _ = std::fs::remove_file(&path);
        assert!(err.contains("INFL v1"), "unexpected error: {err}");
    }

    #[test]
    fn infl_v2_reader_rejects_truncated_file() {
        let path = temp_infl("truncated");
        let records = vec![InflRecord {
            name: "layer_0".to_string(),
            shape: vec![2, 2],
            data: vec![1.0, 2.0, 3.0, 4.0],
        }];
        let err = write_infl_v2(&path, &records)
            .and_then(|()| {
                let mut bytes = std::fs::read(&path)?;
                bytes.truncate(bytes.len() - 3);
                std::fs::write(&path, &bytes)?;
                read_infl_v2(&path).map(|_| ())
            })
            .unwrap_err();
        let _ = std::fs::remove_file(&path);
        assert!(
            err.to_string().contains("truncated"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn infl_v2_reader_rejects_bad_magic() {
        let path = temp_infl("badmagic");
        let mut bytes = b"NOPE".to_vec();
        bytes.extend_from_slice(&2u32.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        let err = std::fs::write(&path, &bytes)
            .map_err(|e| e.to_string())
            .and_then(|()| read_infl_v2(&path).map(|_| ()).map_err(|e| e.to_string()))
            .unwrap_err();
        let _ = std::fs::remove_file(&path);
        assert!(err.contains("bad magic"), "unexpected error: {err}");
    }

    #[test]
    fn infl_v2_reader_rejects_trailing_bytes() {
        let path = temp_infl("trailing");
        let err = write_infl_v2(&path, &[])
            .and_then(|()| {
                let mut bytes = std::fs::read(&path)?;
                bytes.extend_from_slice(&[9, 9, 9]);
                std::fs::write(&path, &bytes)?;
                read_infl_v2(&path).map(|_| ())
            })
            .unwrap_err();
        let _ = std::fs::remove_file(&path);
        assert!(
            err.to_string().contains("trailing bytes"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn infl_v2_writer_rejects_data_shape_mismatch() {
        let path = temp_infl("mismatch");
        let _ = std::fs::remove_file(&path);
        let records = vec![InflRecord {
            name: "layer_0".to_string(),
            shape: vec![2, 2],
            data: vec![1.0, 2.0, 3.0],
        }];
        let err = write_infl_v2(&path, &records).unwrap_err();
        assert!(
            !path.exists(),
            "writer must validate before writing anything"
        );
        assert!(
            err.to_string().contains("data length"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn trace_push_noop_on_none_and_pushes_on_some() {
        trace_push(&None, "layer_0", vec![1], vec![1.0]);
        let sink: TraceSink = Arc::new(Mutex::new(Vec::new()));
        trace_push(&Some(sink.clone()), "layer_0", vec![2], vec![1.0, 2.0]);
        let guard = sink.lock().unwrap();
        assert_eq!(guard.len(), 1);
        assert_eq!(guard[0].name, "layer_0");
        assert_eq!(guard[0].shape, vec![2]);
        assert_eq!(guard[0].data, vec![1.0, 2.0]);
    }
}
