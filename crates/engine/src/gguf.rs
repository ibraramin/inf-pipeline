//! Spec-faithful GGUF v3 reader over memory-mapped or owned bytes.
//!
//! The reader is strict by design (audit F1/F2 in
//! `docs/audit/tiny-infer-2026-12-08.md`):
//!
//! - the dtype table mirrors `enum ggml_type` at the pinned llama.cpp commit
//!   (`5c28615b8266246ce5859320fad5ca622682e4aa`, ids 0–43);
//! - every tensor gets an exact byte extent from its declared shape and dtype;
//! - tensor offsets must be aligned, monotone and non-overlapping, and the
//!   payload must fit in the file;
//! - an unknown dtype id is a parse error, never an unbounded view.
//!
//! Derived in part from tiny-infer (MIT, Copyright (c) 2026 Ibrar Amin).

use std::fmt;
use std::fs::File;
use std::path::Path;

use crate::quant;

/// Magic prefix every GGUF file starts with.
pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";
/// Only GGUF v3 is in the wild for current models.
pub const GGUF_VERSION: u32 = 3;
/// Alignment used when a file does not declare `general.alignment`.
pub const DEFAULT_ALIGNMENT: usize = 32;
/// `GGML_MAX_DIMS`.
pub const MAX_DIMS: usize = 4;

/// Element type ids from `enum ggml_type` (llama.cpp `ggml.h`).
///
/// The ids are load-bearing: they are serialized in every GGUF tensor info.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
    IQ2XXS,
    IQ2XS,
    IQ3XXS,
    IQ1S,
    IQ4NL,
    IQ3S,
    IQ2S,
    IQ4XS,
    I8,
    I16,
    I32,
    I64,
    F64,
    IQ1M,
    BF16,
    TQ1_0,
    TQ2_0,
    MXFP4,
    NVFP4,
    Q1_0,
    Q2_0,
    F8E4M3,
}

impl DType {
    /// Map a serialized `ggml_type` id. Ids 4/5/31/32/33/36/37/38 were removed
    /// upstream and are rejected like any other unknown id.
    pub fn from_id(id: u32) -> Option<Self> {
        Some(match id {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            15 => Self::Q8K,
            16 => Self::IQ2XXS,
            17 => Self::IQ2XS,
            18 => Self::IQ3XXS,
            19 => Self::IQ1S,
            20 => Self::IQ4NL,
            21 => Self::IQ3S,
            22 => Self::IQ2S,
            23 => Self::IQ4XS,
            24 => Self::I8,
            25 => Self::I16,
            26 => Self::I32,
            27 => Self::I64,
            28 => Self::F64,
            29 => Self::IQ1M,
            30 => Self::BF16,
            34 => Self::TQ1_0,
            35 => Self::TQ2_0,
            39 => Self::MXFP4,
            40 => Self::NVFP4,
            41 => Self::Q1_0,
            42 => Self::Q2_0,
            43 => Self::F8E4M3,
            _ => return None,
        })
    }

    /// Serialized `ggml_type` id.
    pub fn id(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q4_1 => 3,
            Self::Q5_0 => 6,
            Self::Q5_1 => 7,
            Self::Q8_0 => 8,
            Self::Q8_1 => 9,
            Self::Q2K => 10,
            Self::Q3K => 11,
            Self::Q4K => 12,
            Self::Q5K => 13,
            Self::Q6K => 14,
            Self::Q8K => 15,
            Self::IQ2XXS => 16,
            Self::IQ2XS => 17,
            Self::IQ3XXS => 18,
            Self::IQ1S => 19,
            Self::IQ4NL => 20,
            Self::IQ3S => 21,
            Self::IQ2S => 22,
            Self::IQ4XS => 23,
            Self::I8 => 24,
            Self::I16 => 25,
            Self::I32 => 26,
            Self::I64 => 27,
            Self::F64 => 28,
            Self::IQ1M => 29,
            Self::BF16 => 30,
            Self::TQ1_0 => 34,
            Self::TQ2_0 => 35,
            Self::MXFP4 => 39,
            Self::NVFP4 => 40,
            Self::Q1_0 => 41,
            Self::Q2_0 => 42,
            Self::F8E4M3 => 43,
        }
    }

    /// Human-readable name matching `ggml_type_name` where it exists.
    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Q4_0 => "q4_0",
            Self::Q4_1 => "q4_1",
            Self::Q5_0 => "q5_0",
            Self::Q5_1 => "q5_1",
            Self::Q8_0 => "q8_0",
            Self::Q8_1 => "q8_1",
            Self::Q2K => "q2_K",
            Self::Q3K => "q3_K",
            Self::Q4K => "q4_K",
            Self::Q5K => "q5_K",
            Self::Q6K => "q6_K",
            Self::Q8K => "q8_K",
            Self::IQ2XXS => "iq2_xxs",
            Self::IQ2XS => "iq2_xs",
            Self::IQ3XXS => "iq3_xxs",
            Self::IQ1S => "iq1_s",
            Self::IQ4NL => "iq4_nl",
            Self::IQ3S => "iq3_s",
            Self::IQ2S => "iq2_s",
            Self::IQ4XS => "iq4_xs",
            Self::I8 => "i8",
            Self::I16 => "i16",
            Self::I32 => "i32",
            Self::I64 => "i64",
            Self::F64 => "f64",
            Self::IQ1M => "iq1_m",
            Self::BF16 => "bf16",
            Self::TQ1_0 => "tq1_0",
            Self::TQ2_0 => "tq2_0",
            Self::MXFP4 => "mxfp4",
            Self::NVFP4 => "nvfp4",
            Self::Q1_0 => "q1_0",
            Self::Q2_0 => "q2_0",
            Self::F8E4M3 => "f8_e4m3",
        }
    }

    /// Elements per quantization block (`ggml_type_traits::blck_size`).
    pub fn block_size(self) -> usize {
        match self {
            Self::Q1_0 => 128,
            Self::Q2_0 => 64,
            Self::NVFP4 => 64,
            Self::Q4_0
            | Self::Q4_1
            | Self::Q5_0
            | Self::Q5_1
            | Self::Q8_0
            | Self::Q8_1
            | Self::IQ4NL
            | Self::MXFP4 => 32,
            Self::Q2K
            | Self::Q3K
            | Self::Q4K
            | Self::Q5K
            | Self::Q6K
            | Self::Q8K
            | Self::IQ2XXS
            | Self::IQ2XS
            | Self::IQ3XXS
            | Self::IQ1S
            | Self::IQ3S
            | Self::IQ2S
            | Self::IQ4XS
            | Self::IQ1M
            | Self::TQ1_0
            | Self::TQ2_0 => 256,
            Self::F32
            | Self::F16
            | Self::BF16
            | Self::F64
            | Self::I8
            | Self::I16
            | Self::I32
            | Self::I64
            | Self::F8E4M3 => 1,
        }
    }

    /// Bytes per quantization block (`ggml_type_traits::type_size`).
    pub fn type_size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
            Self::BF16 => 2,
            Self::F64 => 8,
            Self::I8 => 1,
            Self::I16 => 2,
            Self::I32 => 4,
            Self::I64 => 8,
            Self::F8E4M3 => 1,
            Self::Q1_0 => 18,
            Self::Q2_0 => 18,
            Self::Q4_0 => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::Q8_1 => 36,
            Self::MXFP4 => 17,
            Self::NVFP4 => 36,
            Self::Q2K => 84,
            Self::Q3K => 110,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::Q8K => 292,
            Self::IQ2XXS => 66,
            Self::IQ2XS => 74,
            Self::IQ2S => 82,
            Self::IQ3XXS => 98,
            Self::IQ3S => 110,
            Self::IQ1S => 50,
            Self::IQ1M => 56,
            Self::IQ4NL => 18,
            Self::IQ4XS => 136,
            Self::TQ1_0 => 54,
            Self::TQ2_0 => 66,
        }
    }

    /// True for block-quantized types.
    pub fn is_quantized(self) -> bool {
        !matches!(
            self,
            Self::F32
                | Self::F16
                | Self::BF16
                | Self::F64
                | Self::I8
                | Self::I16
                | Self::I32
                | Self::I64
                | Self::F8E4M3
        )
    }

    /// True when [`TensorView::dequantize`] can materialize this type.
    pub fn is_dequantizable(self) -> bool {
        matches!(
            self,
            Self::F32
                | Self::F16
                | Self::BF16
                | Self::F64
                | Self::Q4_0
                | Self::Q4_1
                | Self::Q5_0
                | Self::Q5_1
                | Self::Q8_0
                | Self::Q8_1
                | Self::Q4K
                | Self::Q6K
        )
    }

    /// Exact byte length of `n_elem` elements of this type.
    pub fn tensor_byte_len(self, n_elem: u64) -> Option<u64> {
        let block = self.block_size() as u64;
        if !n_elem.is_multiple_of(block) {
            return None;
        }
        (n_elem / block).checked_mul(self.type_size() as u64)
    }
}

/// Structured GGUF errors. Every malformed-input path returns one of these.
#[derive(Debug)]
pub enum GgufError {
    BadMagic([u8; 4]),
    UnsupportedVersion(u32),
    Truncated {
        section: &'static str,
        needed: usize,
        available: usize,
    },
    BadUtf8 {
        section: &'static str,
    },
    BadValueType(u32),
    BadDimCount {
        tensor: String,
        dims: u32,
    },
    ElementCountMismatch {
        tensor: String,
        dtype: DType,
        n_elem: u64,
    },
    UnsupportedDType {
        tensor: String,
        id: u32,
    },
    MissingDType(DType),
    AlignmentInvalid(u64),
    OffsetMisaligned {
        tensor: String,
        offset: u64,
        alignment: usize,
    },
    TensorOutOfBounds {
        tensor: String,
        start: usize,
        len: usize,
        file_len: usize,
    },
    TensorsOverlap {
        first: String,
        second: String,
    },
    TensorTooLarge {
        tensor: String,
    },
    Overflow(&'static str),
    Io(std::io::Error),
}

impl fmt::Display for GgufError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadMagic(got) => write!(f, "GGUF: bad magic {got:?}, expected b\"GGUF\""),
            Self::UnsupportedVersion(v) => {
                write!(f, "GGUF: unsupported version {v} (expected {GGUF_VERSION})")
            }
            Self::Truncated {
                section,
                needed,
                available,
            } => write!(
                f,
                "GGUF: truncated {section}: need {needed} bytes, {available} available"
            ),
            Self::BadUtf8 { section } => write!(f, "GGUF: invalid UTF-8 in {section}"),
            Self::BadValueType(t) => write!(f, "GGUF: unknown metadata value type {t}"),
            Self::BadDimCount { tensor, dims } => write!(
                f,
                "GGUF: tensor {tensor:?} declares {dims} dimensions (max {MAX_DIMS})"
            ),
            Self::ElementCountMismatch {
                tensor,
                dtype,
                n_elem,
            } => write!(
                f,
                "GGUF: tensor {tensor:?} has {n_elem} elements, not a multiple of {} (dtype {})",
                dtype.block_size(),
                dtype.name()
            ),
            Self::UnsupportedDType { tensor, id } => write!(
                f,
                "GGUF: tensor {tensor:?} uses unsupported ggml_type id {id}"
            ),
            Self::MissingDType(d) => write!(f, "GGUF: dtype {} has no size rule", d.name()),
            Self::AlignmentInvalid(a) => {
                write!(
                    f,
                    "GGUF: general.alignment {a} must be a non-zero power of two"
                )
            }
            Self::OffsetMisaligned {
                tensor,
                offset,
                alignment,
            } => write!(
                f,
                "GGUF: tensor {tensor:?} offset {offset} is not aligned to {alignment}"
            ),
            Self::TensorOutOfBounds {
                tensor,
                start,
                len,
                file_len,
            } => write!(
                f,
                "GGUF: tensor {tensor:?} spans [{start}, {}) beyond the {file_len}-byte file",
                start.saturating_add(*len)
            ),
            Self::TensorsOverlap { first, second } => {
                write!(f, "GGUF: tensors {first:?} and {second:?} overlap")
            }
            Self::TensorTooLarge { tensor } => {
                write!(f, "GGUF: tensor {tensor:?} byte length overflows usize")
            }
            Self::Overflow(what) => write!(f, "GGUF: arithmetic overflow while reading {what}"),
            Self::Io(e) => write!(f, "GGUF: io error: {e}"),
        }
    }
}

impl std::error::Error for GgufError {}

impl From<std::io::Error> for GgufError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

/// A parsed metadata value. Arrays retain their elements (audit F4).
#[derive(Debug, Clone, PartialEq)]
pub enum MetaValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    String(String),
    Array(Vec<MetaValue>),
}

impl MetaValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::U8(v) => Some(u64::from(*v)),
            Self::U16(v) => Some(u64::from(*v)),
            Self::U32(v) => Some(u64::from(*v)),
            Self::U64(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match self {
            Self::F32(v) => Some(*v),
            Self::F64(v) => Some(*v as f32),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[MetaValue]> {
        match self {
            Self::Array(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_string_array(&self) -> Option<Vec<&str>> {
        let items = self.as_array()?;
        items.iter().map(|v| v.as_str()).collect()
    }
}

/// One tensor's declared metadata plus its validated file extent.
#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    /// `ne[]` as stored: `dims[0]` is the row length, `dims[1]` the row count.
    pub dims: Vec<u64>,
    pub dtype: DType,
    /// Byte offset relative to the tensor-data base.
    pub offset: u64,
    /// Absolute start of the payload in the file.
    pub start: usize,
    /// Exact payload length in bytes.
    pub len: usize,
    /// `dims[0]`.
    pub n_cols: usize,
    /// Product of `dims[1..]` (1 for vectors).
    pub n_rows: usize,
}

impl TensorInfo {
    /// Number of scalar elements.
    pub fn n_elements(&self) -> usize {
        self.n_cols.saturating_mul(self.n_rows)
    }

    /// Bytes of one row (`dims[0]` elements).
    pub fn row_bytes(&self) -> usize {
        (self.n_cols / self.dtype.block_size()) * self.dtype.type_size()
    }
}

/// Parsed GGUF header: metadata, tensor table and data base.
#[derive(Debug, Clone)]
pub struct GgufMeta {
    pub version: u32,
    pub alignment: usize,
    pub data_base: usize,
    pub file_size: usize,
    pub metadata: Vec<(String, MetaValue)>,
    pub tensors: Vec<TensorInfo>,
}

impl GgufMeta {
    /// Parse and validate the header of a GGUF v3 image.
    pub fn parse(bytes: &[u8]) -> Result<Self, GgufError> {
        let mut r = Reader::new(bytes);

        let magic = r.take(4, "magic")?;
        let mut got = [0u8; 4];
        got.copy_from_slice(magic);
        if &got != GGUF_MAGIC {
            return Err(GgufError::BadMagic(got));
        }

        let version = r.u32("version")?;
        if version != GGUF_VERSION {
            return Err(GgufError::UnsupportedVersion(version));
        }

        let tensor_count = r.u64("tensor count")?;
        let kv_count = r.u64("metadata count")?;

        // Every kv entry needs at least 9 bytes (u64 key length + u32 type).
        if kv_count > (r.remaining() / 9) as u64 {
            return Err(GgufError::Truncated {
                section: "metadata table",
                needed: kv_count as usize,
                available: r.remaining() / 9,
            });
        }
        let mut metadata = Vec::with_capacity(kv_count as usize);
        for _ in 0..kv_count {
            let key = r.string("metadata key")?.to_owned();
            let value_type = r.u32("metadata value type")?;
            let value = read_value(&mut r, value_type)?;
            metadata.push((key, value));
        }

        // Every tensor info needs at least 8 + 4 + 8 + 4 + 8 = 32 bytes.
        if tensor_count > (r.remaining() / 32) as u64 {
            return Err(GgufError::Truncated {
                section: "tensor table",
                needed: tensor_count as usize,
                available: r.remaining() / 32,
            });
        }

        struct RawInfo {
            name: String,
            dims: Vec<u64>,
            dtype: DType,
            offset: u64,
        }

        let mut raw = Vec::with_capacity(tensor_count as usize);
        for _ in 0..tensor_count {
            let name = r.string("tensor name")?.to_owned();
            let n_dims = r.u32("tensor dimension count")?;
            if n_dims as usize > MAX_DIMS || n_dims == 0 {
                return Err(GgufError::BadDimCount {
                    tensor: name,
                    dims: n_dims,
                });
            }
            if (n_dims as usize) > r.remaining() / 8 {
                return Err(GgufError::Truncated {
                    section: "tensor dimensions",
                    needed: n_dims as usize * 8,
                    available: r.remaining(),
                });
            }
            let mut dims = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                let d = r.u64("tensor dimension")?;
                if d == 0 {
                    return Err(GgufError::ElementCountMismatch {
                        tensor: name,
                        dtype: DType::F32,
                        n_elem: 0,
                    });
                }
                dims.push(d);
            }
            let dtype_id = r.u32("tensor dtype")?;
            let Some(dtype) = DType::from_id(dtype_id) else {
                return Err(GgufError::UnsupportedDType {
                    tensor: name,
                    id: dtype_id,
                });
            };
            let offset = r.u64("tensor offset")?;
            raw.push(RawInfo {
                name,
                dims,
                dtype,
                offset,
            });
        }

        let alignment = match metadata
            .iter()
            .rev()
            .find(|(k, _)| k == "general.alignment")
            .and_then(|(_, v)| v.as_u64())
        {
            Some(a) => {
                if a == 0 || !a.is_power_of_two() {
                    return Err(GgufError::AlignmentInvalid(a));
                }
                usize::try_from(a).map_err(|_| GgufError::AlignmentInvalid(a))?
            }
            None => DEFAULT_ALIGNMENT,
        };

        let data_base = align_up(r.pos(), alignment)?;
        if data_base > bytes.len() {
            return Err(GgufError::Truncated {
                section: "tensor data base",
                needed: data_base,
                available: bytes.len(),
            });
        }

        let mut tensors = Vec::with_capacity(raw.len());
        for info in raw {
            let n_elem = info
                .dims
                .iter()
                .try_fold(1u64, |acc, d| acc.checked_mul(*d))
                .ok_or(GgufError::Overflow("tensor element count"))?;
            let Some(byte_len) = info.dtype.tensor_byte_len(n_elem) else {
                return Err(GgufError::ElementCountMismatch {
                    tensor: info.name,
                    dtype: info.dtype,
                    n_elem,
                });
            };
            if info.offset % alignment as u64 != 0 {
                return Err(GgufError::OffsetMisaligned {
                    tensor: info.name,
                    offset: info.offset,
                    alignment,
                });
            }
            let start = data_base
                .checked_add(usize::try_from(info.offset).map_err(|_| {
                    GgufError::TensorTooLarge {
                        tensor: info.name.clone(),
                    }
                })?)
                .ok_or(GgufError::Overflow("tensor start"))?;
            let len = usize::try_from(byte_len).map_err(|_| GgufError::TensorTooLarge {
                tensor: info.name.clone(),
            })?;
            if start.checked_add(len).is_none_or(|end| end > bytes.len()) {
                return Err(GgufError::TensorOutOfBounds {
                    tensor: info.name,
                    start,
                    len,
                    file_len: bytes.len(),
                });
            }
            let n_cols = usize::try_from(info.dims[0]).map_err(|_| GgufError::TensorTooLarge {
                tensor: info.name.clone(),
            })?;
            let n_rows = info.dims[1..]
                .iter()
                .try_fold(1usize, |acc, d| {
                    usize::try_from(*d).ok().and_then(|d| acc.checked_mul(d))
                })
                .ok_or_else(|| GgufError::TensorTooLarge {
                    tensor: info.name.clone(),
                })?;
            tensors.push(TensorInfo {
                name: info.name,
                dims: info.dims,
                dtype: info.dtype,
                offset: info.offset,
                start,
                len,
                n_cols,
                n_rows,
            });
        }

        // Non-overlap: sorting by start makes the check linear. Equal starts
        // with non-zero length overlap unless one is empty (empty is invalid).
        let mut order: Vec<usize> = (0..tensors.len()).collect();
        order.sort_by_key(|&i| tensors[i].start);
        for pair in order.windows(2) {
            let a = &tensors[pair[0]];
            let b = &tensors[pair[1]];
            if a.start.saturating_add(a.len) > b.start {
                return Err(GgufError::TensorsOverlap {
                    first: a.name.clone(),
                    second: b.name.clone(),
                });
            }
        }

        Ok(Self {
            version,
            alignment,
            data_base,
            file_size: bytes.len(),
            metadata,
            tensors,
        })
    }

    /// Last-wins metadata lookup (matches llama.cpp duplicate handling).
    pub fn get(&self, key: &str) -> Option<&MetaValue> {
        self.metadata
            .iter()
            .rev()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
    }

    pub fn metadata_string(&self, key: &str) -> Option<&str> {
        self.get(key).and_then(MetaValue::as_str)
    }

    pub fn metadata_u32(&self, key: &str) -> Option<u32> {
        self.get(key)
            .and_then(MetaValue::as_u64)
            .and_then(|v| u32::try_from(v).ok())
    }

    pub fn metadata_u64(&self, key: &str) -> Option<u64> {
        self.get(key).and_then(MetaValue::as_u64)
    }

    pub fn metadata_f32(&self, key: &str) -> Option<f32> {
        self.get(key).and_then(MetaValue::as_f32)
    }

    pub fn metadata_bool(&self, key: &str) -> Option<bool> {
        self.get(key).and_then(MetaValue::as_bool)
    }

    pub fn metadata_string_array(&self, key: &str) -> Option<Vec<&str>> {
        self.get(key).and_then(MetaValue::as_string_array)
    }

    /// Integer array (e.g. `qwen35.rope.dimension_sections`).
    ///
    /// Element types may be any unsigned or signed integer width; signed values
    /// must be non-negative. Returns `None` for a missing key, a non-array value
    /// or a non-integer element.
    pub fn metadata_u64_array(&self, key: &str) -> Option<Vec<u64>> {
        let values = match self.get(key) {
            Some(MetaValue::Array(items)) => items,
            _ => return None,
        };
        values
            .iter()
            .map(|v| match v {
                MetaValue::U8(n) => Some(u64::from(*n)),
                MetaValue::U16(n) => Some(u64::from(*n)),
                MetaValue::U32(n) => Some(u64::from(*n)),
                MetaValue::U64(n) => Some(*n),
                MetaValue::I8(n) => u64::try_from(*n).ok(),
                MetaValue::I16(n) => u64::try_from(*n).ok(),
                MetaValue::I32(n) => u64::try_from(*n).ok(),
                MetaValue::I64(n) => u64::try_from(*n).ok(),
                _ => None,
            })
            .collect()
    }

    /// Index of the named tensor, if present.
    pub fn tensor_index(&self, name: &str) -> Option<usize> {
        self.tensors.iter().position(|t| t.name == name)
    }

    /// Count tensors by dtype.
    pub fn dtype_counts(&self) -> Vec<(DType, usize)> {
        let mut out: Vec<(DType, usize)> = Vec::new();
        for t in &self.tensors {
            match out.iter_mut().find(|(d, _)| *d == t.dtype) {
                Some((_, n)) => *n += 1,
                None => out.push((t.dtype, 1)),
            }
        }
        out.sort_by_key(|(d, _)| d.id());
        out
    }
}

fn read_value(r: &mut Reader<'_>, value_type: u32) -> Result<MetaValue, GgufError> {
    Ok(match value_type {
        0 => MetaValue::U8(r.take(1, "u8 value")?[0]),
        1 => MetaValue::I8(r.take(1, "i8 value")?[0] as i8),
        2 => MetaValue::U16(u16::from_le_bytes(
            r.take(2, "u16 value")?.try_into().unwrap(),
        )),
        3 => MetaValue::I16(i16::from_le_bytes(
            r.take(2, "i16 value")?.try_into().unwrap(),
        )),
        4 => MetaValue::U32(r.u32("u32 value")?),
        5 => MetaValue::I32(i32::from_le_bytes(
            r.take(4, "i32 value")?.try_into().unwrap(),
        )),
        6 => MetaValue::F32(f32::from_le_bytes(
            r.take(4, "f32 value")?.try_into().unwrap(),
        )),
        7 => MetaValue::Bool(r.take(1, "bool value")?[0] != 0),
        8 => MetaValue::String(r.string("string value")?.to_owned()),
        9 => {
            let element_type = r.u32("array element type")?;
            let len = r.u64("array length")?;
            // Each element occupies at least one byte (strings: 8-byte length).
            let min_bytes = if element_type == 8 { 8u64 } else { 1 };
            if len > (r.remaining() as u64) / min_bytes {
                return Err(GgufError::Truncated {
                    section: "metadata array",
                    needed: len as usize,
                    available: r.remaining(),
                });
            }
            let mut items = Vec::with_capacity(len as usize);
            for _ in 0..len {
                items.push(read_value(r, element_type)?);
            }
            MetaValue::Array(items)
        }
        10 => MetaValue::U64(r.u64("u64 value")?),
        11 => MetaValue::I64(i64::from_le_bytes(
            r.take(8, "i64 value")?.try_into().unwrap(),
        )),
        12 => MetaValue::F64(f64::from_le_bytes(
            r.take(8, "f64 value")?.try_into().unwrap(),
        )),
        other => return Err(GgufError::BadValueType(other)),
    })
}

fn align_up(offset: usize, alignment: usize) -> Result<usize, GgufError> {
    let rem = offset % alignment;
    if rem == 0 {
        Ok(offset)
    } else {
        offset
            .checked_add(alignment - rem)
            .ok_or(GgufError::Overflow("alignment"))
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn pos(&self) -> usize {
        self.pos
    }

    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    fn take(&mut self, n: usize, section: &'static str) -> Result<&'a [u8], GgufError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or(GgufError::Overflow(section))?;
        if end > self.bytes.len() {
            return Err(GgufError::Truncated {
                section,
                needed: n,
                available: self.remaining(),
            });
        }
        let out = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(out)
    }

    fn u32(&mut self, section: &'static str) -> Result<u32, GgufError> {
        Ok(u32::from_le_bytes(
            self.take(4, section)?.try_into().unwrap(),
        ))
    }

    fn u64(&mut self, section: &'static str) -> Result<u64, GgufError> {
        Ok(u64::from_le_bytes(
            self.take(8, section)?.try_into().unwrap(),
        ))
    }

    fn string(&mut self, section: &'static str) -> Result<&'a str, GgufError> {
        let len = self.u64(section)?;
        let len = usize::try_from(len).map_err(|_| GgufError::Overflow(section))?;
        let bytes = self.take(len, section)?;
        std::str::from_utf8(bytes).map_err(|_| GgufError::BadUtf8 { section })
    }
}

enum Backing {
    Mmap(memmap2::Mmap),
    Owned(Vec<u8>),
}

impl Backing {
    fn bytes(&self) -> &[u8] {
        match self {
            Self::Mmap(m) => m,
            Self::Owned(v) => v,
        }
    }
}

/// A GGUF file plus its parsed header.
pub struct Gguf {
    backing: Backing,
    meta: GgufMeta,
}

impl Gguf {
    /// Memory-map `path` and parse its header.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, GgufError> {
        let file = File::open(path)?;
        // SAFETY: the map is created read-only and the file is kept open for
        // the lifetime of the mapping. Writing the file concurrently is the
        // caller's responsibility, as with any mmap-based loader.
        #[allow(unsafe_code)]
        let mmap = unsafe { memmap2::Mmap::map(&file)? };
        let meta = GgufMeta::parse(&mmap)?;
        Ok(Self {
            backing: Backing::Mmap(mmap),
            meta,
        })
    }

    /// Parse an in-memory image (tests and fixtures).
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, GgufError> {
        let meta = GgufMeta::parse(&bytes)?;
        Ok(Self {
            backing: Backing::Owned(bytes),
            meta,
        })
    }

    pub fn meta(&self) -> &GgufMeta {
        &self.meta
    }

    pub fn bytes(&self) -> &[u8] {
        self.backing.bytes()
    }

    pub fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        let idx = self.meta.tensor_index(name)?;
        Some(self.tensor_at(idx))
    }

    pub fn tensor_at(&self, index: usize) -> TensorView<'_> {
        let info = &self.meta.tensors[index];
        TensorView {
            info,
            data: &self.backing.bytes()[info.start..info.start + info.len],
        }
    }
}

/// A borrowed tensor payload with its validated shape.
#[derive(Debug, Clone, Copy)]
pub struct TensorView<'a> {
    info: &'a TensorInfo,
    data: &'a [u8],
}

impl<'a> TensorView<'a> {
    pub fn info(&self) -> &'a TensorInfo {
        self.info
    }

    pub fn name(&self) -> &'a str {
        &self.info.name
    }

    pub fn dims(&self) -> &'a [u64] {
        &self.info.dims
    }

    pub fn dtype(&self) -> DType {
        self.info.dtype
    }

    pub fn data(&self) -> &'a [u8] {
        self.data
    }

    pub fn n_cols(&self) -> usize {
        self.info.n_cols
    }

    pub fn n_rows(&self) -> usize {
        self.info.n_rows
    }

    pub fn n_elements(&self) -> usize {
        self.info.n_elements()
    }

    pub fn to_f32(&self) -> Result<Vec<f32>, String> {
        let mut out = vec![0.0f32; self.n_elements()];
        quant::dequantize(self.info.dtype, self.data, &mut out)?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_u32(b: &mut Vec<u8>, v: u32) {
        b.extend_from_slice(&v.to_le_bytes());
    }
    fn push_u64(b: &mut Vec<u8>, v: u64) {
        b.extend_from_slice(&v.to_le_bytes());
    }
    fn push_str(b: &mut Vec<u8>, s: &str) {
        push_u64(b, s.len() as u64);
        b.extend_from_slice(s.as_bytes());
    }

    fn header(tensor_count: u64, kv_count: u64) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(GGUF_MAGIC);
        push_u32(&mut b, 3);
        push_u64(&mut b, tensor_count);
        push_u64(&mut b, kv_count);
        b
    }

    fn add_tensor(b: &mut Vec<u8>, name: &str, dims: &[u64], dtype: u32, offset: u64) {
        push_str(b, name);
        push_u32(b, dims.len() as u32);
        for d in dims {
            push_u64(b, *d);
        }
        push_u32(b, dtype);
        push_u64(b, offset);
    }

    fn pad(b: &mut Vec<u8>) {
        while !b.len().is_multiple_of(DEFAULT_ALIGNMENT) {
            b.push(0);
        }
    }

    #[test]
    fn dtype_ids_match_the_pinned_ggml_enum() {
        let cases: &[(u32, DType)] = &[
            (0, DType::F32),
            (1, DType::F16),
            (2, DType::Q4_0),
            (3, DType::Q4_1),
            (6, DType::Q5_0),
            (7, DType::Q5_1),
            (8, DType::Q8_0),
            (9, DType::Q8_1),
            (10, DType::Q2K),
            (11, DType::Q3K),
            (12, DType::Q4K),
            (13, DType::Q5K),
            (14, DType::Q6K),
            (15, DType::Q8K),
            (16, DType::IQ2XXS),
            (17, DType::IQ2XS),
            (18, DType::IQ3XXS),
            (19, DType::IQ1S),
            (20, DType::IQ4NL),
            (21, DType::IQ3S),
            (22, DType::IQ2S),
            (23, DType::IQ4XS),
            (24, DType::I8),
            (25, DType::I16),
            (26, DType::I32),
            (27, DType::I64),
            (28, DType::F64),
            (29, DType::IQ1M),
            (30, DType::BF16),
            (34, DType::TQ1_0),
            (35, DType::TQ2_0),
            (39, DType::MXFP4),
            (40, DType::NVFP4),
            (41, DType::Q1_0),
            (42, DType::Q2_0),
            (43, DType::F8E4M3),
        ];
        for (id, dtype) in cases {
            assert_eq!(DType::from_id(*id), Some(*dtype), "id {id}");
            assert_eq!(dtype.id(), *id);
        }
        for removed in [4u32, 5, 31, 32, 33, 36, 37, 38, 44, 99] {
            assert_eq!(
                DType::from_id(removed),
                None,
                "id {removed} must be rejected"
            );
        }
    }

    #[test]
    fn block_and_type_sizes_match_ggml() {
        let expected: &[(DType, usize, usize)] = &[
            (DType::F32, 1, 4),
            (DType::F16, 1, 2),
            (DType::BF16, 1, 2),
            (DType::Q1_0, 128, 18),
            (DType::Q2_0, 64, 18),
            (DType::Q4_0, 32, 18),
            (DType::Q4_1, 32, 20),
            (DType::Q5_0, 32, 22),
            (DType::Q5_1, 32, 24),
            (DType::Q8_0, 32, 34),
            (DType::Q8_1, 32, 36),
            (DType::MXFP4, 32, 17),
            (DType::NVFP4, 64, 36),
            (DType::Q2K, 256, 84),
            (DType::Q3K, 256, 110),
            (DType::Q4K, 256, 144),
            (DType::Q5K, 256, 176),
            (DType::Q6K, 256, 210),
            (DType::Q8K, 256, 292),
            (DType::IQ2XXS, 256, 66),
            (DType::IQ2XS, 256, 74),
            (DType::IQ2S, 256, 82),
            (DType::IQ3XXS, 256, 98),
            (DType::IQ3S, 256, 110),
            (DType::IQ1S, 256, 50),
            (DType::IQ1M, 256, 56),
            (DType::IQ4NL, 32, 18),
            (DType::IQ4XS, 256, 136),
            (DType::TQ1_0, 256, 54),
            (DType::TQ2_0, 256, 66),
        ];
        for (dtype, block, size) in expected {
            assert_eq!(dtype.block_size(), *block, "{} block", dtype.name());
            assert_eq!(dtype.type_size(), *size, "{} size", dtype.name());
        }
        // Non-multiples of the block size are rejected, not rounded.
        assert_eq!(DType::Q4K.tensor_byte_len(100), None);
        assert_eq!(DType::Q4K.tensor_byte_len(256), Some(144));
        assert_eq!(DType::Q8_0.tensor_byte_len(64), Some(68));
    }

    #[test]
    fn parses_metadata_including_numeric_arrays() {
        let mut b = header(0, 2);
        push_str(&mut b, "general.alignment");
        push_u32(&mut b, 4);
        push_u32(&mut b, 32);
        push_str(&mut b, "tokenizer.ggml.token_type");
        push_u32(&mut b, 9);
        push_u32(&mut b, 4); // u32 array
        push_u64(&mut b, 3);
        push_u32(&mut b, 1);
        push_u32(&mut b, 2);
        push_u32(&mut b, 3);
        // The tensor-data base is aligned to `general.alignment`.
        pad(&mut b);
        let meta = GgufMeta::parse(&b).unwrap();
        assert_eq!(meta.alignment, 32);
        let types = meta
            .get("tokenizer.ggml.token_type")
            .unwrap()
            .as_array()
            .unwrap();
        assert_eq!(types.len(), 3);
        assert_eq!(types[2].as_u64(), Some(3));
    }

    #[test]
    fn rejects_unknown_dtype_at_parse_time() {
        let mut b = header(1, 0);
        add_tensor(&mut b, "mystery", &[4], 99, 0);
        pad(&mut b);
        b.extend_from_slice(&[0u8; 16]);
        let err = GgufMeta::parse(&b).unwrap_err();
        assert!(matches!(err, GgufError::UnsupportedDType { id: 99, .. }));
    }

    #[test]
    fn rejects_misaligned_offsets() {
        let mut b = header(1, 0);
        add_tensor(&mut b, "t", &[32], 2, 4);
        pad(&mut b);
        b.extend_from_slice(&[0u8; 18]);
        let err = GgufMeta::parse(&b).unwrap_err();
        assert!(matches!(err, GgufError::OffsetMisaligned { .. }));
    }

    #[test]
    fn rejects_overlapping_tensors() {
        let mut b = header(2, 0);
        // `a` spans 36 bytes at offset 0; `b` starts inside it at aligned 32.
        add_tensor(&mut b, "a", &[64], 2, 0);
        add_tensor(&mut b, "b", &[32], 2, 32);
        pad(&mut b);
        b.extend_from_slice(&[0u8; 64]);
        let err = GgufMeta::parse(&b).unwrap_err();
        assert!(matches!(err, GgufError::TensorsOverlap { .. }));
    }

    #[test]
    fn rejects_truncated_payload() {
        let mut b = header(1, 0);
        add_tensor(&mut b, "a", &[32], 2, 0);
        pad(&mut b);
        b.extend_from_slice(&[0u8; 10]);
        let err = GgufMeta::parse(&b).unwrap_err();
        assert!(matches!(err, GgufError::TensorOutOfBounds { .. }));
    }

    #[test]
    fn rejects_bad_alignment() {
        let mut b = header(0, 1);
        push_str(&mut b, "general.alignment");
        push_u32(&mut b, 4);
        push_u32(&mut b, 24);
        let err = GgufMeta::parse(&b).unwrap_err();
        assert!(matches!(err, GgufError::AlignmentInvalid(24)));
    }

    #[test]
    fn parses_and_dequantizes_q4_0_and_f16() {
        let mut b = header(2, 0);
        add_tensor(&mut b, "q4", &[32], 2, 0);
        add_tensor(&mut b, "f16", &[2], 1, 32);
        pad(&mut b);
        let data_base = b.len();
        let mut q4 = 0x3C00u16.to_le_bytes().to_vec();
        q4.extend_from_slice(&[0x98u8; 16]);
        b.extend_from_slice(&q4);
        // `f16` is declared at offset 32, so pad up to it.
        b.resize(data_base + 32, 0);
        b.extend_from_slice(&0x3E00u16.to_le_bytes());
        b.extend_from_slice(&0xC000u16.to_le_bytes());
        let g = Gguf::from_bytes(b).unwrap();
        let q4 = g.tensor("q4").unwrap();
        assert_eq!(q4.dtype(), DType::Q4_0);
        assert_eq!(q4.n_cols(), 32);
        assert_eq!(q4.n_rows(), 1);
        let vals = q4.to_f32().unwrap();
        assert!(vals[..16].iter().all(|v| *v == 0.0));
        assert!(vals[16..].iter().all(|v| (*v - 1.0).abs() < 1e-6));
        let f16 = g.tensor("f16").unwrap();
        let vals = f16.to_f32().unwrap();
        assert!((vals[0] - 1.5).abs() < 1e-6);
        assert!((vals[1] + 2.0).abs() < 1e-6);
    }
}
