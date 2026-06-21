//! Qwen weight loading boundary.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use ironspark_runtime::error::RuntimeError;
use ironspark_runtime::quant::Q4AffineMatrix;
use ironspark_runtime::Result;
use serde::Deserialize;

const SAFETENSORS_HEADER_LEN_BYTES: usize = 8;

/// Physical nibble order used by MLX q4 packed `U32` tensors.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MlxQ4NibbleOrder {
    LeastSignificantFirst,
}

/// SafeTensors dtypes currently needed by the target MLX checkpoint.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
pub enum SafeTensorDType {
    U32,
    BF16,
    F32,
}

impl SafeTensorDType {
    fn byte_size(self) -> u64 {
        match self {
            Self::U32 | Self::F32 => 4,
            Self::BF16 => 2,
        }
    }
}

/// Metadata for one tensor entry in a SafeTensors header.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
pub struct SafeTensorInfo {
    pub dtype: SafeTensorDType,
    pub shape: Vec<usize>,
    pub data_offsets: [u64; 2],
}

impl SafeTensorInfo {
    fn byte_len(&self) -> Result<u64> {
        let [start, end] = self.data_offsets;
        end.checked_sub(start)
            .ok_or_else(|| RuntimeError::new("safetensors data_offsets must be ordered").into())
    }

    fn expected_byte_len(&self) -> Result<u64> {
        let elements = self.shape.iter().try_fold(1_u64, |acc, dim| {
            acc.checked_mul(*dim as u64)
                .ok_or_else(|| RuntimeError::new("safetensors tensor element count overflow"))
        })?;
        elements
            .checked_mul(self.dtype.byte_size())
            .ok_or_else(|| RuntimeError::new("safetensors tensor byte count overflow").into())
    }
}

/// Parsed SafeTensors header without loading the tensor payload.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SafeTensorsHeader {
    tensors: BTreeMap<String, SafeTensorInfo>,
    data_start: u64,
}

/// A Hugging Face SafeTensors shard index plus parsed headers for every shard.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SafeTensorsShardSet {
    root_dir: PathBuf,
    weight_map: BTreeMap<String, PathBuf>,
    headers: BTreeMap<PathBuf, SafeTensorsHeader>,
}

#[derive(Debug, Deserialize)]
struct SafeTensorsIndexFile {
    weight_map: BTreeMap<String, String>,
}

impl SafeTensorsHeader {
    pub fn from_json_str(json: &str) -> Result<Self> {
        let values: BTreeMap<String, serde_json::Value> =
            serde_json::from_str(json).map_err(|error| {
                RuntimeError::new(format!("failed to parse safetensors header json: {error}"))
            })?;
        let mut tensors = BTreeMap::new();
        for (name, value) in values {
            if name == "__metadata__" {
                continue;
            }
            let info: SafeTensorInfo = serde_json::from_value(value).map_err(|error| {
                RuntimeError::new(format!(
                    "failed to parse safetensors tensor {name}: {error}"
                ))
            })?;
            tensors.insert(name, info);
        }
        Ok(Self {
            tensors,
            data_start: 0,
        })
    }

    pub fn from_safetensors_prefix(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < SAFETENSORS_HEADER_LEN_BYTES {
            return Err(
                RuntimeError::new("safetensors prefix is shorter than header length").into(),
            );
        }
        let mut header_len_bytes = [0_u8; SAFETENSORS_HEADER_LEN_BYTES];
        header_len_bytes.copy_from_slice(&bytes[..SAFETENSORS_HEADER_LEN_BYTES]);
        let header_len = u64::from_le_bytes(header_len_bytes) as usize;
        let header_end = SAFETENSORS_HEADER_LEN_BYTES
            .checked_add(header_len)
            .ok_or_else(|| RuntimeError::new("safetensors header length overflow"))?;
        if bytes.len() < header_end {
            return Err(RuntimeError::new(format!(
                "safetensors prefix length {} is shorter than header end {header_end}",
                bytes.len()
            ))
            .into());
        }
        let header_json = std::str::from_utf8(&bytes[SAFETENSORS_HEADER_LEN_BYTES..header_end])
            .map_err(|error| {
                RuntimeError::new(format!("safetensors header is not utf8: {error}"))
            })?;
        let mut header = Self::from_json_str(header_json)?;
        header.data_start = header_end as u64;
        Ok(header)
    }

    pub fn from_safetensors_file(path: impl AsRef<Path>) -> Result<Self> {
        let mut file = File::open(path.as_ref()).map_err(|error| {
            RuntimeError::new(format!(
                "failed to open safetensors file {}: {error}",
                path.as_ref().display()
            ))
        })?;
        let mut header_len_bytes = [0_u8; SAFETENSORS_HEADER_LEN_BYTES];
        file.read_exact(&mut header_len_bytes).map_err(|error| {
            RuntimeError::new(format!("failed to read safetensors header length: {error}"))
        })?;
        let header_len = u64::from_le_bytes(header_len_bytes) as usize;
        let mut prefix = Vec::with_capacity(SAFETENSORS_HEADER_LEN_BYTES + header_len);
        prefix.extend_from_slice(&header_len_bytes);
        prefix.resize(SAFETENSORS_HEADER_LEN_BYTES + header_len, 0);
        file.read_exact(&mut prefix[SAFETENSORS_HEADER_LEN_BYTES..])
            .map_err(|error| {
                RuntimeError::new(format!("failed to read safetensors header: {error}"))
            })?;
        Self::from_safetensors_prefix(&prefix)
    }

    pub fn tensor(&self, name: &str) -> Option<&SafeTensorInfo> {
        self.tensors.get(name)
    }

    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    pub fn contains_tensor(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn data_start(&self) -> u64 {
        self.data_start
    }
}

impl SafeTensorsShardSet {
    pub fn from_index_file(index_path: impl AsRef<Path>) -> Result<Self> {
        let index_path = index_path.as_ref();
        let json = std::fs::read_to_string(index_path).map_err(|error| {
            RuntimeError::new(format!(
                "failed to read safetensors index {}: {error}",
                index_path.display()
            ))
        })?;
        let index: SafeTensorsIndexFile = serde_json::from_str(&json).map_err(|error| {
            RuntimeError::new(format!(
                "failed to parse safetensors index {}: {error}",
                index_path.display()
            ))
        })?;
        let root_dir = index_path
            .parent()
            .map_or_else(|| PathBuf::from("."), Path::to_path_buf);
        let mut weight_map = BTreeMap::new();
        let mut headers = BTreeMap::new();
        for (tensor_name, shard_name) in index.weight_map {
            let shard_path = PathBuf::from(shard_name);
            if !headers.contains_key(&shard_path) {
                let full_path = resolve_shard_path(&root_dir, &shard_path);
                let header = SafeTensorsHeader::from_safetensors_file(&full_path)?;
                headers.insert(shard_path.clone(), header);
            }
            weight_map.insert(tensor_name, shard_path);
        }
        Ok(Self {
            root_dir,
            weight_map,
            headers,
        })
    }

    pub fn tensor_count(&self) -> usize {
        self.weight_map.len()
    }

    pub fn shard_count(&self) -> usize {
        self.headers.len()
    }

    fn tensor_location(&self, name: &str) -> Result<(PathBuf, &SafeTensorsHeader)> {
        let shard_path = self.weight_map.get(name).ok_or_else(|| {
            RuntimeError::new(format!("missing safetensors index entry for tensor {name}"))
        })?;
        let header = self.headers.get(shard_path).ok_or_else(|| {
            RuntimeError::new(format!(
                "missing parsed safetensors header for shard {}",
                shard_path.display()
            ))
        })?;
        if !header.contains_tensor(name) {
            return Err(RuntimeError::new(format!(
                "safetensors shard {} does not contain indexed tensor {name}",
                shard_path.display()
            ))
            .into());
        }
        Ok((resolve_shard_path(&self.root_dir, shard_path), header))
    }

    fn q4_triplet_location(&self, base_name: &str) -> Result<(PathBuf, &SafeTensorsHeader)> {
        let weight_name = format!("{base_name}.weight");
        let scales_name = format!("{base_name}.scales");
        let biases_name = format!("{base_name}.biases");
        let weight_shard = self.weight_map.get(&weight_name).ok_or_else(|| {
            RuntimeError::new(format!(
                "missing safetensors index entry for tensor {weight_name}"
            ))
        })?;
        let scales_shard = self.weight_map.get(&scales_name).ok_or_else(|| {
            RuntimeError::new(format!(
                "missing safetensors index entry for tensor {scales_name}"
            ))
        })?;
        let biases_shard = self.weight_map.get(&biases_name).ok_or_else(|| {
            RuntimeError::new(format!(
                "missing safetensors index entry for tensor {biases_name}"
            ))
        })?;
        if weight_shard != scales_shard || weight_shard != biases_shard {
            return Err(RuntimeError::new(format!(
                "q4 tensor triplet {base_name} spans multiple shards: weight={}, scales={}, biases={}",
                weight_shard.display(),
                scales_shard.display(),
                biases_shard.display()
            ))
            .into());
        }
        let header = self.headers.get(weight_shard).ok_or_else(|| {
            RuntimeError::new(format!(
                "missing parsed safetensors header for shard {}",
                weight_shard.display()
            ))
        })?;
        Ok((resolve_shard_path(&self.root_dir, weight_shard), header))
    }
}

fn resolve_shard_path(root_dir: &Path, shard_path: &Path) -> PathBuf {
    if shard_path.is_absolute() {
        shard_path.to_path_buf()
    } else {
        root_dir.join(shard_path)
    }
}

/// Validated metadata for one MLX affine q4 tensor triplet.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MlxQ4AffineTensorMetadata {
    pub base_name: String,
    pub out_features: usize,
    pub in_features: usize,
    pub weight_words_per_row: usize,
    pub groups_per_row: usize,
    pub weight_dtype: SafeTensorDType,
    pub scales_dtype: SafeTensorDType,
    pub biases_dtype: SafeTensorDType,
    pub weight_data_offsets: [u64; 2],
    pub scales_data_offsets: [u64; 2],
    pub biases_data_offsets: [u64; 2],
    pub nibble_order: MlxQ4NibbleOrder,
}

/// One loaded MLX affine q4 tensor plus its validated checkpoint metadata.
#[derive(Clone, Debug, PartialEq)]
pub struct LoadedMlxQ4AffineTensor {
    pub metadata: MlxQ4AffineTensorMetadata,
    pub matrix: Q4AffineMatrix,
}

/// Q4 MLP projections shared by Qwen layer types.
#[derive(Clone, Debug, PartialEq)]
pub struct QwenMlxMlpQ4Weights {
    pub gate_proj: LoadedMlxQ4AffineTensor,
    pub up_proj: LoadedMlxQ4AffineTensor,
    pub down_proj: LoadedMlxQ4AffineTensor,
}

/// Q4 projections for a Qwen full-attention layer.
#[derive(Clone, Debug, PartialEq)]
pub struct QwenMlxFullAttentionLayerQ4Weights {
    pub layer_index: usize,
    pub q_proj: LoadedMlxQ4AffineTensor,
    pub k_proj: LoadedMlxQ4AffineTensor,
    pub v_proj: LoadedMlxQ4AffineTensor,
    pub o_proj: LoadedMlxQ4AffineTensor,
    pub mlp: QwenMlxMlpQ4Weights,
}

/// Q4 projections for a Qwen linear-attention layer.
#[derive(Clone, Debug, PartialEq)]
pub struct QwenMlxLinearAttentionLayerQ4Weights {
    pub layer_index: usize,
    pub in_proj_qkv: LoadedMlxQ4AffineTensor,
    pub in_proj_z: LoadedMlxQ4AffineTensor,
    pub in_proj_a: LoadedMlxQ4AffineTensor,
    pub in_proj_b: LoadedMlxQ4AffineTensor,
    pub out_proj: LoadedMlxQ4AffineTensor,
    pub mlp: QwenMlxMlpQ4Weights,
}

/// Validated metadata for one dense MLX tensor.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MlxDenseTensorMetadata {
    pub name: String,
    pub dtype: SafeTensorDType,
    pub shape: Vec<usize>,
    pub data_offsets: [u64; 2],
}

/// A dense tensor loaded as f32 values, preserving original dtype metadata.
#[derive(Clone, Debug, PartialEq)]
pub struct LoadedMlxDenseTensor {
    pub metadata: MlxDenseTensorMetadata,
    pub values: Vec<f32>,
}

/// Dense non-q4 tensors for a Qwen full-attention layer.
#[derive(Clone, Debug, PartialEq)]
pub struct QwenMlxFullAttentionLayerDenseWeights {
    pub layer_index: usize,
    pub input_layernorm_weight: LoadedMlxDenseTensor,
    pub post_attention_layernorm_weight: LoadedMlxDenseTensor,
    pub q_norm_weight: LoadedMlxDenseTensor,
    pub k_norm_weight: LoadedMlxDenseTensor,
}

/// Dense non-q4 tensors for a Qwen linear-attention layer.
#[derive(Clone, Debug, PartialEq)]
pub struct QwenMlxLinearAttentionLayerDenseWeights {
    pub layer_index: usize,
    pub input_layernorm_weight: LoadedMlxDenseTensor,
    pub post_attention_layernorm_weight: LoadedMlxDenseTensor,
    pub a_log: LoadedMlxDenseTensor,
    pub conv1d_weight: LoadedMlxDenseTensor,
    pub dt_bias: LoadedMlxDenseTensor,
    pub linear_attn_norm_weight: LoadedMlxDenseTensor,
}

pub fn validate_mlx_q4_affine_triplet(
    header: &SafeTensorsHeader,
    base_name: &str,
    out_features: usize,
    in_features: usize,
    group_size: usize,
    bits: usize,
) -> Result<MlxQ4AffineTensorMetadata> {
    if bits != 4 {
        return Err(
            RuntimeError::new(format!("only q4 tensors are supported, got bits={bits}")).into(),
        );
    }
    if group_size == 0 {
        return Err(RuntimeError::new("q4 group_size must be > 0").into());
    }
    if !in_features.is_multiple_of(8) {
        return Err(RuntimeError::new(format!(
            "q4 in_features {in_features} must be divisible by 8 for U32 packing"
        ))
        .into());
    }
    if !in_features.is_multiple_of(group_size) {
        return Err(RuntimeError::new(format!(
            "q4 in_features {in_features} must be divisible by group_size {group_size}"
        ))
        .into());
    }

    let weight_words_per_row = in_features / 8;
    let groups_per_row = in_features / group_size;
    let weight_name = format!("{base_name}.weight");
    let scales_name = format!("{base_name}.scales");
    let biases_name = format!("{base_name}.biases");
    let weight = expect_tensor(header, &weight_name)?;
    let scales = expect_tensor(header, &scales_name)?;
    let biases = expect_tensor(header, &biases_name)?;

    expect_dtype(&weight_name, weight, SafeTensorDType::U32)?;
    expect_dtype(&scales_name, scales, SafeTensorDType::BF16)?;
    expect_dtype(&biases_name, biases, SafeTensorDType::BF16)?;
    expect_shape(&weight_name, weight, &[out_features, weight_words_per_row])?;
    expect_shape(&scales_name, scales, &[out_features, groups_per_row])?;
    expect_shape(&biases_name, biases, &[out_features, groups_per_row])?;
    expect_byte_span(&weight_name, weight)?;
    expect_byte_span(&scales_name, scales)?;
    expect_byte_span(&biases_name, biases)?;

    Ok(MlxQ4AffineTensorMetadata {
        base_name: base_name.to_string(),
        out_features,
        in_features,
        weight_words_per_row,
        groups_per_row,
        weight_dtype: weight.dtype,
        scales_dtype: scales.dtype,
        biases_dtype: biases.dtype,
        weight_data_offsets: weight.data_offsets,
        scales_data_offsets: scales.data_offsets,
        biases_data_offsets: biases.data_offsets,
        nibble_order: MlxQ4NibbleOrder::LeastSignificantFirst,
    })
}

pub fn validate_mlx_q4_affine_triplet_inferred(
    header: &SafeTensorsHeader,
    base_name: &str,
    group_size: usize,
    bits: usize,
) -> Result<MlxQ4AffineTensorMetadata> {
    if bits != 4 {
        return Err(
            RuntimeError::new(format!("only q4 tensors are supported, got bits={bits}")).into(),
        );
    }
    if group_size == 0 {
        return Err(RuntimeError::new("q4 group_size must be > 0").into());
    }

    let weight_name = format!("{base_name}.weight");
    let weight = expect_tensor(header, &weight_name)?;
    expect_dtype(&weight_name, weight, SafeTensorDType::U32)?;
    if weight.shape.len() != 2 {
        return Err(RuntimeError::new(format!(
            "safetensors tensor {weight_name} shape {:?} must be rank 2",
            weight.shape
        ))
        .into());
    }

    let out_features = weight.shape[0];
    let weight_words_per_row = weight.shape[1];
    let in_features = weight_words_per_row
        .checked_mul(8)
        .ok_or_else(|| RuntimeError::new("q4 inferred in_features overflow"))?;
    validate_mlx_q4_affine_triplet(
        header,
        base_name,
        out_features,
        in_features,
        group_size,
        bits,
    )
}

/// Decodes one MLX q4 `U32` packed word into eight logical q4 codes.
pub fn unpack_mlx_q4_word(word: u32) -> [u8; 8] {
    let mut codes = [0_u8; 8];
    for (index, code) in codes.iter_mut().enumerate() {
        *code = ((word >> (4 * index)) & 0x0f) as u8;
    }
    codes
}

pub fn load_mlx_q4_affine_tensor(
    safetensors_path: impl AsRef<Path>,
    header: &SafeTensorsHeader,
    metadata: &MlxQ4AffineTensorMetadata,
    group_size: usize,
) -> Result<Q4AffineMatrix> {
    let mut file = File::open(safetensors_path.as_ref()).map_err(|error| {
        RuntimeError::new(format!(
            "failed to open safetensors file {}: {error}",
            safetensors_path.as_ref().display()
        ))
    })?;
    let weight_bytes = read_tensor_payload(&mut file, header, metadata.weight_data_offsets)?;
    let scales_bytes = read_tensor_payload(&mut file, header, metadata.scales_data_offsets)?;
    let biases_bytes = read_tensor_payload(&mut file, header, metadata.biases_data_offsets)?;
    let words = decode_u32_le(&weight_bytes)?;
    let scales = decode_bf16_le_as_f32(&scales_bytes)?;
    let biases = decode_bf16_le_as_f32(&biases_bytes)?;

    Q4AffineMatrix::from_mlx_u32_words(
        [metadata.out_features, metadata.in_features],
        group_size,
        &words,
        &scales,
        &biases,
    )
}

pub fn load_mlx_q4_affine_tensor_by_name(
    safetensors_path: impl AsRef<Path>,
    header: &SafeTensorsHeader,
    base_name: &str,
    group_size: usize,
    bits: usize,
) -> Result<LoadedMlxQ4AffineTensor> {
    let metadata = validate_mlx_q4_affine_triplet_inferred(header, base_name, group_size, bits)?;
    let matrix = load_mlx_q4_affine_tensor(safetensors_path, header, &metadata, group_size)?;
    Ok(LoadedMlxQ4AffineTensor { metadata, matrix })
}

pub fn load_mlx_q4_affine_tensor_by_name_from_shards(
    shards: &SafeTensorsShardSet,
    base_name: &str,
    group_size: usize,
    bits: usize,
) -> Result<LoadedMlxQ4AffineTensor> {
    let (safetensors_path, header) = shards.q4_triplet_location(base_name)?;
    let metadata = validate_mlx_q4_affine_triplet_inferred(header, base_name, group_size, bits)?;
    let matrix = load_mlx_q4_affine_tensor(safetensors_path, header, &metadata, group_size)?;
    Ok(LoadedMlxQ4AffineTensor { metadata, matrix })
}

pub fn load_qwen_mlx_full_attention_layer_q4(
    safetensors_path: impl AsRef<Path>,
    header: &SafeTensorsHeader,
    layer_index: usize,
    group_size: usize,
    bits: usize,
) -> Result<QwenMlxFullAttentionLayerQ4Weights> {
    let safetensors_path = safetensors_path.as_ref();
    let prefix = format!("language_model.model.layers.{layer_index}");
    Ok(QwenMlxFullAttentionLayerQ4Weights {
        layer_index,
        q_proj: load_mlx_q4_affine_tensor_by_name(
            safetensors_path,
            header,
            &format!("{prefix}.self_attn.q_proj"),
            group_size,
            bits,
        )?,
        k_proj: load_mlx_q4_affine_tensor_by_name(
            safetensors_path,
            header,
            &format!("{prefix}.self_attn.k_proj"),
            group_size,
            bits,
        )?,
        v_proj: load_mlx_q4_affine_tensor_by_name(
            safetensors_path,
            header,
            &format!("{prefix}.self_attn.v_proj"),
            group_size,
            bits,
        )?,
        o_proj: load_mlx_q4_affine_tensor_by_name(
            safetensors_path,
            header,
            &format!("{prefix}.self_attn.o_proj"),
            group_size,
            bits,
        )?,
        mlp: load_qwen_mlx_mlp_q4(safetensors_path, header, &prefix, group_size, bits)?,
    })
}

pub fn load_qwen_mlx_full_attention_layer_q4_from_shards(
    shards: &SafeTensorsShardSet,
    layer_index: usize,
    group_size: usize,
    bits: usize,
) -> Result<QwenMlxFullAttentionLayerQ4Weights> {
    let prefix = format!("language_model.model.layers.{layer_index}");
    Ok(QwenMlxFullAttentionLayerQ4Weights {
        layer_index,
        q_proj: load_mlx_q4_affine_tensor_by_name_from_shards(
            shards,
            &format!("{prefix}.self_attn.q_proj"),
            group_size,
            bits,
        )?,
        k_proj: load_mlx_q4_affine_tensor_by_name_from_shards(
            shards,
            &format!("{prefix}.self_attn.k_proj"),
            group_size,
            bits,
        )?,
        v_proj: load_mlx_q4_affine_tensor_by_name_from_shards(
            shards,
            &format!("{prefix}.self_attn.v_proj"),
            group_size,
            bits,
        )?,
        o_proj: load_mlx_q4_affine_tensor_by_name_from_shards(
            shards,
            &format!("{prefix}.self_attn.o_proj"),
            group_size,
            bits,
        )?,
        mlp: load_qwen_mlx_mlp_q4_from_shards(shards, &prefix, group_size, bits)?,
    })
}

pub fn load_qwen_mlx_linear_attention_layer_q4(
    safetensors_path: impl AsRef<Path>,
    header: &SafeTensorsHeader,
    layer_index: usize,
    group_size: usize,
    bits: usize,
) -> Result<QwenMlxLinearAttentionLayerQ4Weights> {
    let safetensors_path = safetensors_path.as_ref();
    let prefix = format!("language_model.model.layers.{layer_index}");
    Ok(QwenMlxLinearAttentionLayerQ4Weights {
        layer_index,
        in_proj_qkv: load_mlx_q4_affine_tensor_by_name(
            safetensors_path,
            header,
            &format!("{prefix}.linear_attn.in_proj_qkv"),
            group_size,
            bits,
        )?,
        in_proj_z: load_mlx_q4_affine_tensor_by_name(
            safetensors_path,
            header,
            &format!("{prefix}.linear_attn.in_proj_z"),
            group_size,
            bits,
        )?,
        in_proj_a: load_mlx_q4_affine_tensor_by_name(
            safetensors_path,
            header,
            &format!("{prefix}.linear_attn.in_proj_a"),
            group_size,
            bits,
        )?,
        in_proj_b: load_mlx_q4_affine_tensor_by_name(
            safetensors_path,
            header,
            &format!("{prefix}.linear_attn.in_proj_b"),
            group_size,
            bits,
        )?,
        out_proj: load_mlx_q4_affine_tensor_by_name(
            safetensors_path,
            header,
            &format!("{prefix}.linear_attn.out_proj"),
            group_size,
            bits,
        )?,
        mlp: load_qwen_mlx_mlp_q4(safetensors_path, header, &prefix, group_size, bits)?,
    })
}

pub fn load_qwen_mlx_linear_attention_layer_q4_from_shards(
    shards: &SafeTensorsShardSet,
    layer_index: usize,
    group_size: usize,
    bits: usize,
) -> Result<QwenMlxLinearAttentionLayerQ4Weights> {
    let prefix = format!("language_model.model.layers.{layer_index}");
    Ok(QwenMlxLinearAttentionLayerQ4Weights {
        layer_index,
        in_proj_qkv: load_mlx_q4_affine_tensor_by_name_from_shards(
            shards,
            &format!("{prefix}.linear_attn.in_proj_qkv"),
            group_size,
            bits,
        )?,
        in_proj_z: load_mlx_q4_affine_tensor_by_name_from_shards(
            shards,
            &format!("{prefix}.linear_attn.in_proj_z"),
            group_size,
            bits,
        )?,
        in_proj_a: load_mlx_q4_affine_tensor_by_name_from_shards(
            shards,
            &format!("{prefix}.linear_attn.in_proj_a"),
            group_size,
            bits,
        )?,
        in_proj_b: load_mlx_q4_affine_tensor_by_name_from_shards(
            shards,
            &format!("{prefix}.linear_attn.in_proj_b"),
            group_size,
            bits,
        )?,
        out_proj: load_mlx_q4_affine_tensor_by_name_from_shards(
            shards,
            &format!("{prefix}.linear_attn.out_proj"),
            group_size,
            bits,
        )?,
        mlp: load_qwen_mlx_mlp_q4_from_shards(shards, &prefix, group_size, bits)?,
    })
}

pub fn validate_mlx_dense_tensor(
    header: &SafeTensorsHeader,
    name: &str,
    expected_dtype: SafeTensorDType,
) -> Result<MlxDenseTensorMetadata> {
    if expected_dtype == SafeTensorDType::U32 {
        return Err(RuntimeError::new("dense tensor loader does not support U32 tensors").into());
    }
    let tensor = expect_tensor(header, name)?;
    expect_dtype(name, tensor, expected_dtype)?;
    expect_byte_span(name, tensor)?;
    Ok(MlxDenseTensorMetadata {
        name: name.to_string(),
        dtype: tensor.dtype,
        shape: tensor.shape.clone(),
        data_offsets: tensor.data_offsets,
    })
}

fn validate_mlx_dense_tensor_with_allowed_dtypes(
    header: &SafeTensorsHeader,
    name: &str,
    allowed_dtypes: &[SafeTensorDType],
) -> Result<MlxDenseTensorMetadata> {
    if allowed_dtypes.contains(&SafeTensorDType::U32) {
        return Err(RuntimeError::new("dense tensor loader does not support U32 tensors").into());
    }
    let tensor = expect_tensor(header, name)?;
    if !allowed_dtypes.contains(&tensor.dtype) {
        return Err(RuntimeError::new(format!(
            "safetensors tensor {name} dtype {:?} does not match expected one of {:?}",
            tensor.dtype, allowed_dtypes
        ))
        .into());
    }
    expect_byte_span(name, tensor)?;
    Ok(MlxDenseTensorMetadata {
        name: name.to_string(),
        dtype: tensor.dtype,
        shape: tensor.shape.clone(),
        data_offsets: tensor.data_offsets,
    })
}

pub fn load_mlx_dense_tensor(
    safetensors_path: impl AsRef<Path>,
    header: &SafeTensorsHeader,
    metadata: &MlxDenseTensorMetadata,
) -> Result<LoadedMlxDenseTensor> {
    let mut file = File::open(safetensors_path.as_ref()).map_err(|error| {
        RuntimeError::new(format!(
            "failed to open safetensors file {}: {error}",
            safetensors_path.as_ref().display()
        ))
    })?;
    let bytes = read_tensor_payload(&mut file, header, metadata.data_offsets)?;
    let values = match metadata.dtype {
        SafeTensorDType::BF16 => decode_bf16_le_as_f32(&bytes)?,
        SafeTensorDType::F32 => decode_f32_le(&bytes)?,
        SafeTensorDType::U32 => {
            return Err(
                RuntimeError::new("dense tensor loader does not support U32 tensors").into(),
            )
        }
    };
    Ok(LoadedMlxDenseTensor {
        metadata: metadata.clone(),
        values,
    })
}

pub fn load_mlx_dense_tensor_by_name(
    safetensors_path: impl AsRef<Path>,
    header: &SafeTensorsHeader,
    name: &str,
    expected_dtype: SafeTensorDType,
) -> Result<LoadedMlxDenseTensor> {
    let metadata = validate_mlx_dense_tensor(header, name, expected_dtype)?;
    load_mlx_dense_tensor(safetensors_path, header, &metadata)
}

pub fn load_mlx_dense_tensor_by_name_from_shards(
    shards: &SafeTensorsShardSet,
    name: &str,
    expected_dtype: SafeTensorDType,
) -> Result<LoadedMlxDenseTensor> {
    let (safetensors_path, header) = shards.tensor_location(name)?;
    load_mlx_dense_tensor_by_name(safetensors_path, header, name, expected_dtype)
}

fn load_mlx_dense_tensor_by_name_with_allowed_dtypes(
    safetensors_path: impl AsRef<Path>,
    header: &SafeTensorsHeader,
    name: &str,
    allowed_dtypes: &[SafeTensorDType],
) -> Result<LoadedMlxDenseTensor> {
    let metadata = validate_mlx_dense_tensor_with_allowed_dtypes(header, name, allowed_dtypes)?;
    load_mlx_dense_tensor(safetensors_path, header, &metadata)
}

fn load_mlx_dense_tensor_by_name_with_allowed_dtypes_from_shards(
    shards: &SafeTensorsShardSet,
    name: &str,
    allowed_dtypes: &[SafeTensorDType],
) -> Result<LoadedMlxDenseTensor> {
    let (safetensors_path, header) = shards.tensor_location(name)?;
    load_mlx_dense_tensor_by_name_with_allowed_dtypes(
        safetensors_path,
        header,
        name,
        allowed_dtypes,
    )
}

pub fn load_qwen_mlx_full_attention_layer_dense_weights(
    safetensors_path: impl AsRef<Path>,
    header: &SafeTensorsHeader,
    layer_index: usize,
) -> Result<QwenMlxFullAttentionLayerDenseWeights> {
    let safetensors_path = safetensors_path.as_ref();
    let prefix = format!("language_model.model.layers.{layer_index}");
    Ok(QwenMlxFullAttentionLayerDenseWeights {
        layer_index,
        input_layernorm_weight: load_mlx_dense_tensor_by_name(
            safetensors_path,
            header,
            &format!("{prefix}.input_layernorm.weight"),
            SafeTensorDType::BF16,
        )?,
        post_attention_layernorm_weight: load_mlx_dense_tensor_by_name(
            safetensors_path,
            header,
            &format!("{prefix}.post_attention_layernorm.weight"),
            SafeTensorDType::BF16,
        )?,
        q_norm_weight: load_mlx_dense_tensor_by_name(
            safetensors_path,
            header,
            &format!("{prefix}.self_attn.q_norm.weight"),
            SafeTensorDType::BF16,
        )?,
        k_norm_weight: load_mlx_dense_tensor_by_name(
            safetensors_path,
            header,
            &format!("{prefix}.self_attn.k_norm.weight"),
            SafeTensorDType::BF16,
        )?,
    })
}

pub fn load_qwen_mlx_full_attention_layer_dense_weights_from_shards(
    shards: &SafeTensorsShardSet,
    layer_index: usize,
) -> Result<QwenMlxFullAttentionLayerDenseWeights> {
    let prefix = format!("language_model.model.layers.{layer_index}");
    Ok(QwenMlxFullAttentionLayerDenseWeights {
        layer_index,
        input_layernorm_weight: load_mlx_dense_tensor_by_name_from_shards(
            shards,
            &format!("{prefix}.input_layernorm.weight"),
            SafeTensorDType::BF16,
        )?,
        post_attention_layernorm_weight: load_mlx_dense_tensor_by_name_from_shards(
            shards,
            &format!("{prefix}.post_attention_layernorm.weight"),
            SafeTensorDType::BF16,
        )?,
        q_norm_weight: load_mlx_dense_tensor_by_name_from_shards(
            shards,
            &format!("{prefix}.self_attn.q_norm.weight"),
            SafeTensorDType::BF16,
        )?,
        k_norm_weight: load_mlx_dense_tensor_by_name_from_shards(
            shards,
            &format!("{prefix}.self_attn.k_norm.weight"),
            SafeTensorDType::BF16,
        )?,
    })
}

pub fn load_qwen_mlx_linear_attention_layer_dense_weights(
    safetensors_path: impl AsRef<Path>,
    header: &SafeTensorsHeader,
    layer_index: usize,
) -> Result<QwenMlxLinearAttentionLayerDenseWeights> {
    let safetensors_path = safetensors_path.as_ref();
    let prefix = format!("language_model.model.layers.{layer_index}");
    Ok(QwenMlxLinearAttentionLayerDenseWeights {
        layer_index,
        input_layernorm_weight: load_mlx_dense_tensor_by_name(
            safetensors_path,
            header,
            &format!("{prefix}.input_layernorm.weight"),
            SafeTensorDType::BF16,
        )?,
        post_attention_layernorm_weight: load_mlx_dense_tensor_by_name(
            safetensors_path,
            header,
            &format!("{prefix}.post_attention_layernorm.weight"),
            SafeTensorDType::BF16,
        )?,
        a_log: load_mlx_dense_tensor_by_name_with_allowed_dtypes(
            safetensors_path,
            header,
            &format!("{prefix}.linear_attn.A_log"),
            &[SafeTensorDType::F32, SafeTensorDType::BF16],
        )?,
        conv1d_weight: load_mlx_dense_tensor_by_name(
            safetensors_path,
            header,
            &format!("{prefix}.linear_attn.conv1d.weight"),
            SafeTensorDType::BF16,
        )?,
        dt_bias: load_mlx_dense_tensor_by_name(
            safetensors_path,
            header,
            &format!("{prefix}.linear_attn.dt_bias"),
            SafeTensorDType::BF16,
        )?,
        linear_attn_norm_weight: load_mlx_dense_tensor_by_name(
            safetensors_path,
            header,
            &format!("{prefix}.linear_attn.norm.weight"),
            SafeTensorDType::BF16,
        )?,
    })
}

pub fn load_qwen_mlx_linear_attention_layer_dense_weights_from_shards(
    shards: &SafeTensorsShardSet,
    layer_index: usize,
) -> Result<QwenMlxLinearAttentionLayerDenseWeights> {
    let prefix = format!("language_model.model.layers.{layer_index}");
    Ok(QwenMlxLinearAttentionLayerDenseWeights {
        layer_index,
        input_layernorm_weight: load_mlx_dense_tensor_by_name_from_shards(
            shards,
            &format!("{prefix}.input_layernorm.weight"),
            SafeTensorDType::BF16,
        )?,
        post_attention_layernorm_weight: load_mlx_dense_tensor_by_name_from_shards(
            shards,
            &format!("{prefix}.post_attention_layernorm.weight"),
            SafeTensorDType::BF16,
        )?,
        a_log: load_mlx_dense_tensor_by_name_with_allowed_dtypes_from_shards(
            shards,
            &format!("{prefix}.linear_attn.A_log"),
            &[SafeTensorDType::F32, SafeTensorDType::BF16],
        )?,
        conv1d_weight: load_mlx_dense_tensor_by_name_from_shards(
            shards,
            &format!("{prefix}.linear_attn.conv1d.weight"),
            SafeTensorDType::BF16,
        )?,
        dt_bias: load_mlx_dense_tensor_by_name_from_shards(
            shards,
            &format!("{prefix}.linear_attn.dt_bias"),
            SafeTensorDType::BF16,
        )?,
        linear_attn_norm_weight: load_mlx_dense_tensor_by_name_from_shards(
            shards,
            &format!("{prefix}.linear_attn.norm.weight"),
            SafeTensorDType::BF16,
        )?,
    })
}

fn expect_tensor<'a>(header: &'a SafeTensorsHeader, name: &str) -> Result<&'a SafeTensorInfo> {
    header
        .tensor(name)
        .ok_or_else(|| RuntimeError::new(format!("missing safetensors tensor {name}")).into())
}

fn load_qwen_mlx_mlp_q4(
    safetensors_path: &Path,
    header: &SafeTensorsHeader,
    layer_prefix: &str,
    group_size: usize,
    bits: usize,
) -> Result<QwenMlxMlpQ4Weights> {
    Ok(QwenMlxMlpQ4Weights {
        gate_proj: load_mlx_q4_affine_tensor_by_name(
            safetensors_path,
            header,
            &format!("{layer_prefix}.mlp.gate_proj"),
            group_size,
            bits,
        )?,
        up_proj: load_mlx_q4_affine_tensor_by_name(
            safetensors_path,
            header,
            &format!("{layer_prefix}.mlp.up_proj"),
            group_size,
            bits,
        )?,
        down_proj: load_mlx_q4_affine_tensor_by_name(
            safetensors_path,
            header,
            &format!("{layer_prefix}.mlp.down_proj"),
            group_size,
            bits,
        )?,
    })
}

fn load_qwen_mlx_mlp_q4_from_shards(
    shards: &SafeTensorsShardSet,
    layer_prefix: &str,
    group_size: usize,
    bits: usize,
) -> Result<QwenMlxMlpQ4Weights> {
    Ok(QwenMlxMlpQ4Weights {
        gate_proj: load_mlx_q4_affine_tensor_by_name_from_shards(
            shards,
            &format!("{layer_prefix}.mlp.gate_proj"),
            group_size,
            bits,
        )?,
        up_proj: load_mlx_q4_affine_tensor_by_name_from_shards(
            shards,
            &format!("{layer_prefix}.mlp.up_proj"),
            group_size,
            bits,
        )?,
        down_proj: load_mlx_q4_affine_tensor_by_name_from_shards(
            shards,
            &format!("{layer_prefix}.mlp.down_proj"),
            group_size,
            bits,
        )?,
    })
}

fn read_tensor_payload(
    file: &mut File,
    header: &SafeTensorsHeader,
    data_offsets: [u64; 2],
) -> Result<Vec<u8>> {
    let [start, end] = data_offsets;
    let len = end
        .checked_sub(start)
        .ok_or_else(|| RuntimeError::new("safetensors data_offsets must be ordered"))?;
    let absolute_start = header
        .data_start()
        .checked_add(start)
        .ok_or_else(|| RuntimeError::new("safetensors absolute data offset overflow"))?;
    let len_usize = usize::try_from(len)
        .map_err(|_| RuntimeError::new("safetensors tensor payload is too large"))?;
    let mut bytes = vec![0_u8; len_usize];
    file.seek(SeekFrom::Start(absolute_start))
        .map_err(|error| {
            RuntimeError::new(format!("failed to seek safetensors payload: {error}"))
        })?;
    file.read_exact(&mut bytes).map_err(|error| {
        RuntimeError::new(format!("failed to read safetensors payload: {error}"))
    })?;
    Ok(bytes)
}

fn decode_u32_le(bytes: &[u8]) -> Result<Vec<u32>> {
    if !bytes.len().is_multiple_of(4) {
        return Err(RuntimeError::new(format!(
            "U32 tensor byte length {} is not divisible by 4",
            bytes.len()
        ))
        .into());
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect())
}

fn decode_bf16_le_as_f32(bytes: &[u8]) -> Result<Vec<f32>> {
    if !bytes.len().is_multiple_of(2) {
        return Err(RuntimeError::new(format!(
            "BF16 tensor byte length {} is not divisible by 2",
            bytes.len()
        ))
        .into());
    }
    Ok(bytes
        .chunks_exact(2)
        .map(|chunk| {
            let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
            f32::from_bits((bits as u32) << 16)
        })
        .collect())
}

fn decode_f32_le(bytes: &[u8]) -> Result<Vec<f32>> {
    if !bytes.len().is_multiple_of(4) {
        return Err(RuntimeError::new(format!(
            "F32 tensor byte length {} is not divisible by 4",
            bytes.len()
        ))
        .into());
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect())
}

fn expect_dtype(name: &str, tensor: &SafeTensorInfo, expected: SafeTensorDType) -> Result<()> {
    if tensor.dtype != expected {
        return Err(RuntimeError::new(format!(
            "safetensors tensor {name} dtype {:?} does not match expected {:?}",
            tensor.dtype, expected
        ))
        .into());
    }
    Ok(())
}

fn expect_shape(name: &str, tensor: &SafeTensorInfo, expected: &[usize]) -> Result<()> {
    if tensor.shape != expected {
        return Err(RuntimeError::new(format!(
            "safetensors tensor {name} shape {:?} does not match expected {:?}",
            tensor.shape, expected
        ))
        .into());
    }
    Ok(())
}

fn expect_byte_span(name: &str, tensor: &SafeTensorInfo) -> Result<()> {
    let actual = tensor.byte_len()?;
    let expected = tensor.expected_byte_len()?;
    if actual != expected {
        return Err(RuntimeError::new(format!(
            "safetensors tensor {name} byte span {actual} does not match expected {expected}"
        ))
        .into());
    }
    Ok(())
}
