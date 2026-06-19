use std::env;
use std::fs;

use ironspark_qwen::config::QwenMlxConfig;
use ironspark_qwen::loader::{
    load_mlx_q4_affine_tensor, validate_mlx_q4_affine_triplet, MlxQ4AffineTensorMetadata,
    SafeTensorsHeader,
};
use ironspark_runtime::error::RuntimeError;
use ironspark_runtime::Result;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Q4Probe {
    base_name: &'static str,
    out_features: usize,
    in_features: usize,
}

fn main() -> Result<()> {
    let args = env::args().collect::<Vec<_>>();
    if args.len() != 3 {
        return Err(RuntimeError::new(format!(
            "usage: {} <config.json> <model.safetensors>",
            args.first()
                .map_or("validate_mlx_checkpoint", String::as_str)
        ))
        .into());
    }

    let config_json = fs::read_to_string(&args[1]).map_err(|error| {
        RuntimeError::new(format!("failed to read config {}: {error}", args[1]))
    })?;
    let config = QwenMlxConfig::from_json_str(&config_json)?;
    validate_supported_quantization(&config)?;
    let header = SafeTensorsHeader::from_safetensors_file(&args[2])?;

    println!(
        "checkpoint model_type={} tensors={} bits={} group_size={} mode={}",
        config.model_type,
        header.tensor_count(),
        config.quantization.bits,
        config.quantization.group_size,
        config.quantization.mode
    );
    println!("q4_nibble_order=least_significant_first");

    let probes = qwen35_four_b_probes(&config);
    for probe in &probes {
        let metadata = validate_mlx_q4_affine_triplet(
            &header,
            probe.base_name,
            probe.out_features,
            probe.in_features,
            config.quantization.group_size,
            config.quantization.bits,
        )?;
        print_metadata(&metadata);
    }
    let payload_probe = probes
        .iter()
        .find(|probe| probe.base_name == "language_model.model.layers.3.mlp.gate_proj")
        .ok_or_else(|| RuntimeError::new("missing payload probe"))?;
    let payload_metadata = validate_mlx_q4_affine_triplet(
        &header,
        payload_probe.base_name,
        payload_probe.out_features,
        payload_probe.in_features,
        config.quantization.group_size,
        config.quantization.bits,
    )?;
    let loaded = load_mlx_q4_affine_tensor(
        &args[2],
        &header,
        &payload_metadata,
        config.quantization.group_size,
    )?;
    println!(
        "loaded_q4 base={} packed_bytes={} scales={} biases={}",
        payload_metadata.base_name,
        loaded.packed_values().len(),
        loaded.scales().len(),
        loaded.biases().len()
    );

    Ok(())
}

fn validate_supported_quantization(config: &QwenMlxConfig) -> Result<()> {
    if config.quantization.bits != 4 {
        return Err(RuntimeError::new(format!(
            "expected q4 checkpoint, got bits={}",
            config.quantization.bits
        ))
        .into());
    }
    if config.quantization.group_size != 64 {
        return Err(RuntimeError::new(format!(
            "expected group_size=64, got {}",
            config.quantization.group_size
        ))
        .into());
    }
    if config.quantization.mode != "affine" {
        return Err(RuntimeError::new(format!(
            "expected affine quantization, got {}",
            config.quantization.mode
        ))
        .into());
    }
    Ok(())
}

fn qwen35_four_b_probes(config: &QwenMlxConfig) -> Vec<Q4Probe> {
    let hidden = config.text_config.hidden_size;
    let intermediate = config.text_config.intermediate_size;
    let vocab = config.text_config.vocab_size;
    vec![
        Q4Probe {
            base_name: "language_model.model.embed_tokens",
            out_features: vocab,
            in_features: hidden,
        },
        Q4Probe {
            base_name: "language_model.model.layers.0.linear_attn.in_proj_qkv",
            out_features: 8192,
            in_features: hidden,
        },
        Q4Probe {
            base_name: "language_model.model.layers.0.linear_attn.out_proj",
            out_features: hidden,
            in_features: 4096,
        },
        Q4Probe {
            base_name: "language_model.model.layers.3.self_attn.q_proj",
            out_features: 8192,
            in_features: hidden,
        },
        Q4Probe {
            base_name: "language_model.model.layers.3.self_attn.k_proj",
            out_features: 1024,
            in_features: hidden,
        },
        Q4Probe {
            base_name: "language_model.model.layers.3.self_attn.v_proj",
            out_features: 1024,
            in_features: hidden,
        },
        Q4Probe {
            base_name: "language_model.model.layers.3.self_attn.o_proj",
            out_features: hidden,
            in_features: 4096,
        },
        Q4Probe {
            base_name: "language_model.model.layers.3.mlp.gate_proj",
            out_features: intermediate,
            in_features: hidden,
        },
        Q4Probe {
            base_name: "language_model.model.layers.3.mlp.up_proj",
            out_features: intermediate,
            in_features: hidden,
        },
        Q4Probe {
            base_name: "language_model.model.layers.3.mlp.down_proj",
            out_features: hidden,
            in_features: intermediate,
        },
    ]
}

fn print_metadata(metadata: &MlxQ4AffineTensorMetadata) {
    println!(
        "q4 base={} logical_shape=[{},{}] weight_u32_shape=[{},{}] groups_per_row={} weight_offsets={:?} scales_offsets={:?} biases_offsets={:?}",
        metadata.base_name,
        metadata.out_features,
        metadata.in_features,
        metadata.out_features,
        metadata.weight_words_per_row,
        metadata.groups_per_row,
        metadata.weight_data_offsets,
        metadata.scales_data_offsets,
        metadata.biases_data_offsets
    );
}
