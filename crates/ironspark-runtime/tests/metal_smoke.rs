#![cfg(feature = "metal")]

use ironspark_runtime::backend::metal::MetalRuntime;
use ironspark_runtime::quant::Q4AffineMatrix;

#[test]
fn metal_buffer_roundtrips_f32_values() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let input = [3.5_f32, -1.25, 0.0, 7.75];

    let buffer = runtime
        .buffer_from_f32_slice(&input)
        .expect("create buffer from f32 slice");
    assert_eq!(buffer.byte_len(), input.len() * std::mem::size_of::<f32>());
    assert_eq!(buffer.read_f32(input.len()).expect("read f32"), input);

    let output = runtime
        .alloc_buffer(input.len() * std::mem::size_of::<f32>())
        .expect("allocate f32 output buffer");
    output.write_f32(&input).expect("write f32 values");
    assert_eq!(output.read_f32(input.len()).expect("read output"), input);
}

#[test]
fn scale_f32_smoke_doubles_values() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let input = [1.0_f32, -2.5, 0.25, 4.0, 8.0];

    let output = runtime
        .scale_f32(&input, 2.0)
        .expect("dispatch scale_f32 smoke kernel");

    assert_eq!(output.len(), input.len());
    for (actual, expected) in output.iter().zip(input.iter().map(|v| v * 2.0)) {
        assert!(
            (actual - expected).abs() <= f32::EPSILON,
            "expected {expected}, got {actual}"
        );
    }
}

#[test]
fn command_batch_scales_preallocated_buffers() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let input_values = [1.0_f32, -2.0, 0.5, 8.0];
    let input = runtime
        .buffer_from_f32_slice(&input_values)
        .expect("create input buffer");
    let output = runtime
        .alloc_buffer(input_values.len() * std::mem::size_of::<f32>())
        .expect("create output buffer");

    let mut batch = runtime.begin_commands().expect("begin command batch");
    batch
        .encode_scale_f32(&input, &output, input_values.len(), 3.0)
        .expect("encode scale");
    batch.commit_and_wait().expect("commit and wait");

    let actual = output.read_f32(input_values.len()).expect("read output");
    let expected = input_values.map(|v| v * 3.0);
    assert_eq!(actual, expected);
}

#[test]
fn embedding_q4_fused_gathers_token_rows() {
    let runtime = MetalRuntime::new().expect("create Metal runtime");
    let values = [
        1_u8, 2, 3, 4, //
        5, 6, 7, 8, //
        9, 10, 11, 12,
    ];
    let weight = Q4AffineMatrix::from_unpacked(
        [3, 4],
        2,
        &values,
        &[0.5, 1.0, 0.25, 0.75, 1.5, 2.0],
        &[0.0, -1.0, 1.0, 0.5, -2.0, 3.0],
    )
    .expect("q4 embedding weight");
    let weight = runtime.upload_q4_affine(&weight).expect("upload q4");

    let actual = runtime
        .embedding_q4_fused(&[2, 0, 1], &weight)
        .expect("embedding q4 fused");

    let expected = [
        11.5_f32, 13.0, 25.0, 27.0, //
        0.5, 1.0, 2.0, 3.0, //
        2.25, 2.5, 5.75, 6.5,
    ];
    assert_eq!(actual.shape().dims(), &[3, 4]);
    assert_eq!(actual.read_f32().expect("read embeddings"), expected);
}
