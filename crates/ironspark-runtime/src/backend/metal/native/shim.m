#import "shim.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static const size_t IS_ATTENTION_MAX_CACHED_SCORES = 4096;
static const size_t IS_DECODE_ATTENTION_TILE_SIZE = 1024;
static const size_t IS_DECODE_ATTENTION_MAX_HEAD_DIM = 256;

@interface IronsparkMetalRuntime : NSObject
@property(nonatomic, strong) id<MTLDevice> device;
@property(nonatomic, strong) id<MTLCommandQueue> queue;
@property(nonatomic, strong) id<MTLComputePipelineState> scaleF32Pipeline;
@property(nonatomic, strong) id<MTLComputePipelineState> rmsNormF32Pipeline;
@property(nonatomic, strong) id<MTLComputePipelineState> siluMulF32Pipeline;
@property(nonatomic, strong) id<MTLComputePipelineState> sigmoidMulF32Pipeline;
@property(nonatomic, strong) id<MTLComputePipelineState> depthwiseCausalConv1dSiluF32Pipeline;
@property(nonatomic, strong) id<MTLComputePipelineState> linearAttentionDecodeConv1dSiluF32Pipeline;
@property(nonatomic, strong) id<MTLComputePipelineState> addF32Pipeline;
@property(nonatomic, strong) id<MTLComputePipelineState> splitQGateF32Pipeline;
@property(nonatomic, strong) id<MTLComputePipelineState> splitQkvF32Pipeline;
@property(nonatomic, strong) id<MTLComputePipelineState> gatedDeltaF32Pipeline;
@property(nonatomic, strong) id<MTLComputePipelineState> gatedDeltaWithStateF32Pipeline;
@property(nonatomic, strong) id<MTLComputePipelineState> gatedDeltaStepF32Pipeline;
@property(nonatomic, strong) id<MTLComputePipelineState> ropeF32Pipeline;
@property(nonatomic, strong) id<MTLComputePipelineState> bufferCopyF32Pipeline;
@property(nonatomic, strong) id<MTLComputePipelineState> causalAttentionF32ScalarPipeline;
@property(nonatomic, strong) id<MTLComputePipelineState> causalAttentionF32Pipeline;
@property(nonatomic, strong) id<MTLComputePipelineState> decodeAttentionF32ScalarPipeline;
@property(nonatomic, strong) id<MTLComputePipelineState> decodeAttentionF32Pipeline;
@property(nonatomic, strong) id<MTLComputePipelineState> decodeAttentionF32TiledPipeline;
@property(nonatomic, strong) id<MTLComputePipelineState> linearF32Pipeline;
@property(nonatomic, strong) id<MTLComputePipelineState> linearQ4F32Pipeline;
@property(nonatomic, strong) id<MTLComputePipelineState> linearQ4F16CacheF32Pipeline;
@property(nonatomic, strong) id<MTLComputePipelineState> qkRmsNormRopeF32Pipeline;
@property(nonatomic, strong) id<MTLComputePipelineState> linearQ4F32QmvFastPipeline;
@property(nonatomic, strong) id<MTLComputePipelineState> linearQ4F32QmvFastResidualPipeline;
@property(nonatomic, strong) id<MTLComputePipelineState> linearQ4F32QmvFastB2Pipeline;
@property(nonatomic, strong) id<MTLComputePipelineState> linearQ4F32QmvFastB4Pipeline;
@property(nonatomic, strong) id<MTLComputePipelineState> linearQ4F32QmvFastSplitKPipeline;
@property(nonatomic, strong) id<MTLComputePipelineState> linearQ4F32QmvFastSplitKReducePipeline;
@property(nonatomic, strong) id<MTLComputePipelineState> q4InputGroupSumsF32Pipeline;
@property(nonatomic, strong) id<MTLComputePipelineState> linearQ4F32TiledGroup64Pipeline;
@property(nonatomic, strong) id<MTLComputePipelineState> linearQ4F32TiledGroup64B4Pipeline;
@property(nonatomic, strong) id<MTLComputePipelineState> linearQ4F32MmaGroup64Pipeline;
@property(nonatomic, strong) id<MTLComputePipelineState> embeddingQ4F32Pipeline;
@end

@implementation IronsparkMetalRuntime
@end

@interface IronsparkMetalBuffer : NSObject
@property(nonatomic, strong) id<MTLBuffer> buffer;
@property(nonatomic) size_t byteLength;
@end

@implementation IronsparkMetalBuffer
@end

@interface IronsparkMetalCommandBatch : NSObject
@property(nonatomic, strong) IronsparkMetalRuntime *runtime;
@property(nonatomic, strong) id<MTLCommandBuffer> commandBuffer;
@property(nonatomic, strong) id<MTLComputeCommandEncoder> encoder;
@property(nonatomic) BOOL committed;
@end

@implementation IronsparkMetalCommandBatch
@end

static void is_set_error(char *error, size_t error_len, const char *message) {
    if (!error || error_len == 0) {
        return;
    }
    if (!message) {
        message = "unknown Metal error";
    }
    snprintf(error, error_len, "%s", message);
}

static void is_set_ns_error(char *error,
                            size_t error_len,
                            const char *prefix,
                            NSError *ns_error) {
    const char *detail = ns_error ? [[ns_error localizedDescription] UTF8String] : "unknown";
    char buffer[1024];
    snprintf(buffer, sizeof(buffer), "%s: %s", prefix, detail);
    is_set_error(error, error_len, buffer);
}

static id<MTLComputePipelineState> is_create_pipeline(id<MTLDevice> device,
                                                       id<MTLLibrary> library,
                                                       const char *function_name,
                                                       char *error,
                                                       size_t error_len) {
    NSString *name = [NSString stringWithUTF8String:function_name];
    id<MTLFunction> function = [library newFunctionWithName:name];
    if (!function) {
        char buffer[256];
        snprintf(buffer, sizeof(buffer), "Metal function %s not found", function_name);
        is_set_error(error, error_len, buffer);
        return nil;
    }

    NSError *pipeline_error = nil;
    id<MTLComputePipelineState> pipeline =
        [device newComputePipelineStateWithFunction:function error:&pipeline_error];
    if (!pipeline) {
        char buffer[256];
        snprintf(buffer, sizeof(buffer), "failed to create %s pipeline", function_name);
        is_set_ns_error(error, error_len, buffer, pipeline_error);
        return nil;
    }
    return pipeline;
}

static int is_check_range(size_t capacity,
                          size_t offset,
                          size_t byte_len,
                          char *error,
                          size_t error_len,
                          const char *op) {
    if (offset > capacity || byte_len > capacity - offset) {
        char buffer[256];
        snprintf(buffer,
                 sizeof(buffer),
                 "%s range [%zu, %zu) exceeds buffer length %zu",
                 op,
                 offset,
                 offset + byte_len,
                 capacity);
        is_set_error(error, error_len, buffer);
        return 0;
    }
    return 1;
}

static int is_checked_mul_size(size_t lhs,
                               size_t rhs,
                               size_t *out,
                               char *error,
                               size_t error_len,
                               const char *op) {
    if (rhs != 0 && lhs > SIZE_MAX / rhs) {
        char buffer[256];
        snprintf(buffer, sizeof(buffer), "%s size overflow", op);
        is_set_error(error, error_len, buffer);
        return 0;
    }
    *out = lhs * rhs;
    return 1;
}

static NSUInteger is_power_of_two_threadgroup_width(size_t elements, NSUInteger max_threads) {
    NSUInteger limit = max_threads;
    if (limit > 256) {
        limit = 256;
    }
    if (limit > elements) {
        limit = (NSUInteger)elements;
    }
    if (limit == 0) {
        return 1;
    }

    NSUInteger width = 1;
    while ((width << 1) <= limit) {
        width <<= 1;
    }
    return width;
}

static IronsparkMetalRuntime *is_runtime_from_handle(IsMetalRuntime *runtime) {
    return (__bridge IronsparkMetalRuntime *)runtime;
}

static IronsparkMetalBuffer *is_buffer_from_handle(IsMetalBuffer *buffer) {
    return (__bridge IronsparkMetalBuffer *)buffer;
}

static IronsparkMetalCommandBatch *is_batch_from_handle(IsMetalCommandBatch *batch) {
    return (__bridge IronsparkMetalCommandBatch *)batch;
}

int is_metal_runtime_create(const char *source,
                            size_t source_len,
                            IsMetalRuntime **out_runtime,
                            char *error,
                            size_t error_len) {
    @autoreleasepool {
        if (!out_runtime) {
            is_set_error(error, error_len, "out_runtime must not be null");
            return 0;
        }
        *out_runtime = NULL;

        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            is_set_error(error, error_len, "Metal device not available");
            return 0;
        }

        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (!queue) {
            is_set_error(error, error_len, "failed to create Metal command queue");
            return 0;
        }

        NSString *metal_source = [[NSString alloc] initWithBytes:source
                                                          length:source_len
                                                        encoding:NSUTF8StringEncoding];
        if (!metal_source) {
            is_set_error(error, error_len, "failed to decode Metal source as UTF-8");
            return 0;
        }

        NSError *compile_error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:metal_source
                                                      options:nil
                                                        error:&compile_error];
        if (!library) {
            is_set_ns_error(error, error_len, "failed to compile Metal library", compile_error);
            return 0;
        }

        id<MTLComputePipelineState> scale_pipeline =
            is_create_pipeline(device, library, "is_scale_f32", error, error_len);
        if (!scale_pipeline) {
            return 0;
        }
        id<MTLComputePipelineState> rms_norm_pipeline =
            is_create_pipeline(device, library, "is_rms_norm_f32", error, error_len);
        if (!rms_norm_pipeline) {
            return 0;
        }
        id<MTLComputePipelineState> silu_mul_pipeline =
            is_create_pipeline(device, library, "is_silu_mul_f32", error, error_len);
        if (!silu_mul_pipeline) {
            return 0;
        }
        id<MTLComputePipelineState> sigmoid_mul_pipeline =
            is_create_pipeline(device, library, "is_sigmoid_mul_f32", error, error_len);
        if (!sigmoid_mul_pipeline) {
            return 0;
        }
        id<MTLComputePipelineState> depthwise_conv1d_pipeline =
            is_create_pipeline(device, library, "is_depthwise_causal_conv1d_silu_f32", error, error_len);
        if (!depthwise_conv1d_pipeline) {
            return 0;
        }
        id<MTLComputePipelineState> linear_attention_decode_conv1d_pipeline =
            is_create_pipeline(device, library, "is_linear_attention_decode_conv1d_silu_f32", error, error_len);
        if (!linear_attention_decode_conv1d_pipeline) {
            return 0;
        }
        id<MTLComputePipelineState> add_pipeline =
            is_create_pipeline(device, library, "is_add_f32", error, error_len);
        if (!add_pipeline) {
            return 0;
        }
        id<MTLComputePipelineState> split_q_gate_pipeline =
            is_create_pipeline(device, library, "is_split_q_gate_f32", error, error_len);
        if (!split_q_gate_pipeline) {
            return 0;
        }
        id<MTLComputePipelineState> split_qkv_pipeline =
            is_create_pipeline(device, library, "is_split_qkv_f32", error, error_len);
        if (!split_qkv_pipeline) {
            return 0;
        }
        id<MTLComputePipelineState> gated_delta_pipeline =
            is_create_pipeline(device, library, "is_gated_delta_f32", error, error_len);
        if (!gated_delta_pipeline) {
            return 0;
        }
        id<MTLComputePipelineState> gated_delta_with_state_pipeline =
            is_create_pipeline(device, library, "is_gated_delta_with_state_f32", error, error_len);
        if (!gated_delta_with_state_pipeline) {
            return 0;
        }
        id<MTLComputePipelineState> gated_delta_step_pipeline =
            is_create_pipeline(device, library, "is_gated_delta_step_f32", error, error_len);
        if (!gated_delta_step_pipeline) {
            return 0;
        }
        id<MTLComputePipelineState> rope_pipeline =
            is_create_pipeline(device, library, "is_rope_f32", error, error_len);
        if (!rope_pipeline) {
            return 0;
        }
        id<MTLComputePipelineState> qk_rms_norm_rope_pipeline =
            is_create_pipeline(device, library, "is_qk_rms_norm_rope_f32", error, error_len);
        if (!qk_rms_norm_rope_pipeline) {
            return 0;
        }
        id<MTLComputePipelineState> copy_pipeline =
            is_create_pipeline(device, library, "is_copy_f32", error, error_len);
        if (!copy_pipeline) {
            return 0;
        }
        id<MTLComputePipelineState> causal_attention_pipeline =
            is_create_pipeline(device, library, "is_causal_attention_f32", error, error_len);
        if (!causal_attention_pipeline) {
            return 0;
        }
        id<MTLComputePipelineState> causal_attention_scalar_pipeline =
            is_create_pipeline(device, library, "is_causal_attention_f32_scalar", error, error_len);
        if (!causal_attention_scalar_pipeline) {
            return 0;
        }
        id<MTLComputePipelineState> decode_attention_pipeline =
            is_create_pipeline(device, library, "is_decode_attention_f32", error, error_len);
        if (!decode_attention_pipeline) {
            return 0;
        }
        id<MTLComputePipelineState> decode_attention_scalar_pipeline =
            is_create_pipeline(device, library, "is_decode_attention_f32_scalar", error, error_len);
        if (!decode_attention_scalar_pipeline) {
            return 0;
        }
        id<MTLComputePipelineState> decode_attention_tiled_pipeline =
            is_create_pipeline(device, library, "is_decode_attention_f32_tiled", error, error_len);
        if (!decode_attention_tiled_pipeline) {
            return 0;
        }
        id<MTLComputePipelineState> linear_pipeline =
            is_create_pipeline(device, library, "is_linear_f32", error, error_len);
        if (!linear_pipeline) {
            return 0;
        }
        id<MTLComputePipelineState> linear_q4_pipeline =
            is_create_pipeline(device, library, "is_linear_q4_f32", error, error_len);
        if (!linear_q4_pipeline) {
            return 0;
        }
        id<MTLComputePipelineState> linear_q4_f16_cache_pipeline =
            is_create_pipeline(device, library, "is_linear_q4_f16_cache_f32", error, error_len);
        if (!linear_q4_f16_cache_pipeline) {
            return 0;
        }
        id<MTLComputePipelineState> linear_q4_qmv_fast_pipeline =
            is_create_pipeline(device, library, "is_linear_q4_f32_qmv_fast", error, error_len);
        if (!linear_q4_qmv_fast_pipeline) {
            return 0;
        }
        id<MTLComputePipelineState> linear_q4_qmv_fast_residual_pipeline =
            is_create_pipeline(device, library, "is_linear_q4_f32_qmv_fast_residual", error, error_len);
        if (!linear_q4_qmv_fast_residual_pipeline) {
            return 0;
        }
        id<MTLComputePipelineState> linear_q4_qmv_fast_b2_pipeline =
            is_create_pipeline(device, library, "is_linear_q4_f32_qmv_fast_b2", error, error_len);
        if (!linear_q4_qmv_fast_b2_pipeline) {
            return 0;
        }
        id<MTLComputePipelineState> linear_q4_qmv_fast_b4_pipeline =
            is_create_pipeline(device, library, "is_linear_q4_f32_qmv_fast_b4", error, error_len);
        if (!linear_q4_qmv_fast_b4_pipeline) {
            return 0;
        }
        id<MTLComputePipelineState> linear_q4_qmv_fast_splitk_pipeline =
            is_create_pipeline(device, library, "is_linear_q4_f32_qmv_fast_splitk", error, error_len);
        if (!linear_q4_qmv_fast_splitk_pipeline) {
            return 0;
        }
        id<MTLComputePipelineState> linear_q4_qmv_fast_splitk_reduce_pipeline =
            is_create_pipeline(device, library, "is_linear_q4_f32_qmv_fast_splitk_reduce", error, error_len);
        if (!linear_q4_qmv_fast_splitk_reduce_pipeline) {
            return 0;
        }
        id<MTLComputePipelineState> q4_input_group_sums_pipeline =
            is_create_pipeline(device, library, "is_q4_input_group_sums_f32", error, error_len);
        if (!q4_input_group_sums_pipeline) {
            return 0;
        }
        id<MTLComputePipelineState> linear_q4_tiled_group64_pipeline =
            is_create_pipeline(device, library, "is_linear_q4_f32_tiled_group64", error, error_len);
        if (!linear_q4_tiled_group64_pipeline) {
            return 0;
        }
        id<MTLComputePipelineState> linear_q4_tiled_group64_b4_pipeline =
            is_create_pipeline(device, library, "is_linear_q4_f32_tiled_group64_b4", error, error_len);
        if (!linear_q4_tiled_group64_b4_pipeline) {
            return 0;
        }
        id<MTLComputePipelineState> linear_q4_mma_group64_pipeline =
            is_create_pipeline(device, library, "is_linear_q4_f32_mma_group64", error, error_len);
        if (!linear_q4_mma_group64_pipeline) {
            return 0;
        }
        id<MTLComputePipelineState> embedding_q4_pipeline =
            is_create_pipeline(device, library, "is_embedding_q4_f32", error, error_len);
        if (!embedding_q4_pipeline) {
            return 0;
        }

        IronsparkMetalRuntime *runtime = [IronsparkMetalRuntime new];
        runtime.device = device;
        runtime.queue = queue;
        runtime.scaleF32Pipeline = scale_pipeline;
        runtime.rmsNormF32Pipeline = rms_norm_pipeline;
        runtime.siluMulF32Pipeline = silu_mul_pipeline;
        runtime.sigmoidMulF32Pipeline = sigmoid_mul_pipeline;
        runtime.depthwiseCausalConv1dSiluF32Pipeline = depthwise_conv1d_pipeline;
        runtime.linearAttentionDecodeConv1dSiluF32Pipeline = linear_attention_decode_conv1d_pipeline;
        runtime.addF32Pipeline = add_pipeline;
        runtime.splitQGateF32Pipeline = split_q_gate_pipeline;
        runtime.splitQkvF32Pipeline = split_qkv_pipeline;
        runtime.gatedDeltaF32Pipeline = gated_delta_pipeline;
        runtime.gatedDeltaWithStateF32Pipeline = gated_delta_with_state_pipeline;
        runtime.gatedDeltaStepF32Pipeline = gated_delta_step_pipeline;
        runtime.ropeF32Pipeline = rope_pipeline;
        runtime.qkRmsNormRopeF32Pipeline = qk_rms_norm_rope_pipeline;
        runtime.bufferCopyF32Pipeline = copy_pipeline;
        runtime.causalAttentionF32ScalarPipeline = causal_attention_scalar_pipeline;
        runtime.causalAttentionF32Pipeline = causal_attention_pipeline;
        runtime.decodeAttentionF32ScalarPipeline = decode_attention_scalar_pipeline;
        runtime.decodeAttentionF32Pipeline = decode_attention_pipeline;
        runtime.decodeAttentionF32TiledPipeline = decode_attention_tiled_pipeline;
        runtime.linearF32Pipeline = linear_pipeline;
        runtime.linearQ4F32Pipeline = linear_q4_pipeline;
        runtime.linearQ4F16CacheF32Pipeline = linear_q4_f16_cache_pipeline;
        runtime.linearQ4F32QmvFastPipeline = linear_q4_qmv_fast_pipeline;
        runtime.linearQ4F32QmvFastResidualPipeline = linear_q4_qmv_fast_residual_pipeline;
        runtime.linearQ4F32QmvFastB2Pipeline = linear_q4_qmv_fast_b2_pipeline;
        runtime.linearQ4F32QmvFastB4Pipeline = linear_q4_qmv_fast_b4_pipeline;
        runtime.linearQ4F32QmvFastSplitKPipeline = linear_q4_qmv_fast_splitk_pipeline;
        runtime.linearQ4F32QmvFastSplitKReducePipeline = linear_q4_qmv_fast_splitk_reduce_pipeline;
        runtime.q4InputGroupSumsF32Pipeline = q4_input_group_sums_pipeline;
        runtime.linearQ4F32TiledGroup64Pipeline = linear_q4_tiled_group64_pipeline;
        runtime.linearQ4F32TiledGroup64B4Pipeline = linear_q4_tiled_group64_b4_pipeline;
        runtime.linearQ4F32MmaGroup64Pipeline = linear_q4_mma_group64_pipeline;
        runtime.embeddingQ4F32Pipeline = embedding_q4_pipeline;

        *out_runtime = (__bridge_retained IsMetalRuntime *)runtime;
        return 1;
    }
}

void is_metal_runtime_destroy(IsMetalRuntime *runtime) {
    if (!runtime) {
        return;
    }
    IronsparkMetalRuntime *owned = (__bridge_transfer IronsparkMetalRuntime *)runtime;
    (void)owned;
    owned = nil;
}

int is_metal_buffer_alloc(IsMetalRuntime *runtime_handle,
                          size_t byte_len,
                          IsMetalBuffer **out_buffer,
                          char *error,
                          size_t error_len) {
    @autoreleasepool {
        if (!runtime_handle || !out_buffer) {
            is_set_error(error, error_len, "runtime and out_buffer must not be null");
            return 0;
        }
        *out_buffer = NULL;

        IronsparkMetalRuntime *runtime = is_runtime_from_handle(runtime_handle);
        const NSUInteger alloc_len = byte_len == 0 ? 1 : (NSUInteger)byte_len;
        id<MTLBuffer> buffer = [runtime.device newBufferWithLength:alloc_len
                                                           options:MTLResourceStorageModeShared];
        if (!buffer) {
            is_set_error(error, error_len, "failed to allocate Metal buffer");
            return 0;
        }

        IronsparkMetalBuffer *wrapper = [IronsparkMetalBuffer new];
        wrapper.buffer = buffer;
        wrapper.byteLength = byte_len;
        *out_buffer = (__bridge_retained IsMetalBuffer *)wrapper;
        return 1;
    }
}

int is_metal_buffer_from_bytes(IsMetalRuntime *runtime_handle,
                               const void *bytes,
                               size_t byte_len,
                               IsMetalBuffer **out_buffer,
                               char *error,
                               size_t error_len) {
    @autoreleasepool {
        if (byte_len > 0 && !bytes) {
            is_set_error(error, error_len, "bytes must not be null when byte_len > 0");
            return 0;
        }
        if (!is_metal_buffer_alloc(runtime_handle, byte_len, out_buffer, error, error_len)) {
            return 0;
        }
        if (byte_len == 0) {
            return 1;
        }
        if (!is_metal_buffer_write(*out_buffer, 0, bytes, byte_len, error, error_len)) {
            is_metal_buffer_destroy(*out_buffer);
            *out_buffer = NULL;
            return 0;
        }
        return 1;
    }
}

void is_metal_buffer_destroy(IsMetalBuffer *buffer) {
    if (!buffer) {
        return;
    }
    IronsparkMetalBuffer *owned = (__bridge_transfer IronsparkMetalBuffer *)buffer;
    (void)owned;
    owned = nil;
}

int is_metal_buffer_write(IsMetalBuffer *buffer_handle,
                          size_t offset,
                          const void *bytes,
                          size_t byte_len,
                          char *error,
                          size_t error_len) {
    @autoreleasepool {
        if (!buffer_handle || (byte_len > 0 && !bytes)) {
            is_set_error(error, error_len, "buffer and bytes must not be null");
            return 0;
        }
        IronsparkMetalBuffer *buffer = is_buffer_from_handle(buffer_handle);
        if (!is_check_range(buffer.byteLength, offset, byte_len, error, error_len, "buffer write")) {
            return 0;
        }
        if (byte_len > 0) {
            memcpy((uint8_t *)[buffer.buffer contents] + offset, bytes, byte_len);
        }
        return 1;
    }
}

int is_metal_buffer_read(IsMetalBuffer *buffer_handle,
                         size_t offset,
                         void *bytes,
                         size_t byte_len,
                         char *error,
                         size_t error_len) {
    @autoreleasepool {
        if (!buffer_handle || (byte_len > 0 && !bytes)) {
            is_set_error(error, error_len, "buffer and bytes must not be null");
            return 0;
        }
        IronsparkMetalBuffer *buffer = is_buffer_from_handle(buffer_handle);
        if (!is_check_range(buffer.byteLength, offset, byte_len, error, error_len, "buffer read")) {
            return 0;
        }
        if (byte_len > 0) {
            memcpy(bytes, (const uint8_t *)[buffer.buffer contents] + offset, byte_len);
        }
        return 1;
    }
}

int is_metal_command_batch_begin(IsMetalRuntime *runtime_handle,
                                 IsMetalCommandBatch **out_batch,
                                 char *error,
                                 size_t error_len) {
    @autoreleasepool {
        if (!runtime_handle || !out_batch) {
            is_set_error(error, error_len, "runtime and out_batch must not be null");
            return 0;
        }
        *out_batch = NULL;

        IronsparkMetalRuntime *runtime = is_runtime_from_handle(runtime_handle);
        id<MTLCommandBuffer> command_buffer = [runtime.queue commandBuffer];
        if (!command_buffer) {
            is_set_error(error, error_len, "failed to create Metal command buffer");
            return 0;
        }

        id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
        if (!encoder) {
            is_set_error(error, error_len, "failed to create Metal compute encoder");
            return 0;
        }

        IronsparkMetalCommandBatch *batch = [IronsparkMetalCommandBatch new];
        batch.runtime = runtime;
        batch.commandBuffer = command_buffer;
        batch.encoder = encoder;
        batch.committed = NO;
        *out_batch = (__bridge_retained IsMetalCommandBatch *)batch;
        return 1;
    }
}

int is_metal_command_batch_encode_scale_f32(IsMetalCommandBatch *batch_handle,
                                            IsMetalBuffer *input_handle,
                                            IsMetalBuffer *output_handle,
                                            size_t count,
                                            float scale,
                                            char *error,
                                            size_t error_len) {
    @autoreleasepool {
        if (!batch_handle || !input_handle || !output_handle) {
            is_set_error(error, error_len, "batch, input, and output must not be null");
            return 0;
        }
        if (count > UINT32_MAX) {
            is_set_error(error, error_len, "scale_f32 count exceeds uint32 range");
            return 0;
        }

        const size_t byte_len = count * sizeof(float);
        IronsparkMetalCommandBatch *batch = is_batch_from_handle(batch_handle);
        IronsparkMetalBuffer *input = is_buffer_from_handle(input_handle);
        IronsparkMetalBuffer *output = is_buffer_from_handle(output_handle);

        if (batch.committed || !batch.encoder) {
            is_set_error(error, error_len, "cannot encode into a committed command batch");
            return 0;
        }
        if (!is_check_range(input.byteLength, 0, byte_len, error, error_len, "scale_f32 input")) {
            return 0;
        }
        if (!is_check_range(output.byteLength, 0, byte_len, error, error_len, "scale_f32 output")) {
            return 0;
        }
        if (count == 0) {
            return 1;
        }

        uint32_t count_u32 = (uint32_t)count;
        [batch.encoder setComputePipelineState:batch.runtime.scaleF32Pipeline];
        [batch.encoder setBuffer:input.buffer offset:0 atIndex:0];
        [batch.encoder setBuffer:output.buffer offset:0 atIndex:1];
        [batch.encoder setBytes:&scale length:sizeof(scale) atIndex:2];
        [batch.encoder setBytes:&count_u32 length:sizeof(count_u32) atIndex:3];

        NSUInteger threads = batch.runtime.scaleF32Pipeline.maxTotalThreadsPerThreadgroup;
        if (threads > count) {
            threads = count;
        }
        [batch.encoder dispatchThreads:MTLSizeMake((NSUInteger)count, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        return 1;
    }
}

int is_metal_command_batch_encode_rms_norm_f32(IsMetalCommandBatch *batch_handle,
                                               IsMetalBuffer *input_handle,
                                               IsMetalBuffer *weight_handle,
                                               IsMetalBuffer *output_handle,
                                               size_t rows,
                                               size_t hidden,
                                               float epsilon,
                                               char *error,
                                               size_t error_len) {
    @autoreleasepool {
        if (!batch_handle || !input_handle || !weight_handle || !output_handle) {
            is_set_error(error, error_len, "batch, input, weight, and output must not be null");
            return 0;
        }
        if (rows > UINT32_MAX || hidden > UINT32_MAX) {
            is_set_error(error, error_len, "rms_norm dimensions exceed uint32 range");
            return 0;
        }

        size_t elements = 0;
        if (!is_checked_mul_size(rows, hidden, &elements, error, error_len, "rms_norm tensor")) {
            return 0;
        }
        size_t tensor_bytes = 0;
        if (!is_checked_mul_size(elements, sizeof(float), &tensor_bytes, error, error_len, "rms_norm tensor")) {
            return 0;
        }
        size_t weight_bytes = 0;
        if (!is_checked_mul_size(hidden, sizeof(float), &weight_bytes, error, error_len, "rms_norm weight")) {
            return 0;
        }

        IronsparkMetalCommandBatch *batch = is_batch_from_handle(batch_handle);
        IronsparkMetalBuffer *input = is_buffer_from_handle(input_handle);
        IronsparkMetalBuffer *weight = is_buffer_from_handle(weight_handle);
        IronsparkMetalBuffer *output = is_buffer_from_handle(output_handle);

        if (batch.committed || !batch.encoder) {
            is_set_error(error, error_len, "cannot encode into a committed command batch");
            return 0;
        }
        if (!is_check_range(input.byteLength, 0, tensor_bytes, error, error_len, "rms_norm input")) {
            return 0;
        }
        if (!is_check_range(weight.byteLength, 0, weight_bytes, error, error_len, "rms_norm weight")) {
            return 0;
        }
        if (!is_check_range(output.byteLength, 0, tensor_bytes, error, error_len, "rms_norm output")) {
            return 0;
        }
        if (rows == 0 || hidden == 0) {
            return 1;
        }

        uint32_t rows_u32 = (uint32_t)rows;
        uint32_t hidden_u32 = (uint32_t)hidden;
        [batch.encoder setComputePipelineState:batch.runtime.rmsNormF32Pipeline];
        [batch.encoder setBuffer:input.buffer offset:0 atIndex:0];
        [batch.encoder setBuffer:weight.buffer offset:0 atIndex:1];
        [batch.encoder setBuffer:output.buffer offset:0 atIndex:2];
        [batch.encoder setBytes:&rows_u32 length:sizeof(rows_u32) atIndex:3];
        [batch.encoder setBytes:&hidden_u32 length:sizeof(hidden_u32) atIndex:4];
        [batch.encoder setBytes:&epsilon length:sizeof(epsilon) atIndex:5];

        NSUInteger threads = is_power_of_two_threadgroup_width(hidden,
                                                               batch.runtime.rmsNormF32Pipeline.maxTotalThreadsPerThreadgroup);
        [batch.encoder dispatchThreadgroups:MTLSizeMake((NSUInteger)rows, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        return 1;
    }
}

int is_metal_command_batch_encode_silu_mul_f32(IsMetalCommandBatch *batch_handle,
                                               IsMetalBuffer *gate_handle,
                                               IsMetalBuffer *up_handle,
                                               IsMetalBuffer *output_handle,
                                               size_t count,
                                               char *error,
                                               size_t error_len) {
    @autoreleasepool {
        if (!batch_handle || !gate_handle || !up_handle || !output_handle) {
            is_set_error(error, error_len, "batch, gate, up, and output must not be null");
            return 0;
        }
        if (count > UINT32_MAX) {
            is_set_error(error, error_len, "silu_mul count exceeds uint32 range");
            return 0;
        }

        size_t byte_len = 0;
        if (!is_checked_mul_size(count, sizeof(float), &byte_len, error, error_len, "silu_mul tensor")) {
            return 0;
        }

        IronsparkMetalCommandBatch *batch = is_batch_from_handle(batch_handle);
        IronsparkMetalBuffer *gate = is_buffer_from_handle(gate_handle);
        IronsparkMetalBuffer *up = is_buffer_from_handle(up_handle);
        IronsparkMetalBuffer *output = is_buffer_from_handle(output_handle);

        if (batch.committed || !batch.encoder) {
            is_set_error(error, error_len, "cannot encode into a committed command batch");
            return 0;
        }
        if (!is_check_range(gate.byteLength, 0, byte_len, error, error_len, "silu_mul gate")) {
            return 0;
        }
        if (!is_check_range(up.byteLength, 0, byte_len, error, error_len, "silu_mul up")) {
            return 0;
        }
        if (!is_check_range(output.byteLength, 0, byte_len, error, error_len, "silu_mul output")) {
            return 0;
        }
        if (count == 0) {
            return 1;
        }

        uint32_t count_u32 = (uint32_t)count;
        [batch.encoder setComputePipelineState:batch.runtime.siluMulF32Pipeline];
        [batch.encoder setBuffer:gate.buffer offset:0 atIndex:0];
        [batch.encoder setBuffer:up.buffer offset:0 atIndex:1];
        [batch.encoder setBuffer:output.buffer offset:0 atIndex:2];
        [batch.encoder setBytes:&count_u32 length:sizeof(count_u32) atIndex:3];

        NSUInteger threads = batch.runtime.siluMulF32Pipeline.maxTotalThreadsPerThreadgroup;
        if (threads > count) {
            threads = count;
        }
        [batch.encoder dispatchThreads:MTLSizeMake((NSUInteger)count, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        return 1;
    }
}

int is_metal_command_batch_encode_sigmoid_mul_f32(IsMetalCommandBatch *batch_handle,
                                                  IsMetalBuffer *gate_handle,
                                                  IsMetalBuffer *value_handle,
                                                  IsMetalBuffer *output_handle,
                                                  size_t count,
                                                  char *error,
                                                  size_t error_len) {
    @autoreleasepool {
        if (!batch_handle || !gate_handle || !value_handle || !output_handle) {
            is_set_error(error, error_len, "batch, gate, value, and output must not be null");
            return 0;
        }
        if (count > UINT32_MAX) {
            is_set_error(error, error_len, "sigmoid_mul count exceeds uint32 range");
            return 0;
        }

        size_t byte_len = 0;
        if (!is_checked_mul_size(count, sizeof(float), &byte_len, error, error_len, "sigmoid_mul tensor")) {
            return 0;
        }

        IronsparkMetalCommandBatch *batch = is_batch_from_handle(batch_handle);
        IronsparkMetalBuffer *gate = is_buffer_from_handle(gate_handle);
        IronsparkMetalBuffer *value = is_buffer_from_handle(value_handle);
        IronsparkMetalBuffer *output = is_buffer_from_handle(output_handle);

        if (batch.committed || !batch.encoder) {
            is_set_error(error, error_len, "cannot encode into a committed command batch");
            return 0;
        }
        if (!is_check_range(gate.byteLength, 0, byte_len, error, error_len, "sigmoid_mul gate")) {
            return 0;
        }
        if (!is_check_range(value.byteLength, 0, byte_len, error, error_len, "sigmoid_mul value")) {
            return 0;
        }
        if (!is_check_range(output.byteLength, 0, byte_len, error, error_len, "sigmoid_mul output")) {
            return 0;
        }
        if (count == 0) {
            return 1;
        }

        uint32_t count_u32 = (uint32_t)count;
        [batch.encoder setComputePipelineState:batch.runtime.sigmoidMulF32Pipeline];
        [batch.encoder setBuffer:gate.buffer offset:0 atIndex:0];
        [batch.encoder setBuffer:value.buffer offset:0 atIndex:1];
        [batch.encoder setBuffer:output.buffer offset:0 atIndex:2];
        [batch.encoder setBytes:&count_u32 length:sizeof(count_u32) atIndex:3];

        NSUInteger threads = batch.runtime.sigmoidMulF32Pipeline.maxTotalThreadsPerThreadgroup;
        if (threads > count) {
            threads = count;
        }
        [batch.encoder dispatchThreads:MTLSizeMake((NSUInteger)count, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        return 1;
    }
}

int is_metal_command_batch_encode_depthwise_causal_conv1d_silu_f32(IsMetalCommandBatch *batch_handle,
                                                                   IsMetalBuffer *input_handle,
                                                                   IsMetalBuffer *weight_handle,
                                                                   IsMetalBuffer *output_handle,
                                                                   size_t seq_len,
                                                                   size_t channels,
                                                                   size_t kernel_dim,
                                                                   char *error,
                                                                   size_t error_len) {
    @autoreleasepool {
        if (!batch_handle || !input_handle || !weight_handle || !output_handle) {
            is_set_error(error, error_len, "batch, input, weight, and output must not be null");
            return 0;
        }
        if (seq_len > UINT32_MAX || channels > UINT32_MAX || kernel_dim > UINT32_MAX) {
            is_set_error(error, error_len, "depthwise_causal_conv1d_silu dimensions exceed uint32 range");
            return 0;
        }

        size_t output_elements = 0;
        if (!is_checked_mul_size(seq_len,
                                 channels,
                                 &output_elements,
                                 error,
                                 error_len,
                                 "depthwise_causal_conv1d_silu output")) {
            return 0;
        }
        size_t weight_elements = 0;
        if (!is_checked_mul_size(channels,
                                 kernel_dim,
                                 &weight_elements,
                                 error,
                                 error_len,
                                 "depthwise_causal_conv1d_silu weight")) {
            return 0;
        }
        size_t output_bytes = 0;
        if (!is_checked_mul_size(output_elements,
                                 sizeof(float),
                                 &output_bytes,
                                 error,
                                 error_len,
                                 "depthwise_causal_conv1d_silu output")) {
            return 0;
        }
        size_t weight_bytes = 0;
        if (!is_checked_mul_size(weight_elements,
                                 sizeof(float),
                                 &weight_bytes,
                                 error,
                                 error_len,
                                 "depthwise_causal_conv1d_silu weight")) {
            return 0;
        }

        IronsparkMetalCommandBatch *batch = is_batch_from_handle(batch_handle);
        IronsparkMetalBuffer *input = is_buffer_from_handle(input_handle);
        IronsparkMetalBuffer *weight = is_buffer_from_handle(weight_handle);
        IronsparkMetalBuffer *output = is_buffer_from_handle(output_handle);

        if (batch.committed || !batch.encoder) {
            is_set_error(error, error_len, "cannot encode into a committed command batch");
            return 0;
        }
        if (!is_check_range(input.byteLength, 0, output_bytes, error, error_len, "depthwise_causal_conv1d_silu input")) {
            return 0;
        }
        if (!is_check_range(weight.byteLength, 0, weight_bytes, error, error_len, "depthwise_causal_conv1d_silu weight")) {
            return 0;
        }
        if (!is_check_range(output.byteLength, 0, output_bytes, error, error_len, "depthwise_causal_conv1d_silu output")) {
            return 0;
        }
        if (output_elements == 0) {
            return 1;
        }

        uint32_t seq_len_u32 = (uint32_t)seq_len;
        uint32_t channels_u32 = (uint32_t)channels;
        uint32_t kernel_dim_u32 = (uint32_t)kernel_dim;
        [batch.encoder setComputePipelineState:batch.runtime.depthwiseCausalConv1dSiluF32Pipeline];
        [batch.encoder setBuffer:input.buffer offset:0 atIndex:0];
        [batch.encoder setBuffer:weight.buffer offset:0 atIndex:1];
        [batch.encoder setBuffer:output.buffer offset:0 atIndex:2];
        [batch.encoder setBytes:&seq_len_u32 length:sizeof(seq_len_u32) atIndex:3];
        [batch.encoder setBytes:&channels_u32 length:sizeof(channels_u32) atIndex:4];
        [batch.encoder setBytes:&kernel_dim_u32 length:sizeof(kernel_dim_u32) atIndex:5];

        NSUInteger threads = batch.runtime.depthwiseCausalConv1dSiluF32Pipeline.maxTotalThreadsPerThreadgroup;
        if (threads > output_elements) {
            threads = output_elements;
        }
        [batch.encoder dispatchThreads:MTLSizeMake((NSUInteger)output_elements, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        return 1;
    }
}

int is_metal_command_batch_encode_linear_attention_decode_conv1d_silu_f32(IsMetalCommandBatch *batch_handle,
                                                                          IsMetalBuffer *current_handle,
                                                                          IsMetalBuffer *history_handle,
                                                                          IsMetalBuffer *weight_handle,
                                                                          IsMetalBuffer *output_handle,
                                                                          size_t channels,
                                                                          size_t kernel_dim,
                                                                          size_t history_len,
                                                                          char *error,
                                                                          size_t error_len) {
    @autoreleasepool {
        if (!batch_handle || !current_handle || !history_handle || !weight_handle || !output_handle) {
            is_set_error(error, error_len, "batch, current, history, weight, and output must not be null");
            return 0;
        }
        if (channels == 0 || kernel_dim == 0) {
            is_set_error(error, error_len, "linear_attention_decode_conv1d channels and kernel_dim must be > 0");
            return 0;
        }
        const size_t history_capacity = kernel_dim - 1;
        if (history_len > history_capacity) {
            is_set_error(error, error_len, "linear_attention_decode_conv1d history_len exceeds capacity");
            return 0;
        }
        if (channels > UINT32_MAX || kernel_dim > UINT32_MAX || history_len > UINT32_MAX) {
            is_set_error(error, error_len, "linear_attention_decode_conv1d dimensions exceed uint32 range");
            return 0;
        }

        size_t current_bytes = 0;
        if (!is_checked_mul_size(channels, sizeof(float), &current_bytes, error, error_len, "linear_attention_decode_conv1d current")) {
            return 0;
        }
        size_t history_elements = 0;
        if (!is_checked_mul_size(history_capacity, channels, &history_elements, error, error_len, "linear_attention_decode_conv1d history")) {
            return 0;
        }
        size_t history_bytes = 0;
        if (!is_checked_mul_size(history_elements, sizeof(float), &history_bytes, error, error_len, "linear_attention_decode_conv1d history")) {
            return 0;
        }
        size_t weight_elements = 0;
        if (!is_checked_mul_size(channels, kernel_dim, &weight_elements, error, error_len, "linear_attention_decode_conv1d weight")) {
            return 0;
        }
        size_t weight_bytes = 0;
        if (!is_checked_mul_size(weight_elements, sizeof(float), &weight_bytes, error, error_len, "linear_attention_decode_conv1d weight")) {
            return 0;
        }

        IronsparkMetalCommandBatch *batch = is_batch_from_handle(batch_handle);
        IronsparkMetalBuffer *current = is_buffer_from_handle(current_handle);
        IronsparkMetalBuffer *history = is_buffer_from_handle(history_handle);
        IronsparkMetalBuffer *weight = is_buffer_from_handle(weight_handle);
        IronsparkMetalBuffer *output = is_buffer_from_handle(output_handle);

        if (batch.committed || !batch.encoder) {
            is_set_error(error, error_len, "cannot encode into a committed command batch");
            return 0;
        }
        if (!is_check_range(current.byteLength, 0, current_bytes, error, error_len, "linear_attention_decode_conv1d current")) {
            return 0;
        }
        if (!is_check_range(history.byteLength, 0, history_bytes, error, error_len, "linear_attention_decode_conv1d history")) {
            return 0;
        }
        if (!is_check_range(weight.byteLength, 0, weight_bytes, error, error_len, "linear_attention_decode_conv1d weight")) {
            return 0;
        }
        if (!is_check_range(output.byteLength, 0, current_bytes, error, error_len, "linear_attention_decode_conv1d output")) {
            return 0;
        }

        uint32_t channels_u32 = (uint32_t)channels;
        uint32_t kernel_dim_u32 = (uint32_t)kernel_dim;
        uint32_t history_len_u32 = (uint32_t)history_len;
        [batch.encoder setComputePipelineState:batch.runtime.linearAttentionDecodeConv1dSiluF32Pipeline];
        [batch.encoder setBuffer:current.buffer offset:0 atIndex:0];
        [batch.encoder setBuffer:history.buffer offset:0 atIndex:1];
        [batch.encoder setBuffer:weight.buffer offset:0 atIndex:2];
        [batch.encoder setBuffer:output.buffer offset:0 atIndex:3];
        [batch.encoder setBytes:&channels_u32 length:sizeof(channels_u32) atIndex:4];
        [batch.encoder setBytes:&kernel_dim_u32 length:sizeof(kernel_dim_u32) atIndex:5];
        [batch.encoder setBytes:&history_len_u32 length:sizeof(history_len_u32) atIndex:6];

        NSUInteger threads = batch.runtime.linearAttentionDecodeConv1dSiluF32Pipeline.maxTotalThreadsPerThreadgroup;
        if (threads > channels) {
            threads = channels;
        }
        [batch.encoder dispatchThreads:MTLSizeMake((NSUInteger)channels, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        return 1;
    }
}

int is_metal_command_batch_encode_split_qkv_f32(IsMetalCommandBatch *batch_handle,
                                                IsMetalBuffer *input_handle,
                                                IsMetalBuffer *q_handle,
                                                IsMetalBuffer *k_handle,
                                                IsMetalBuffer *v_handle,
                                                size_t seq_len,
                                                size_t num_key_heads,
                                                size_t num_value_heads,
                                                size_t key_head_dim,
                                                size_t value_head_dim,
                                                char *error,
                                                size_t error_len) {
    @autoreleasepool {
        if (!batch_handle || !input_handle || !q_handle || !k_handle || !v_handle) {
            is_set_error(error, error_len, "batch, input, q, k, and v must not be null");
            return 0;
        }
        if (seq_len == 0 || num_key_heads == 0 || num_value_heads == 0 ||
            key_head_dim == 0 || value_head_dim == 0) {
            is_set_error(error, error_len, "split_qkv dimensions must be > 0");
            return 0;
        }
        if (seq_len > UINT32_MAX || num_key_heads > UINT32_MAX ||
            num_value_heads > UINT32_MAX || key_head_dim > UINT32_MAX ||
            value_head_dim > UINT32_MAX) {
            is_set_error(error, error_len, "split_qkv dimensions exceed uint32 range");
            return 0;
        }

        size_t key_features = 0;
        if (!is_checked_mul_size(num_key_heads,
                                 key_head_dim,
                                 &key_features,
                                 error,
                                 error_len,
                                 "split_qkv key features")) {
            return 0;
        }
        size_t value_features = 0;
        if (!is_checked_mul_size(num_value_heads,
                                 value_head_dim,
                                 &value_features,
                                 error,
                                 error_len,
                                 "split_qkv value features")) {
            return 0;
        }
        size_t qkv_features = 0;
        if (!is_checked_mul_size(key_features, 2, &qkv_features, error, error_len, "split_qkv qk features")) {
            return 0;
        }
        if (qkv_features > SIZE_MAX - value_features) {
            is_set_error(error, error_len, "split_qkv feature count overflow");
            return 0;
        }
        qkv_features += value_features;

        size_t q_elements = 0;
        if (!is_checked_mul_size(seq_len, key_features, &q_elements, error, error_len, "split_qkv q")) {
            return 0;
        }
        size_t v_elements = 0;
        if (!is_checked_mul_size(seq_len, value_features, &v_elements, error, error_len, "split_qkv v")) {
            return 0;
        }
        size_t input_elements = 0;
        if (!is_checked_mul_size(seq_len, qkv_features, &input_elements, error, error_len, "split_qkv input")) {
            return 0;
        }
        if (input_elements > UINT32_MAX) {
            is_set_error(error, error_len, "split_qkv input element count exceeds uint32 range");
            return 0;
        }

        size_t q_bytes = 0;
        if (!is_checked_mul_size(q_elements, sizeof(float), &q_bytes, error, error_len, "split_qkv q")) {
            return 0;
        }
        size_t v_bytes = 0;
        if (!is_checked_mul_size(v_elements, sizeof(float), &v_bytes, error, error_len, "split_qkv v")) {
            return 0;
        }
        size_t input_bytes = 0;
        if (!is_checked_mul_size(input_elements, sizeof(float), &input_bytes, error, error_len, "split_qkv input")) {
            return 0;
        }

        IronsparkMetalCommandBatch *batch = is_batch_from_handle(batch_handle);
        IronsparkMetalBuffer *input = is_buffer_from_handle(input_handle);
        IronsparkMetalBuffer *q = is_buffer_from_handle(q_handle);
        IronsparkMetalBuffer *k = is_buffer_from_handle(k_handle);
        IronsparkMetalBuffer *v = is_buffer_from_handle(v_handle);

        if (batch.committed || !batch.encoder) {
            is_set_error(error, error_len, "cannot encode into a committed command batch");
            return 0;
        }
        if (!is_check_range(input.byteLength, 0, input_bytes, error, error_len, "split_qkv input")) {
            return 0;
        }
        if (!is_check_range(q.byteLength, 0, q_bytes, error, error_len, "split_qkv q")) {
            return 0;
        }
        if (!is_check_range(k.byteLength, 0, q_bytes, error, error_len, "split_qkv k")) {
            return 0;
        }
        if (!is_check_range(v.byteLength, 0, v_bytes, error, error_len, "split_qkv v")) {
            return 0;
        }

        uint32_t seq_len_u32 = (uint32_t)seq_len;
        uint32_t key_heads_u32 = (uint32_t)num_key_heads;
        uint32_t value_heads_u32 = (uint32_t)num_value_heads;
        uint32_t key_head_dim_u32 = (uint32_t)key_head_dim;
        uint32_t value_head_dim_u32 = (uint32_t)value_head_dim;
        [batch.encoder setComputePipelineState:batch.runtime.splitQkvF32Pipeline];
        [batch.encoder setBuffer:input.buffer offset:0 atIndex:0];
        [batch.encoder setBuffer:q.buffer offset:0 atIndex:1];
        [batch.encoder setBuffer:k.buffer offset:0 atIndex:2];
        [batch.encoder setBuffer:v.buffer offset:0 atIndex:3];
        [batch.encoder setBytes:&seq_len_u32 length:sizeof(seq_len_u32) atIndex:4];
        [batch.encoder setBytes:&key_heads_u32 length:sizeof(key_heads_u32) atIndex:5];
        [batch.encoder setBytes:&value_heads_u32 length:sizeof(value_heads_u32) atIndex:6];
        [batch.encoder setBytes:&key_head_dim_u32 length:sizeof(key_head_dim_u32) atIndex:7];
        [batch.encoder setBytes:&value_head_dim_u32 length:sizeof(value_head_dim_u32) atIndex:8];

        NSUInteger threads = batch.runtime.splitQkvF32Pipeline.maxTotalThreadsPerThreadgroup;
        if (threads > input_elements) {
            threads = input_elements;
        }
        [batch.encoder dispatchThreads:MTLSizeMake((NSUInteger)input_elements, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        return 1;
    }
}

int is_metal_command_batch_encode_add_f32(IsMetalCommandBatch *batch_handle,
                                          IsMetalBuffer *left_handle,
                                          IsMetalBuffer *right_handle,
                                          IsMetalBuffer *output_handle,
                                          size_t count,
                                          char *error,
                                          size_t error_len) {
    @autoreleasepool {
        if (!batch_handle || !left_handle || !right_handle || !output_handle) {
            is_set_error(error, error_len, "batch, left, right, and output must not be null");
            return 0;
        }
        if (count > UINT32_MAX) {
            is_set_error(error, error_len, "add_f32 count exceeds uint32 range");
            return 0;
        }

        size_t byte_len = 0;
        if (!is_checked_mul_size(count, sizeof(float), &byte_len, error, error_len, "add_f32 tensor")) {
            return 0;
        }

        IronsparkMetalCommandBatch *batch = is_batch_from_handle(batch_handle);
        IronsparkMetalBuffer *left = is_buffer_from_handle(left_handle);
        IronsparkMetalBuffer *right = is_buffer_from_handle(right_handle);
        IronsparkMetalBuffer *output = is_buffer_from_handle(output_handle);

        if (batch.committed || !batch.encoder) {
            is_set_error(error, error_len, "cannot encode into a committed command batch");
            return 0;
        }
        if (!is_check_range(left.byteLength, 0, byte_len, error, error_len, "add_f32 left")) {
            return 0;
        }
        if (!is_check_range(right.byteLength, 0, byte_len, error, error_len, "add_f32 right")) {
            return 0;
        }
        if (!is_check_range(output.byteLength, 0, byte_len, error, error_len, "add_f32 output")) {
            return 0;
        }
        if (count == 0) {
            return 1;
        }

        uint32_t count_u32 = (uint32_t)count;
        [batch.encoder setComputePipelineState:batch.runtime.addF32Pipeline];
        [batch.encoder setBuffer:left.buffer offset:0 atIndex:0];
        [batch.encoder setBuffer:right.buffer offset:0 atIndex:1];
        [batch.encoder setBuffer:output.buffer offset:0 atIndex:2];
        [batch.encoder setBytes:&count_u32 length:sizeof(count_u32) atIndex:3];

        NSUInteger threads = batch.runtime.addF32Pipeline.maxTotalThreadsPerThreadgroup;
        if (threads > count) {
            threads = count;
        }
        [batch.encoder dispatchThreads:MTLSizeMake((NSUInteger)count, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        return 1;
    }
}

int is_metal_command_batch_encode_split_q_gate_f32(IsMetalCommandBatch *batch_handle,
                                                   IsMetalBuffer *input_handle,
                                                   IsMetalBuffer *q_handle,
                                                   IsMetalBuffer *gate_handle,
                                                   size_t batch_size,
                                                   size_t num_heads,
                                                   size_t head_dim,
                                                   char *error,
                                                   size_t error_len) {
    @autoreleasepool {
        if (!batch_handle || !input_handle || !q_handle || !gate_handle) {
            is_set_error(error, error_len, "batch, input, q, and gate must not be null");
            return 0;
        }
        if (batch_size > UINT32_MAX || num_heads > UINT32_MAX || head_dim > UINT32_MAX) {
            is_set_error(error, error_len, "split_q_gate dimensions exceed uint32 range");
            return 0;
        }

        size_t q_elements = 0;
        if (!is_checked_mul_size(batch_size, num_heads, &q_elements, error, error_len, "split_q_gate output")) {
            return 0;
        }
        if (!is_checked_mul_size(q_elements, head_dim, &q_elements, error, error_len, "split_q_gate output")) {
            return 0;
        }
        size_t input_elements = 0;
        if (!is_checked_mul_size(q_elements, 2, &input_elements, error, error_len, "split_q_gate input")) {
            return 0;
        }
        size_t q_bytes = 0;
        if (!is_checked_mul_size(q_elements, sizeof(float), &q_bytes, error, error_len, "split_q_gate output")) {
            return 0;
        }
        size_t input_bytes = 0;
        if (!is_checked_mul_size(input_elements, sizeof(float), &input_bytes, error, error_len, "split_q_gate input")) {
            return 0;
        }

        IronsparkMetalCommandBatch *batch = is_batch_from_handle(batch_handle);
        IronsparkMetalBuffer *input = is_buffer_from_handle(input_handle);
        IronsparkMetalBuffer *q = is_buffer_from_handle(q_handle);
        IronsparkMetalBuffer *gate = is_buffer_from_handle(gate_handle);

        if (batch.committed || !batch.encoder) {
            is_set_error(error, error_len, "cannot encode into a committed command batch");
            return 0;
        }
        if (!is_check_range(input.byteLength, 0, input_bytes, error, error_len, "split_q_gate input")) {
            return 0;
        }
        if (!is_check_range(q.byteLength, 0, q_bytes, error, error_len, "split_q_gate q")) {
            return 0;
        }
        if (!is_check_range(gate.byteLength, 0, q_bytes, error, error_len, "split_q_gate gate")) {
            return 0;
        }
        if (q_elements == 0) {
            return 1;
        }

        uint32_t batch_u32 = (uint32_t)batch_size;
        uint32_t heads_u32 = (uint32_t)num_heads;
        uint32_t head_dim_u32 = (uint32_t)head_dim;
        [batch.encoder setComputePipelineState:batch.runtime.splitQGateF32Pipeline];
        [batch.encoder setBuffer:input.buffer offset:0 atIndex:0];
        [batch.encoder setBuffer:q.buffer offset:0 atIndex:1];
        [batch.encoder setBuffer:gate.buffer offset:0 atIndex:2];
        [batch.encoder setBytes:&batch_u32 length:sizeof(batch_u32) atIndex:3];
        [batch.encoder setBytes:&heads_u32 length:sizeof(heads_u32) atIndex:4];
        [batch.encoder setBytes:&head_dim_u32 length:sizeof(head_dim_u32) atIndex:5];

        NSUInteger threads = batch.runtime.splitQGateF32Pipeline.maxTotalThreadsPerThreadgroup;
        if (threads > q_elements) {
            threads = q_elements;
        }
        [batch.encoder dispatchThreads:MTLSizeMake((NSUInteger)q_elements, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        return 1;
    }
}

int is_metal_command_batch_encode_gated_delta_f32(IsMetalCommandBatch *batch_handle,
                                                  IsMetalBuffer *q_handle,
                                                  IsMetalBuffer *k_handle,
                                                  IsMetalBuffer *v_handle,
                                                  IsMetalBuffer *a_handle,
                                                  IsMetalBuffer *b_handle,
                                                  IsMetalBuffer *a_log_handle,
                                                  IsMetalBuffer *dt_bias_handle,
                                                  IsMetalBuffer *output_handle,
                                                  size_t seq_len,
                                                  size_t num_key_heads,
                                                  size_t num_value_heads,
                                                  size_t key_head_dim,
                                                  size_t value_head_dim,
                                                  char *error,
                                                  size_t error_len) {
    @autoreleasepool {
        if (!batch_handle || !q_handle || !k_handle || !v_handle || !a_handle || !b_handle ||
            !a_log_handle || !dt_bias_handle || !output_handle) {
            is_set_error(error,
                         error_len,
                         "batch, q, k, v, a, b, a_log, dt_bias, and output must not be null");
            return 0;
        }
        if (seq_len == 0 || num_key_heads == 0 || num_value_heads == 0 ||
            key_head_dim == 0 || value_head_dim == 0) {
            is_set_error(error, error_len, "gated_delta dimensions must be > 0");
            return 0;
        }
        if (num_value_heads % num_key_heads != 0) {
            is_set_error(error, error_len, "gated_delta num_value_heads must be divisible by num_key_heads");
            return 0;
        }
        if (key_head_dim > 256) {
            is_set_error(error, error_len, "gated_delta key_head_dim exceeds max 256");
            return 0;
        }
        if (seq_len > UINT32_MAX || num_key_heads > UINT32_MAX ||
            num_value_heads > UINT32_MAX || key_head_dim > UINT32_MAX ||
            value_head_dim > UINT32_MAX) {
            is_set_error(error, error_len, "gated_delta dimensions exceed uint32 range");
            return 0;
        }

        size_t key_features = 0;
        if (!is_checked_mul_size(num_key_heads,
                                 key_head_dim,
                                 &key_features,
                                 error,
                                 error_len,
                                 "gated_delta key features")) {
            return 0;
        }
        size_t value_features = 0;
        if (!is_checked_mul_size(num_value_heads,
                                 value_head_dim,
                                 &value_features,
                                 error,
                                 error_len,
                                 "gated_delta value features")) {
            return 0;
        }
        size_t key_elements = 0;
        if (!is_checked_mul_size(seq_len, key_features, &key_elements, error, error_len, "gated_delta qk")) {
            return 0;
        }
        size_t value_elements = 0;
        if (!is_checked_mul_size(seq_len, value_features, &value_elements, error, error_len, "gated_delta value")) {
            return 0;
        }
        size_t gate_elements = 0;
        if (!is_checked_mul_size(seq_len, num_value_heads, &gate_elements, error, error_len, "gated_delta gates")) {
            return 0;
        }
        size_t work_items = value_features;
        if (work_items > UINT32_MAX) {
            is_set_error(error, error_len, "gated_delta work item count exceeds uint32 range");
            return 0;
        }

        size_t key_bytes = 0;
        if (!is_checked_mul_size(key_elements, sizeof(float), &key_bytes, error, error_len, "gated_delta qk")) {
            return 0;
        }
        size_t value_bytes = 0;
        if (!is_checked_mul_size(value_elements, sizeof(float), &value_bytes, error, error_len, "gated_delta value")) {
            return 0;
        }
        size_t gate_bytes = 0;
        if (!is_checked_mul_size(gate_elements, sizeof(float), &gate_bytes, error, error_len, "gated_delta gates")) {
            return 0;
        }
        size_t value_head_bytes = 0;
        if (!is_checked_mul_size(num_value_heads, sizeof(float), &value_head_bytes, error, error_len, "gated_delta head params")) {
            return 0;
        }

        IronsparkMetalCommandBatch *batch = is_batch_from_handle(batch_handle);
        IronsparkMetalBuffer *q = is_buffer_from_handle(q_handle);
        IronsparkMetalBuffer *k = is_buffer_from_handle(k_handle);
        IronsparkMetalBuffer *v = is_buffer_from_handle(v_handle);
        IronsparkMetalBuffer *a = is_buffer_from_handle(a_handle);
        IronsparkMetalBuffer *b = is_buffer_from_handle(b_handle);
        IronsparkMetalBuffer *a_log = is_buffer_from_handle(a_log_handle);
        IronsparkMetalBuffer *dt_bias = is_buffer_from_handle(dt_bias_handle);
        IronsparkMetalBuffer *output = is_buffer_from_handle(output_handle);

        if (batch.committed || !batch.encoder) {
            is_set_error(error, error_len, "cannot encode into a committed command batch");
            return 0;
        }
        if (!is_check_range(q.byteLength, 0, key_bytes, error, error_len, "gated_delta q")) {
            return 0;
        }
        if (!is_check_range(k.byteLength, 0, key_bytes, error, error_len, "gated_delta k")) {
            return 0;
        }
        if (!is_check_range(v.byteLength, 0, value_bytes, error, error_len, "gated_delta v")) {
            return 0;
        }
        if (!is_check_range(a.byteLength, 0, gate_bytes, error, error_len, "gated_delta a")) {
            return 0;
        }
        if (!is_check_range(b.byteLength, 0, gate_bytes, error, error_len, "gated_delta b")) {
            return 0;
        }
        if (!is_check_range(a_log.byteLength, 0, value_head_bytes, error, error_len, "gated_delta a_log")) {
            return 0;
        }
        if (!is_check_range(dt_bias.byteLength, 0, value_head_bytes, error, error_len, "gated_delta dt_bias")) {
            return 0;
        }
        if (!is_check_range(output.byteLength, 0, value_bytes, error, error_len, "gated_delta output")) {
            return 0;
        }

        uint32_t seq_len_u32 = (uint32_t)seq_len;
        uint32_t key_heads_u32 = (uint32_t)num_key_heads;
        uint32_t value_heads_u32 = (uint32_t)num_value_heads;
        uint32_t key_head_dim_u32 = (uint32_t)key_head_dim;
        uint32_t value_head_dim_u32 = (uint32_t)value_head_dim;
        [batch.encoder setComputePipelineState:batch.runtime.gatedDeltaF32Pipeline];
        [batch.encoder setBuffer:q.buffer offset:0 atIndex:0];
        [batch.encoder setBuffer:k.buffer offset:0 atIndex:1];
        [batch.encoder setBuffer:v.buffer offset:0 atIndex:2];
        [batch.encoder setBuffer:a.buffer offset:0 atIndex:3];
        [batch.encoder setBuffer:b.buffer offset:0 atIndex:4];
        [batch.encoder setBuffer:a_log.buffer offset:0 atIndex:5];
        [batch.encoder setBuffer:dt_bias.buffer offset:0 atIndex:6];
        [batch.encoder setBuffer:output.buffer offset:0 atIndex:7];
        [batch.encoder setBytes:&seq_len_u32 length:sizeof(seq_len_u32) atIndex:8];
        [batch.encoder setBytes:&key_heads_u32 length:sizeof(key_heads_u32) atIndex:9];
        [batch.encoder setBytes:&value_heads_u32 length:sizeof(value_heads_u32) atIndex:10];
        [batch.encoder setBytes:&key_head_dim_u32 length:sizeof(key_head_dim_u32) atIndex:11];
        [batch.encoder setBytes:&value_head_dim_u32 length:sizeof(value_head_dim_u32) atIndex:12];

        NSUInteger threads = batch.runtime.gatedDeltaF32Pipeline.maxTotalThreadsPerThreadgroup;
        if (threads > work_items) {
            threads = work_items;
        }
        [batch.encoder dispatchThreads:MTLSizeMake((NSUInteger)work_items, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        return 1;
    }
}

int is_metal_command_batch_encode_gated_delta_with_state_f32(IsMetalCommandBatch *batch_handle,
                                                             IsMetalBuffer *q_handle,
                                                             IsMetalBuffer *k_handle,
                                                             IsMetalBuffer *v_handle,
                                                             IsMetalBuffer *a_handle,
                                                             IsMetalBuffer *b_handle,
                                                             IsMetalBuffer *a_log_handle,
                                                             IsMetalBuffer *dt_bias_handle,
                                                             IsMetalBuffer *state_handle,
                                                             IsMetalBuffer *output_handle,
                                                             size_t seq_len,
                                                             size_t num_key_heads,
                                                             size_t num_value_heads,
                                                             size_t key_head_dim,
                                                             size_t value_head_dim,
                                                             char *error,
                                                             size_t error_len) {
    @autoreleasepool {
        if (!batch_handle || !q_handle || !k_handle || !v_handle || !a_handle || !b_handle ||
            !a_log_handle || !dt_bias_handle || !state_handle || !output_handle) {
            is_set_error(error,
                         error_len,
                         "batch, q, k, v, a, b, a_log, dt_bias, state, and output must not be null");
            return 0;
        }
        if (seq_len == 0 || num_key_heads == 0 || num_value_heads == 0 ||
            key_head_dim == 0 || value_head_dim == 0) {
            is_set_error(error, error_len, "gated_delta_with_state dimensions must be > 0");
            return 0;
        }
        if (num_value_heads % num_key_heads != 0) {
            is_set_error(error, error_len, "gated_delta_with_state num_value_heads must be divisible by num_key_heads");
            return 0;
        }
        if (key_head_dim > 256) {
            is_set_error(error, error_len, "gated_delta_with_state key_head_dim exceeds max 256");
            return 0;
        }
        if (seq_len > UINT32_MAX || num_key_heads > UINT32_MAX ||
            num_value_heads > UINT32_MAX || key_head_dim > UINT32_MAX ||
            value_head_dim > UINT32_MAX) {
            is_set_error(error, error_len, "gated_delta_with_state dimensions exceed uint32 range");
            return 0;
        }

        size_t key_features = 0;
        if (!is_checked_mul_size(num_key_heads,
                                 key_head_dim,
                                 &key_features,
                                 error,
                                 error_len,
                                 "gated_delta_with_state key features")) {
            return 0;
        }
        size_t value_features = 0;
        if (!is_checked_mul_size(num_value_heads,
                                 value_head_dim,
                                 &value_features,
                                 error,
                                 error_len,
                                 "gated_delta_with_state value features")) {
            return 0;
        }
        size_t key_elements = 0;
        if (!is_checked_mul_size(seq_len, key_features, &key_elements, error, error_len, "gated_delta_with_state qk")) {
            return 0;
        }
        size_t value_elements = 0;
        if (!is_checked_mul_size(seq_len, value_features, &value_elements, error, error_len, "gated_delta_with_state value")) {
            return 0;
        }
        size_t gate_elements = 0;
        if (!is_checked_mul_size(seq_len, num_value_heads, &gate_elements, error, error_len, "gated_delta_with_state gates")) {
            return 0;
        }
        size_t state_elements = 0;
        if (!is_checked_mul_size(value_features, key_head_dim, &state_elements, error, error_len, "gated_delta_with_state state")) {
            return 0;
        }
        size_t work_items = value_features;
        if (work_items > UINT32_MAX) {
            is_set_error(error, error_len, "gated_delta_with_state work item count exceeds uint32 range");
            return 0;
        }

        size_t key_bytes = 0;
        if (!is_checked_mul_size(key_elements, sizeof(float), &key_bytes, error, error_len, "gated_delta_with_state qk")) {
            return 0;
        }
        size_t value_bytes = 0;
        if (!is_checked_mul_size(value_elements, sizeof(float), &value_bytes, error, error_len, "gated_delta_with_state value")) {
            return 0;
        }
        size_t gate_bytes = 0;
        if (!is_checked_mul_size(gate_elements, sizeof(float), &gate_bytes, error, error_len, "gated_delta_with_state gates")) {
            return 0;
        }
        size_t value_head_bytes = 0;
        if (!is_checked_mul_size(num_value_heads, sizeof(float), &value_head_bytes, error, error_len, "gated_delta_with_state head params")) {
            return 0;
        }
        size_t state_bytes = 0;
        if (!is_checked_mul_size(state_elements, sizeof(float), &state_bytes, error, error_len, "gated_delta_with_state state")) {
            return 0;
        }

        IronsparkMetalCommandBatch *batch = is_batch_from_handle(batch_handle);
        IronsparkMetalBuffer *q = is_buffer_from_handle(q_handle);
        IronsparkMetalBuffer *k = is_buffer_from_handle(k_handle);
        IronsparkMetalBuffer *v = is_buffer_from_handle(v_handle);
        IronsparkMetalBuffer *a = is_buffer_from_handle(a_handle);
        IronsparkMetalBuffer *b = is_buffer_from_handle(b_handle);
        IronsparkMetalBuffer *a_log = is_buffer_from_handle(a_log_handle);
        IronsparkMetalBuffer *dt_bias = is_buffer_from_handle(dt_bias_handle);
        IronsparkMetalBuffer *state = is_buffer_from_handle(state_handle);
        IronsparkMetalBuffer *output = is_buffer_from_handle(output_handle);

        if (batch.committed || !batch.encoder) {
            is_set_error(error, error_len, "cannot encode into a committed command batch");
            return 0;
        }
        if (!is_check_range(q.byteLength, 0, key_bytes, error, error_len, "gated_delta_with_state q")) {
            return 0;
        }
        if (!is_check_range(k.byteLength, 0, key_bytes, error, error_len, "gated_delta_with_state k")) {
            return 0;
        }
        if (!is_check_range(v.byteLength, 0, value_bytes, error, error_len, "gated_delta_with_state v")) {
            return 0;
        }
        if (!is_check_range(a.byteLength, 0, gate_bytes, error, error_len, "gated_delta_with_state a")) {
            return 0;
        }
        if (!is_check_range(b.byteLength, 0, gate_bytes, error, error_len, "gated_delta_with_state b")) {
            return 0;
        }
        if (!is_check_range(a_log.byteLength, 0, value_head_bytes, error, error_len, "gated_delta_with_state a_log")) {
            return 0;
        }
        if (!is_check_range(dt_bias.byteLength, 0, value_head_bytes, error, error_len, "gated_delta_with_state dt_bias")) {
            return 0;
        }
        if (!is_check_range(state.byteLength, 0, state_bytes, error, error_len, "gated_delta_with_state state")) {
            return 0;
        }
        if (!is_check_range(output.byteLength, 0, value_bytes, error, error_len, "gated_delta_with_state output")) {
            return 0;
        }

        uint32_t seq_len_u32 = (uint32_t)seq_len;
        uint32_t key_heads_u32 = (uint32_t)num_key_heads;
        uint32_t value_heads_u32 = (uint32_t)num_value_heads;
        uint32_t key_head_dim_u32 = (uint32_t)key_head_dim;
        uint32_t value_head_dim_u32 = (uint32_t)value_head_dim;
        [batch.encoder setComputePipelineState:batch.runtime.gatedDeltaWithStateF32Pipeline];
        [batch.encoder setBuffer:q.buffer offset:0 atIndex:0];
        [batch.encoder setBuffer:k.buffer offset:0 atIndex:1];
        [batch.encoder setBuffer:v.buffer offset:0 atIndex:2];
        [batch.encoder setBuffer:a.buffer offset:0 atIndex:3];
        [batch.encoder setBuffer:b.buffer offset:0 atIndex:4];
        [batch.encoder setBuffer:a_log.buffer offset:0 atIndex:5];
        [batch.encoder setBuffer:dt_bias.buffer offset:0 atIndex:6];
        [batch.encoder setBuffer:state.buffer offset:0 atIndex:7];
        [batch.encoder setBuffer:output.buffer offset:0 atIndex:8];
        [batch.encoder setBytes:&seq_len_u32 length:sizeof(seq_len_u32) atIndex:9];
        [batch.encoder setBytes:&key_heads_u32 length:sizeof(key_heads_u32) atIndex:10];
        [batch.encoder setBytes:&value_heads_u32 length:sizeof(value_heads_u32) atIndex:11];
        [batch.encoder setBytes:&key_head_dim_u32 length:sizeof(key_head_dim_u32) atIndex:12];
        [batch.encoder setBytes:&value_head_dim_u32 length:sizeof(value_head_dim_u32) atIndex:13];

        NSUInteger threads = batch.runtime.gatedDeltaWithStateF32Pipeline.maxTotalThreadsPerThreadgroup;
        if (threads > work_items) {
            threads = work_items;
        }
        [batch.encoder dispatchThreads:MTLSizeMake((NSUInteger)work_items, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        return 1;
    }
}

int is_metal_command_batch_encode_gated_delta_step_f32(IsMetalCommandBatch *batch_handle,
                                                       IsMetalBuffer *q_handle,
                                                       IsMetalBuffer *k_handle,
                                                       IsMetalBuffer *v_handle,
                                                       IsMetalBuffer *a_handle,
                                                       IsMetalBuffer *b_handle,
                                                       IsMetalBuffer *a_log_handle,
                                                       IsMetalBuffer *dt_bias_handle,
                                                       IsMetalBuffer *state_handle,
                                                       IsMetalBuffer *output_handle,
                                                       size_t num_key_heads,
                                                       size_t num_value_heads,
                                                       size_t key_head_dim,
                                                       size_t value_head_dim,
                                                       char *error,
                                                       size_t error_len) {
    @autoreleasepool {
        if (!batch_handle || !q_handle || !k_handle || !v_handle || !a_handle || !b_handle ||
            !a_log_handle || !dt_bias_handle || !state_handle || !output_handle) {
            is_set_error(error,
                         error_len,
                         "batch, q, k, v, a, b, a_log, dt_bias, state, and output must not be null");
            return 0;
        }
        if (num_key_heads == 0 || num_value_heads == 0 || key_head_dim == 0 || value_head_dim == 0) {
            is_set_error(error, error_len, "gated_delta_step dimensions must be > 0");
            return 0;
        }
        if (num_value_heads % num_key_heads != 0) {
            is_set_error(error, error_len, "gated_delta_step num_value_heads must be divisible by num_key_heads");
            return 0;
        }
        if (key_head_dim > 256) {
            is_set_error(error, error_len, "gated_delta_step key_head_dim exceeds max 256");
            return 0;
        }
        if (num_key_heads > UINT32_MAX || num_value_heads > UINT32_MAX ||
            key_head_dim > UINT32_MAX || value_head_dim > UINT32_MAX) {
            is_set_error(error, error_len, "gated_delta_step dimensions exceed uint32 range");
            return 0;
        }

        size_t key_features = 0;
        if (!is_checked_mul_size(num_key_heads,
                                 key_head_dim,
                                 &key_features,
                                 error,
                                 error_len,
                                 "gated_delta_step key features")) {
            return 0;
        }
        size_t value_features = 0;
        if (!is_checked_mul_size(num_value_heads,
                                 value_head_dim,
                                 &value_features,
                                 error,
                                 error_len,
                                 "gated_delta_step value features")) {
            return 0;
        }
        size_t state_elements = 0;
        if (!is_checked_mul_size(value_features, key_head_dim, &state_elements, error, error_len, "gated_delta_step state")) {
            return 0;
        }
        size_t key_bytes = 0;
        if (!is_checked_mul_size(key_features, sizeof(float), &key_bytes, error, error_len, "gated_delta_step qk")) {
            return 0;
        }
        size_t value_bytes = 0;
        if (!is_checked_mul_size(value_features, sizeof(float), &value_bytes, error, error_len, "gated_delta_step value")) {
            return 0;
        }
        size_t gate_bytes = 0;
        if (!is_checked_mul_size(num_value_heads, sizeof(float), &gate_bytes, error, error_len, "gated_delta_step gates")) {
            return 0;
        }
        size_t state_bytes = 0;
        if (!is_checked_mul_size(state_elements, sizeof(float), &state_bytes, error, error_len, "gated_delta_step state")) {
            return 0;
        }

        IronsparkMetalCommandBatch *batch = is_batch_from_handle(batch_handle);
        IronsparkMetalBuffer *q = is_buffer_from_handle(q_handle);
        IronsparkMetalBuffer *k = is_buffer_from_handle(k_handle);
        IronsparkMetalBuffer *v = is_buffer_from_handle(v_handle);
        IronsparkMetalBuffer *a = is_buffer_from_handle(a_handle);
        IronsparkMetalBuffer *b = is_buffer_from_handle(b_handle);
        IronsparkMetalBuffer *a_log = is_buffer_from_handle(a_log_handle);
        IronsparkMetalBuffer *dt_bias = is_buffer_from_handle(dt_bias_handle);
        IronsparkMetalBuffer *state = is_buffer_from_handle(state_handle);
        IronsparkMetalBuffer *output = is_buffer_from_handle(output_handle);

        if (batch.committed || !batch.encoder) {
            is_set_error(error, error_len, "cannot encode into a committed command batch");
            return 0;
        }
        if (!is_check_range(q.byteLength, 0, key_bytes, error, error_len, "gated_delta_step q")) {
            return 0;
        }
        if (!is_check_range(k.byteLength, 0, key_bytes, error, error_len, "gated_delta_step k")) {
            return 0;
        }
        if (!is_check_range(v.byteLength, 0, value_bytes, error, error_len, "gated_delta_step v")) {
            return 0;
        }
        if (!is_check_range(a.byteLength, 0, gate_bytes, error, error_len, "gated_delta_step a")) {
            return 0;
        }
        if (!is_check_range(b.byteLength, 0, gate_bytes, error, error_len, "gated_delta_step b")) {
            return 0;
        }
        if (!is_check_range(a_log.byteLength, 0, gate_bytes, error, error_len, "gated_delta_step a_log")) {
            return 0;
        }
        if (!is_check_range(dt_bias.byteLength, 0, gate_bytes, error, error_len, "gated_delta_step dt_bias")) {
            return 0;
        }
        if (!is_check_range(state.byteLength, 0, state_bytes, error, error_len, "gated_delta_step state")) {
            return 0;
        }
        if (!is_check_range(output.byteLength, 0, value_bytes, error, error_len, "gated_delta_step output")) {
            return 0;
        }

        uint32_t key_heads_u32 = (uint32_t)num_key_heads;
        uint32_t value_heads_u32 = (uint32_t)num_value_heads;
        uint32_t key_head_dim_u32 = (uint32_t)key_head_dim;
        uint32_t value_head_dim_u32 = (uint32_t)value_head_dim;
        [batch.encoder setComputePipelineState:batch.runtime.gatedDeltaStepF32Pipeline];
        [batch.encoder setBuffer:q.buffer offset:0 atIndex:0];
        [batch.encoder setBuffer:k.buffer offset:0 atIndex:1];
        [batch.encoder setBuffer:v.buffer offset:0 atIndex:2];
        [batch.encoder setBuffer:a.buffer offset:0 atIndex:3];
        [batch.encoder setBuffer:b.buffer offset:0 atIndex:4];
        [batch.encoder setBuffer:a_log.buffer offset:0 atIndex:5];
        [batch.encoder setBuffer:dt_bias.buffer offset:0 atIndex:6];
        [batch.encoder setBuffer:state.buffer offset:0 atIndex:7];
        [batch.encoder setBuffer:output.buffer offset:0 atIndex:8];
        [batch.encoder setBytes:&key_heads_u32 length:sizeof(key_heads_u32) atIndex:9];
        [batch.encoder setBytes:&value_heads_u32 length:sizeof(value_heads_u32) atIndex:10];
        [batch.encoder setBytes:&key_head_dim_u32 length:sizeof(key_head_dim_u32) atIndex:11];
        [batch.encoder setBytes:&value_head_dim_u32 length:sizeof(value_head_dim_u32) atIndex:12];

        NSUInteger threads = batch.runtime.gatedDeltaStepF32Pipeline.maxTotalThreadsPerThreadgroup;
        if (threads > value_features) {
            threads = value_features;
        }
        [batch.encoder dispatchThreads:MTLSizeMake((NSUInteger)value_features, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        return 1;
    }
}

int is_metal_command_batch_encode_rope_f32(IsMetalCommandBatch *batch_handle,
                                           IsMetalBuffer *input_handle,
                                           IsMetalBuffer *output_handle,
                                           size_t seq_len,
                                           size_t num_heads,
                                           size_t head_dim,
                                           size_t rotary_dim,
                                           float theta,
                                           size_t position_offset,
                                           char *error,
                                           size_t error_len) {
    @autoreleasepool {
        if (!batch_handle || !input_handle || !output_handle) {
            is_set_error(error, error_len, "batch, input, and output must not be null");
            return 0;
        }
        if (seq_len == 0 || num_heads == 0 || head_dim == 0) {
            is_set_error(error, error_len, "rope seq_len, num_heads, and head_dim must be > 0");
            return 0;
        }
        if (rotary_dim == 0 || rotary_dim > head_dim || rotary_dim % 2 != 0) {
            is_set_error(error, error_len, "rope rotary_dim must be even and within head_dim");
            return 0;
        }
        if (!isfinite(theta) || theta <= 0.0f) {
            is_set_error(error, error_len, "rope theta must be finite and > 0");
            return 0;
        }
        if (seq_len > UINT32_MAX || num_heads > UINT32_MAX || head_dim > UINT32_MAX ||
            rotary_dim > UINT32_MAX || position_offset > UINT32_MAX) {
            is_set_error(error, error_len, "rope dimensions exceed uint32 range");
            return 0;
        }

        size_t elements = 0;
        if (!is_checked_mul_size(seq_len, num_heads, &elements, error, error_len, "rope tensor")) {
            return 0;
        }
        if (!is_checked_mul_size(elements, head_dim, &elements, error, error_len, "rope tensor")) {
            return 0;
        }
        size_t byte_len = 0;
        if (!is_checked_mul_size(elements, sizeof(float), &byte_len, error, error_len, "rope tensor")) {
            return 0;
        }

        IronsparkMetalCommandBatch *batch = is_batch_from_handle(batch_handle);
        IronsparkMetalBuffer *input = is_buffer_from_handle(input_handle);
        IronsparkMetalBuffer *output = is_buffer_from_handle(output_handle);

        if (batch.committed || !batch.encoder) {
            is_set_error(error, error_len, "cannot encode into a committed command batch");
            return 0;
        }
        if (!is_check_range(input.byteLength, 0, byte_len, error, error_len, "rope input")) {
            return 0;
        }
        if (!is_check_range(output.byteLength, 0, byte_len, error, error_len, "rope output")) {
            return 0;
        }

        uint32_t seq_len_u32 = (uint32_t)seq_len;
        uint32_t heads_u32 = (uint32_t)num_heads;
        uint32_t head_dim_u32 = (uint32_t)head_dim;
        uint32_t rotary_dim_u32 = (uint32_t)rotary_dim;
        uint32_t position_offset_u32 = (uint32_t)position_offset;
        [batch.encoder setComputePipelineState:batch.runtime.ropeF32Pipeline];
        [batch.encoder setBuffer:input.buffer offset:0 atIndex:0];
        [batch.encoder setBuffer:output.buffer offset:0 atIndex:1];
        [batch.encoder setBytes:&seq_len_u32 length:sizeof(seq_len_u32) atIndex:2];
        [batch.encoder setBytes:&heads_u32 length:sizeof(heads_u32) atIndex:3];
        [batch.encoder setBytes:&head_dim_u32 length:sizeof(head_dim_u32) atIndex:4];
        [batch.encoder setBytes:&rotary_dim_u32 length:sizeof(rotary_dim_u32) atIndex:5];
        [batch.encoder setBytes:&theta length:sizeof(theta) atIndex:6];
        [batch.encoder setBytes:&position_offset_u32 length:sizeof(position_offset_u32) atIndex:7];

        NSUInteger threads = batch.runtime.ropeF32Pipeline.maxTotalThreadsPerThreadgroup;
        if (threads > elements) {
            threads = elements;
        }
        [batch.encoder dispatchThreads:MTLSizeMake((NSUInteger)elements, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        return 1;
    }
}

int is_metal_command_batch_encode_qk_rms_norm_rope_f32(IsMetalCommandBatch *batch_handle,
                                                       IsMetalBuffer *q_input_handle,
                                                       IsMetalBuffer *k_input_handle,
                                                       IsMetalBuffer *q_weight_handle,
                                                       IsMetalBuffer *k_weight_handle,
                                                       IsMetalBuffer *q_output_handle,
                                                       IsMetalBuffer *k_output_handle,
                                                       size_t seq_len,
                                                       size_t num_attention_heads,
                                                       size_t num_key_value_heads,
                                                       size_t head_dim,
                                                       size_t rotary_dim,
                                                       float theta,
                                                       float epsilon,
                                                       size_t position_offset,
                                                       char *error,
                                                       size_t error_len) {
    @autoreleasepool {
        if (!batch_handle || !q_input_handle || !k_input_handle || !q_weight_handle || !k_weight_handle ||
            !q_output_handle || !k_output_handle) {
            is_set_error(error, error_len, "qk_rms_norm_rope batch, inputs, weights, and outputs must not be null");
            return 0;
        }
        if (seq_len == 0 || num_attention_heads == 0 || num_key_value_heads == 0 || head_dim == 0) {
            is_set_error(error, error_len, "qk_rms_norm_rope seq_len, heads, and head_dim must be > 0");
            return 0;
        }
        if (rotary_dim == 0 || rotary_dim > head_dim || rotary_dim % 2 != 0) {
            is_set_error(error, error_len, "qk_rms_norm_rope rotary_dim must be even and within head_dim");
            return 0;
        }
        if (!isfinite(theta) || theta <= 0.0f) {
            is_set_error(error, error_len, "qk_rms_norm_rope theta must be finite and > 0");
            return 0;
        }
        if (!isfinite(epsilon) || epsilon < 0.0f) {
            is_set_error(error, error_len, "qk_rms_norm_rope epsilon must be finite and >= 0");
            return 0;
        }
        if (seq_len > UINT32_MAX || num_attention_heads > UINT32_MAX ||
            num_key_value_heads > UINT32_MAX || head_dim > UINT32_MAX ||
            rotary_dim > UINT32_MAX || position_offset > UINT32_MAX) {
            is_set_error(error, error_len, "qk_rms_norm_rope dimensions exceed uint32 range");
            return 0;
        }

        size_t q_elements = 0;
        if (!is_checked_mul_size(seq_len, num_attention_heads, &q_elements, error, error_len, "qk_rms_norm_rope q rows")) {
            return 0;
        }
        if (!is_checked_mul_size(q_elements, head_dim, &q_elements, error, error_len, "qk_rms_norm_rope q tensor")) {
            return 0;
        }
        size_t k_elements = 0;
        if (!is_checked_mul_size(seq_len, num_key_value_heads, &k_elements, error, error_len, "qk_rms_norm_rope k rows")) {
            return 0;
        }
        if (!is_checked_mul_size(k_elements, head_dim, &k_elements, error, error_len, "qk_rms_norm_rope k tensor")) {
            return 0;
        }
        size_t q_bytes = 0;
        if (!is_checked_mul_size(q_elements, sizeof(float), &q_bytes, error, error_len, "qk_rms_norm_rope q tensor")) {
            return 0;
        }
        size_t k_bytes = 0;
        if (!is_checked_mul_size(k_elements, sizeof(float), &k_bytes, error, error_len, "qk_rms_norm_rope k tensor")) {
            return 0;
        }
        size_t weight_bytes = 0;
        if (!is_checked_mul_size(head_dim, sizeof(float), &weight_bytes, error, error_len, "qk_rms_norm_rope weight")) {
            return 0;
        }

        IronsparkMetalCommandBatch *batch = is_batch_from_handle(batch_handle);
        IronsparkMetalBuffer *q_input = is_buffer_from_handle(q_input_handle);
        IronsparkMetalBuffer *k_input = is_buffer_from_handle(k_input_handle);
        IronsparkMetalBuffer *q_weight = is_buffer_from_handle(q_weight_handle);
        IronsparkMetalBuffer *k_weight = is_buffer_from_handle(k_weight_handle);
        IronsparkMetalBuffer *q_output = is_buffer_from_handle(q_output_handle);
        IronsparkMetalBuffer *k_output = is_buffer_from_handle(k_output_handle);

        if (batch.committed || !batch.encoder) {
            is_set_error(error, error_len, "cannot encode into a committed command batch");
            return 0;
        }
        if (!is_check_range(q_input.byteLength, 0, q_bytes, error, error_len, "qk_rms_norm_rope q input") ||
            !is_check_range(k_input.byteLength, 0, k_bytes, error, error_len, "qk_rms_norm_rope k input") ||
            !is_check_range(q_weight.byteLength, 0, weight_bytes, error, error_len, "qk_rms_norm_rope q weight") ||
            !is_check_range(k_weight.byteLength, 0, weight_bytes, error, error_len, "qk_rms_norm_rope k weight") ||
            !is_check_range(q_output.byteLength, 0, q_bytes, error, error_len, "qk_rms_norm_rope q output") ||
            !is_check_range(k_output.byteLength, 0, k_bytes, error, error_len, "qk_rms_norm_rope k output")) {
            return 0;
        }

        uint32_t seq_len_u32 = (uint32_t)seq_len;
        uint32_t attention_heads_u32 = (uint32_t)num_attention_heads;
        uint32_t kv_heads_u32 = (uint32_t)num_key_value_heads;
        uint32_t head_dim_u32 = (uint32_t)head_dim;
        uint32_t rotary_dim_u32 = (uint32_t)rotary_dim;
        uint32_t position_offset_u32 = (uint32_t)position_offset;
        [batch.encoder setComputePipelineState:batch.runtime.qkRmsNormRopeF32Pipeline];
        [batch.encoder setBuffer:q_input.buffer offset:0 atIndex:0];
        [batch.encoder setBuffer:k_input.buffer offset:0 atIndex:1];
        [batch.encoder setBuffer:q_weight.buffer offset:0 atIndex:2];
        [batch.encoder setBuffer:k_weight.buffer offset:0 atIndex:3];
        [batch.encoder setBuffer:q_output.buffer offset:0 atIndex:4];
        [batch.encoder setBuffer:k_output.buffer offset:0 atIndex:5];
        [batch.encoder setBytes:&seq_len_u32 length:sizeof(seq_len_u32) atIndex:6];
        [batch.encoder setBytes:&attention_heads_u32 length:sizeof(attention_heads_u32) atIndex:7];
        [batch.encoder setBytes:&kv_heads_u32 length:sizeof(kv_heads_u32) atIndex:8];
        [batch.encoder setBytes:&head_dim_u32 length:sizeof(head_dim_u32) atIndex:9];
        [batch.encoder setBytes:&rotary_dim_u32 length:sizeof(rotary_dim_u32) atIndex:10];
        [batch.encoder setBytes:&theta length:sizeof(theta) atIndex:11];
        [batch.encoder setBytes:&epsilon length:sizeof(epsilon) atIndex:12];
        [batch.encoder setBytes:&position_offset_u32 length:sizeof(position_offset_u32) atIndex:13];

        size_t rows = 0;
        if (!is_checked_mul_size(seq_len, num_attention_heads + num_key_value_heads, &rows, error, error_len, "qk_rms_norm_rope rows")) {
            return 0;
        }
        NSUInteger threads = is_power_of_two_threadgroup_width(head_dim,
                                                               batch.runtime.qkRmsNormRopeF32Pipeline.maxTotalThreadsPerThreadgroup);
        [batch.encoder dispatchThreadgroups:MTLSizeMake((NSUInteger)rows, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        return 1;
    }
}

int is_metal_command_batch_encode_copy_f32(IsMetalCommandBatch *batch_handle,
                                           IsMetalBuffer *source_handle,
                                           IsMetalBuffer *destination_handle,
                                           size_t source_element_offset,
                                           size_t destination_element_offset,
                                           size_t count,
                                           char *error,
                                           size_t error_len) {
    @autoreleasepool {
        if (!batch_handle || !source_handle || !destination_handle) {
            is_set_error(error, error_len, "batch, source, and destination must not be null");
            return 0;
        }
        if (source_element_offset > UINT32_MAX || destination_element_offset > UINT32_MAX ||
            count > UINT32_MAX) {
            is_set_error(error, error_len, "copy_f32 offsets and count exceed uint32 range");
            return 0;
        }

        size_t source_offset_bytes = 0;
        if (!is_checked_mul_size(source_element_offset, sizeof(float), &source_offset_bytes, error, error_len, "copy_f32 source offset")) {
            return 0;
        }
        size_t destination_offset_bytes = 0;
        if (!is_checked_mul_size(destination_element_offset, sizeof(float), &destination_offset_bytes, error, error_len, "copy_f32 destination offset")) {
            return 0;
        }
        size_t byte_len = 0;
        if (!is_checked_mul_size(count, sizeof(float), &byte_len, error, error_len, "copy_f32 tensor")) {
            return 0;
        }

        IronsparkMetalCommandBatch *batch = is_batch_from_handle(batch_handle);
        IronsparkMetalBuffer *source = is_buffer_from_handle(source_handle);
        IronsparkMetalBuffer *destination = is_buffer_from_handle(destination_handle);

        if (batch.committed || !batch.encoder) {
            is_set_error(error, error_len, "cannot encode into a committed command batch");
            return 0;
        }
        if (!is_check_range(source.byteLength, source_offset_bytes, byte_len, error, error_len, "copy_f32 source")) {
            return 0;
        }
        if (!is_check_range(destination.byteLength, destination_offset_bytes, byte_len, error, error_len, "copy_f32 destination")) {
            return 0;
        }
        if (count == 0) {
            return 1;
        }

        uint32_t source_offset_u32 = (uint32_t)source_element_offset;
        uint32_t destination_offset_u32 = (uint32_t)destination_element_offset;
        uint32_t count_u32 = (uint32_t)count;
        [batch.encoder setComputePipelineState:batch.runtime.bufferCopyF32Pipeline];
        [batch.encoder setBuffer:source.buffer offset:0 atIndex:0];
        [batch.encoder setBuffer:destination.buffer offset:0 atIndex:1];
        [batch.encoder setBytes:&source_offset_u32 length:sizeof(source_offset_u32) atIndex:2];
        [batch.encoder setBytes:&destination_offset_u32 length:sizeof(destination_offset_u32) atIndex:3];
        [batch.encoder setBytes:&count_u32 length:sizeof(count_u32) atIndex:4];

        NSUInteger threads = batch.runtime.bufferCopyF32Pipeline.maxTotalThreadsPerThreadgroup;
        if (threads > count) {
            threads = count;
        }
        [batch.encoder dispatchThreads:MTLSizeMake((NSUInteger)count, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        return 1;
    }
}

int is_metal_command_batch_encode_causal_attention_f32(IsMetalCommandBatch *batch_handle,
                                                       IsMetalBuffer *q_handle,
                                                       IsMetalBuffer *k_handle,
                                                       IsMetalBuffer *v_handle,
                                                       IsMetalBuffer *output_handle,
                                                       size_t seq_len,
                                                       size_t num_heads,
                                                       size_t num_kv_heads,
                                                       size_t head_dim,
                                                       char *error,
                                                       size_t error_len) {
    @autoreleasepool {
        if (!batch_handle || !q_handle || !k_handle || !v_handle || !output_handle) {
            is_set_error(error, error_len, "batch, q, k, v, and output must not be null");
            return 0;
        }
        if (seq_len == 0 || num_heads == 0 || num_kv_heads == 0 || head_dim == 0) {
            is_set_error(error, error_len, "causal_attention dimensions must be > 0");
            return 0;
        }
        if (num_heads % num_kv_heads != 0) {
            is_set_error(error, error_len, "causal_attention num_heads must be divisible by num_kv_heads");
            return 0;
        }
        if (seq_len > UINT32_MAX || num_heads > UINT32_MAX || num_kv_heads > UINT32_MAX ||
            head_dim > UINT32_MAX) {
            is_set_error(error, error_len, "causal_attention dimensions exceed uint32 range");
            return 0;
        }

        size_t q_elements = 0;
        if (!is_checked_mul_size(seq_len, num_heads, &q_elements, error, error_len, "causal_attention q")) {
            return 0;
        }
        if (!is_checked_mul_size(q_elements, head_dim, &q_elements, error, error_len, "causal_attention q")) {
            return 0;
        }
        size_t kv_elements = 0;
        if (!is_checked_mul_size(seq_len, num_kv_heads, &kv_elements, error, error_len, "causal_attention kv")) {
            return 0;
        }
        if (!is_checked_mul_size(kv_elements, head_dim, &kv_elements, error, error_len, "causal_attention kv")) {
            return 0;
        }
        size_t q_bytes = 0;
        if (!is_checked_mul_size(q_elements, sizeof(float), &q_bytes, error, error_len, "causal_attention q")) {
            return 0;
        }
        size_t kv_bytes = 0;
        if (!is_checked_mul_size(kv_elements, sizeof(float), &kv_bytes, error, error_len, "causal_attention kv")) {
            return 0;
        }

        IronsparkMetalCommandBatch *batch = is_batch_from_handle(batch_handle);
        IronsparkMetalBuffer *q = is_buffer_from_handle(q_handle);
        IronsparkMetalBuffer *k = is_buffer_from_handle(k_handle);
        IronsparkMetalBuffer *v = is_buffer_from_handle(v_handle);
        IronsparkMetalBuffer *output = is_buffer_from_handle(output_handle);

        if (batch.committed || !batch.encoder) {
            is_set_error(error, error_len, "cannot encode into a committed command batch");
            return 0;
        }
        if (!is_check_range(q.byteLength, 0, q_bytes, error, error_len, "causal_attention q")) {
            return 0;
        }
        if (!is_check_range(k.byteLength, 0, kv_bytes, error, error_len, "causal_attention k")) {
            return 0;
        }
        if (!is_check_range(v.byteLength, 0, kv_bytes, error, error_len, "causal_attention v")) {
            return 0;
        }
        if (!is_check_range(output.byteLength, 0, q_bytes, error, error_len, "causal_attention output")) {
            return 0;
        }

        uint32_t seq_len_u32 = (uint32_t)seq_len;
        uint32_t heads_u32 = (uint32_t)num_heads;
        uint32_t kv_heads_u32 = (uint32_t)num_kv_heads;
        uint32_t head_dim_u32 = (uint32_t)head_dim;
        [batch.encoder setBuffer:q.buffer offset:0 atIndex:0];
        [batch.encoder setBuffer:k.buffer offset:0 atIndex:1];
        [batch.encoder setBuffer:v.buffer offset:0 atIndex:2];
        [batch.encoder setBuffer:output.buffer offset:0 atIndex:3];
        [batch.encoder setBytes:&seq_len_u32 length:sizeof(seq_len_u32) atIndex:4];
        [batch.encoder setBytes:&heads_u32 length:sizeof(heads_u32) atIndex:5];
        [batch.encoder setBytes:&kv_heads_u32 length:sizeof(kv_heads_u32) atIndex:6];
        [batch.encoder setBytes:&head_dim_u32 length:sizeof(head_dim_u32) atIndex:7];

        if (seq_len <= IS_ATTENTION_MAX_CACHED_SCORES) {
            [batch.encoder setComputePipelineState:batch.runtime.causalAttentionF32Pipeline];
            size_t work_items = seq_len > head_dim ? seq_len : head_dim;
            NSUInteger threads = is_power_of_two_threadgroup_width(work_items,
                                                                   batch.runtime.causalAttentionF32Pipeline.maxTotalThreadsPerThreadgroup);
            size_t group_count = 0;
            if (!is_checked_mul_size(seq_len, num_heads, &group_count, error, error_len, "causal_attention group count")) {
                return 0;
            }
            [batch.encoder dispatchThreadgroups:MTLSizeMake((NSUInteger)group_count, 1, 1)
                         threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        } else {
            [batch.encoder setComputePipelineState:batch.runtime.causalAttentionF32ScalarPipeline];
            NSUInteger threads = batch.runtime.causalAttentionF32ScalarPipeline.maxTotalThreadsPerThreadgroup;
            if (threads > q_elements) {
                threads = q_elements;
            }
            [batch.encoder dispatchThreads:MTLSizeMake((NSUInteger)q_elements, 1, 1)
                     threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        }
        return 1;
    }
}

int is_metal_command_batch_encode_decode_attention_f32(IsMetalCommandBatch *batch_handle,
                                                       IsMetalBuffer *q_handle,
                                                       IsMetalBuffer *k_handle,
                                                       IsMetalBuffer *v_handle,
                                                       IsMetalBuffer *output_handle,
                                                       size_t kv_len,
                                                       size_t num_heads,
                                                       size_t num_kv_heads,
                                                       size_t head_dim,
                                                       char *error,
                                                       size_t error_len) {
    @autoreleasepool {
        if (!batch_handle || !q_handle || !k_handle || !v_handle || !output_handle) {
            is_set_error(error, error_len, "batch, q, k, v, and output must not be null");
            return 0;
        }
        if (kv_len == 0 || num_heads == 0 || num_kv_heads == 0 || head_dim == 0) {
            is_set_error(error, error_len, "decode_attention dimensions must be > 0");
            return 0;
        }
        if (num_heads % num_kv_heads != 0) {
            is_set_error(error, error_len, "decode_attention num_heads must be divisible by num_kv_heads");
            return 0;
        }
        if (kv_len > UINT32_MAX || num_heads > UINT32_MAX || num_kv_heads > UINT32_MAX ||
            head_dim > UINT32_MAX) {
            is_set_error(error, error_len, "decode_attention dimensions exceed uint32 range");
            return 0;
        }

        size_t q_elements = 0;
        if (!is_checked_mul_size(num_heads, head_dim, &q_elements, error, error_len, "decode_attention q")) {
            return 0;
        }
        size_t kv_elements = 0;
        if (!is_checked_mul_size(kv_len, num_kv_heads, &kv_elements, error, error_len, "decode_attention kv")) {
            return 0;
        }
        if (!is_checked_mul_size(kv_elements, head_dim, &kv_elements, error, error_len, "decode_attention kv")) {
            return 0;
        }
        size_t q_bytes = 0;
        if (!is_checked_mul_size(q_elements, sizeof(float), &q_bytes, error, error_len, "decode_attention q")) {
            return 0;
        }
        size_t kv_bytes = 0;
        if (!is_checked_mul_size(kv_elements, sizeof(float), &kv_bytes, error, error_len, "decode_attention kv")) {
            return 0;
        }

        IronsparkMetalCommandBatch *batch = is_batch_from_handle(batch_handle);
        IronsparkMetalBuffer *q = is_buffer_from_handle(q_handle);
        IronsparkMetalBuffer *k = is_buffer_from_handle(k_handle);
        IronsparkMetalBuffer *v = is_buffer_from_handle(v_handle);
        IronsparkMetalBuffer *output = is_buffer_from_handle(output_handle);

        if (batch.committed || !batch.encoder) {
            is_set_error(error, error_len, "cannot encode into a committed command batch");
            return 0;
        }
        if (!is_check_range(q.byteLength, 0, q_bytes, error, error_len, "decode_attention q")) {
            return 0;
        }
        if (!is_check_range(k.byteLength, 0, kv_bytes, error, error_len, "decode_attention k")) {
            return 0;
        }
        if (!is_check_range(v.byteLength, 0, kv_bytes, error, error_len, "decode_attention v")) {
            return 0;
        }
        if (!is_check_range(output.byteLength, 0, q_bytes, error, error_len, "decode_attention output")) {
            return 0;
        }

        uint32_t kv_len_u32 = (uint32_t)kv_len;
        uint32_t heads_u32 = (uint32_t)num_heads;
        uint32_t kv_heads_u32 = (uint32_t)num_kv_heads;
        uint32_t head_dim_u32 = (uint32_t)head_dim;
        [batch.encoder setBuffer:q.buffer offset:0 atIndex:0];
        [batch.encoder setBuffer:k.buffer offset:0 atIndex:1];
        [batch.encoder setBuffer:v.buffer offset:0 atIndex:2];
        [batch.encoder setBuffer:output.buffer offset:0 atIndex:3];
        [batch.encoder setBytes:&kv_len_u32 length:sizeof(kv_len_u32) atIndex:4];
        [batch.encoder setBytes:&heads_u32 length:sizeof(heads_u32) atIndex:5];
        [batch.encoder setBytes:&kv_heads_u32 length:sizeof(kv_heads_u32) atIndex:6];
        [batch.encoder setBytes:&head_dim_u32 length:sizeof(head_dim_u32) atIndex:7];

        if (kv_len <= IS_ATTENTION_MAX_CACHED_SCORES) {
            [batch.encoder setComputePipelineState:batch.runtime.decodeAttentionF32Pipeline];
            size_t work_items = kv_len > head_dim ? kv_len : head_dim;
            NSUInteger threads = is_power_of_two_threadgroup_width(work_items,
                                                                   batch.runtime.decodeAttentionF32Pipeline.maxTotalThreadsPerThreadgroup);
            [batch.encoder dispatchThreadgroups:MTLSizeMake((NSUInteger)num_heads, 1, 1)
                         threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        } else if (head_dim <= IS_DECODE_ATTENTION_MAX_HEAD_DIM) {
            [batch.encoder setComputePipelineState:batch.runtime.decodeAttentionF32TiledPipeline];
            size_t work_items = IS_DECODE_ATTENTION_TILE_SIZE > head_dim ? IS_DECODE_ATTENTION_TILE_SIZE : head_dim;
            NSUInteger threads = is_power_of_two_threadgroup_width(work_items,
                                                                   batch.runtime.decodeAttentionF32TiledPipeline.maxTotalThreadsPerThreadgroup);
            [batch.encoder dispatchThreadgroups:MTLSizeMake((NSUInteger)num_heads, 1, 1)
                         threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        } else {
            [batch.encoder setComputePipelineState:batch.runtime.decodeAttentionF32ScalarPipeline];
            NSUInteger threads = batch.runtime.decodeAttentionF32ScalarPipeline.maxTotalThreadsPerThreadgroup;
            if (threads > q_elements) {
                threads = q_elements;
            }
            [batch.encoder dispatchThreads:MTLSizeMake((NSUInteger)q_elements, 1, 1)
                     threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        }
        return 1;
    }
}

int is_metal_command_batch_encode_linear_f32(IsMetalCommandBatch *batch_handle,
                                             IsMetalBuffer *input_handle,
                                             IsMetalBuffer *weight_handle,
                                             IsMetalBuffer *bias_handle,
                                             IsMetalBuffer *output_handle,
                                             size_t batch_size,
                                             size_t in_features,
                                             size_t out_features,
                                             int has_bias,
                                             char *error,
                                             size_t error_len) {
    @autoreleasepool {
        if (!batch_handle || !input_handle || !weight_handle || !output_handle) {
            is_set_error(error, error_len, "batch, input, weight, and output must not be null");
            return 0;
        }
        if (has_bias && !bias_handle) {
            is_set_error(error, error_len, "linear bias handle must not be null when has_bias is set");
            return 0;
        }
        if (batch_size > UINT32_MAX || in_features > UINT32_MAX || out_features > UINT32_MAX) {
            is_set_error(error, error_len, "linear dimensions exceed uint32 range");
            return 0;
        }

        size_t input_elements = 0;
        if (!is_checked_mul_size(batch_size, in_features, &input_elements, error, error_len, "linear input")) {
            return 0;
        }
        size_t weight_elements = 0;
        if (!is_checked_mul_size(out_features, in_features, &weight_elements, error, error_len, "linear weight")) {
            return 0;
        }
        size_t output_elements = 0;
        if (!is_checked_mul_size(batch_size, out_features, &output_elements, error, error_len, "linear output")) {
            return 0;
        }
        size_t input_bytes = 0;
        if (!is_checked_mul_size(input_elements, sizeof(float), &input_bytes, error, error_len, "linear input")) {
            return 0;
        }
        size_t weight_bytes = 0;
        if (!is_checked_mul_size(weight_elements, sizeof(float), &weight_bytes, error, error_len, "linear weight")) {
            return 0;
        }
        size_t output_bytes = 0;
        if (!is_checked_mul_size(output_elements, sizeof(float), &output_bytes, error, error_len, "linear output")) {
            return 0;
        }
        size_t bias_bytes = 0;
        if (!is_checked_mul_size(out_features, sizeof(float), &bias_bytes, error, error_len, "linear bias")) {
            return 0;
        }

        IronsparkMetalCommandBatch *batch = is_batch_from_handle(batch_handle);
        IronsparkMetalBuffer *input = is_buffer_from_handle(input_handle);
        IronsparkMetalBuffer *weight = is_buffer_from_handle(weight_handle);
        IronsparkMetalBuffer *output = is_buffer_from_handle(output_handle);
        IronsparkMetalBuffer *bias = has_bias ? is_buffer_from_handle(bias_handle) : output;

        if (batch.committed || !batch.encoder) {
            is_set_error(error, error_len, "cannot encode into a committed command batch");
            return 0;
        }
        if (!is_check_range(input.byteLength, 0, input_bytes, error, error_len, "linear input")) {
            return 0;
        }
        if (!is_check_range(weight.byteLength, 0, weight_bytes, error, error_len, "linear weight")) {
            return 0;
        }
        if (!is_check_range(output.byteLength, 0, output_bytes, error, error_len, "linear output")) {
            return 0;
        }
        if (has_bias && !is_check_range(bias.byteLength, 0, bias_bytes, error, error_len, "linear bias")) {
            return 0;
        }
        if (output_elements == 0) {
            return 1;
        }

        uint32_t batch_u32 = (uint32_t)batch_size;
        uint32_t in_features_u32 = (uint32_t)in_features;
        uint32_t out_features_u32 = (uint32_t)out_features;
        uint32_t has_bias_u32 = has_bias ? 1u : 0u;
        [batch.encoder setComputePipelineState:batch.runtime.linearF32Pipeline];
        [batch.encoder setBuffer:input.buffer offset:0 atIndex:0];
        [batch.encoder setBuffer:weight.buffer offset:0 atIndex:1];
        [batch.encoder setBuffer:bias.buffer offset:0 atIndex:2];
        [batch.encoder setBuffer:output.buffer offset:0 atIndex:3];
        [batch.encoder setBytes:&batch_u32 length:sizeof(batch_u32) atIndex:4];
        [batch.encoder setBytes:&in_features_u32 length:sizeof(in_features_u32) atIndex:5];
        [batch.encoder setBytes:&out_features_u32 length:sizeof(out_features_u32) atIndex:6];
        [batch.encoder setBytes:&has_bias_u32 length:sizeof(has_bias_u32) atIndex:7];

        NSUInteger threads = batch.runtime.linearF32Pipeline.maxTotalThreadsPerThreadgroup;
        if (threads > output_elements) {
            threads = output_elements;
        }
        [batch.encoder dispatchThreads:MTLSizeMake((NSUInteger)output_elements, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        return 1;
    }
}

int is_metal_command_batch_encode_linear_q4_f32(IsMetalCommandBatch *batch_handle,
                                                IsMetalBuffer *input_handle,
                                                IsMetalBuffer *qweight_handle,
                                                IsMetalBuffer *qscales_handle,
                                                IsMetalBuffer *qbiases_handle,
                                                IsMetalBuffer *bias_handle,
                                                IsMetalBuffer *output_handle,
                                                size_t batch_size,
                                                size_t in_features,
                                                size_t out_features,
                                                size_t group_size,
                                                size_t groups_per_row,
                                                int has_bias,
                                                char *error,
                                                size_t error_len) {
    @autoreleasepool {
        if (!batch_handle || !input_handle || !qweight_handle || !qscales_handle || !qbiases_handle ||
            !output_handle) {
            is_set_error(error, error_len, "batch, input, qweight, qscales, qbiases, and output must not be null");
            return 0;
        }
        if (has_bias && !bias_handle) {
            is_set_error(error, error_len, "linear_q4 bias handle must not be null when has_bias is set");
            return 0;
        }
        if (group_size == 0 || groups_per_row == 0) {
            is_set_error(error, error_len, "linear_q4 group_size and groups_per_row must be > 0");
            return 0;
        }
        if (in_features % group_size != 0 || groups_per_row != in_features / group_size) {
            is_set_error(error, error_len, "linear_q4 group metadata does not match in_features");
            return 0;
        }
        if (batch_size > UINT32_MAX || in_features > UINT32_MAX || out_features > UINT32_MAX ||
            group_size > UINT32_MAX || groups_per_row > UINT32_MAX) {
            is_set_error(error, error_len, "linear_q4 dimensions exceed uint32 range");
            return 0;
        }

        size_t input_elements = 0;
        if (!is_checked_mul_size(batch_size, in_features, &input_elements, error, error_len, "linear_q4 input")) {
            return 0;
        }
        size_t qweight_elements = 0;
        if (!is_checked_mul_size(out_features, in_features, &qweight_elements, error, error_len, "linear_q4 weight")) {
            return 0;
        }
        size_t output_elements = 0;
        if (!is_checked_mul_size(batch_size, out_features, &output_elements, error, error_len, "linear_q4 output")) {
            return 0;
        }
        size_t group_count = 0;
        if (!is_checked_mul_size(out_features, groups_per_row, &group_count, error, error_len, "linear_q4 groups")) {
            return 0;
        }

        size_t input_bytes = 0;
        if (!is_checked_mul_size(input_elements, sizeof(float), &input_bytes, error, error_len, "linear_q4 input")) {
            return 0;
        }
        const size_t qweight_bytes = qweight_elements / 2 + qweight_elements % 2;
        size_t qmetadata_bytes = 0;
        if (!is_checked_mul_size(group_count, sizeof(float), &qmetadata_bytes, error, error_len, "linear_q4 metadata")) {
            return 0;
        }
        size_t output_bytes = 0;
        if (!is_checked_mul_size(output_elements, sizeof(float), &output_bytes, error, error_len, "linear_q4 output")) {
            return 0;
        }
        size_t dense_bias_bytes = 0;
        if (!is_checked_mul_size(out_features, sizeof(float), &dense_bias_bytes, error, error_len, "linear_q4 dense bias")) {
            return 0;
        }

        IronsparkMetalCommandBatch *batch = is_batch_from_handle(batch_handle);
        IronsparkMetalBuffer *input = is_buffer_from_handle(input_handle);
        IronsparkMetalBuffer *qweight = is_buffer_from_handle(qweight_handle);
        IronsparkMetalBuffer *qscales = is_buffer_from_handle(qscales_handle);
        IronsparkMetalBuffer *qbiases = is_buffer_from_handle(qbiases_handle);
        IronsparkMetalBuffer *output = is_buffer_from_handle(output_handle);
        IronsparkMetalBuffer *bias = has_bias ? is_buffer_from_handle(bias_handle) : output;

        if (batch.committed || !batch.encoder) {
            is_set_error(error, error_len, "cannot encode into a committed command batch");
            return 0;
        }
        if (!is_check_range(input.byteLength, 0, input_bytes, error, error_len, "linear_q4 input")) {
            return 0;
        }
        if (!is_check_range(qweight.byteLength, 0, qweight_bytes, error, error_len, "linear_q4 qweight")) {
            return 0;
        }
        if (!is_check_range(qscales.byteLength, 0, qmetadata_bytes, error, error_len, "linear_q4 qscales")) {
            return 0;
        }
        if (!is_check_range(qbiases.byteLength, 0, qmetadata_bytes, error, error_len, "linear_q4 qbiases")) {
            return 0;
        }
        if (!is_check_range(output.byteLength, 0, output_bytes, error, error_len, "linear_q4 output")) {
            return 0;
        }
        if (has_bias && !is_check_range(bias.byteLength, 0, dense_bias_bytes, error, error_len, "linear_q4 dense bias")) {
            return 0;
        }
        if (output_elements == 0) {
            return 1;
        }

        uint32_t batch_u32 = (uint32_t)batch_size;
        uint32_t in_features_u32 = (uint32_t)in_features;
        uint32_t out_features_u32 = (uint32_t)out_features;
        uint32_t group_size_u32 = (uint32_t)group_size;
        uint32_t groups_per_row_u32 = (uint32_t)groups_per_row;
        uint32_t has_bias_u32 = has_bias ? 1u : 0u;
        [batch.encoder setComputePipelineState:batch.runtime.linearQ4F32Pipeline];
        [batch.encoder setBuffer:input.buffer offset:0 atIndex:0];
        [batch.encoder setBuffer:qweight.buffer offset:0 atIndex:1];
        [batch.encoder setBuffer:qscales.buffer offset:0 atIndex:2];
        [batch.encoder setBuffer:qbiases.buffer offset:0 atIndex:3];
        [batch.encoder setBuffer:bias.buffer offset:0 atIndex:4];
        [batch.encoder setBuffer:output.buffer offset:0 atIndex:5];
        [batch.encoder setBytes:&batch_u32 length:sizeof(batch_u32) atIndex:6];
        [batch.encoder setBytes:&in_features_u32 length:sizeof(in_features_u32) atIndex:7];
        [batch.encoder setBytes:&out_features_u32 length:sizeof(out_features_u32) atIndex:8];
        [batch.encoder setBytes:&group_size_u32 length:sizeof(group_size_u32) atIndex:9];
        [batch.encoder setBytes:&groups_per_row_u32 length:sizeof(groups_per_row_u32) atIndex:10];
        [batch.encoder setBytes:&has_bias_u32 length:sizeof(has_bias_u32) atIndex:11];

        NSUInteger threads = is_power_of_two_threadgroup_width(in_features,
                                                               batch.runtime.linearQ4F32Pipeline.maxTotalThreadsPerThreadgroup);
        const size_t out_tile = 4;
        const size_t out_tile_count = (out_features + out_tile - 1) / out_tile;
        size_t threadgroup_count = 0;
        if (!is_checked_mul_size(batch_size, out_tile_count, &threadgroup_count, error, error_len, "linear_q4 threadgroup count")) {
            return 0;
        }
        [batch.encoder dispatchThreadgroups:MTLSizeMake((NSUInteger)threadgroup_count, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        return 1;
    }
}

int is_metal_command_batch_encode_linear_q4_f16_cache_f32(IsMetalCommandBatch *batch_handle,
                                                          IsMetalBuffer *input_handle,
                                                          IsMetalBuffer *weight_handle,
                                                          IsMetalBuffer *bias_handle,
                                                          IsMetalBuffer *output_handle,
                                                          size_t batch_size,
                                                          size_t in_features,
                                                          size_t out_features,
                                                          int has_bias,
                                                          char *error,
                                                          size_t error_len) {
    @autoreleasepool {
        if (!batch_handle || !input_handle || !weight_handle || !output_handle) {
            is_set_error(error, error_len, "half-cache linear_q4 batch, input, weight, and output must not be null");
            return 0;
        }
        if (has_bias && !bias_handle) {
            is_set_error(error, error_len, "half-cache linear_q4 bias handle must not be null when has_bias is set");
            return 0;
        }
        if (batch_size > UINT32_MAX || in_features > UINT32_MAX || out_features > UINT32_MAX) {
            is_set_error(error, error_len, "half-cache linear_q4 dimensions exceed uint32 range");
            return 0;
        }

        size_t input_elements = 0;
        if (!is_checked_mul_size(batch_size, in_features, &input_elements, error, error_len, "half-cache linear_q4 input")) {
            return 0;
        }
        size_t weight_elements = 0;
        if (!is_checked_mul_size(out_features, in_features, &weight_elements, error, error_len, "half-cache linear_q4 weight")) {
            return 0;
        }
        size_t output_elements = 0;
        if (!is_checked_mul_size(batch_size, out_features, &output_elements, error, error_len, "half-cache linear_q4 output")) {
            return 0;
        }
        size_t input_bytes = 0;
        if (!is_checked_mul_size(input_elements, sizeof(float), &input_bytes, error, error_len, "half-cache linear_q4 input")) {
            return 0;
        }
        size_t weight_bytes = 0;
        if (!is_checked_mul_size(weight_elements, sizeof(uint16_t), &weight_bytes, error, error_len, "half-cache linear_q4 weight")) {
            return 0;
        }
        size_t output_bytes = 0;
        if (!is_checked_mul_size(output_elements, sizeof(float), &output_bytes, error, error_len, "half-cache linear_q4 output")) {
            return 0;
        }
        size_t dense_bias_bytes = 0;
        if (!is_checked_mul_size(out_features, sizeof(float), &dense_bias_bytes, error, error_len, "half-cache linear_q4 dense bias")) {
            return 0;
        }

        IronsparkMetalCommandBatch *batch = is_batch_from_handle(batch_handle);
        IronsparkMetalBuffer *input = is_buffer_from_handle(input_handle);
        IronsparkMetalBuffer *weight = is_buffer_from_handle(weight_handle);
        IronsparkMetalBuffer *output = is_buffer_from_handle(output_handle);
        IronsparkMetalBuffer *bias = has_bias ? is_buffer_from_handle(bias_handle) : output;

        if (batch.committed || !batch.encoder) {
            is_set_error(error, error_len, "cannot encode into a committed command batch");
            return 0;
        }
        if (!is_check_range(input.byteLength, 0, input_bytes, error, error_len, "half-cache linear_q4 input")) {
            return 0;
        }
        if (!is_check_range(weight.byteLength, 0, weight_bytes, error, error_len, "half-cache linear_q4 weight")) {
            return 0;
        }
        if (!is_check_range(output.byteLength, 0, output_bytes, error, error_len, "half-cache linear_q4 output")) {
            return 0;
        }
        if (has_bias && !is_check_range(bias.byteLength, 0, dense_bias_bytes, error, error_len, "half-cache linear_q4 dense bias")) {
            return 0;
        }
        if (output_elements == 0) {
            return 1;
        }

        uint32_t batch_u32 = (uint32_t)batch_size;
        uint32_t in_features_u32 = (uint32_t)in_features;
        uint32_t out_features_u32 = (uint32_t)out_features;
        uint32_t has_bias_u32 = has_bias ? 1u : 0u;
        [batch.encoder setComputePipelineState:batch.runtime.linearQ4F16CacheF32Pipeline];
        [batch.encoder setBuffer:input.buffer offset:0 atIndex:0];
        [batch.encoder setBuffer:weight.buffer offset:0 atIndex:1];
        [batch.encoder setBuffer:bias.buffer offset:0 atIndex:2];
        [batch.encoder setBuffer:output.buffer offset:0 atIndex:3];
        [batch.encoder setBytes:&batch_u32 length:sizeof(batch_u32) atIndex:4];
        [batch.encoder setBytes:&in_features_u32 length:sizeof(in_features_u32) atIndex:5];
        [batch.encoder setBytes:&out_features_u32 length:sizeof(out_features_u32) atIndex:6];
        [batch.encoder setBytes:&has_bias_u32 length:sizeof(has_bias_u32) atIndex:7];

        const size_t batch_tile = 8;
        const size_t out_tile = 32;
        const size_t batch_tile_count = (batch_size + batch_tile - 1) / batch_tile;
        const size_t out_tile_count = (out_features + out_tile - 1) / out_tile;
        [batch.encoder dispatchThreadgroups:MTLSizeMake((NSUInteger)out_tile_count, (NSUInteger)batch_tile_count, 1)
                 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return 1;
    }
}

int is_metal_command_batch_encode_linear_q4_f32_qmv_fast(IsMetalCommandBatch *batch_handle,
                                                         IsMetalBuffer *input_handle,
                                                         IsMetalBuffer *qweight_handle,
                                                         IsMetalBuffer *qscales_handle,
                                                         IsMetalBuffer *qbiases_handle,
                                                         IsMetalBuffer *bias_handle,
                                                         IsMetalBuffer *output_handle,
                                                         size_t batch_size,
                                                         size_t in_features,
                                                         size_t out_features,
                                                         size_t groups_per_row,
                                                         int has_bias,
                                                         char *error,
                                                         size_t error_len) {
    @autoreleasepool {
        if (!batch_handle || !input_handle || !qweight_handle || !qscales_handle || !qbiases_handle ||
            !output_handle) {
            is_set_error(error, error_len, "qmv_fast linear_q4 batch, input, qweight, qscales, qbiases, and output must not be null");
            return 0;
        }
        if (has_bias && !bias_handle) {
            is_set_error(error, error_len, "qmv_fast linear_q4 bias handle must not be null when has_bias is set");
            return 0;
        }
        const size_t group_size = 64;
        if (groups_per_row == 0 || in_features % group_size != 0 || groups_per_row != in_features / group_size) {
            is_set_error(error, error_len, "qmv_fast linear_q4 requires group_size 64 metadata matching in_features");
            return 0;
        }
        if (in_features % 512 != 0) {
            is_set_error(error, error_len, "qmv_fast linear_q4 requires in_features divisible by 512");
            return 0;
        }
        if (out_features % 16 != 0) {
            is_set_error(error, error_len, "qmv_fast linear_q4 requires out_features divisible by 16");
            return 0;
        }
        if (batch_size > UINT32_MAX || in_features > UINT32_MAX || out_features > UINT32_MAX ||
            groups_per_row > UINT32_MAX) {
            is_set_error(error, error_len, "qmv_fast linear_q4 dimensions exceed uint32 range");
            return 0;
        }

        size_t input_elements = 0;
        if (!is_checked_mul_size(batch_size, in_features, &input_elements, error, error_len, "qmv_fast linear_q4 input")) {
            return 0;
        }
        size_t qweight_elements = 0;
        if (!is_checked_mul_size(out_features, in_features, &qweight_elements, error, error_len, "qmv_fast linear_q4 weight")) {
            return 0;
        }
        size_t output_elements = 0;
        if (!is_checked_mul_size(batch_size, out_features, &output_elements, error, error_len, "qmv_fast linear_q4 output")) {
            return 0;
        }
        size_t group_count = 0;
        if (!is_checked_mul_size(out_features, groups_per_row, &group_count, error, error_len, "qmv_fast linear_q4 groups")) {
            return 0;
        }
        size_t input_bytes = 0;
        if (!is_checked_mul_size(input_elements, sizeof(float), &input_bytes, error, error_len, "qmv_fast linear_q4 input")) {
            return 0;
        }
        const size_t qweight_bytes = qweight_elements / 2 + qweight_elements % 2;
        size_t qmetadata_bytes = 0;
        if (!is_checked_mul_size(group_count, sizeof(float), &qmetadata_bytes, error, error_len, "qmv_fast linear_q4 metadata")) {
            return 0;
        }
        size_t output_bytes = 0;
        if (!is_checked_mul_size(output_elements, sizeof(float), &output_bytes, error, error_len, "qmv_fast linear_q4 output")) {
            return 0;
        }
        size_t dense_bias_bytes = 0;
        if (!is_checked_mul_size(out_features, sizeof(float), &dense_bias_bytes, error, error_len, "qmv_fast linear_q4 dense bias")) {
            return 0;
        }

        IronsparkMetalCommandBatch *batch = is_batch_from_handle(batch_handle);
        IronsparkMetalBuffer *input = is_buffer_from_handle(input_handle);
        IronsparkMetalBuffer *qweight = is_buffer_from_handle(qweight_handle);
        IronsparkMetalBuffer *qscales = is_buffer_from_handle(qscales_handle);
        IronsparkMetalBuffer *qbiases = is_buffer_from_handle(qbiases_handle);
        IronsparkMetalBuffer *output = is_buffer_from_handle(output_handle);
        IronsparkMetalBuffer *bias = has_bias ? is_buffer_from_handle(bias_handle) : output;

        if (batch.committed || !batch.encoder) {
            is_set_error(error, error_len, "cannot encode into a committed command batch");
            return 0;
        }
        if (!is_check_range(input.byteLength, 0, input_bytes, error, error_len, "qmv_fast linear_q4 input")) {
            return 0;
        }
        if (!is_check_range(qweight.byteLength, 0, qweight_bytes, error, error_len, "qmv_fast linear_q4 qweight")) {
            return 0;
        }
        if (!is_check_range(qscales.byteLength, 0, qmetadata_bytes, error, error_len, "qmv_fast linear_q4 qscales")) {
            return 0;
        }
        if (!is_check_range(qbiases.byteLength, 0, qmetadata_bytes, error, error_len, "qmv_fast linear_q4 qbiases")) {
            return 0;
        }
        if (!is_check_range(output.byteLength, 0, output_bytes, error, error_len, "qmv_fast linear_q4 output")) {
            return 0;
        }
        if (has_bias && !is_check_range(bias.byteLength, 0, dense_bias_bytes, error, error_len, "qmv_fast linear_q4 dense bias")) {
            return 0;
        }
        if (output_elements == 0) {
            return 1;
        }

        uint32_t batch_u32 = (uint32_t)batch_size;
        uint32_t in_features_u32 = (uint32_t)in_features;
        uint32_t out_features_u32 = (uint32_t)out_features;
        uint32_t groups_per_row_u32 = (uint32_t)groups_per_row;
        uint32_t has_bias_u32 = has_bias ? 1u : 0u;
        [batch.encoder setComputePipelineState:batch.runtime.linearQ4F32QmvFastPipeline];
        [batch.encoder setBuffer:input.buffer offset:0 atIndex:0];
        [batch.encoder setBuffer:qweight.buffer offset:0 atIndex:1];
        [batch.encoder setBuffer:qscales.buffer offset:0 atIndex:2];
        [batch.encoder setBuffer:qbiases.buffer offset:0 atIndex:3];
        [batch.encoder setBuffer:bias.buffer offset:0 atIndex:4];
        [batch.encoder setBuffer:output.buffer offset:0 atIndex:5];
        [batch.encoder setBytes:&batch_u32 length:sizeof(batch_u32) atIndex:6];
        [batch.encoder setBytes:&in_features_u32 length:sizeof(in_features_u32) atIndex:7];
        [batch.encoder setBytes:&out_features_u32 length:sizeof(out_features_u32) atIndex:8];
        [batch.encoder setBytes:&groups_per_row_u32 length:sizeof(groups_per_row_u32) atIndex:9];
        [batch.encoder setBytes:&has_bias_u32 length:sizeof(has_bias_u32) atIndex:10];

        const size_t out_tile = 16;
        const size_t out_tile_count = (out_features + out_tile - 1) / out_tile;
        [batch.encoder dispatchThreadgroups:MTLSizeMake((NSUInteger)batch_size, (NSUInteger)out_tile_count, 1)
                 threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        return 1;
    }
}

int is_metal_command_batch_encode_linear_q4_f32_qmv_fast_residual(IsMetalCommandBatch *batch_handle,
                                                                  IsMetalBuffer *input_handle,
                                                                  IsMetalBuffer *qweight_handle,
                                                                  IsMetalBuffer *qscales_handle,
                                                                  IsMetalBuffer *qbiases_handle,
                                                                  IsMetalBuffer *residual_handle,
                                                                  IsMetalBuffer *output_handle,
                                                                  size_t batch_size,
                                                                  size_t in_features,
                                                                  size_t out_features,
                                                                  size_t groups_per_row,
                                                                  char *error,
                                                                  size_t error_len) {
    @autoreleasepool {
        if (!batch_handle || !input_handle || !qweight_handle || !qscales_handle || !qbiases_handle ||
            !residual_handle || !output_handle) {
            is_set_error(error, error_len, "qmv_fast residual linear_q4 batch, input, qweight, qscales, qbiases, residual, and output must not be null");
            return 0;
        }
        const size_t group_size = 64;
        if (groups_per_row == 0 || in_features % group_size != 0 || groups_per_row != in_features / group_size) {
            is_set_error(error, error_len, "qmv_fast residual linear_q4 requires group_size 64 metadata matching in_features");
            return 0;
        }
        if (in_features % 512 != 0) {
            is_set_error(error, error_len, "qmv_fast residual linear_q4 requires in_features divisible by 512");
            return 0;
        }
        if (out_features % 16 != 0) {
            is_set_error(error, error_len, "qmv_fast residual linear_q4 requires out_features divisible by 16");
            return 0;
        }
        if (batch_size > UINT32_MAX || in_features > UINT32_MAX || out_features > UINT32_MAX ||
            groups_per_row > UINT32_MAX) {
            is_set_error(error, error_len, "qmv_fast residual linear_q4 dimensions exceed uint32 range");
            return 0;
        }

        size_t input_elements = 0;
        if (!is_checked_mul_size(batch_size, in_features, &input_elements, error, error_len, "qmv_fast residual linear_q4 input")) {
            return 0;
        }
        size_t qweight_elements = 0;
        if (!is_checked_mul_size(out_features, in_features, &qweight_elements, error, error_len, "qmv_fast residual linear_q4 weight")) {
            return 0;
        }
        size_t output_elements = 0;
        if (!is_checked_mul_size(batch_size, out_features, &output_elements, error, error_len, "qmv_fast residual linear_q4 output")) {
            return 0;
        }
        size_t group_count = 0;
        if (!is_checked_mul_size(out_features, groups_per_row, &group_count, error, error_len, "qmv_fast residual linear_q4 groups")) {
            return 0;
        }
        size_t input_bytes = 0;
        if (!is_checked_mul_size(input_elements, sizeof(float), &input_bytes, error, error_len, "qmv_fast residual linear_q4 input")) {
            return 0;
        }
        const size_t qweight_bytes = qweight_elements / 2 + qweight_elements % 2;
        size_t qmetadata_bytes = 0;
        if (!is_checked_mul_size(group_count, sizeof(float), &qmetadata_bytes, error, error_len, "qmv_fast residual linear_q4 metadata")) {
            return 0;
        }
        size_t output_bytes = 0;
        if (!is_checked_mul_size(output_elements, sizeof(float), &output_bytes, error, error_len, "qmv_fast residual linear_q4 output")) {
            return 0;
        }

        IronsparkMetalCommandBatch *batch = is_batch_from_handle(batch_handle);
        IronsparkMetalBuffer *input = is_buffer_from_handle(input_handle);
        IronsparkMetalBuffer *qweight = is_buffer_from_handle(qweight_handle);
        IronsparkMetalBuffer *qscales = is_buffer_from_handle(qscales_handle);
        IronsparkMetalBuffer *qbiases = is_buffer_from_handle(qbiases_handle);
        IronsparkMetalBuffer *residual = is_buffer_from_handle(residual_handle);
        IronsparkMetalBuffer *output = is_buffer_from_handle(output_handle);

        if (batch.committed || !batch.encoder) {
            is_set_error(error, error_len, "cannot encode into a committed command batch");
            return 0;
        }
        if (!is_check_range(input.byteLength, 0, input_bytes, error, error_len, "qmv_fast residual linear_q4 input") ||
            !is_check_range(qweight.byteLength, 0, qweight_bytes, error, error_len, "qmv_fast residual linear_q4 qweight") ||
            !is_check_range(qscales.byteLength, 0, qmetadata_bytes, error, error_len, "qmv_fast residual linear_q4 qscales") ||
            !is_check_range(qbiases.byteLength, 0, qmetadata_bytes, error, error_len, "qmv_fast residual linear_q4 qbiases") ||
            !is_check_range(residual.byteLength, 0, output_bytes, error, error_len, "qmv_fast residual linear_q4 residual") ||
            !is_check_range(output.byteLength, 0, output_bytes, error, error_len, "qmv_fast residual linear_q4 output")) {
            return 0;
        }
        if (output_elements == 0) {
            return 1;
        }

        uint32_t batch_u32 = (uint32_t)batch_size;
        uint32_t in_features_u32 = (uint32_t)in_features;
        uint32_t out_features_u32 = (uint32_t)out_features;
        uint32_t groups_per_row_u32 = (uint32_t)groups_per_row;
        [batch.encoder setComputePipelineState:batch.runtime.linearQ4F32QmvFastResidualPipeline];
        [batch.encoder setBuffer:input.buffer offset:0 atIndex:0];
        [batch.encoder setBuffer:qweight.buffer offset:0 atIndex:1];
        [batch.encoder setBuffer:qscales.buffer offset:0 atIndex:2];
        [batch.encoder setBuffer:qbiases.buffer offset:0 atIndex:3];
        [batch.encoder setBuffer:residual.buffer offset:0 atIndex:4];
        [batch.encoder setBuffer:output.buffer offset:0 atIndex:5];
        [batch.encoder setBytes:&batch_u32 length:sizeof(batch_u32) atIndex:6];
        [batch.encoder setBytes:&in_features_u32 length:sizeof(in_features_u32) atIndex:7];
        [batch.encoder setBytes:&out_features_u32 length:sizeof(out_features_u32) atIndex:8];
        [batch.encoder setBytes:&groups_per_row_u32 length:sizeof(groups_per_row_u32) atIndex:9];

        const size_t out_tile = 16;
        const size_t out_tile_count = (out_features + out_tile - 1) / out_tile;
        [batch.encoder dispatchThreadgroups:MTLSizeMake((NSUInteger)batch_size, (NSUInteger)out_tile_count, 1)
                 threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        return 1;
    }
}

int is_metal_command_batch_encode_linear_q4_f32_qmv_fast_b4(IsMetalCommandBatch *batch_handle,
                                                            IsMetalBuffer *input_handle,
                                                            IsMetalBuffer *qweight_handle,
                                                            IsMetalBuffer *qscales_handle,
                                                            IsMetalBuffer *qbiases_handle,
                                                            IsMetalBuffer *bias_handle,
                                                            IsMetalBuffer *output_handle,
                                                            size_t in_features,
                                                            size_t out_features,
                                                            size_t groups_per_row,
                                                            int has_bias,
                                                            char *error,
                                                            size_t error_len) {
    @autoreleasepool {
        if (!batch_handle || !input_handle || !qweight_handle || !qscales_handle || !qbiases_handle ||
            !output_handle) {
            is_set_error(error, error_len, "qmv_fast_b4 linear_q4 batch, input, qweight, qscales, qbiases, and output must not be null");
            return 0;
        }
        if (has_bias && !bias_handle) {
            is_set_error(error, error_len, "qmv_fast_b4 linear_q4 bias handle must not be null when has_bias is set");
            return 0;
        }
        const size_t batch_size = 4;
        const size_t group_size = 64;
        if (groups_per_row == 0 || in_features % group_size != 0 || groups_per_row != in_features / group_size) {
            is_set_error(error, error_len, "qmv_fast_b4 linear_q4 requires group_size 64 metadata matching in_features");
            return 0;
        }
        if (in_features % 512 != 0) {
            is_set_error(error, error_len, "qmv_fast_b4 linear_q4 requires in_features divisible by 512");
            return 0;
        }
        if (out_features % 8 != 0) {
            is_set_error(error, error_len, "qmv_fast_b4 linear_q4 requires out_features divisible by 8");
            return 0;
        }
        if (in_features > UINT32_MAX || out_features > UINT32_MAX || groups_per_row > UINT32_MAX) {
            is_set_error(error, error_len, "qmv_fast_b4 linear_q4 dimensions exceed uint32 range");
            return 0;
        }

        size_t input_elements = 0;
        if (!is_checked_mul_size(batch_size, in_features, &input_elements, error, error_len, "qmv_fast_b4 linear_q4 input")) {
            return 0;
        }
        size_t qweight_elements = 0;
        if (!is_checked_mul_size(out_features, in_features, &qweight_elements, error, error_len, "qmv_fast_b4 linear_q4 weight")) {
            return 0;
        }
        size_t output_elements = 0;
        if (!is_checked_mul_size(batch_size, out_features, &output_elements, error, error_len, "qmv_fast_b4 linear_q4 output")) {
            return 0;
        }
        size_t group_count = 0;
        if (!is_checked_mul_size(out_features, groups_per_row, &group_count, error, error_len, "qmv_fast_b4 linear_q4 groups")) {
            return 0;
        }
        size_t input_bytes = 0;
        if (!is_checked_mul_size(input_elements, sizeof(float), &input_bytes, error, error_len, "qmv_fast_b4 linear_q4 input")) {
            return 0;
        }
        const size_t qweight_bytes = qweight_elements / 2 + qweight_elements % 2;
        size_t qmetadata_bytes = 0;
        if (!is_checked_mul_size(group_count, sizeof(float), &qmetadata_bytes, error, error_len, "qmv_fast_b4 linear_q4 metadata")) {
            return 0;
        }
        size_t output_bytes = 0;
        if (!is_checked_mul_size(output_elements, sizeof(float), &output_bytes, error, error_len, "qmv_fast_b4 linear_q4 output")) {
            return 0;
        }
        size_t dense_bias_bytes = 0;
        if (!is_checked_mul_size(out_features, sizeof(float), &dense_bias_bytes, error, error_len, "qmv_fast_b4 linear_q4 dense bias")) {
            return 0;
        }

        IronsparkMetalCommandBatch *batch = is_batch_from_handle(batch_handle);
        IronsparkMetalBuffer *input = is_buffer_from_handle(input_handle);
        IronsparkMetalBuffer *qweight = is_buffer_from_handle(qweight_handle);
        IronsparkMetalBuffer *qscales = is_buffer_from_handle(qscales_handle);
        IronsparkMetalBuffer *qbiases = is_buffer_from_handle(qbiases_handle);
        IronsparkMetalBuffer *output = is_buffer_from_handle(output_handle);
        IronsparkMetalBuffer *bias = has_bias ? is_buffer_from_handle(bias_handle) : output;

        if (batch.committed || !batch.encoder) {
            is_set_error(error, error_len, "cannot encode into a committed command batch");
            return 0;
        }
        if (!is_check_range(input.byteLength, 0, input_bytes, error, error_len, "qmv_fast_b4 linear_q4 input")) {
            return 0;
        }
        if (!is_check_range(qweight.byteLength, 0, qweight_bytes, error, error_len, "qmv_fast_b4 linear_q4 qweight")) {
            return 0;
        }
        if (!is_check_range(qscales.byteLength, 0, qmetadata_bytes, error, error_len, "qmv_fast_b4 linear_q4 qscales")) {
            return 0;
        }
        if (!is_check_range(qbiases.byteLength, 0, qmetadata_bytes, error, error_len, "qmv_fast_b4 linear_q4 qbiases")) {
            return 0;
        }
        if (!is_check_range(output.byteLength, 0, output_bytes, error, error_len, "qmv_fast_b4 linear_q4 output")) {
            return 0;
        }
        if (has_bias && !is_check_range(bias.byteLength, 0, dense_bias_bytes, error, error_len, "qmv_fast_b4 linear_q4 dense bias")) {
            return 0;
        }

        uint32_t in_features_u32 = (uint32_t)in_features;
        uint32_t out_features_u32 = (uint32_t)out_features;
        uint32_t groups_per_row_u32 = (uint32_t)groups_per_row;
        uint32_t has_bias_u32 = has_bias ? 1u : 0u;
        [batch.encoder setComputePipelineState:batch.runtime.linearQ4F32QmvFastB4Pipeline];
        [batch.encoder setBuffer:input.buffer offset:0 atIndex:0];
        [batch.encoder setBuffer:qweight.buffer offset:0 atIndex:1];
        [batch.encoder setBuffer:qscales.buffer offset:0 atIndex:2];
        [batch.encoder setBuffer:qbiases.buffer offset:0 atIndex:3];
        [batch.encoder setBuffer:bias.buffer offset:0 atIndex:4];
        [batch.encoder setBuffer:output.buffer offset:0 atIndex:5];
        [batch.encoder setBytes:&in_features_u32 length:sizeof(in_features_u32) atIndex:6];
        [batch.encoder setBytes:&out_features_u32 length:sizeof(out_features_u32) atIndex:7];
        [batch.encoder setBytes:&groups_per_row_u32 length:sizeof(groups_per_row_u32) atIndex:8];
        [batch.encoder setBytes:&has_bias_u32 length:sizeof(has_bias_u32) atIndex:9];

        const size_t out_tile = 8;
        const size_t out_tile_count = out_features / out_tile;
        [batch.encoder dispatchThreadgroups:MTLSizeMake((NSUInteger)out_tile_count, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(32, 2, 1)];
        return 1;
    }
}

int is_metal_command_batch_encode_linear_q4_f32_qmv_fast_b2(IsMetalCommandBatch *batch_handle,
                                                            IsMetalBuffer *input_handle,
                                                            IsMetalBuffer *qweight_handle,
                                                            IsMetalBuffer *qscales_handle,
                                                            IsMetalBuffer *qbiases_handle,
                                                            IsMetalBuffer *bias_handle,
                                                            IsMetalBuffer *output_handle,
                                                            size_t in_features,
                                                            size_t out_features,
                                                            size_t groups_per_row,
                                                            int has_bias,
                                                            char *error,
                                                            size_t error_len) {
    @autoreleasepool {
        if (!batch_handle || !input_handle || !qweight_handle || !qscales_handle || !qbiases_handle ||
            !output_handle) {
            is_set_error(error, error_len, "qmv_fast_b2 linear_q4 batch, input, qweight, qscales, qbiases, and output must not be null");
            return 0;
        }
        if (has_bias && !bias_handle) {
            is_set_error(error, error_len, "qmv_fast_b2 linear_q4 bias handle must not be null when has_bias is set");
            return 0;
        }
        const size_t batch_size = 4;
        const size_t group_size = 64;
        if (groups_per_row == 0 || in_features % group_size != 0 || groups_per_row != in_features / group_size) {
            is_set_error(error, error_len, "qmv_fast_b2 linear_q4 requires group_size 64 metadata matching in_features");
            return 0;
        }
        if (in_features % 512 != 0) {
            is_set_error(error, error_len, "qmv_fast_b2 linear_q4 requires in_features divisible by 512");
            return 0;
        }
        if (out_features % 8 != 0) {
            is_set_error(error, error_len, "qmv_fast_b2 linear_q4 requires out_features divisible by 8");
            return 0;
        }
        if (in_features > UINT32_MAX || out_features > UINT32_MAX || groups_per_row > UINT32_MAX) {
            is_set_error(error, error_len, "qmv_fast_b2 linear_q4 dimensions exceed uint32 range");
            return 0;
        }

        size_t input_elements = 0;
        if (!is_checked_mul_size(batch_size, in_features, &input_elements, error, error_len, "qmv_fast_b2 linear_q4 input")) {
            return 0;
        }
        size_t qweight_elements = 0;
        if (!is_checked_mul_size(out_features, in_features, &qweight_elements, error, error_len, "qmv_fast_b2 linear_q4 weight")) {
            return 0;
        }
        size_t output_elements = 0;
        if (!is_checked_mul_size(batch_size, out_features, &output_elements, error, error_len, "qmv_fast_b2 linear_q4 output")) {
            return 0;
        }
        size_t group_count = 0;
        if (!is_checked_mul_size(out_features, groups_per_row, &group_count, error, error_len, "qmv_fast_b2 linear_q4 groups")) {
            return 0;
        }
        size_t input_bytes = 0;
        if (!is_checked_mul_size(input_elements, sizeof(float), &input_bytes, error, error_len, "qmv_fast_b2 linear_q4 input")) {
            return 0;
        }
        const size_t qweight_bytes = qweight_elements / 2 + qweight_elements % 2;
        size_t qmetadata_bytes = 0;
        if (!is_checked_mul_size(group_count, sizeof(float), &qmetadata_bytes, error, error_len, "qmv_fast_b2 linear_q4 metadata")) {
            return 0;
        }
        size_t output_bytes = 0;
        if (!is_checked_mul_size(output_elements, sizeof(float), &output_bytes, error, error_len, "qmv_fast_b2 linear_q4 output")) {
            return 0;
        }
        size_t dense_bias_bytes = 0;
        if (!is_checked_mul_size(out_features, sizeof(float), &dense_bias_bytes, error, error_len, "qmv_fast_b2 linear_q4 dense bias")) {
            return 0;
        }

        IronsparkMetalCommandBatch *batch = is_batch_from_handle(batch_handle);
        IronsparkMetalBuffer *input = is_buffer_from_handle(input_handle);
        IronsparkMetalBuffer *qweight = is_buffer_from_handle(qweight_handle);
        IronsparkMetalBuffer *qscales = is_buffer_from_handle(qscales_handle);
        IronsparkMetalBuffer *qbiases = is_buffer_from_handle(qbiases_handle);
        IronsparkMetalBuffer *output = is_buffer_from_handle(output_handle);
        IronsparkMetalBuffer *bias = has_bias ? is_buffer_from_handle(bias_handle) : output;

        if (batch.committed || !batch.encoder) {
            is_set_error(error, error_len, "cannot encode into a committed command batch");
            return 0;
        }
        if (!is_check_range(input.byteLength, 0, input_bytes, error, error_len, "qmv_fast_b2 linear_q4 input") ||
            !is_check_range(qweight.byteLength, 0, qweight_bytes, error, error_len, "qmv_fast_b2 linear_q4 qweight") ||
            !is_check_range(qscales.byteLength, 0, qmetadata_bytes, error, error_len, "qmv_fast_b2 linear_q4 qscales") ||
            !is_check_range(qbiases.byteLength, 0, qmetadata_bytes, error, error_len, "qmv_fast_b2 linear_q4 qbiases") ||
            !is_check_range(output.byteLength, 0, output_bytes, error, error_len, "qmv_fast_b2 linear_q4 output")) {
            return 0;
        }
        if (has_bias && !is_check_range(bias.byteLength, 0, dense_bias_bytes, error, error_len, "qmv_fast_b2 linear_q4 dense bias")) {
            return 0;
        }

        uint32_t in_features_u32 = (uint32_t)in_features;
        uint32_t out_features_u32 = (uint32_t)out_features;
        uint32_t groups_per_row_u32 = (uint32_t)groups_per_row;
        uint32_t has_bias_u32 = has_bias ? 1u : 0u;
        [batch.encoder setComputePipelineState:batch.runtime.linearQ4F32QmvFastB2Pipeline];
        [batch.encoder setBuffer:input.buffer offset:0 atIndex:0];
        [batch.encoder setBuffer:qweight.buffer offset:0 atIndex:1];
        [batch.encoder setBuffer:qscales.buffer offset:0 atIndex:2];
        [batch.encoder setBuffer:qbiases.buffer offset:0 atIndex:3];
        [batch.encoder setBuffer:bias.buffer offset:0 atIndex:4];
        [batch.encoder setBuffer:output.buffer offset:0 atIndex:5];
        [batch.encoder setBytes:&in_features_u32 length:sizeof(in_features_u32) atIndex:6];
        [batch.encoder setBytes:&out_features_u32 length:sizeof(out_features_u32) atIndex:7];
        [batch.encoder setBytes:&groups_per_row_u32 length:sizeof(groups_per_row_u32) atIndex:8];
        [batch.encoder setBytes:&has_bias_u32 length:sizeof(has_bias_u32) atIndex:9];

        const size_t out_tile = 8;
        const size_t out_tile_count = out_features / out_tile;
        [batch.encoder dispatchThreadgroups:MTLSizeMake(2, (NSUInteger)out_tile_count, 1)
                 threadsPerThreadgroup:MTLSizeMake(32, 2, 1)];
        return 1;
    }
}

int is_metal_command_batch_encode_linear_q4_f32_qmv_fast_splitk(IsMetalCommandBatch *batch_handle,
                                                                IsMetalBuffer *input_handle,
                                                                IsMetalBuffer *qweight_handle,
                                                                IsMetalBuffer *qscales_handle,
                                                                IsMetalBuffer *qbiases_handle,
                                                                IsMetalBuffer *partial_output_handle,
                                                                size_t batch_size,
                                                                size_t in_features,
                                                                size_t out_features,
                                                                size_t groups_per_row,
                                                                size_t split_count,
                                                                char *error,
                                                                size_t error_len) {
    @autoreleasepool {
        if (!batch_handle || !input_handle || !qweight_handle || !qscales_handle || !qbiases_handle ||
            !partial_output_handle) {
            is_set_error(error, error_len, "qmv_fast split-K linear_q4 batch, input, qweight, qscales, qbiases, and partial output must not be null");
            return 0;
        }
        const size_t group_size = 64;
        if (split_count == 0) {
            is_set_error(error, error_len, "qmv_fast split-K split_count must be > 0");
            return 0;
        }
        if (groups_per_row == 0 || in_features % group_size != 0 || groups_per_row != in_features / group_size) {
            is_set_error(error, error_len, "qmv_fast split-K linear_q4 requires group_size 64 metadata matching in_features");
            return 0;
        }
        if (in_features % 512 != 0 || (in_features / 512) % split_count != 0) {
            is_set_error(error, error_len, "qmv_fast split-K linear_q4 requires complete 512-wide K partitions");
            return 0;
        }
        if (out_features % 8 != 0) {
            is_set_error(error, error_len, "qmv_fast split-K linear_q4 requires out_features divisible by 8");
            return 0;
        }
        if (batch_size > UINT32_MAX || in_features > UINT32_MAX || out_features > UINT32_MAX ||
            groups_per_row > UINT32_MAX || split_count > UINT32_MAX) {
            is_set_error(error, error_len, "qmv_fast split-K linear_q4 dimensions exceed uint32 range");
            return 0;
        }

        size_t input_elements = 0;
        if (!is_checked_mul_size(batch_size, in_features, &input_elements, error, error_len, "qmv_fast split-K linear_q4 input")) {
            return 0;
        }
        size_t qweight_elements = 0;
        if (!is_checked_mul_size(out_features, in_features, &qweight_elements, error, error_len, "qmv_fast split-K linear_q4 weight")) {
            return 0;
        }
        size_t output_elements = 0;
        if (!is_checked_mul_size(batch_size, out_features, &output_elements, error, error_len, "qmv_fast split-K linear_q4 output")) {
            return 0;
        }
        size_t partial_elements = 0;
        if (!is_checked_mul_size(split_count, output_elements, &partial_elements, error, error_len, "qmv_fast split-K linear_q4 partial output")) {
            return 0;
        }
        size_t group_count = 0;
        if (!is_checked_mul_size(out_features, groups_per_row, &group_count, error, error_len, "qmv_fast split-K linear_q4 groups")) {
            return 0;
        }
        size_t input_bytes = 0;
        if (!is_checked_mul_size(input_elements, sizeof(float), &input_bytes, error, error_len, "qmv_fast split-K linear_q4 input")) {
            return 0;
        }
        const size_t qweight_bytes = qweight_elements / 2 + qweight_elements % 2;
        size_t qmetadata_bytes = 0;
        if (!is_checked_mul_size(group_count, sizeof(float), &qmetadata_bytes, error, error_len, "qmv_fast split-K linear_q4 metadata")) {
            return 0;
        }
        size_t partial_bytes = 0;
        if (!is_checked_mul_size(partial_elements, sizeof(float), &partial_bytes, error, error_len, "qmv_fast split-K linear_q4 partial output")) {
            return 0;
        }

        IronsparkMetalCommandBatch *batch = is_batch_from_handle(batch_handle);
        IronsparkMetalBuffer *input = is_buffer_from_handle(input_handle);
        IronsparkMetalBuffer *qweight = is_buffer_from_handle(qweight_handle);
        IronsparkMetalBuffer *qscales = is_buffer_from_handle(qscales_handle);
        IronsparkMetalBuffer *qbiases = is_buffer_from_handle(qbiases_handle);
        IronsparkMetalBuffer *partial_output = is_buffer_from_handle(partial_output_handle);

        if (batch.committed || !batch.encoder) {
            is_set_error(error, error_len, "cannot encode into a committed command batch");
            return 0;
        }
        if (!is_check_range(input.byteLength, 0, input_bytes, error, error_len, "qmv_fast split-K linear_q4 input") ||
            !is_check_range(qweight.byteLength, 0, qweight_bytes, error, error_len, "qmv_fast split-K linear_q4 qweight") ||
            !is_check_range(qscales.byteLength, 0, qmetadata_bytes, error, error_len, "qmv_fast split-K linear_q4 qscales") ||
            !is_check_range(qbiases.byteLength, 0, qmetadata_bytes, error, error_len, "qmv_fast split-K linear_q4 qbiases") ||
            !is_check_range(partial_output.byteLength, 0, partial_bytes, error, error_len, "qmv_fast split-K linear_q4 partial output")) {
            return 0;
        }

        uint32_t batch_u32 = (uint32_t)batch_size;
        uint32_t in_features_u32 = (uint32_t)in_features;
        uint32_t out_features_u32 = (uint32_t)out_features;
        uint32_t groups_per_row_u32 = (uint32_t)groups_per_row;
        uint32_t split_count_u32 = (uint32_t)split_count;
        [batch.encoder setComputePipelineState:batch.runtime.linearQ4F32QmvFastSplitKPipeline];
        [batch.encoder setBuffer:input.buffer offset:0 atIndex:0];
        [batch.encoder setBuffer:qweight.buffer offset:0 atIndex:1];
        [batch.encoder setBuffer:qscales.buffer offset:0 atIndex:2];
        [batch.encoder setBuffer:qbiases.buffer offset:0 atIndex:3];
        [batch.encoder setBuffer:partial_output.buffer offset:0 atIndex:4];
        [batch.encoder setBytes:&batch_u32 length:sizeof(batch_u32) atIndex:5];
        [batch.encoder setBytes:&in_features_u32 length:sizeof(in_features_u32) atIndex:6];
        [batch.encoder setBytes:&out_features_u32 length:sizeof(out_features_u32) atIndex:7];
        [batch.encoder setBytes:&groups_per_row_u32 length:sizeof(groups_per_row_u32) atIndex:8];
        [batch.encoder setBytes:&split_count_u32 length:sizeof(split_count_u32) atIndex:9];

        const size_t out_tile = 8;
        const size_t out_tile_count = out_features / out_tile;
        [batch.encoder dispatchThreadgroups:MTLSizeMake((NSUInteger)batch_size, (NSUInteger)out_tile_count, (NSUInteger)split_count)
                 threadsPerThreadgroup:MTLSizeMake(32, 2, 1)];
        return 1;
    }
}

int is_metal_command_batch_encode_linear_q4_f32_qmv_fast_splitk_reduce(IsMetalCommandBatch *batch_handle,
                                                                       IsMetalBuffer *partial_output_handle,
                                                                       IsMetalBuffer *bias_handle,
                                                                       IsMetalBuffer *output_handle,
                                                                       size_t batch_size,
                                                                       size_t out_features,
                                                                       size_t split_count,
                                                                       int has_bias,
                                                                       char *error,
                                                                       size_t error_len) {
    @autoreleasepool {
        if (!batch_handle || !partial_output_handle || !output_handle) {
            is_set_error(error, error_len, "qmv_fast split-K reduce batch, partial output, and output must not be null");
            return 0;
        }
        if (has_bias && !bias_handle) {
            is_set_error(error, error_len, "qmv_fast split-K reduce bias handle must not be null when has_bias is set");
            return 0;
        }
        if (batch_size > UINT32_MAX || out_features > UINT32_MAX || split_count > UINT32_MAX) {
            is_set_error(error, error_len, "qmv_fast split-K reduce dimensions exceed uint32 range");
            return 0;
        }
        size_t output_elements = 0;
        if (!is_checked_mul_size(batch_size, out_features, &output_elements, error, error_len, "qmv_fast split-K reduce output")) {
            return 0;
        }
        size_t partial_elements = 0;
        if (!is_checked_mul_size(split_count, output_elements, &partial_elements, error, error_len, "qmv_fast split-K reduce partial output")) {
            return 0;
        }
        size_t output_bytes = 0;
        if (!is_checked_mul_size(output_elements, sizeof(float), &output_bytes, error, error_len, "qmv_fast split-K reduce output")) {
            return 0;
        }
        size_t partial_bytes = 0;
        if (!is_checked_mul_size(partial_elements, sizeof(float), &partial_bytes, error, error_len, "qmv_fast split-K reduce partial output")) {
            return 0;
        }
        size_t dense_bias_bytes = 0;
        if (!is_checked_mul_size(out_features, sizeof(float), &dense_bias_bytes, error, error_len, "qmv_fast split-K reduce dense bias")) {
            return 0;
        }

        IronsparkMetalCommandBatch *batch = is_batch_from_handle(batch_handle);
        IronsparkMetalBuffer *partial_output = is_buffer_from_handle(partial_output_handle);
        IronsparkMetalBuffer *output = is_buffer_from_handle(output_handle);
        IronsparkMetalBuffer *bias = has_bias ? is_buffer_from_handle(bias_handle) : output;

        if (batch.committed || !batch.encoder) {
            is_set_error(error, error_len, "cannot encode into a committed command batch");
            return 0;
        }
        if (!is_check_range(partial_output.byteLength, 0, partial_bytes, error, error_len, "qmv_fast split-K reduce partial output") ||
            !is_check_range(output.byteLength, 0, output_bytes, error, error_len, "qmv_fast split-K reduce output")) {
            return 0;
        }
        if (has_bias && !is_check_range(bias.byteLength, 0, dense_bias_bytes, error, error_len, "qmv_fast split-K reduce dense bias")) {
            return 0;
        }

        uint32_t batch_u32 = (uint32_t)batch_size;
        uint32_t out_features_u32 = (uint32_t)out_features;
        uint32_t split_count_u32 = (uint32_t)split_count;
        uint32_t has_bias_u32 = has_bias ? 1u : 0u;
        [batch.encoder setComputePipelineState:batch.runtime.linearQ4F32QmvFastSplitKReducePipeline];
        [batch.encoder setBuffer:partial_output.buffer offset:0 atIndex:0];
        [batch.encoder setBuffer:bias.buffer offset:0 atIndex:1];
        [batch.encoder setBuffer:output.buffer offset:0 atIndex:2];
        [batch.encoder setBytes:&batch_u32 length:sizeof(batch_u32) atIndex:3];
        [batch.encoder setBytes:&out_features_u32 length:sizeof(out_features_u32) atIndex:4];
        [batch.encoder setBytes:&split_count_u32 length:sizeof(split_count_u32) atIndex:5];
        [batch.encoder setBytes:&has_bias_u32 length:sizeof(has_bias_u32) atIndex:6];

        NSUInteger threads = batch.runtime.linearQ4F32QmvFastSplitKReducePipeline.maxTotalThreadsPerThreadgroup;
        if (threads > output_elements) {
            threads = output_elements;
        }
        [batch.encoder dispatchThreads:MTLSizeMake((NSUInteger)output_elements, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        return 1;
    }
}

int is_metal_command_batch_encode_q4_input_group_sums_f32(IsMetalCommandBatch *batch_handle,
                                                          IsMetalBuffer *input_handle,
                                                          IsMetalBuffer *group_sums_handle,
                                                          size_t batch_size,
                                                          size_t in_features,
                                                          size_t groups_per_row,
                                                          char *error,
                                                          size_t error_len) {
    @autoreleasepool {
        if (!batch_handle || !input_handle || !group_sums_handle) {
            is_set_error(error, error_len, "q4 input group sums batch, input, and output must not be null");
            return 0;
        }
        const size_t group_size = 64;
        if (groups_per_row == 0 || in_features % group_size != 0 || groups_per_row != in_features / group_size) {
            is_set_error(error, error_len, "q4 input group sums requires group_size 64 metadata matching in_features");
            return 0;
        }
        if (batch_size > UINT32_MAX || in_features > UINT32_MAX || groups_per_row > UINT32_MAX) {
            is_set_error(error, error_len, "q4 input group sums dimensions exceed uint32 range");
            return 0;
        }

        size_t input_elements = 0;
        if (!is_checked_mul_size(batch_size, in_features, &input_elements, error, error_len, "q4 input group sums input")) {
            return 0;
        }
        size_t group_sum_elements = 0;
        if (!is_checked_mul_size(batch_size, groups_per_row, &group_sum_elements, error, error_len, "q4 input group sums output")) {
            return 0;
        }
        size_t input_bytes = 0;
        if (!is_checked_mul_size(input_elements, sizeof(float), &input_bytes, error, error_len, "q4 input group sums input")) {
            return 0;
        }
        size_t group_sum_bytes = 0;
        if (!is_checked_mul_size(group_sum_elements, sizeof(float), &group_sum_bytes, error, error_len, "q4 input group sums output")) {
            return 0;
        }

        IronsparkMetalCommandBatch *batch = is_batch_from_handle(batch_handle);
        IronsparkMetalBuffer *input = is_buffer_from_handle(input_handle);
        IronsparkMetalBuffer *group_sums = is_buffer_from_handle(group_sums_handle);
        if (batch.committed || !batch.encoder) {
            is_set_error(error, error_len, "cannot encode into a committed command batch");
            return 0;
        }
        if (!is_check_range(input.byteLength, 0, input_bytes, error, error_len, "q4 input group sums input")) {
            return 0;
        }
        if (!is_check_range(group_sums.byteLength, 0, group_sum_bytes, error, error_len, "q4 input group sums output")) {
            return 0;
        }
        if (group_sum_elements == 0) {
            return 1;
        }

        uint32_t batch_u32 = (uint32_t)batch_size;
        uint32_t in_features_u32 = (uint32_t)in_features;
        uint32_t groups_per_row_u32 = (uint32_t)groups_per_row;
        [batch.encoder setComputePipelineState:batch.runtime.q4InputGroupSumsF32Pipeline];
        [batch.encoder setBuffer:input.buffer offset:0 atIndex:0];
        [batch.encoder setBuffer:group_sums.buffer offset:0 atIndex:1];
        [batch.encoder setBytes:&batch_u32 length:sizeof(batch_u32) atIndex:2];
        [batch.encoder setBytes:&in_features_u32 length:sizeof(in_features_u32) atIndex:3];
        [batch.encoder setBytes:&groups_per_row_u32 length:sizeof(groups_per_row_u32) atIndex:4];
        [batch.encoder dispatchThreadgroups:MTLSizeMake((NSUInteger)group_sum_elements, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        return 1;
    }
}

int is_metal_command_batch_encode_linear_q4_f32_tiled_group64(IsMetalCommandBatch *batch_handle,
                                                              IsMetalBuffer *input_handle,
                                                              IsMetalBuffer *qweight_handle,
                                                              IsMetalBuffer *qscales_handle,
                                                              IsMetalBuffer *qbiases_handle,
                                                              IsMetalBuffer *bias_handle,
                                                              IsMetalBuffer *input_group_sums_handle,
                                                              IsMetalBuffer *output_handle,
                                                              size_t batch_size,
                                                              size_t in_features,
                                                              size_t out_features,
                                                              size_t groups_per_row,
                                                              int has_bias,
                                                              char *error,
                                                              size_t error_len) {
    @autoreleasepool {
        if (!batch_handle || !input_handle || !qweight_handle || !qscales_handle || !qbiases_handle ||
            !input_group_sums_handle ||
            !output_handle) {
            is_set_error(error, error_len, "tiled linear_q4 batch, input, qweight, qscales, qbiases, group sums, and output must not be null");
            return 0;
        }
        if (has_bias && !bias_handle) {
            is_set_error(error, error_len, "tiled linear_q4 bias handle must not be null when has_bias is set");
            return 0;
        }
        const size_t group_size = 64;
        if (groups_per_row == 0 || in_features % group_size != 0 || groups_per_row != in_features / group_size) {
            is_set_error(error, error_len, "tiled linear_q4 requires group_size 64 metadata matching in_features");
            return 0;
        }
        if (batch_size > UINT32_MAX || in_features > UINT32_MAX || out_features > UINT32_MAX ||
            groups_per_row > UINT32_MAX) {
            is_set_error(error, error_len, "tiled linear_q4 dimensions exceed uint32 range");
            return 0;
        }

        size_t input_elements = 0;
        if (!is_checked_mul_size(batch_size, in_features, &input_elements, error, error_len, "tiled linear_q4 input")) {
            return 0;
        }
        size_t qweight_elements = 0;
        if (!is_checked_mul_size(out_features, in_features, &qweight_elements, error, error_len, "tiled linear_q4 weight")) {
            return 0;
        }
        size_t output_elements = 0;
        if (!is_checked_mul_size(batch_size, out_features, &output_elements, error, error_len, "tiled linear_q4 output")) {
            return 0;
        }
        size_t group_sum_elements = 0;
        if (!is_checked_mul_size(batch_size, groups_per_row, &group_sum_elements, error, error_len, "tiled linear_q4 group sums")) {
            return 0;
        }
        size_t group_count = 0;
        if (!is_checked_mul_size(out_features, groups_per_row, &group_count, error, error_len, "tiled linear_q4 groups")) {
            return 0;
        }

        size_t input_bytes = 0;
        if (!is_checked_mul_size(input_elements, sizeof(float), &input_bytes, error, error_len, "tiled linear_q4 input")) {
            return 0;
        }
        const size_t qweight_bytes = qweight_elements / 2 + qweight_elements % 2;
        size_t qmetadata_bytes = 0;
        if (!is_checked_mul_size(group_count, sizeof(float), &qmetadata_bytes, error, error_len, "tiled linear_q4 metadata")) {
            return 0;
        }
        size_t output_bytes = 0;
        if (!is_checked_mul_size(output_elements, sizeof(float), &output_bytes, error, error_len, "tiled linear_q4 output")) {
            return 0;
        }
        size_t group_sum_bytes = 0;
        if (!is_checked_mul_size(group_sum_elements, sizeof(float), &group_sum_bytes, error, error_len, "tiled linear_q4 group sums")) {
            return 0;
        }
        size_t dense_bias_bytes = 0;
        if (!is_checked_mul_size(out_features, sizeof(float), &dense_bias_bytes, error, error_len, "tiled linear_q4 dense bias")) {
            return 0;
        }

        IronsparkMetalCommandBatch *batch = is_batch_from_handle(batch_handle);
        IronsparkMetalBuffer *input = is_buffer_from_handle(input_handle);
        IronsparkMetalBuffer *qweight = is_buffer_from_handle(qweight_handle);
        IronsparkMetalBuffer *qscales = is_buffer_from_handle(qscales_handle);
        IronsparkMetalBuffer *qbiases = is_buffer_from_handle(qbiases_handle);
        IronsparkMetalBuffer *input_group_sums = is_buffer_from_handle(input_group_sums_handle);
        IronsparkMetalBuffer *output = is_buffer_from_handle(output_handle);
        IronsparkMetalBuffer *bias = has_bias ? is_buffer_from_handle(bias_handle) : output;

        if (batch.committed || !batch.encoder) {
            is_set_error(error, error_len, "cannot encode into a committed command batch");
            return 0;
        }
        if (!is_check_range(input.byteLength, 0, input_bytes, error, error_len, "tiled linear_q4 input")) {
            return 0;
        }
        if (!is_check_range(qweight.byteLength, 0, qweight_bytes, error, error_len, "tiled linear_q4 qweight")) {
            return 0;
        }
        if (!is_check_range(qscales.byteLength, 0, qmetadata_bytes, error, error_len, "tiled linear_q4 qscales")) {
            return 0;
        }
        if (!is_check_range(qbiases.byteLength, 0, qmetadata_bytes, error, error_len, "tiled linear_q4 qbiases")) {
            return 0;
        }
        if (!is_check_range(output.byteLength, 0, output_bytes, error, error_len, "tiled linear_q4 output")) {
            return 0;
        }
        if (!is_check_range(input_group_sums.byteLength, 0, group_sum_bytes, error, error_len, "tiled linear_q4 group sums")) {
            return 0;
        }
        if (has_bias && !is_check_range(bias.byteLength, 0, dense_bias_bytes, error, error_len, "tiled linear_q4 dense bias")) {
            return 0;
        }
        if (output_elements == 0) {
            return 1;
        }

        uint32_t batch_u32 = (uint32_t)batch_size;
        uint32_t in_features_u32 = (uint32_t)in_features;
        uint32_t out_features_u32 = (uint32_t)out_features;
        uint32_t groups_per_row_u32 = (uint32_t)groups_per_row;
        uint32_t has_bias_u32 = has_bias ? 1u : 0u;
        const BOOL use_batch4_kernel = batch_size == 4;
        [batch.encoder setComputePipelineState:use_batch4_kernel
            ? batch.runtime.linearQ4F32TiledGroup64B4Pipeline
            : batch.runtime.linearQ4F32TiledGroup64Pipeline];
        [batch.encoder setBuffer:input.buffer offset:0 atIndex:0];
        [batch.encoder setBuffer:qweight.buffer offset:0 atIndex:1];
        [batch.encoder setBuffer:qscales.buffer offset:0 atIndex:2];
        [batch.encoder setBuffer:qbiases.buffer offset:0 atIndex:3];
        [batch.encoder setBuffer:bias.buffer offset:0 atIndex:4];
        [batch.encoder setBuffer:output.buffer offset:0 atIndex:5];
        [batch.encoder setBytes:&batch_u32 length:sizeof(batch_u32) atIndex:6];
        [batch.encoder setBytes:&in_features_u32 length:sizeof(in_features_u32) atIndex:7];
        [batch.encoder setBytes:&out_features_u32 length:sizeof(out_features_u32) atIndex:8];
        [batch.encoder setBytes:&groups_per_row_u32 length:sizeof(groups_per_row_u32) atIndex:9];
        [batch.encoder setBytes:&has_bias_u32 length:sizeof(has_bias_u32) atIndex:10];
        [batch.encoder setBuffer:input_group_sums.buffer offset:0 atIndex:11];

        const size_t out_tile = use_batch4_kernel ? 4 : 8;
        const size_t out_tile_count = (out_features + out_tile - 1) / out_tile;
        size_t threadgroup_count = out_tile_count;
        if (!use_batch4_kernel &&
            !is_checked_mul_size(batch_size, out_tile_count, &threadgroup_count, error, error_len, "tiled linear_q4 threadgroup count")) {
            return 0;
        }
        [batch.encoder dispatchThreadgroups:MTLSizeMake((NSUInteger)threadgroup_count, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return 1;
    }
}

int is_metal_command_batch_encode_linear_q4_f32_mma_group64(IsMetalCommandBatch *batch_handle,
                                                            IsMetalBuffer *input_handle,
                                                            IsMetalBuffer *qweight_handle,
                                                            IsMetalBuffer *qscales_handle,
                                                            IsMetalBuffer *qbiases_handle,
                                                            IsMetalBuffer *bias_handle,
                                                            IsMetalBuffer *output_handle,
                                                            size_t batch_size,
                                                            size_t in_features,
                                                            size_t out_features,
                                                            size_t groups_per_row,
                                                            int has_bias,
                                                            char *error,
                                                            size_t error_len) {
    @autoreleasepool {
        if (!batch_handle || !input_handle || !qweight_handle || !qscales_handle || !qbiases_handle ||
            !output_handle) {
            is_set_error(error, error_len, "mma linear_q4 batch, input, qweight, qscales, qbiases, and output must not be null");
            return 0;
        }
        if (has_bias && !bias_handle) {
            is_set_error(error, error_len, "mma linear_q4 bias handle must not be null when has_bias is set");
            return 0;
        }
        const size_t group_size = 64;
        if (batch_size == 0) {
            is_set_error(error, error_len, "mma linear_q4 requires batch_size > 0");
            return 0;
        }
        if (groups_per_row == 0 || in_features % group_size != 0 || groups_per_row != in_features / group_size) {
            is_set_error(error, error_len, "mma linear_q4 requires group_size 64 metadata matching in_features");
            return 0;
        }
        if (batch_size > UINT32_MAX || in_features > UINT32_MAX || out_features > UINT32_MAX ||
            groups_per_row > UINT32_MAX) {
            is_set_error(error, error_len, "mma linear_q4 dimensions exceed uint32 range");
            return 0;
        }

        size_t input_elements = 0;
        if (!is_checked_mul_size(batch_size, in_features, &input_elements, error, error_len, "mma linear_q4 input")) {
            return 0;
        }
        size_t qweight_elements = 0;
        if (!is_checked_mul_size(out_features, in_features, &qweight_elements, error, error_len, "mma linear_q4 weight")) {
            return 0;
        }
        size_t output_elements = 0;
        if (!is_checked_mul_size(batch_size, out_features, &output_elements, error, error_len, "mma linear_q4 output")) {
            return 0;
        }
        size_t group_count = 0;
        if (!is_checked_mul_size(out_features, groups_per_row, &group_count, error, error_len, "mma linear_q4 groups")) {
            return 0;
        }

        size_t input_bytes = 0;
        if (!is_checked_mul_size(input_elements, sizeof(float), &input_bytes, error, error_len, "mma linear_q4 input")) {
            return 0;
        }
        const size_t qweight_bytes = qweight_elements / 2 + qweight_elements % 2;
        size_t qmetadata_bytes = 0;
        if (!is_checked_mul_size(group_count, sizeof(float), &qmetadata_bytes, error, error_len, "mma linear_q4 metadata")) {
            return 0;
        }
        size_t output_bytes = 0;
        if (!is_checked_mul_size(output_elements, sizeof(float), &output_bytes, error, error_len, "mma linear_q4 output")) {
            return 0;
        }
        size_t dense_bias_bytes = 0;
        if (!is_checked_mul_size(out_features, sizeof(float), &dense_bias_bytes, error, error_len, "mma linear_q4 dense bias")) {
            return 0;
        }

        IronsparkMetalCommandBatch *batch = is_batch_from_handle(batch_handle);
        IronsparkMetalBuffer *input = is_buffer_from_handle(input_handle);
        IronsparkMetalBuffer *qweight = is_buffer_from_handle(qweight_handle);
        IronsparkMetalBuffer *qscales = is_buffer_from_handle(qscales_handle);
        IronsparkMetalBuffer *qbiases = is_buffer_from_handle(qbiases_handle);
        IronsparkMetalBuffer *output = is_buffer_from_handle(output_handle);
        IronsparkMetalBuffer *bias = has_bias ? is_buffer_from_handle(bias_handle) : output;

        if (batch.committed || !batch.encoder) {
            is_set_error(error, error_len, "cannot encode into a committed command batch");
            return 0;
        }
        if (!is_check_range(input.byteLength, 0, input_bytes, error, error_len, "mma linear_q4 input")) {
            return 0;
        }
        if (!is_check_range(qweight.byteLength, 0, qweight_bytes, error, error_len, "mma linear_q4 qweight")) {
            return 0;
        }
        if (!is_check_range(qscales.byteLength, 0, qmetadata_bytes, error, error_len, "mma linear_q4 qscales")) {
            return 0;
        }
        if (!is_check_range(qbiases.byteLength, 0, qmetadata_bytes, error, error_len, "mma linear_q4 qbiases")) {
            return 0;
        }
        if (!is_check_range(output.byteLength, 0, output_bytes, error, error_len, "mma linear_q4 output")) {
            return 0;
        }
        if (has_bias && !is_check_range(bias.byteLength, 0, dense_bias_bytes, error, error_len, "mma linear_q4 dense bias")) {
            return 0;
        }
        if (output_elements == 0) {
            return 1;
        }

        uint32_t batch_u32 = (uint32_t)batch_size;
        uint32_t in_features_u32 = (uint32_t)in_features;
        uint32_t out_features_u32 = (uint32_t)out_features;
        uint32_t groups_per_row_u32 = (uint32_t)groups_per_row;
        uint32_t has_bias_u32 = has_bias ? 1u : 0u;
        [batch.encoder setComputePipelineState:batch.runtime.linearQ4F32MmaGroup64Pipeline];
        [batch.encoder setBuffer:input.buffer offset:0 atIndex:0];
        [batch.encoder setBuffer:qweight.buffer offset:0 atIndex:1];
        [batch.encoder setBuffer:qscales.buffer offset:0 atIndex:2];
        [batch.encoder setBuffer:qbiases.buffer offset:0 atIndex:3];
        [batch.encoder setBuffer:bias.buffer offset:0 atIndex:4];
        [batch.encoder setBuffer:output.buffer offset:0 atIndex:5];
        [batch.encoder setBytes:&batch_u32 length:sizeof(batch_u32) atIndex:6];
        [batch.encoder setBytes:&in_features_u32 length:sizeof(in_features_u32) atIndex:7];
        [batch.encoder setBytes:&out_features_u32 length:sizeof(out_features_u32) atIndex:8];
        [batch.encoder setBytes:&groups_per_row_u32 length:sizeof(groups_per_row_u32) atIndex:9];
        [batch.encoder setBytes:&has_bias_u32 length:sizeof(has_bias_u32) atIndex:10];

        const size_t out_tile = 8;
        const size_t out_tile_count = (out_features + out_tile - 1) / out_tile;
        size_t threadgroup_count = 0;
        if (!is_checked_mul_size(batch_size, out_tile_count, &threadgroup_count, error, error_len, "mma linear_q4 threadgroup count")) {
            return 0;
        }
        [batch.encoder dispatchThreadgroups:MTLSizeMake((NSUInteger)threadgroup_count, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return 1;
    }
}

int is_metal_command_batch_encode_embedding_q4_f32(IsMetalCommandBatch *batch_handle,
                                                   IsMetalBuffer *token_ids_handle,
                                                   IsMetalBuffer *qweight_handle,
                                                   IsMetalBuffer *qscales_handle,
                                                   IsMetalBuffer *qbiases_handle,
                                                   IsMetalBuffer *output_handle,
                                                   size_t token_count,
                                                   size_t vocab_size,
                                                   size_t hidden_size,
                                                   size_t group_size,
                                                   size_t groups_per_row,
                                                   char *error,
                                                   size_t error_len) {
    @autoreleasepool {
        if (!batch_handle || !token_ids_handle || !qweight_handle || !qscales_handle ||
            !qbiases_handle || !output_handle) {
            is_set_error(error, error_len, "batch, token_ids, qweight, qscales, qbiases, and output must not be null");
            return 0;
        }
        if (vocab_size == 0 || hidden_size == 0 || group_size == 0 || groups_per_row == 0) {
            is_set_error(error, error_len, "embedding_q4 dimensions must be > 0");
            return 0;
        }
        if (hidden_size % group_size != 0 || groups_per_row != hidden_size / group_size) {
            is_set_error(error, error_len, "embedding_q4 group metadata does not match hidden_size");
            return 0;
        }
        if (token_count > UINT32_MAX || vocab_size > UINT32_MAX || hidden_size > UINT32_MAX ||
            group_size > UINT32_MAX || groups_per_row > UINT32_MAX) {
            is_set_error(error, error_len, "embedding_q4 dimensions exceed uint32 range");
            return 0;
        }

        size_t output_elements = 0;
        if (!is_checked_mul_size(token_count, hidden_size, &output_elements, error, error_len, "embedding_q4 output")) {
            return 0;
        }
        size_t qweight_elements = 0;
        if (!is_checked_mul_size(vocab_size, hidden_size, &qweight_elements, error, error_len, "embedding_q4 weight")) {
            return 0;
        }
        size_t group_count = 0;
        if (!is_checked_mul_size(vocab_size, groups_per_row, &group_count, error, error_len, "embedding_q4 groups")) {
            return 0;
        }

        size_t token_bytes = 0;
        if (!is_checked_mul_size(token_count, sizeof(uint32_t), &token_bytes, error, error_len, "embedding_q4 token ids")) {
            return 0;
        }
        const size_t qweight_bytes = qweight_elements / 2 + qweight_elements % 2;
        size_t qmetadata_bytes = 0;
        if (!is_checked_mul_size(group_count, sizeof(float), &qmetadata_bytes, error, error_len, "embedding_q4 metadata")) {
            return 0;
        }
        size_t output_bytes = 0;
        if (!is_checked_mul_size(output_elements, sizeof(float), &output_bytes, error, error_len, "embedding_q4 output")) {
            return 0;
        }

        IronsparkMetalCommandBatch *batch = is_batch_from_handle(batch_handle);
        IronsparkMetalBuffer *token_ids = is_buffer_from_handle(token_ids_handle);
        IronsparkMetalBuffer *qweight = is_buffer_from_handle(qweight_handle);
        IronsparkMetalBuffer *qscales = is_buffer_from_handle(qscales_handle);
        IronsparkMetalBuffer *qbiases = is_buffer_from_handle(qbiases_handle);
        IronsparkMetalBuffer *output = is_buffer_from_handle(output_handle);

        if (batch.committed || !batch.encoder) {
            is_set_error(error, error_len, "cannot encode into a committed command batch");
            return 0;
        }
        if (!is_check_range(token_ids.byteLength, 0, token_bytes, error, error_len, "embedding_q4 token ids")) {
            return 0;
        }
        if (!is_check_range(qweight.byteLength, 0, qweight_bytes, error, error_len, "embedding_q4 qweight")) {
            return 0;
        }
        if (!is_check_range(qscales.byteLength, 0, qmetadata_bytes, error, error_len, "embedding_q4 qscales")) {
            return 0;
        }
        if (!is_check_range(qbiases.byteLength, 0, qmetadata_bytes, error, error_len, "embedding_q4 qbiases")) {
            return 0;
        }
        if (!is_check_range(output.byteLength, 0, output_bytes, error, error_len, "embedding_q4 output")) {
            return 0;
        }
        if (output_elements == 0) {
            return 1;
        }

        uint32_t token_count_u32 = (uint32_t)token_count;
        uint32_t vocab_size_u32 = (uint32_t)vocab_size;
        uint32_t hidden_size_u32 = (uint32_t)hidden_size;
        uint32_t group_size_u32 = (uint32_t)group_size;
        uint32_t groups_per_row_u32 = (uint32_t)groups_per_row;
        [batch.encoder setComputePipelineState:batch.runtime.embeddingQ4F32Pipeline];
        [batch.encoder setBuffer:token_ids.buffer offset:0 atIndex:0];
        [batch.encoder setBuffer:qweight.buffer offset:0 atIndex:1];
        [batch.encoder setBuffer:qscales.buffer offset:0 atIndex:2];
        [batch.encoder setBuffer:qbiases.buffer offset:0 atIndex:3];
        [batch.encoder setBuffer:output.buffer offset:0 atIndex:4];
        [batch.encoder setBytes:&token_count_u32 length:sizeof(token_count_u32) atIndex:5];
        [batch.encoder setBytes:&vocab_size_u32 length:sizeof(vocab_size_u32) atIndex:6];
        [batch.encoder setBytes:&hidden_size_u32 length:sizeof(hidden_size_u32) atIndex:7];
        [batch.encoder setBytes:&group_size_u32 length:sizeof(group_size_u32) atIndex:8];
        [batch.encoder setBytes:&groups_per_row_u32 length:sizeof(groups_per_row_u32) atIndex:9];

        NSUInteger threads = batch.runtime.embeddingQ4F32Pipeline.maxTotalThreadsPerThreadgroup;
        if (threads > output_elements) {
            threads = output_elements;
        }
        [batch.encoder dispatchThreads:MTLSizeMake((NSUInteger)output_elements, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        return 1;
    }
}

int is_metal_command_batch_commit_and_wait(IsMetalCommandBatch *batch_handle,
                                           char *error,
                                           size_t error_len) {
    @autoreleasepool {
        if (!batch_handle) {
            is_set_error(error, error_len, "batch must not be null");
            return 0;
        }
        IronsparkMetalCommandBatch *batch = is_batch_from_handle(batch_handle);
        if (batch.committed) {
            is_set_error(error, error_len, "command batch already committed");
            return 0;
        }
        if (batch.encoder) {
            [batch.encoder endEncoding];
            batch.encoder = nil;
        }
        [batch.commandBuffer commit];
        batch.committed = YES;
        [batch.commandBuffer waitUntilCompleted];

        if (batch.commandBuffer.status != MTLCommandBufferStatusCompleted) {
            NSError *command_error = batch.commandBuffer.error;
            is_set_ns_error(error, error_len, "command batch failed", command_error);
            return 0;
        }
        return 1;
    }
}

void is_metal_command_batch_destroy(IsMetalCommandBatch *batch_handle) {
    if (!batch_handle) {
        return;
    }
    IronsparkMetalCommandBatch *batch =
        (__bridge_transfer IronsparkMetalCommandBatch *)batch_handle;
    if (!batch.committed && batch.encoder) {
        [batch.encoder endEncoding];
        batch.encoder = nil;
    }
    batch = nil;
}

int is_metal_scale_f32(IsMetalRuntime *runtime_handle,
                       const float *input,
                       float *output,
                       size_t count,
                       float scale,
                       char *error,
                       size_t error_len) {
    @autoreleasepool {
        if (!runtime_handle || !input || !output) {
            is_set_error(error, error_len, "runtime, input, and output must not be null");
            return 0;
        }
        if (count == 0) {
            return 1;
        }
        if (count > UINT32_MAX) {
            is_set_error(error, error_len, "scale_f32 count exceeds uint32 range");
            return 0;
        }

        IronsparkMetalRuntime *runtime = (__bridge IronsparkMetalRuntime *)runtime_handle;
        const size_t byte_count = count * sizeof(float);

        id<MTLBuffer> input_buffer = [runtime.device newBufferWithBytes:input
                                                                 length:byte_count
                                                                options:MTLResourceStorageModeShared];
        if (!input_buffer) {
            is_set_error(error, error_len, "failed to allocate scale_f32 input buffer");
            return 0;
        }

        id<MTLBuffer> output_buffer = [runtime.device newBufferWithLength:byte_count
                                                                  options:MTLResourceStorageModeShared];
        if (!output_buffer) {
            is_set_error(error, error_len, "failed to allocate scale_f32 output buffer");
            return 0;
        }

        id<MTLCommandBuffer> command_buffer = [runtime.queue commandBuffer];
        if (!command_buffer) {
            is_set_error(error, error_len, "failed to create Metal command buffer");
            return 0;
        }

        id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
        if (!encoder) {
            is_set_error(error, error_len, "failed to create Metal compute encoder");
            return 0;
        }

        uint32_t count_u32 = (uint32_t)count;
        [encoder setComputePipelineState:runtime.scaleF32Pipeline];
        [encoder setBuffer:input_buffer offset:0 atIndex:0];
        [encoder setBuffer:output_buffer offset:0 atIndex:1];
        [encoder setBytes:&scale length:sizeof(scale) atIndex:2];
        [encoder setBytes:&count_u32 length:sizeof(count_u32) atIndex:3];

        NSUInteger threads = runtime.scaleF32Pipeline.maxTotalThreadsPerThreadgroup;
        if (threads > count) {
            threads = count;
        }
        [encoder dispatchThreads:MTLSizeMake((NSUInteger)count, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        [encoder endEncoding];

        [command_buffer commit];
        [command_buffer waitUntilCompleted];

        if (command_buffer.status != MTLCommandBufferStatusCompleted) {
            NSError *command_error = command_buffer.error;
            is_set_ns_error(error, error_len, "scale_f32 command buffer failed", command_error);
            return 0;
        }

        memcpy(output, [output_buffer contents], byte_count);
        return 1;
    }
}
