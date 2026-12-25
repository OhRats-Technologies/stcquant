// Native Metal host for water/targets/metal.py: a C ABI over devices, pipelines, buffers and recorded
// launch lists. Replay encodes a whole list in one compute encoder without entering Python.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace {

struct Context {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLCommandBuffer> last;  // most recent submission; the queue runs in order
    std::mutex lock;
    std::string async_error;
    double gpu_seconds = 0.0;
    id<MTLResidencySet> held;  // buffers that must stay in memory between launches
};

struct Binding {
    id<MTLBuffer> buffer;
    size_t offset;
};

struct Launch {
    id<MTLComputePipelineState> pipeline;
    std::vector<Binding> buffers;
    std::vector<uint8_t> params;  // bound with setBytes after the buffers when not empty
    MTLSize groups, group_size;
    size_t shared_bytes;
    bool wait;
};

struct Graph {
    std::vector<Launch> launches;
};

thread_local std::string g_error;

void encode(const Graph& graph, id<MTLComputeCommandEncoder> enc, bool barrier_first) {
    bool first = true;
    id<MTLComputePipelineState> bound = nil;
    for (const Launch& l : graph.launches) {
        if (l.wait && (!first || barrier_first)) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        first = false;
        if (l.pipeline != bound) {
            [enc setComputePipelineState:l.pipeline];
            bound = l.pipeline;
        }
        NSUInteger index = 0;
        for (const Binding& b : l.buffers) [enc setBuffer:b.buffer offset:b.offset atIndex:index++];
        if (!l.params.empty()) [enc setBytes:l.params.data() length:l.params.size() atIndex:index];
        if (l.shared_bytes) [enc setThreadgroupMemoryLength:l.shared_bytes atIndex:0];
        [enc dispatchThreadgroups:l.groups threadsPerThreadgroup:l.group_size];
    }
}

}  // namespace

extern "C" {

const char* wm_error() { return g_error.c_str(); }

void* wm_open() {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) { g_error = "no Metal device"; return nullptr; }
        Context* c = new Context();
        c->device = device;
        c->queue = [device newCommandQueue];
        return c;
    }
}

const char* wm_device_name(void* ctx) { return ((Context*)ctx)->device.name.UTF8String; }

void wm_memory(void* ctx, uint64_t* allocated, uint64_t* budget, uint64_t* max_buffer) {
    id<MTLDevice> d = ((Context*)ctx)->device;
    *allocated = d.currentAllocatedSize;
    *budget = d.recommendedMaxWorkingSetSize;
    *max_buffer = d.maxBufferLength;
}

uint64_t wm_shared_limit(void* ctx) { return ((Context*)ctx)->device.maxThreadgroupMemoryLength; }

void* wm_compile(void* ctx, const char* source) {
    @autoreleasepool {
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeFast;
        // The default follows the SDK that python was linked against; the matrix kernels need Metal 4.
        if (@available(macOS 26.0, *)) opts.languageVersion = MTLLanguageVersion4_0;
        NSError* err = nil;
        id<MTLLibrary> lib = [((Context*)ctx)->device newLibraryWithSource:@(source) options:opts error:&err];
        if (!lib) { g_error = err.localizedDescription.UTF8String; return nullptr; }
        return (__bridge_retained void*)lib;
    }
}

// Also reports what the kernel declares: its number of buffer slots and the byte size of the last one.
void* wm_pipeline(void* ctx, void* library, const char* name, uint32_t* slots, uint32_t* last_bytes) {
    @autoreleasepool {
        id<MTLFunction> fn = [(__bridge id<MTLLibrary>)library newFunctionWithName:@(name)];
        if (!fn) { g_error = std::string("no kernel ") + name; return nullptr; }
        NSError* err = nil;
        MTLComputePipelineReflection* info = nil;
        MTLPipelineOption options = MTLPipelineOptionBindingInfo | MTLPipelineOptionBufferTypeInfo;
        id<MTLComputePipelineState> p =
            [((Context*)ctx)->device newComputePipelineStateWithFunction:fn options:options reflection:&info error:&err];
        if (!p) { g_error = err.localizedDescription.UTF8String; return nullptr; }
        *slots = *last_bytes = 0;
        for (id<MTLBinding> b in info.bindings) {
            if (b.type != MTLBindingTypeBuffer || b.index < *slots) continue;
            *slots = (uint32_t)b.index + 1;
            *last_bytes = (uint32_t)((id<MTLBufferBinding>)b).bufferDataSize;
        }
        return (__bridge_retained void*)p;
    }
}

void wm_pipeline_limits(void* pipeline, uint32_t* simd_width, uint32_t* max_threads) {
    id<MTLComputePipelineState> p = (__bridge id<MTLComputePipelineState>)pipeline;
    *simd_width = (uint32_t)p.threadExecutionWidth;
    *max_threads = (uint32_t)p.maxTotalThreadsPerThreadgroup;
}

void* wm_alloc(void* ctx, uint64_t nbytes) {
    id<MTLBuffer> b = [((Context*)ctx)->device newBufferWithLength:nbytes options:MTLResourceStorageModeShared];
    if (!b) { g_error = "newBufferWithLength failed for " + std::to_string(nbytes) + " bytes"; return nullptr; }
    return (__bridge_retained void*)b;
}

// Keep these buffers in memory. macOS lets go of them soon after the last request, so callers repeat wm_refresh.
int wm_hold(void* ctx, void** buffers, int n) {
    Context* c = (Context*)ctx;
    @autoreleasepool {
        NSError* err = nil;
        id<MTLResidencySet> set = [c->device newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&err];
        if (!set) { g_error = err.localizedDescription.UTF8String; return -1; }
        for (int i = 0; i < n; ++i) [set addAllocation:(__bridge id<MTLBuffer>)buffers[i]];
        [set commit];
        [set requestResidency];
        c->held = set;
    }
    return 0;
}

void wm_refresh(void* ctx) {
    @autoreleasepool { [((Context*)ctx)->held requestResidency]; }
}

void wm_unhold(void* ctx) {
    Context* c = (Context*)ctx;
    @autoreleasepool {
        [c->held endResidency];
        c->held = nil;
    }
}

// Python never drains an autorelease pool. Without one here, `contents` keeps a reference to the buffer forever.
void* wm_contents(void* buffer) {
    @autoreleasepool { return ((__bridge id<MTLBuffer>)buffer).contents; }
}

void wm_release(void* object) { if (object) CFRelease(object); }

void* wm_graph_new() { return new Graph(); }

void wm_graph_free(void* graph) { delete (Graph*)graph; }

void wm_graph_add(void* graph, void* pipeline, int n_buffers, void** buffers, const uint64_t* offsets,
                  const void* params, uint32_t params_bytes, const uint32_t* groups, const uint32_t* group_size,
                  uint32_t shared_bytes, int wait) {
    Launch l;
    l.pipeline = (__bridge id<MTLComputePipelineState>)pipeline;
    for (int i = 0; i < n_buffers; ++i) l.buffers.push_back({(__bridge id<MTLBuffer>)buffers[i], (size_t)offsets[i]});
    l.params.assign((const uint8_t*)params, (const uint8_t*)params + params_bytes);
    l.groups = MTLSizeMake(groups[0], groups[1], groups[2]);
    l.group_size = MTLSizeMake(group_size[0], group_size[1], group_size[2]);
    l.shared_bytes = shared_bytes;
    l.wait = wait != 0;
    ((Graph*)graph)->launches.push_back(std::move(l));
}

// Enqueue `times` replays, one command buffer each, without waiting for the GPU.
int wm_graph_replay(void* ctx, void* graph, int times) {
    Context* c = (Context*)ctx;
    for (int i = 0; i < times; ++i) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [c->queue commandBuffer];
            if (!cb) { g_error = "commandBuffer failed"; return -1; }
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            encode(*(Graph*)graph, enc, false);
            [enc endEncoding];
            [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
                std::lock_guard<std::mutex> g(c->lock);
                c->gpu_seconds += done.GPUEndTime - done.GPUStartTime;
                if (done.error) c->async_error = done.error.localizedDescription.UTF8String;
            }];
            [cb commit];
            c->last = cb;
        }
    }
    return 0;
}

// Wait for everything enqueued. Returns -1 if any replay since the last call failed.
int wm_synchronize(void* ctx, double* gpu_seconds) {
    Context* c = (Context*)ctx;
    if (c->last) {
        @autoreleasepool { [c->last waitUntilCompleted]; c->last = nil; }
    }
    std::lock_guard<std::mutex> g(c->lock);
    *gpu_seconds = c->gpu_seconds;
    c->gpu_seconds = 0.0;
    if (c->async_error.empty()) return 0;
    g_error = c->async_error;
    c->async_error.clear();
    return -1;
}

}  // extern "C"
