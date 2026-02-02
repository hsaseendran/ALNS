#pragma once

#include <cuda_runtime.h>
#include <curand_kernel.h>
#include "data_structures.cuh"

// ============================================================================
// FAST XORSHIFT RNG (GPU-friendly)
// ============================================================================

struct XorShift128 {
    uint32_t state[4];

    __device__ __forceinline__
    void init(uint64_t seed, int thread_id) {
        // Initialize with splitmix64 to get good initial state
        uint64_t s = seed + thread_id * 0x9E3779B97F4A7C15ULL;

        s = (s ^ (s >> 30)) * 0xBF58476D1CE4E5B9ULL;
        state[0] = static_cast<uint32_t>(s);
        state[1] = static_cast<uint32_t>(s >> 32);

        s = (s ^ (s >> 27)) * 0x94D049BB133111EBULL;
        state[2] = static_cast<uint32_t>(s);
        state[3] = static_cast<uint32_t>(s >> 32);
    }

    __device__ __forceinline__
    uint32_t next() {
        // xorshift128
        uint32_t t = state[3];
        uint32_t s = state[0];
        state[3] = state[2];
        state[2] = state[1];
        state[1] = s;
        t ^= t << 11;
        t ^= t >> 8;
        state[0] = t ^ s ^ (s >> 19);
        return state[0];
    }

    __device__ __forceinline__
    float nextFloat() {
        // Returns [0, 1)
        return (next() >> 8) * (1.0f / 16777216.0f);
    }

    __device__ __forceinline__
    int nextInt(int max) {
        // Returns [0, max)
        return static_cast<int>(nextFloat() * max);
    }

    __device__ __forceinline__
    int nextIntRange(int min, int max) {
        // Returns [min, max]
        return min + nextInt(max - min + 1);
    }
};

// ============================================================================
// ROULETTE WHEEL SELECTION
// ============================================================================

__device__ __forceinline__
int rouletteWheelSelect(const float* weights, int n, XorShift128& rng) {
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        sum += weights[i];
    }

    float r = rng.nextFloat() * sum;
    float cumulative = 0.0f;

    for (int i = 0; i < n - 1; i++) {
        cumulative += weights[i];
        if (r < cumulative) {
            return i;
        }
    }
    return n - 1;
}

// ============================================================================
// WARP-LEVEL PRIMITIVES
// ============================================================================

__device__ __forceinline__
float warpReduceMax(float val) {
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        float other = __shfl_down_sync(0xFFFFFFFF, val, offset);
        val = fmaxf(val, other);
    }
    return val;
}

__device__ __forceinline__
float warpReduceMin(float val) {
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        float other = __shfl_down_sync(0xFFFFFFFF, val, offset);
        val = fminf(val, other);
    }
    return val;
}

__device__ __forceinline__
float warpReduceSum(float val) {
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

__device__ __forceinline__
int warpReduceMinIndex(float val, int idx) {
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        float other_val = __shfl_down_sync(0xFFFFFFFF, val, offset);
        int other_idx = __shfl_down_sync(0xFFFFFFFF, idx, offset);
        if (other_val < val) {
            val = other_val;
            idx = other_idx;
        }
    }
    return idx;
}

__device__ __forceinline__
int warpReduceMaxIndex(float val, int idx) {
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        float other_val = __shfl_down_sync(0xFFFFFFFF, val, offset);
        int other_idx = __shfl_down_sync(0xFFFFFFFF, idx, offset);
        if (other_val > val) {
            val = other_val;
            idx = other_idx;
        }
    }
    return idx;
}

// Inclusive prefix sum within warp
__device__ __forceinline__
float warpPrefixSum(float val) {
    for (int offset = 1; offset < WARP_SIZE; offset *= 2) {
        float n = __shfl_up_sync(0xFFFFFFFF, val, offset);
        if (threadIdx.x % WARP_SIZE >= offset) {
            val += n;
        }
    }
    return val;
}

// Inclusive prefix max within warp
__device__ __forceinline__
float warpPrefixMax(float val) {
    for (int offset = 1; offset < WARP_SIZE; offset *= 2) {
        float n = __shfl_up_sync(0xFFFFFFFF, val, offset);
        if (threadIdx.x % WARP_SIZE >= offset) {
            val = fmaxf(val, n);
        }
    }
    return val;
}

// ============================================================================
// BLOCK-LEVEL PRIMITIVES
// ============================================================================

__device__ __forceinline__
float blockReduceMax(float val, float* shared_data) {
    int lane = threadIdx.x % WARP_SIZE;
    int warp_id = threadIdx.x / WARP_SIZE;

    val = warpReduceMax(val);

    if (lane == 0) {
        shared_data[warp_id] = val;
    }
    __syncthreads();

    // First warp reduces across warps
    if (warp_id == 0) {
        val = (lane < blockDim.x / WARP_SIZE) ? shared_data[lane] : -FLT_MAX;
        val = warpReduceMax(val);
    }

    return val;
}

__device__ __forceinline__
float blockReduceMin(float val, float* shared_data) {
    int lane = threadIdx.x % WARP_SIZE;
    int warp_id = threadIdx.x / WARP_SIZE;

    val = warpReduceMin(val);

    if (lane == 0) {
        shared_data[warp_id] = val;
    }
    __syncthreads();

    if (warp_id == 0) {
        val = (lane < blockDim.x / WARP_SIZE) ? shared_data[lane] : FLT_MAX;
        val = warpReduceMin(val);
    }

    return val;
}

// ============================================================================
// VECTORIZED MEMORY OPERATIONS
// ============================================================================

// Copy solution using vectorized loads (4 floats at a time)
__device__ __forceinline__
void copySolutionVectorized(Solution* __restrict__ dst,
                            const Solution* __restrict__ src,
                            int tid, int stride) {
    float4* dst_vec = reinterpret_cast<float4*>(dst);
    const float4* src_vec = reinterpret_cast<const float4*>(src);
    constexpr int num_vec = sizeof(Solution) / sizeof(float4);

    for (int i = tid; i < num_vec; i += stride) {
        dst_vec[i] = src_vec[i];
    }
}

// ============================================================================
// TRAVEL TIME ACCESS
// ============================================================================

// Helper function with explicit matrix pointer
__device__ __forceinline__
float getTravel(const float* travel_times, int pitch, int from, int to) {
    return travel_times[from * pitch + to];
}

// ============================================================================
// ATOMIC OPERATIONS
// ============================================================================

// Atomic min for floats
__device__ __forceinline__
float atomicMinFloat(float* addr, float value) {
    int* addr_as_int = reinterpret_cast<int*>(addr);
    int old = *addr_as_int;
    int assumed;

    do {
        assumed = old;
        if (__int_as_float(assumed) <= value) {
            break;
        }
        old = atomicCAS(addr_as_int, assumed, __float_as_int(value));
    } while (assumed != old);

    return __int_as_float(old);
}

// Atomic max for floats
__device__ __forceinline__
float atomicMaxFloat(float* addr, float value) {
    int* addr_as_int = reinterpret_cast<int*>(addr);
    int old = *addr_as_int;
    int assumed;

    do {
        assumed = old;
        if (__int_as_float(assumed) >= value) {
            break;
        }
        old = atomicCAS(addr_as_int, assumed, __float_as_int(value));
    } while (assumed != old);

    return __int_as_float(old);
}

// ============================================================================
// SPIN LOCK
// ============================================================================

__device__ __forceinline__
void spinLock(int* lock) {
    while (atomicCAS(lock, 0, 1) != 0) {
        // Spin
    }
    __threadfence();
}

__device__ __forceinline__
void spinUnlock(int* lock) {
    __threadfence();
    atomicExch(lock, 0);
}

// ============================================================================
// HASH FUNCTION FOR SOLUTION DEDUPLICATION
// ============================================================================

__device__ __forceinline__
uint32_t hashSolution(const Solution* sol, int num_agents) {
    uint32_t hash = 0x811C9DC5;  // FNV-1a offset basis

    for (int a = 0; a < num_agents; a++) {
        int len = sol->route_lengths[a];
        for (int i = 0; i < len; i++) {
            uint32_t val = sol->route_ops[a][i];
            hash ^= val;
            hash *= 0x01000193;  // FNV-1a prime
        }
        hash ^= len;
        hash *= 0x01000193;
    }

    return hash;
}
