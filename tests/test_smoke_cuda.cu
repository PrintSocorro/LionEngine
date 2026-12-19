#include <cuda_runtime.h>
#include <iostream>

namespace {

bool check(cudaError_t status, const char* operation) {
    if (status == cudaSuccess) {
        return true;
    }

    std::cerr << operation << ": " << cudaGetErrorString(status) << '\n';
    return false;
}

__global__ void add(int* output, int lhs, int rhs) {
    *output = lhs + rhs;
}

}  // namespace

int main() {
    cudaDeviceProp device{};
    if (!check(cudaGetDeviceProperties(&device, 0), "cudaGetDeviceProperties")) {
        return 1;
    }

    if (device.major != 8 || device.minor != 6) {
        std::cerr << "Expected SM 8.6, found " << device.major << '.' << device.minor << '\n';
        return 1;
    }

    int* device_result = nullptr;
    if (!check(cudaMalloc(&device_result, sizeof(int)), "cudaMalloc")) {
        return 1;
    }

    constexpr int lhs = 19;
    constexpr int rhs = 23;
    int result = 0;
    add<<<1, 1>>>(device_result, lhs, rhs);
    const bool executed = check(cudaGetLastError(), "kernel launch") &&
        check(cudaDeviceSynchronize(), "cudaDeviceSynchronize") &&
        check(cudaMemcpy(&result, device_result, sizeof(result), cudaMemcpyDeviceToHost), "cudaMemcpy");
    const bool released = check(cudaFree(device_result), "cudaFree");
    if (!executed || !released) {
        return 1;
    }

    if (result != lhs + rhs) {
        std::cerr << "CUDA result mismatch: expected " << lhs + rhs << ", got " << result << '\n';
        return 1;
    }

    std::cout << device.name << " SM 8.6: CUDA smoke test passed (" << result << ")\n";
    return 0;
}
