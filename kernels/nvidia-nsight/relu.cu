#include <algorithm>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <string>
#include <vector>

#define WARP_SIZE 32
#define INT4(value) (reinterpret_cast<int4 *>(&(value))[0])
#define FLOAT4(value) (reinterpret_cast<float4 *>(&(value))[0])
#define HALF2(value) (reinterpret_cast<half2 *>(&(value))[0])
#define BFLOAT2(value) (reinterpret_cast<__nv_bfloat162 *>(&(value))[0])
#define LDST128BITS(value) (reinterpret_cast<float4 *>(&(value))[0])

// FP32
// Relu x: N, y: N y=max(0,x)
// grid(N/256), block(K=256)
__global__ void relu_f32_kernel(float *x, float *y, int N) {
  // TODO: Implement this kernel
}

// Relu x: N, y: N y=max(0,x) Vec4
// grid(N/256/4), block(256/4)
__global__ void relu_f32x4_kernel(float *x, float *y, int N) {
  // TODO: Implement this kernel
}

// FP16
__global__ void relu_f16_kernel(half *x, half *y, int N) {
  // TODO: Implement this kernel
}

__global__ void relu_f16x2_kernel(half *x, half *y, int N) {
  // TODO: Implement this kernel
}

__global__ void relu_f16x8_kernel(half *x, half *y, int N) {
  // TODO: Implement this kernel
}

__global__ void relu_f16x8_pack_kernel(half *x, half *y, int N) {
  // TODO: Implement this kernel
}

int main(int argc, char *argv[]) {
  constexpr int S = 4096;
  constexpr int K = 4096;
  constexpr int N = S * K;
  int R = 10; // repeat
  if (argc > 1)
    R = std::stoi(argv[1]);
  printf("S=%d, K=%d, R=%d\n", S, K, R);

  half *x_host = (half *)malloc(N * sizeof(half));
  half *x_device;
  cudaMalloc((void **)&x_device, N * sizeof(half));
  for (int i = 0; i < N; i++)
    x_host[i] = (i % 2) ? 1.0 : -1.0;
  cudaMemcpy(x_device, x_host, N * sizeof(half), cudaMemcpyHostToDevice);

  half *y_host = (half *)malloc(N * sizeof(half));
  half *y_device;
  cudaMalloc((void **)&y_device, N * sizeof(half));

  // naive relu fp16
  {
    dim3 block(1024);
    dim3 grid((N + 1024 - 1) / 1024);

    // warmup
    for (int i = 0; i < 5; ++i)
      relu_f16_kernel<<<grid, block>>>(x_device, y_device, N);
    cudaDeviceSynchronize(); // synchronzie

    cudaEvent_t start, stop;
    float time;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start, 0);

    for (int i = 0; i < R; ++i)
      relu_f16_kernel<<<grid, block>>>(x_device, y_device, N);
    cudaDeviceSynchronize(); // synchronzie

    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&time, start, stop);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    printf("naive  relu: %f ms\n", time / (float)R);

    cudaMemcpy(y_host, y_device, N * sizeof(half), cudaMemcpyDeviceToHost);
  }

  // vectorize relu fp16x2
  {
    dim3 block(1024 / 2);
    dim3 grid((N + 1024 - 1) / 1024);

    // warmup
    for (int i = 0; i < 5; ++i)
      relu_f16x2_kernel<<<grid, block>>>(x_device, y_device, N);
    cudaDeviceSynchronize(); // synchronzie

    cudaEvent_t start, stop;
    float time;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start, 0);

    for (int i = 0; i < R; ++i)
      relu_f16x2_kernel<<<grid, block>>>(x_device, y_device, N);
    cudaDeviceSynchronize(); // synchronzie

    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&time, start, stop);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    printf("f16x2  relu: %f ms\n", time / (float)R);

    cudaMemcpy(y_host, y_device, N * sizeof(half), cudaMemcpyDeviceToHost);
  }

  // unpack relu fp16x8
  {
    dim3 block(K / (8)); // 4096/8=512
    dim3 grid(S);

    // warmup
    for (int i = 0; i < 5; ++i)
      relu_f16x8_kernel<<<grid, block>>>(x_device, y_device, N);
    cudaDeviceSynchronize(); // synchronzie

    cudaEvent_t start, stop;
    float time;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start, 0);

    for (int i = 0; i < R; ++i)
      relu_f16x8_kernel<<<grid, block>>>(x_device, y_device, N);
    cudaDeviceSynchronize(); // synchronzie

    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&time, start, stop);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    printf("unpack relu: %f ms\n", time / (float)R);

    cudaMemcpy(y_host, y_device, N * sizeof(half), cudaMemcpyDeviceToHost);
  }

  // pack relu fp16x8
  {
    dim3 block(K / (8)); // 4096/8=512
    dim3 grid(S);

    // warmup
    for (int i = 0; i < 5; ++i)
      relu_f16x8_pack_kernel<<<grid, block>>>(x_device, y_device, N);
    cudaDeviceSynchronize(); // synchronzie

    cudaEvent_t start, stop;
    float time;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start, 0);

    for (int i = 0; i < R; ++i)
      relu_f16x8_pack_kernel<<<grid, block>>>(x_device, y_device, N);
    cudaDeviceSynchronize(); // synchronzie

    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&time, start, stop);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    printf("pack   relu: %f ms\n", time / (float)R);

    cudaMemcpy(y_host, y_device, N * sizeof(half), cudaMemcpyDeviceToHost);
  }

  free(x_host);
  free(y_host);
  cudaFree(x_device);
  cudaFree(y_device);
  return 0;
}
