// Launch bounds of the portable BM3D kernels (Sources/slang/bm3d2.slang), included by mvcuda_bm3d2_slang.cu before
// the generated source: 128 threads per workgroup, about 24 KB of group-shared memory; 3 workgroups per SM caps the
// registers at 168.
#pragma once

#define BM3D2_BOUNDS __launch_bounds__(128, 3)
#define k_bm3d2_basic_k8(...) BM3D2_BOUNDS k_bm3d2_basic_k8(__VA_ARGS__)
#define k_bm3d2_basic_k8_t(...) BM3D2_BOUNDS k_bm3d2_basic_k8_t(__VA_ARGS__)
#define k_bm3d2_basic_k16(...) BM3D2_BOUNDS k_bm3d2_basic_k16(__VA_ARGS__)
#define k_bm3d2_basic_k16_t(...) BM3D2_BOUNDS k_bm3d2_basic_k16_t(__VA_ARGS__)
#define k_bm3d2_basic_k8_a(...) BM3D2_BOUNDS k_bm3d2_basic_k8_a(__VA_ARGS__)
#define k_bm3d2_basic_k8_t_a(...) BM3D2_BOUNDS k_bm3d2_basic_k8_t_a(__VA_ARGS__)
#define k_bm3d2_basic_k16_a(...) BM3D2_BOUNDS k_bm3d2_basic_k16_a(__VA_ARGS__)
#define k_bm3d2_basic_k16_t_a(...) BM3D2_BOUNDS k_bm3d2_basic_k16_t_a(__VA_ARGS__)
#define k_bm3d2_basic_k8_s(...) BM3D2_BOUNDS k_bm3d2_basic_k8_s(__VA_ARGS__)
#define k_bm3d2_basic_k8_a_s(...) BM3D2_BOUNDS k_bm3d2_basic_k8_a_s(__VA_ARGS__)
#define k_bm3d2_basic_k8_t_s(...) BM3D2_BOUNDS k_bm3d2_basic_k8_t_s(__VA_ARGS__)
#define k_bm3d2_basic_k8_t_a_s(...) BM3D2_BOUNDS k_bm3d2_basic_k8_t_a_s(__VA_ARGS__)
#define k_bm3d2_basic_k16_s(...) BM3D2_BOUNDS k_bm3d2_basic_k16_s(__VA_ARGS__)
#define k_bm3d2_basic_k16_a_s(...) BM3D2_BOUNDS k_bm3d2_basic_k16_a_s(__VA_ARGS__)
#define k_bm3d2_basic_k16_t_s(...) BM3D2_BOUNDS k_bm3d2_basic_k16_t_s(__VA_ARGS__)
#define k_bm3d2_basic_k16_t_a_s(...) BM3D2_BOUNDS k_bm3d2_basic_k16_t_a_s(__VA_ARGS__)
