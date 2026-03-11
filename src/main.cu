#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION

#include "stb_image.h"
#include "stb_image_write.h"

#include <iostream>
#include <filesystem>
#include <vector>
#include <string>
#include <chrono>
#include <algorithm>
#include <cstring>

#include <cuda_runtime.h>
#include <nppi.h>
#include <nppi_filtering_functions.h>

namespace fs = std::filesystem;

// ─────────────────────────────────────────────
// Error check helpers
// ─────────────────────────────────────────────
#define CUDA_CHECK(call)                                                    \
    do {                                                                    \
        cudaError_t err = (call);                                           \
        if (err != cudaSuccess) {                                           \
            std::cerr << "[CUDA ERROR] " << cudaGetErrorString(err)         \
                      << "  at " << __FILE__ << ":" << __LINE__ << "\n";   \
            std::exit(EXIT_FAILURE);                                        \
        }                                                                   \
    } while (0)

#define NPP_CHECK(call)                                                     \
    do {                                                                    \
        NppStatus st = (call);                                              \
        if (st != NPP_SUCCESS) {                                            \
            std::cerr << "[NPP ERROR] code=" << st                         \
                      << "  at " << __FILE__ << ":" << __LINE__ << "\n";   \
            std::exit(EXIT_FAILURE);                                        \
        }                                                                   \
    } while (0)

// ─────────────────────────────────────────────
// Host image (tight RGB, no padding)
// ─────────────────────────────────────────────
struct HostImage {
    std::vector<Npp8u> data;
    int width    = 0;
    int height   = 0;
    int channels = 0; // always forced to 3 (RGB)
};

// ─────────────────────────────────────────────
// Load via stb_image → HostImage (RGB, 3ch)
// ─────────────────────────────────────────────
bool loadImage(const std::string& path, HostImage& img)
{
    int w, h, ch;
    unsigned char* pixels = stbi_load(path.c_str(), &w, &h, &ch, 3);
    if (!pixels) {
        std::cerr << "[WARN] stbi_load failed: " << stbi_failure_reason() << "\n";
        return false;
    }

    img.width    = w;
    img.height   = h;
    img.channels = 3;
    img.data.assign(pixels, pixels + w * h * 3);

    stbi_image_free(pixels);
    return true;
}

// ─────────────────────────────────────────────
// Save via stb_image_write (PNG)
// ─────────────────────────────────────────────
bool saveImage(const std::string& path, const HostImage& img)
{
    int ok = stbi_write_png(
        path.c_str(),
        img.width, img.height, img.channels,
        img.data.data(),
        img.width * img.channels // stride in bytes
    );
    return ok != 0;
}

// ─────────────────────────────────────────────
// GPU Gaussian Blur via NPP (3-channel RGB)
// CUDA 13.1+: use _Ctx version with NppStreamContext
// ─────────────────────────────────────────────
void gaussianBlurGPU(const HostImage& src, HostImage& dst,
                     NppiMaskSize maskSize, NppStreamContext& nppCtx)
{
    dst.width    = src.width;
    dst.height   = src.height;
    dst.channels = src.channels;
    dst.data.resize(src.data.size());

    int rowBytes = src.width * src.channels;

    // Allocate NPP-aligned device buffers
    int srcPitch = 0, dstPitch = 0;
    Npp8u* d_src = nppiMalloc_8u_C3(src.width, src.height, &srcPitch);
    Npp8u* d_dst = nppiMalloc_8u_C3(dst.width, dst.height, &dstPitch);

    if (!d_src || !d_dst) {
        std::cerr << "[ERROR] nppiMalloc failed\n";
        std::exit(EXIT_FAILURE);
    }

    // Upload: tight host rows → pitched device rows
    CUDA_CHECK(cudaMemcpy2D(
        d_src, srcPitch,
        src.data.data(), rowBytes,
        rowBytes, src.height,
        cudaMemcpyHostToDevice));

    NppiSize roi = { src.width, src.height };

    // 5x5 Gaussian blur on GPU (Ctx version required in CUDA 13.1+)
    NPP_CHECK(nppiFilterGauss_8u_C3R_Ctx(
        d_src, srcPitch,
        d_dst, dstPitch,
        roi, maskSize, nppCtx));

    // Download: pitched device rows → tight host rows
    CUDA_CHECK(cudaMemcpy2D(
        dst.data.data(), rowBytes,
        d_dst, dstPitch,
        rowBytes, dst.height,
        cudaMemcpyDeviceToHost));

    nppiFree(d_src);
    nppiFree(d_dst);
}

// ─────────────────────────────────────────────
// Collect image paths from directory
// ─────────────────────────────────────────────
std::vector<fs::path> collectImages(const fs::path& dir)
{
    static const std::vector<std::string> exts = {
        ".jpg", ".jpeg", ".png", ".bmp", ".tga"
    };
    std::vector<fs::path> result;
    for (auto& entry : fs::directory_iterator(dir)) {
        if (!entry.is_regular_file()) continue;
        std::string ext = entry.path().extension().string();
        for (auto& c : ext) c = static_cast<char>(std::tolower(c));
        for (auto& e : exts)
            if (ext == e) { result.push_back(entry.path()); break; }
    }
    std::sort(result.begin(), result.end());
    return result;
}

// ─────────────────────────────────────────────
// main
// ─────────────────────────────────────────────
int main(int argc, char* argv[])
{
    std::string inputDir  = (argc >= 2) ? argv[1] : "input";
    std::string outputDir = (argc >= 3) ? argv[2] : "output";

    // Print GPU info
    int deviceCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
    if (deviceCount == 0) {
        std::cerr << "[ERROR] No CUDA-capable device found.\n";
        return EXIT_FAILURE;
    }
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::cout << "GPU : " << prop.name
              << "  (compute " << prop.major << "." << prop.minor << ")\n";

    // Collect images
    auto images = collectImages(inputDir);
    if (images.empty()) {
        std::cerr << "[ERROR] No images found in: " << inputDir << "\n";
        return EXIT_FAILURE;
    }
    std::cout << "Found " << images.size() << " image(s) in " << inputDir << "\n\n";

    fs::create_directories(outputDir);

    // Initialize NppStreamContext manually (CUDA 13.1 compatible)
    NppStreamContext nppCtx;
    memset(&nppCtx, 0, sizeof(NppStreamContext));
    nppCtx.hStream = 0; // default stream
    CUDA_CHECK(cudaGetDevice(&nppCtx.nCudaDeviceId));
    CUDA_CHECK(cudaDeviceGetAttribute(&nppCtx.nMultiProcessorCount,
                                      cudaDevAttrMultiProcessorCount,
                                      nppCtx.nCudaDeviceId));
    CUDA_CHECK(cudaDeviceGetAttribute(&nppCtx.nMaxThreadsPerMultiProcessor,
                                      cudaDevAttrMaxThreadsPerMultiProcessor,
                                      nppCtx.nCudaDeviceId));
    CUDA_CHECK(cudaDeviceGetAttribute(&nppCtx.nMaxThreadsPerBlock,
                                      cudaDevAttrMaxThreadsPerBlock,
                                      nppCtx.nCudaDeviceId));
    int sharedMem = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&sharedMem,
                                      cudaDevAttrMaxSharedMemoryPerBlock,
                                      nppCtx.nCudaDeviceId));
    nppCtx.nSharedMemPerBlock = static_cast<size_t>(sharedMem);

    NppiMaskSize maskSize = NPP_MASK_SIZE_5_X_5;

    int processed = 0;
    auto t0 = std::chrono::high_resolution_clock::now();

    for (const auto& imgPath : images)
    {
        HostImage src, dst;

        if (!loadImage(imgPath.string(), src)) {
            std::cerr << "[WARN] Skipping: " << imgPath.filename() << "\n";
            continue;
        }

        gaussianBlurGPU(src, dst, maskSize, nppCtx);

        fs::path outPath = fs::path(outputDir) / imgPath.stem();
        outPath += "_blurred.png";

        if (!saveImage(outPath.string(), dst)) {
            std::cerr << "[WARN] Failed to save: " << outPath.filename() << "\n";
            continue;
        }

        ++processed;
        std::cout << "[" << processed << "/" << images.size() << "] "
                  << imgPath.filename().string()
                  << " -> " << outPath.filename().string()
                  << "  (" << src.width << "x" << src.height << ")\n";
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    double elapsed = std::chrono::duration<double>(t1 - t0).count();

    std::cout << "\nDone. " << processed << "/" << images.size()
              << " image(s) in " << elapsed << "s"
              << "  (avg " << (processed > 0 ? elapsed / processed : 0.0)
              << "s/image)\n";

    return EXIT_SUCCESS;
}
