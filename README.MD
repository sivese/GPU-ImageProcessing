# GPU Gaussian Blur — CUDA NPP

Batch Gaussian blur processor using **NVIDIA NPP** (`nppiFilterGauss_8u_C3R`).  
Processes hundreds of images entirely on the GPU.

---

## Requirements

| Component | Version |
|-----------|---------|
| Windows 10/11 (x64) | — |
| Visual Studio 2019 or 2022 | MSVC (`cl.exe`) |
| CUDA Toolkit | 11.x or 12.x |
| FreeImage | 3.18+ (Win64 DLL) |

---

## FreeImage Setup

1. Download the **Win64 DLL** from https://freeimage.sourceforge.io/download.html  
2. Unzip and place files under `FreeImage/` next to the `Makefile`:

```
gpu_blur/
├── FreeImage/
│   ├── include/
│   │   └── FreeImage.h
│   ├── lib/
│   │   └── FreeImage.lib
│   └── bin/
│       └── FreeImage.dll
├── Makefile
└── src/
    └── main.cpp
```

> To use a different location, pass `FREEIMAGE_ROOT=C:\path\to\FreeImage` to nmake.

---

## Build

Open **Developer Command Prompt for VS** (or run `vcvars64.bat`), then:

```bat
nmake
```

The executable is placed at `bin\gpu_blur.exe` and `FreeImage.dll` is copied there automatically.

### Override paths if needed

```bat
nmake CUDA_PATH="C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4" ^
      FREEIMAGE_ROOT=C:\FreeImage
```

### Clean

```bat
nmake clean
```

---

## Usage

```
bin\gpu_blur.exe [input_dir] [output_dir]
```

| Argument | Default | Description |
|----------|---------|-------------|
| `input_dir` | `input` | Directory containing input images |
| `output_dir` | `output` | Directory where blurred images are saved |

**Example:**

```bat
bin\gpu_blur.exe input output
```

Or use the shorthand make target:

```bat
nmake run
```

- Supported input formats: `.jpg` `.jpeg` `.png` `.bmp` `.tif` `.tiff`
- Output is always saved as **PNG** (lossless)
- Blur kernel: **5×5 Gaussian** (`NPP_MASK_SIZE_5_X_5`)

---

## Sample Output

```
GPU: NVIDIA GeForce RTX 3070  (compute 8.6)
Found 500 image(s) in input
[1/500] img_0001.jpg -> img_0001.png  (256x256)
[2/500] img_0002.jpg -> img_0002.png  (256x256)
...
Done. Processed 500/500 image(s) in 3.42s  (avg 0.00684s/image)
```

---

## Project Structure

```
gpu_blur/
├── Makefile            # NMake build script (MSVC + CUDA)
├── README.md
├── src/
│   └── main.cpp        # CUDA NPP Gaussian blur pipeline
├── input/              # Place input images here
└── output/             # Blurred results appear here
```

---

## How It Works

1. **FreeImage** loads each image from disk and converts it to 24-bit BGR.
2. Pixel data is uploaded to GPU memory via `cudaMemcpy2D` into an NPP-aligned buffer.
3. **`nppiFilterGauss_8u_C3R`** applies a 5×5 Gaussian blur entirely on the GPU.
4. Result is downloaded back to host memory and saved as PNG via FreeImage.

---

## License

MIT
