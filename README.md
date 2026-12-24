# Fractal Image Compression (C++20 / CMake / Qt6)

A C++20 implementation of Fractal Image Compression (PIFS) with a Qt6 Widgets GUI, built around the space-for-time design from your Notion notes:

- Precomputes downsampled domain blocks with their DC means and squared norms. The CPU search stores each domain once in interleaved 16-domain SIMD panels and applies the 8 dihedral ($D_4$) symmetries to range blocks (runtime AVX2+FMA, with a portable fallback).
- Multi-threaded CPU encoding and decoding via `std::thread`, with progress reporting and cancellation for encoding.
- Qt6 desktop GUI (`fic_gui`) for loading images, configuring parameters, running encode/decode asynchronously, visualizing each reconstruction iteration with an adjustable pause delay (`Delay` / `Replay`), inspecting PSNR & timings, and saving/loading `.fic` files.
- Supports common image formats via installed Qt6 image plugins (PNG, JPEG, TIFF, BMP, WebP, GIF, Netpbm, AVIF/HEIF, camera RAW via `kimg_raw`, etc.) as well as headerless 8-bit `.raw` / `.bin` pixel data.
- Supports grayscale, planar RGB, and chroma-subsampled BT.601 YCbCr 4:2:0 color images through a unified multi-channel codec API.
- Serializes eligible encodings to quantized bit-packed `.fic` v4 (dynamic domain-index bit widths, 3-bit symmetry, 6-bit scale, 8-bit offset) with backward-compatible `.fic` v1/v2/v3 loading and fallback. Quadtree images use `.fic` v5, which stores exactly what the encoder returned. Note: in-memory `decode()` uses unquantized float transforms while `serializedSizeBytes()` reports the quantized v4 size when eligible.
- Lightweight CLI (`fic_cli`) for quick testing and benchmarking.

See [doc/Tech.html](doc/Tech.html) for the technical log of improvements, issues, and decisions (Traditional Chinese).

## Build

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

## Run

GUI:
```bash
# macOS (App Bundle — double-click in Finder without opening Terminal)
open ./build/fic_gui.app
# or run the binary directly
./build/fic_gui.app/Contents/MacOS/fic_gui

# Linux / Windows
./build/fic_gui
```

CLI:
```bash
./build/fic_cli [options] <input_image> <output_image> [range_size=4] [domain_step=4] [decode_iters=10]
./build/fic_cli [options] --raw <WxHxC> <input.raw> <output_image> [range_size=4] [domain_step=4] [decode_iters=10]
```

`--search` (GUI: Search) selects how domains are searched. Every strategy except `exhaustive` runs on the CPU:

| Strategy | Quality | Notes |
| --- | --- | --- |
| `exhaustive` | Best | Default; also runs on Metal, Accelerate, CUDA, and oneMKL |
| `norm-pruned` | Same as exhaustive | Stops once the remaining domains have too little contrast to win |
| `fisher` | About -0.3 dB | Only compares blocks with the same quadrant brightness order |
| `fast` | Under -0.1 dB | Like `fisher`, but also tries one near-tie order; `--fast` is a shorthand |
| `kd-tree` | -0.1 to -0.3 dB | Nearest-neighbor search; fastest with small domain steps (1 or 2) |

`--partition quadtree` (GUI: Partition) uses large range blocks where they fit well and splits the others down to `range_size`. It runs on the CPU with any search strategy and is saved as `.fic` v5:

- `--max-range <size>`: largest block, `range_size` times a power of 2 (default 16)
- `--tolerance <rms>`: split blocks with a higher RMS error (default 8); lower means better quality and larger files

`--deblock` (GUI: Deblock) smooths the seams of blocks of 8 x 8 and larger after decoding. It does not change the `.fic` file. `--save-fic <path>` writes the compressed file.

```bash
./build/fic_cli --partition quadtree --search kd-tree --deblock --save-fic lena.fic images/lena.png out.png
```

## Next Steps

- Add an optional OpenCL/Vulkan GPU backend for the 1D `DomainPool` dot-product search.
- Add entropy coding (e.g., Huffman/range coding) on top of the `.fic` v4 and v5 bitstreams.
- Run quadtree partitioning and the kd-tree search on the GPU.
