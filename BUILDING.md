# Building

## Tested environment

Everything in TESTING.md marked "currently verified" was produced with:

| Component | Version |
| --- | --- |
| OS | Windows 11 Pro (build 26200), x64 |
| Toolchain | MSYS2 MinGW64, GCC 16.1.0 |
| CMake | 4.4.0, generator "MinGW Makefiles" |
| SDL3 | 3.4.12 (MSYS2 package `mingw-w64-x86_64-sdl3`) |
| SDL2 | MSYS2 package `mingw-w64-x86_64-SDL2` (for the comparison build) |
| GPU | AMD Radeon 780M (Direct3D 12 and Vulkan) |

Other configurations may well work; they have not been exercised here.

## Dependencies (MSYS2)

From an **MSYS2 MinGW64** shell:

```
pacman -S --needed \
  mingw-w64-x86_64-gcc mingw-w64-x86_64-cmake mingw-w64-x86_64-make \
  mingw-w64-x86_64-sdl3 mingw-w64-x86_64-SDL2 \
  mingw-w64-x86_64-freetype mingw-w64-x86_64-libpng mingw-w64-x86_64-zlib \
  mingw-w64-x86_64-bzip2 mingw-w64-x86_64-zstd mingw-w64-x86_64-miniupnpc
```

## Build (CMake, the verified path)

SDL3 backend (platform layer + software renderer + GPU renderer):

```
cmake -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release -DSIMUTRANS_BACKEND=sdl3
cmake --build build -j 12
```

The executable is `build/simutrans/simutrans.exe`.

SDL2 comparison build from the same tree (no GPU renderer — the GPU code is
only compiled for `sdl3`):

```
cmake -B build-sdl2 -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release -DSIMUTRANS_BACKEND=sdl2
cmake --build build-sdl2 -j 12
```

`sdl3` is never selected automatically: without an explicit
`-DSIMUTRANS_BACKEND=sdl3` the build behaves exactly as upstream trunk.

## Shaders

The GPU renderer loads compiled shader blobs at start-up (`.dxil` for
Direct3D 12, `.spv` for Vulkan) and verifies each against the SHA-256
manifest in `src/simutrans/display/gpu3_shader_manifest.h` before use; a
mismatch is a hard error, not a warning.

The 20 blobs are **committed** at `src/simutrans/display/shaders/compiled/`,
so no shader toolchain is needed to build or run. They were produced from the
committed HLSL sources with DirectXShaderCompiler (dxc); the exact compiler
version and command line are recorded in the manifest header. To modify a
shader, rebuild blobs and manifest together with
`src/simutrans/display/shaders/compile-shaders.sh` (requires dxc).

## Running

Use the launchers in the repository root (`run-software.bat`,
`run-d3d12.bat`, `run-vulkan.bat`); they set the renderer environment,
point `SIMUTRANS_GPU3_SHADERS` at the committed blobs, and write a log next
to themselves. A pakset must be installed at `simutrans/pak/` first (pak64
is what was validated; not included — see README.md).

## Other build paths (present, not exercised here)

- **Makefile**: the classic build has an `sdl3` backend block. It was
  source-reviewed; the validated builds used CMake. On Linux/macOS the
  Makefile currently pairs `BACKEND=sdl3` with `no_sound` (sound is native
  per platform: XAudio2 on Windows) — a known production gap, not an
  oversight.
- **MSVC**: `Simutrans-SDL3.vcxproj` and a solution entry exist and
  `vcpkg.json` lists `sdl3`, but the MSVC path has **not** been built or
  tested in this validation. Treat it as a starting point, not a claim.
- **Linux**: build-system support is present and the platform code is
  believed portable, but **no Linux build or run has been executed** for
  this demonstration. No sound backend is selected for SDL3 builds there.
- **macOS**: the GPU path cannot start — there is no Metal shader output
  (SDL_GPU on macOS wants MSL). The SDL3 platform layer itself is untested
  on macOS.
