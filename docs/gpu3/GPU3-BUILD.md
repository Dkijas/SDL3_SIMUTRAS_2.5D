# GPU3 — building this branch

Two Windows configurations passed full builds on this exact source, plus a
Linux build. Only what is described here has been validated.

## Dependencies

- **SDL 3.4.14** built **with the Vulkan feature enabled**. The vcpkg
  manifest in this branch already requests it
  (`{ "name": "sdl3", "features": [ "vulkan" ] }` in `vcpkg.json`).
- SDL2 remains a dependency of the classic backend; both are listed in the
  manifest.
- Everything else is the usual Simutrans dependency set (freetype, zlib,
  zstd, miniupnpc, ...).

## Shaders (one-time step to run the GPU renderer)

Compiled shader blobs are **build artefacts and are not committed** (see the
note in `.gitignore`). What is committed is
`src/simutrans/display/gpu3_shader_manifest.h`: the renderer hashes each blob
it loads and refuses to build a pipeline on a mismatch, so a blob cannot be
quietly replaced.

To produce the blobs:

    cd src/simutrans/display/shaders
    ./compile-shaders.sh            # needs DXC; set DXC=/path/to/dxc if not on PATH

This emits one `.dxil` (Direct3D 12) and one `.spv` (Vulkan) per shader from
a **single HLSL source** — the two backends never diverge in shader source —
and regenerates the manifest. DXC is only needed when shaders change; the
blobs are otherwise reusable, and SPIR-V is platform-independent (the Linux
build reuses the same `.spv` files).

At runtime the renderer loads the blobs from the directory named by the
`SIMUTRANS_GPU3_SHADERS` environment variable, defaulting to `shaders/`
relative to the working directory.

## MSVC (Visual Studio 2022)

- Open `Simutrans.sln`, build **Simutrans-SDL3**, x64 Release.
- Dependencies via the vcpkg manifest: `sdl3[core,vulkan]` as
  `x64-windows-static`, version 3.4.14.
- Notes already encoded in the project files: each project pins its own SDL
  static library, and the return-address intrinsic is spelled portably (no
  `__builtin_return_address` on MSVC paths). The build fails without these,
  and does not with them.

## MinGW (msys2, CMake)

    cmake -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release \
          -DSIMUTRANS_BACKEND=sdl3 -DMSG_LEVEL=3 <source-dir>
    cmake --build . -j

with `PKG_CONFIG_PATH` pointing at an SDL3 3.4.14 installation prefix (static
link; the CMake setup pins the SDL library directories explicitly so the link
cannot silently resolve against a different SDL installation). Validated with
gcc 16 (msys2 mingw64).

## Linux (validated under WSL2/WSLg, gcc 15, Ninja)

    cmake -G Ninja -DCMAKE_BUILD_TYPE=Release -DSIMUTRANS_BACKEND=sdl3 <source-dir>
    ninja

with SDL 3.4.14 built from the release source and `PKG_CONFIG_PATH` pointing
at its prefix. Note: this configuration builds without sound
(`no_sound.cc` is selected for the SDL3 backend on non-Windows/Apple), and
the validated Vulkan runtime was llvmpipe — see GPU3-KNOWN-LIMITATIONS.md.

## Running

Renderer selection is by environment variable:

    SIMUTRANS_RENDERER=gpu3
    SIMUTRANS_GPU3_DRIVER=vulkan       # or: direct3d12

Unset `SIMUTRANS_RENDERER` (or set anything else) to get the classic software
renderer from the same executable, which is the comparison baseline. The
validated command schedulers/frame paths are the build defaults on this
branch. `tools/gpu3-preview/` contains the launcher scripts used for the
Windows preview package, which encode the exact tested configuration.
