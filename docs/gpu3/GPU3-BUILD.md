# GPU3 — building this branch

Two Windows configurations passed full builds on this exact source. **Linux
does not build on this branch** — see the Linux section. Only what is described
here has been validated.

Two build directories are used deliberately and they are not
interchangeable. The **shipped** executable is built with no extra flags. A
second directory adds `-DQ12_ZOOM_TRACE -DQ16A_CAPTURE`, which compiles in the
frame-capture harness used to compare pixels against the software renderer.
Running the validation harness against a build without those flags does not
fail loudly - it simply never engages, and the run produces nothing. If a
capture run yields no output, check the flags before anything else.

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
cannot silently resolve against a different SDL installation).

Check this every time you create a build directory, because getting it wrong
does not produce a warning - it produces an access violation under Direct3D 12:

    grep '^SDL3_VERSION' build-*/CMakeCache.txt     # must say 3.4.14

Validated with gcc 16.1.0 and CMake 4.4.0 (msys2 mingw64).

## Linux — does NOT build on this branch

Demo 3 built and ran on Linux (WSL2/WSLg, gcc 15, Ninja, SDL 3.4.14 from
source). **This branch does not.** Configuration succeeds; the build stops at

    src/simutrans/display/simgraph_gpu3.cc:4393:
    error: 'RtlCaptureStackBackTrace' was not declared in this scope

The declaration of that Windows API is inside `#ifdef _WIN32`; the call site is
not. It sits in a research clip-log path that is switched on by an environment
variable at run time, which does not help the compiler.

It is a missing guard, not a design problem, and it is the first item on the
next cycle's list. Until it is fixed, no Linux claim is made for this branch:
the test-suite and pixel-parity results quoted for Demo 3 have **not** been
re-measured here.

Note also that the Linux build path selects the no-sound implementation, as
before.

## Running

Renderer selection is by environment variable:

    SIMUTRANS_RENDERER=gpu3
    SIMUTRANS_GPU3_DRIVER=vulkan       # or: direct3d12

Unset `SIMUTRANS_RENDERER` (or set anything else) to get the classic software
renderer from the same executable, which is the comparison baseline. The
validated command schedulers/frame paths are the build defaults on this
branch. `tools/gpu3-preview/` contains the launcher scripts used for the
Windows preview package, which encode the exact tested configuration.
