# Simutrans SDL3 / SDL_GPU demonstration

This repository is an **experimental demonstration** of an SDL3 platform
backend and an SDL_GPU renderer (Direct3D 12 / Vulkan) for Simutrans
Standard.

It is based on official Simutrans trunk **SVN r12171** with the SDL3 work
applied on top. It is **not** an official Simutrans release, **not** an
upstream-approved patch, and **not** production-supported. Its purpose is to
let a reviewer clone, build, run and inspect the work independently.

The original Simutrans README is preserved unchanged as
[README.upstream.md](README.upstream.md).

## What is demonstrated

- **SDL3 platform backend** (`BACKEND=sdl3`): window, events, cursors, and
  the existing software renderer drawing into an SDL3 texture. SDL2, GDI and
  headless backends are untouched; SDL2 and SDL3 are never compiled into the
  same binary.
- **GPU renderer** (`SIMUTRANS_RENDERER=gpu3`, SDL3 builds only): the
  simulation stays on the CPU; drawing is reimplemented on top of SDL_GPU and
  executed by Direct3D 12 or Vulkan. On the validated scene (tutorial64,
  1024x768, zoom 1:1) software, D3D12 and Vulkan produce the identical
  786,432 pixels.
- **Coexistence**: the same tree builds and passes the full automated test
  suite (286/286) with `BACKEND=sdl2` and with `BACKEND=sdl3`.

See [TESTING.md](TESTING.md) for exactly what was verified, how, and what was
not. See [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md) before forming an
opinion from a quick play session — zoom, among other things, is 1:1 only.

## Quick start (Windows, the tested platform)

1. Install dependencies and build — see [BUILDING.md](BUILDING.md). Short
   version, from an MSYS2 MinGW64 shell:

   ```
   cmake -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release -DSIMUTRANS_BACKEND=sdl3
   cmake --build build -j 12
   ```

2. Install a pakset. The demonstration was validated with **pak64**; place it
   at `simutrans/pak/` (download from https://www.simutrans.com/ or copy from
   an existing installation). Paksets are not part of this repository.

3. Run one of the launchers in the repository root:

   | Launcher | Renderer |
   | --- | --- |
   | `run-software.bat` | existing software renderer (reference) |
   | `run-d3d12.bat` | GPU renderer on Direct3D 12 |
   | `run-vulkan.bat` | GPU renderer on Vulkan |

   Each writes a log (`simu-<backend>.log`) next to itself; the log is the
   only place that says which device and backend were actually used. To load
   the validated savegame directly: `run-d3d12.bat tutorial64.sve`
   (`simutrans/save/tutorial64.sve` is included).

If a GPU backend cannot be created the game stops with a clear error instead
of silently switching to software; this is deliberate.

## Renderer selection

Renderer selection is currently by environment variable (a research-stage
interface; a production cut would use a command-line flag or settings):

- `SIMUTRANS_RENDERER` = `software` (default) or `gpu3`
- `SIMUTRANS_GPU3_DRIVER` = `direct3d12` or `vulkan`
- `SIMUTRANS_GPU3_SHADERS` = directory with the compiled shader blobs
  (the launchers point it at `src/simutrans/display/shaders/compiled/`,
  which is committed in this repository)

## Relationship to upstream

This repository is a demonstration, deliberately larger than what would be
proposed for upstream review. The suggested upstream path is progressive:
the first cut would be the SDL3 platform backend alone (existing software
renderer, no GPU code, SDL3 optional and never default), each further cut
independently reviewable. Cloning or building this demo implies no acceptance
of any of it.

The source code still carries research instrumentation (pixel-comparison
witnesses, counters, negative-control hooks) and internal experiment IDs
(`Q16`…`Q31`) in comments. These would be removed for any upstream
submission; they are left in here because this tree is exactly the one the
validation evidence was produced from.

## Documentation

| File | Content |
| --- | --- |
| [BUILDING.md](BUILDING.md) | dependencies, build commands, per-platform status |
| [ARCHITECTURE.md](ARCHITECTURE.md) | components, boundaries, threading, shader pipeline |
| [TESTING.md](TESTING.md) | what is verified, commands, current vs. previous evidence |
| [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md) | honest list of gaps and open issues |
| [UPSTREAM_BASELINE.md](UPSTREAM_BASELINE.md) | exact baseline, toolchain and validation record |

## License

Simutrans is licensed under the Artistic License (see
[LICENSE.txt](LICENSE.txt)); the changes in this repository are offered under
the same terms. All upstream copyright and attribution files are preserved
unchanged.
