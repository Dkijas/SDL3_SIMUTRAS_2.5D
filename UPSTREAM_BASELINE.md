# Upstream baseline and validation record

This file pins down exactly what this repository was built from and what was
executed against it, so that a reviewer knows precisely what they are
compiling.

## Baseline

| Item | Value |
| --- | --- |
| Upstream | Simutrans Standard trunk, `svn://servers.simutrans.org/simutrans/trunk` |
| SVN revision | **r12171** (last change 2026-08-17, script API convoy-state predicates) |
| Git mirror equivalent | `5980c1925` (github.com/simutrans/simutrans, master) |
| Baseline queried live | 2026-08-17 (`svn info` against the official server) |
| SDL3 | 3.4.12 |
| Repository layout | commit 1 = byte-identical import of the r12171 tree; commit 2 = the SDL3/GPU work (43 files, +25,353/−2 lines); later commits = committed shader blobs, documentation, launchers |

The SDL3 work was originally developed against trunk r12138 and rebased onto
r12171 in an isolated experiment: 56/56 commits applied, zero conflicts, no
semantic resolution needed. This repository's history intentionally does not
carry those 56 research commits; it presents the result as one reviewable
change on top of the baseline.

## Toolchain used for validation

| Component | Version |
| --- | --- |
| OS | Windows 11 Pro (build 26200), x64 |
| Compiler | GCC 16.1.0 (MSYS2 MinGW64) |
| CMake | 4.4.0, "MinGW Makefiles" |
| SDL3 | 3.4.12 (`mingw-w64-x86_64-sdl3`) |
| GPU | AMD Radeon 780M (D3D12 and Vulkan) |
| Pakset | pak64 (installed separately, see README.md) |

## Build commands

```
cmake -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release -DSIMUTRANS_BACKEND=sdl3
cmake --build build -j 12

cmake -B build-sdl2 -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release -DSIMUTRANS_BACKEND=sdl2
cmake --build build-sdl2 -j 12
```

## Validation record (this repository, fresh clone)

The record below was produced from a **fresh clone** of this repository in an
empty directory, following BUILDING.md, with pak64 installed as documented —
not from the development tree.

*(recorded in the final validation commit of this repository)*

## Renderer paths tested

- SDL3 + software renderer (reference)
- SDL3 + GPU renderer, Direct3D 12
- SDL3 + GPU renderer, Vulkan
- SDL2 build of the same tree (regression comparison)

## Known gaps

See KNOWN_LIMITATIONS.md — in particular: zoom 1:1 only, one pixel-verified
scene, Linux not executed, macOS GPU unsupported, high-DPI only at scale
1.00, MSVC untested, R16_UNORM capability check missing.
