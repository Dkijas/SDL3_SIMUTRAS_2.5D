# Architecture

## Overview

```
Simutrans core (simulation, GUI, tools — unchanged)
   │ gfx->callback(...)              86 function pointers
   ▼
simgraph_t dispatch (already in trunk)     sys/simsys.h  (dr_* contract)
   │ +1 enum value, #ifdef                    │
   ▼                                          ▼
simgraph_gpu3.cc  "adapter"               simsys_s3.cc  (SDL3 platform)
fonts, UTF-8 layout, palette,             window, events, cursors;
RLE decode, clipping, cache keys          software mode: CPU framebuffer
   │ own types, no SDL headers            GPU mode: window only
   ▼                                          │ dr_get_gpu_window() → void*
gpu3_command_list  (ordering, RAW/WAR/WAW)    │
gpu3_sprite_atlas  (shelf packing, no SDL)    │
   │ closed runs via callback                 │
   ▼                                          ▼
gpu3_renderer.cc — all SDL_GPU calls  ◄───────┘
device, swapchain, pipelines, textures, passes, present
   ▼
SDL_GPU → Direct3D 12 | Vulkan
```

## Components and ownership

| File | Role | SDL dependency |
| --- | --- | --- |
| `sys/simsys_s3.{cc,h}` | SDL3 platform backend: window, events, cursors, clipboard; in software mode also the framebuffer texture | SDL3 |
| `display/simgraph_gpu3.{cc,h}` | Adapter implementing the `simgraph_t` callbacks: font/UTF-8 layout, palette and player-colour processing, RLE sprite decode, clipping, cache keys. Produces logical drawing commands | none (own types only) |
| `display/gpu3_command_list.{cc,h}` | Orders logical commands; detects RAW/WAR/WAW hazards; closes runs and hands them to the renderer | none |
| `display/gpu3_sprite_atlas.{cc,h}` | Shelf-packing texture atlas bookkeeping | none |
| `display/gpu3_renderer.{cc,h}` | The only file that talks to SDL_GPU: device, swapchain, pipelines, buffers, textures, render passes, present | SDL3 (SDL_GPU) |
| `display/gpu3_shader_manifest.h` | Generated SHA-256 manifest binding HLSL sources to compiled blobs | none |
| `display/shaders/` | HLSL sources (single source per shader, one for both backends), compile script, committed compiled blobs | — |

Boundaries worth noting: no SDL header reaches the adapter or its callers;
the platform layer never draws in GPU mode (it only owns the window and
hands it over through one `void*` seam, `dr_get_gpu_window()`); SDL2 and
SDL3 are never compiled into the same binary — the backend selects exactly
one platform file.

## Renderer selection

`simmain.cc` reads `SIMUTRANS_RENDERER` (`software` | `gpu3`). A build
without the GPU renderer refuses `gpu3` with an explicit error rather than
silently falling back to software; a GPU-capable build that cannot create
the requested device also stops with an error. "No silent fallback" is a
design decision: a renderer that quietly becomes a different renderer makes
comparisons meaningless.

## Threading

Simutrans worker threads prepare logical rendering work; a **single
GPU-owner thread** performs all SDL_GPU calls. This matches the SDL_GPU
contract (command buffers must be acquired and used on the same thread;
window claims on the window's thread), and the renderer additionally
verifies ownership at runtime in debug instrumentation.

## Shader pipeline

One HLSL source per shader → DirectXShaderCompiler (dxc) → two artefacts
(DXIL for D3D12, SPIR-V for Vulkan). D3D12 and Vulkan cannot diverge in
shader source because there is only one source. At start-up every blob is
hashed and compared against `gpu3_shader_manifest.h`; the manifest also
records the hash of the HLSL each blob was built from, which catches the
reverse mistake (edited source, stale artefacts).

## Software renderer under SDL3

In `SIMUTRANS_RENDERER=software` the unchanged Simutrans software renderer
draws into a CPU framebuffer that `simsys_s3.cc` uploads to an SDL3
streaming texture. This is the reference picture the GPU renderer is
compared against.

## Research instrumentation (still present)

This tree is the one the validation evidence was produced from, so it still
contains research machinery that a production version would drop:

- pixel-witness instrumentation (including a block in `simgraph16.cc` and
  `display/q31_witness.h`) used for byte-exact frame comparison;
- negative-control hooks (deliberate fault injection to prove the detectors
  can fail), reachable only through development environment variables;
- counters and censuses; legacy alternative code paths.

Comments reference internal experiment IDs (`Q16`…`Q31`); they map to the
research log of the originating laboratory and are left in place so that
code and evidence stay traceable to each other.

## Palette duplication

The GPU adapter currently generates its palette/day-night tables with code
duplicated line-for-line from `simgraph16.cc` (deliberate, to guarantee
identical values). Extracting a shared generator is the obvious refactor for
any upstream integration.
