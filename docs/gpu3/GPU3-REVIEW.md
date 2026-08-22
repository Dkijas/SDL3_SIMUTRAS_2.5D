# GPU3 — technical review notes (Demo 4)

This branch exists so the GPU renderer currently under validation can be
inspected and built from source. It is a **technical review branch**, not an
upstream merge proposal, not a release, and not a replacement for the earlier
demo history on `main`.

- **Base:** Simutrans Standard SVN **r12194** (queried live; the Git mirror
  commit `ce3f3071834ac3002937385a21172b5532f341c0` was proven to be that
  revision by comparing all 2,142 files against a pristine SVN checkout)
- **Review branch:** `review/gpu3-demo4-r12194`
- **Previous review branch:** `review/gpu3-cut03-r12174` (tag `demo-3`)
- Related documents: [GPU3-BUILD.md](GPU3-BUILD.md),
  [GPU3-VALIDATION.md](GPU3-VALIDATION.md),
  [GPU3-KNOWN-LIMITATIONS.md](GPU3-KNOWN-LIMITATIONS.md)

## Architecture in one page

The simulation and all game logic stay on the CPU. The renderer replaces the
pixel work only:

    Simutrans draw calls (simgraph API)
        -> GPU3 command list (ordering, clip, dependency tracking)
        -> sprite/text atlas and caches
        -> SDL_GPU
        -> Direct3D 12 or Vulkan

- **No direct Vulkan/OpenGL/D3D API use inside Simutrans.** SDL_GPU owns the
  backend; the renderer speaks SDL_GPU only. One HLSL shader source set is
  compiled offline to DXIL and SPIR-V (see GPU3-BUILD.md).
- **The existing SDL2/software path is retained unchanged.** The SDL3 backend
  (`src/simutrans/sys/simsys_s3.cc`) can also run the classic software
  renderer, which is the comparison oracle for all pixel-identity claims.
- **Zoom:** the existing CPU-compatible rezoom kernel from trunk produces each
  zoom level's pixel data; a lazy per-level GPU atlas caches it; drawing is
  then 1:1 on the GPU. This keeps zoomed output identical to the software
  renderer instead of approximating it with GPU filtering.
- The renderer aims for **byte-identical output** with the software renderer
  and is validated frame-by-frame against it (see GPU3-VALIDATION.md).

## What changed since Demo 3

### 1. The base moved from r12174 to r12194

Twenty upstream revisions were inherited. The audit is deliberate rather than
implied:

- Files upstream changed: 36. Files this branch changes: 53 (32 of them new).
  **The intersection is three files.**
- Those three were reviewed three ways (old base, live upstream, candidate).
  In all three the renderer's divergence is **purely additive**: zero upstream
  lines removed.
- Every file this branch does *not* touch was compared against a pristine SVN
  r12194 checkout: **2,088 files, zero differences**, and **zero** files
  present upstream but missing here.
- `git range-diff` over the 99 renderer commits before and after the rebase:
  **99 of 99 identical**, nothing adapted, nothing dropped.

One overlap deserved real attention rather than a clean-rebase shrug.
r12179 changed *how* mouse-wheel zoom picks its anchor tile, and this branch
had put an environment-gated input probe **inside that same block**. Git
applied both without complaint — which is exactly the case where a semantic
change can quietly disappear. It did not: the narrowed condition and the new
`get_new_cursor_position` call are intact, and the probe now reports the
corrected values.

### 2. First-use sprite uploads no longer cost one submit and one fence each

The expensive part of a cold frame was not moving pixels. It was doing the
same nine-step transfer dance once per new sprite: create a transfer buffer,
map, copy, unmap, acquire a command buffer, record a copy pass, submit, block
on a fence, destroy.

At the most zoomed-out level of a dense city that was **884 command buffers
and 884 blocking fence waits to move 88 KiB in total** — and the per-sprite
cost stayed flat at 0.5–0.65 ms while the bytes per sprite fell by a factor of
98 between zoom levels. A cost that ignores volume that completely is a cost
per *operation*.

The drained uploads now share one staging buffer, one copy pass with N
regions, one submit and one fence. The single wait keeps exactly the guarantee
the many waits gave: when the drain returns, every one of those texels is on
the GPU, so the replay that follows cannot reference an entry whose pixels
have not landed.

The change is 138 lines of code in one file.

Measured on the heavy cold test (dense city at night, most zoomed-out level):

| | before | after |
|---|---|---|
| Vulkan | 532.5 ms | **124.4 ms** |
| Direct3D 12 | 598.0 ms | **196.6 ms** |
| submits / fences | 884 | **82** |

All ten zoom levels improved, eight of them by more than 85%.

The 82 remaining submits are not a vague residue. On every level they
decompose exactly as `1 batch + owner in-place uploads + non-sprite uploads`.

### 3. Wider exactness validation

The pixel-identity claim now covers ten zoom levels rather than one, five
sprite-atlas sizes (1 to 31 atlas pages), 1/3/6/12 producer threads, and both
GPU backends: **58 runs, 580 comparisons, zero differing pixels**, plus an
atlas-content oracle at **2,914,320 checks, zero mismatches**.

## What this is not

- **Not faster than the software renderer.** In these benchmarks the GPU path
  is still several times slower, cold and warm. Demo 4 removes one specific
  barrier; it does not make the renderer competitive.
- **Not a steady-state improvement.** In the warm frame the changed code does
  not execute at all: zero admissions, zero uploads, zero fences. The measured
  warm delta is within the session noise floor, which was measured
  independently at ±3.7% on the software renderer.
- **Not upstream-ready.** See GPU3-KNOWN-LIMITATIONS.md.

## Open question for the maintainer, unchanged since Demo 3

The exact compositing path can require thousands of framebuffer snapshot
interruptions per frame on highly translucent scenes. Conventional GPU
blending would be far cheaper there, but it would not be the historical
integer composition, and the byte-identity property is what makes this
renderer verifiable at all.

That trade is a project decision, not an implementation detail, and it is
still deliberately not decided here.
