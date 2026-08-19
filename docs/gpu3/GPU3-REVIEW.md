# GPU3 — technical review notes

This branch exists so the GPU renderer currently under validation can be
inspected and built from source. It is a **technical review branch**, not an
upstream merge proposal, not a release, and not a replacement for the earlier
demo history on `main`.

- **Base:** Simutrans Standard SVN **r12174**
- **Review branch:** `review/gpu3-cut03-r12174`
- **Validated code HEAD (before this documentation commit):**
  `8574817c326f22bf5b2e05177c9176fbd01c3556`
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

## What the CUT-03 hardening pass changed

Three fixes, each from a defect reproduced first:

**A. Image-proc recursion (crash fix).** Opening an object-info window that
draws an alpha-masked image at 1:1 zoom caused a real stack overflow
(0xC00000FD), reproduced on both Vulkan and Direct3D 12. Cause: the GPU
base-image wrappers delegated through the interchangeable image-proc function
pointers, which in GUI mode point back at the same wrapper. Fix: direct calls
matching trunk's own call shape, applied to both the alpha wrapper and its
latent `_blend` twin.

**B. Ticker scroll (`move_scroll_band`).** The only renderer callback known to
be exercised by every game session was still a stub, leaving ticker text
unreadable. Now implemented as an ordered band scroll (fence, then
target→scratch→target copy passes). Validated byte-identical to the software
renderer over 24 consecutive ticker frames on both GPU backends.

**C. Graph tint (`draw_stretch_map_blend`).** Restores the color tinting of
chart buttons (132 calls per finance window). A **known deterministic
residual** remains: 4,591 pixels differ from the software renderer in the
specific reproducer, related to stale-snapshot/compositing semantics. This
path is **not** claimed pixel-exact (see GPU3-KNOWN-LIMITATIONS.md).

## Callback coverage

Census of the 86 renderer entry points: **72 implemented, 13 minimal,
1 stub**. The remaining stub is `draw_signal_direction`, reachable only
through the off-by-default reservation display (`show_reservations`); it is
documented, not hidden.

## R1 / R1b (pixel identity vs. nondeterminism)

- **R1 is closed:** software, Direct3D 12 and Vulkan produce byte-identical
  frames on the validated scenes at zoom levels L0–L7.
- **R1b is characterized, not fixed:** at the two most zoomed-out levels
  (L8/L9) GPU runs show small per-run nondeterminism (0.002–0.12% of the
  frame; repeated runs can differ in fully disjoint pixel subsets; also
  reproduced under Linux llvmpipe; the software renderer is deterministic).
  The causal control: with `-threads 1`, Direct3D 12 becomes byte-identical
  to software at L8 and fully deterministic at L9. Conclusion: the variance
  comes from producer-thread chunk opening/order during parallel frame
  preparation. A deterministic-replay fix exists on paper but reorders global
  composition, so it belongs with the R3 decision below and was deliberately
  **not** applied.

## R3 — the open question for the maintainer

This is the key semantic decision the renderer needs before further
optimization work:

The current exact path preserves the historical integer compositing semantics
of the software renderer, which on pathological scenes (highly translucent,
heavily zoomed) can require thousands of framebuffer snapshot interruptions
per frame. Switching those cases to conventional GPU blending would improve
throughput substantially, but would no longer guarantee exact historical
integer composition. The R1b ordering work above touches this same semantic
area, which is why no unilateral optimization or fix was made on either.

**Question:** should GPU3 preserve exact historical compositing semantics
wherever possible, or is visually comparable conventional GPU blending
acceptable for these cases?

## R4 — SDL_GPU Direct3D 12 issue (upstream SDL, not this renderer)

There is a known descriptor-heap overflow in SDL_GPU's D3D12 backend with
affected SDL builds. It is an SDL issue, not a Simutrans renderer defect, and
this source branch contains **no** Simutrans-side workaround for it. D3D12
validation runs used a locally patched SDL where required; Vulkan and the
software renderer are unaffected. The branch does contain one related build
fix: the CMake link setup pins the SDL library directories explicitly so the
build cannot silently link a different SDL installation than the one it was
configured with. Details in GPU3-KNOWN-LIMITATIONS.md and GPU3-BUILD.md.
