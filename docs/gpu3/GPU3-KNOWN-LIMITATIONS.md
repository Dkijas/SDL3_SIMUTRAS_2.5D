# GPU3 — known limitations

Honest list, in rough order of reviewer relevance. Nothing here is hidden
behind a default; where a limitation has a reproducer, it is deterministic
and documented.

1. **R3 (performance on pathological scenes) is an open semantic decision.**
   The exact compositing path can require thousands of framebuffer snapshot
   interruptions per frame on highly translucent/zoomed scenes. Conventional
   GPU blending would be much faster there but not exactly the historical
   integer composition. Deliberately not decided unilaterally — see the
   question in GPU3-REVIEW.md.

2. **R1b: per-run nondeterminism at L8/L9.** 0.002–0.12% of the frame can
   differ between runs at the two most zoomed-out levels, on both GPU
   backends (software renderer is deterministic). Cause proven to be
   producer-thread chunk-open ordering (`-threads 1` removes it). Fix is
   deferred because it reorders composition (R3-adjacent).

3. **`draw_stretch_map_blend` is not pixel-exact.** The chart-button tint
   path has a deterministic residual of 4,591 pixels in its reproducer
   (stale-snapshot/compositing semantics). Functionally correct tinting;
   exactness pending the same R3-family decision.

4. **One callback stub remains:** `draw_signal_direction`, reachable only via
   the off-by-default reservation overlay (`show_reservations`). Census:
   86 entry points = 72 implemented / 13 minimal / 1 stub.

5. **`take_screenshot` is not implemented for the GPU path.** Pressing the
   screenshot key under the GPU renderer refuses instead of capturing.
   (Validation used an instrumented capture path in a research branch, not
   this production code.)

6. **High-DPI (scaling ≠ 100%) is untested.** All input/picking validation
   ran at 100% display scaling; other scales are environment-blocked so far,
   not known-broken.

7. **Linux support is real but bounded.** Builds and runs (validated under
   WSL2/WSLg): full test suite passes, software↔Vulkan pixel parity holds —
   but the validated Vulkan device was **llvmpipe** (software rasterizer);
   hardware Vulkan on Linux is **not yet claimed**. Sound is absent on this
   build path (the SDL3 backend selects the no-sound implementation on
   non-Windows/Apple platforms; an SDL3 sound backend does not exist yet).

8. **macOS is not supported.** No Metal (MSL) shader variants exist; SDL_GPU
   on macOS would require them.

9. **R4: SDL_GPU D3D12 descriptor-heap overflow in affected SDL builds.**
   This is an upstream SDL issue, not a renderer defect, and no Simutrans-side
   workaround is embedded in this branch. Direct3D 12 validation used a
   locally patched SDL where required; unpatched SDL 3.4.x can hit the
   overflow under D3D12 on long sessions. Vulkan and software paths are
   unaffected. The branch's CMake pins SDL link directories explicitly to
   prevent accidentally linking a different SDL than intended.

10. **Zoom-level animation phase.** Byte-identity comparisons exclude frames
    where animated objects (e.g. clouds) are mid-phase; this is a property of
    comparing screenshots of a live simulation, not of the renderer.
