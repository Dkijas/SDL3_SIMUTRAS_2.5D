# GPU3 — known limitations (Demo 4)

Honest list, in rough order of reviewer relevance. Nothing here is hidden
behind a default; where a limitation has a reproducer, it is deterministic
and documented.

1. **The GPU path is still slower than the software renderer.** On the heavy
   benchmark scene the cold frame is 124 ms (Vulkan) against 20 ms for
   software, and the warm frame is 57 ms against 11 ms. Demo 4 removed one
   specific barrier — the per-sprite upload round trip — and did not make the
   renderer competitive. This is the headline limitation and it is not close
   to being resolved.

2. **Direct3D 12 is materially slower than Vulkan**, and the cause is
   understood: SDL's D3D12 backend rewrites GPU sampler descriptors, and past
   a threshold in its 2,048-entry sampler heap the cost per rewrite jumps by
   roughly 17×. Measured, with the threshold crossing reproduced on both
   sides. It is the next optimization target and it is **not** a renderer
   defect in the sense of producing wrong pixels — output is byte-identical.

3. **The exact compositing path is an open semantic decision.** It can require
   thousands of framebuffer snapshot interruptions per frame on highly
   translucent scenes. Conventional GPU blending would be much faster there
   but would not be the historical integer composition. Deliberately not
   decided unilaterally — see the question in GPU3-REVIEW.md.

4. **One callback is unsupported:** `draw_signal_direction`, reachable only
   via the off-by-default reservation overlay. Census: 86 entry points =
   72 implemented / 13 minimal / 1 unsupported.

5. **`take_screenshot` is minimal on the GPU path.** The screenshot key
   refuses under the GPU renderer instead of capturing. Pixel-identity
   validation uses an instrumented capture path compiled only into the
   validation build, not into the shipped executable.

6. **High-DPI (scaling ≠ 100%) is untested.** All input/picking validation ran
   at 100% display scaling; other scales are environment-blocked so far, not
   known-broken.

7. **Per-run nondeterminism at the two most zoomed-out levels was
   characterised, not fixed.** It was traced to producer-thread chunk-open
   ordering (`-threads 1` removes it); the fix reorders composition and is
   therefore tied to the decision in item 3. The Demo 4 exactness campaign —
   58 runs including 1/3/6/12 producer threads — showed zero divergence on
   its scene, which is evidence that it does not reproduce there, **not** proof
   that the earlier finding is closed.

8. **Linux does not build on this branch.** A Windows-only stack-trace call
   (`RtlCaptureStackBackTrace`, in a research clip-log path) is used without the
   `_WIN32` guard its declaration has, so the build stops at
   `simgraph_gpu3.cc:4393`. Demo 3 did build and run on Linux; those results are
   **not** restated for this branch because they have not been re-measured. The
   fix is a missing guard and is first on the next cycle's list. Note also that
   the Linux build path has no sound (the SDL3 backend selects the no-sound
   implementation on non-Windows/Apple platforms).

9. **macOS is not supported.** No Metal (MSL) shader variants exist; SDL_GPU
   on macOS would require them.

10. **SDL_GPU D3D12 descriptor-heap overflow in unpatched SDL builds.** This is
    an upstream SDL issue, not a renderer defect, and no Simutrans-side
    workaround is embedded. Direct3D 12 validation and the shipped Windows
    build use a locally patched SDL 3.4.14; unpatched SDL 3.4.x can hit the
    overflow under D3D12 on long sessions. Vulkan and software paths are
    unaffected. The branch's CMake pins SDL link directories explicitly so the
    link cannot silently resolve against a different SDL.

11. **Only one scene is pixel-verified.** All byte-identity evidence comes from
    one deterministic save on pak64. Other paksets, window sizes and saves are
    untested rather than known-good.

12. **Animated-object phase.** Byte-identity comparisons exclude frames where
    animated objects (e.g. clouds) are mid-phase; this is a property of
    comparing screenshots of a live simulation, not of the renderer.
