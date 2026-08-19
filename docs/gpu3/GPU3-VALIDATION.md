# GPU3 — validation summary

Only measured results are listed. "Byte-identical" always means: the GPU
frame equals the software renderer's frame for the same scene, pixel for
pixel, compared from framebuffer readback.

## Correctness

- **Test suite:** 286/286 scenario tests pass on this source
  (run three times across the hardening pass: at the r12174 refresh, before
  the final head, and on the final head).
- **Flat scene:** 10/10 zoom levels byte-identical, Vulkan and Direct3D 12.
- **Hills scene:** zoom levels L0–L7 byte-identical, both backends.
  (L8/L9 carry the known per-run nondeterminism — see limitations.)
- **Night:** darkness levels L0–L7 byte-identical, both backends, driven
  through the production day/night path.
- **Ticker:** 24 consecutive scrolling frames byte-identical to software,
  both backends.

## Input / interaction

Full practical matrix on Windows across software, Vulkan and Direct3D 12:
screen→tile picking at three window sizes, clicks, mouse-wheel zoom with
anchor drift 0, keyboard and drag scrolling, UTF-8 text entry, resize,
maximize/restore, minimize/restore, fullscreen walk, focus loss/regain,
Alt-Tab, clean close. All passed on all three renderers. Display scaling
other than 100% remained environment-blocked (untested, not known-broken).
The matrix also exposed a real crash (image-proc recursion), fixed in this
series — see GPU3-REVIEW.md.

## Stability

Long runs with continuous simulation and event pumping, native exit 0:

- Direct3D 12: 10,000 frames
- Vulkan: 5,000 frames
- Software: 5,000 frames

Memory, handle and thread counts flat over the runs.

## Atlas / performance

- Sprite atlas on a representative pak128 city scene: **96.7% hit rate,
  0 atlas flushes** (1 page, 2 MB, most zoomed-out level).
- No performance regression against the pre-hardening baseline; the
  representative pak128 1080p scene renders in the same ~150–158 ms class
  at the most zoomed-out level (Vulkan) as before the changes.

## Builds

- **MSVC** (VS 2022, x64 Release, vcpkg sdl3[core,vulkan] 3.4.14 static):
  builds and runs.
- **MinGW** (msys2 gcc, CMake, SDL3 3.4.14 static): builds and runs; this
  produced the binaries behind the pixel-identity evidence above.
- **Linux** (WSL2/WSLg, gcc 15, Ninja, SDL 3.4.14 from source): builds and
  runs; test suite **286/286**; software↔Vulkan parity holds within Linux
  (Vulkan via **llvmpipe** — hardware Vulkan not claimed); with a pinned
  font, Linux and Windows software frames are byte-identical at L3–L9
  (L0–L2 differ only by an animated-cloud phase artifact, proven by
  controls). Sound not validated (no-sound build path).
