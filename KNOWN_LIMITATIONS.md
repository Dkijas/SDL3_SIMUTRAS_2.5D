# Known limitations

Honest list, current as of the validation recorded in UPSTREAM_BASELINE.md.
Nothing here is hidden behind a claim elsewhere; if you find something wrong
that is NOT on this list, that is valuable information.

## Functional

- **Zoom is 1:1 only.** Other zoom levels are refused with a log message,
  not approximated. The strategy is decided and prototyped (keep trunk's CPU
  rezoom, upload one indexed variant per active level) but not integrated.
  This is the single biggest gap for real play.
- Three drawing operations were never reached by any tested workload and are
  self-reporting stubs: `move_scroll_band`, `draw_stretch_map_blend`,
  `draw_signal_direction`. If a scene reaches one, the renderer says so in
  the log.
- `tint_rect` covers the loading-screen case (alpha 32) only.
- Alpha blending combined with a non-zero player colour has never been
  reached by a tested scene. It may work; nobody has seen it.

## Pixel identity scope

The claim "software, Direct3D 12 and Vulkan produce the same picture" was
measured on **one deterministic scene**: tutorial64 at 1024x768, zoom 1:1,
paused — 786,432/786,432 identical pixels, thread counts 1–12, both GPU
backends. Other paksets, other window sizes, the GUI in motion: not
pixel-verified. Do not read the zero as a guarantee for the whole game.

## Input

- X1/X2 mouse buttons, IME text editing (TEXTEDITING) and touch events are
  counted but not translated.
- High-DPI is only validated at scale 1.00 (the validation machine has no
  other). SDL3 enables high-DPI by default, so other scales are a real risk,
  not a theoretical one.

## Platform

- **Linux**: build-system support exists but no Linux build or run has been
  executed. SDL3 builds currently select `no_sound` there (sound is native
  per platform; Windows uses XAudio2).
- **macOS**: the GPU path cannot start — no Metal shader output exists.
  The SDL3 platform layer is untested on macOS.
- **MSVC**: project files exist but the MSVC build has not been exercised.

## Robustness / open issues

- **Shutdown stack overflow, unexplained**: 2 of 107 development runs exited
  with a stack overflow long after the measured frame; never reproduced by
  directed testing; cause unknown.
- **R16_UNORM capability**: the renderer uses R16_UNORM as a color target.
  The Vulkan specification does not universally require that format to be
  renderable, and the code does not yet call
  `SDL_GPUTextureSupportsFormat(...COLOR_TARGET)` at device creation. On the
  tested hardware it works; on other hardware the correct behaviour (clear
  failure instead of undefined) is not yet guaranteed.
- The automated test log contains one pre-existing `roadsign_t::~roadsign_t()`
  ERROR line. It is emitted by a signal test on plain upstream trunk as well
  (verified on r12170/r12171) and is unrelated to SDL3.

## Production shape

- The source carries research instrumentation and legacy alternative paths
  (see ARCHITECTURE.md); an upstream submission would remove them.
- Renderer selection is by environment variable; production wants a
  command-line flag or settings entry.
- Performance was measured **only** on the validated scene (1024x768,
  pak64): median render work per frame 537–559 µs on D3D12 and 500–530 µs
  on Vulkan, vsync excluded, 350 samples per configuration. Large maps, 4K
  and large paksets are deliberately unmeasured.
