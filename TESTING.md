# Testing

Every claim in this repository is labelled with one of four statuses:

- **CURRENTLY VERIFIED** — executed against this repository's tree (trunk
  r12171 + SDL3 work), results recorded in UPSTREAM_BASELINE.md.
- **PREVIOUSLY VERIFIED** — executed against the same source at an earlier
  baseline (trunk r12138), not re-run on r12171. The affected source files
  did not change between the two baselines, but the label is kept honest.
- **SOURCE-REVIEWED** — the code was read, never executed.
- **NOT TESTED** — neither.

## The automated regression suite

Simutrans ships a scripted test scenario (`automated-tests`, 286 test cases)
that exercises simulation, tools and script API. It requires **pak64**
installed at `simutrans/pak/`.

```
run-tests.bat
```

The launcher installs the scenario from this repository's `tests/` directory
into the pakset before running. That step matters: the tests are versioned
with the source tree, and a stale `scenario/automated-tests` copy left inside
a pakset from an earlier installation silently runs an older, smaller test
list. If the header of the run does not say 286 tests, that is what happened.

Or by hand (software renderer, any backend), after copying `tests/*` into
`simutrans/pak/scenario/automated-tests/` the same way:

```
build\simutrans\simutrans.exe -set_basedir <repo>\simutrans -objects pak ^
    -scenario automated-tests -debug 2 -lang en -fps 100 > simu-tests.log 2>&1
```

The run does not terminate by itself; success is the line
`Tests completed successfully` in the log (the suite takes seconds once the
game has started). One pre-existing `roadsign_t::~roadsign_t()` ERROR line
appears in the log on plain upstream trunk too; it is not SDL3-related.

Status: **CURRENTLY VERIFIED** on `BACKEND=sdl3` and on `BACKEND=sdl2`
builds of this tree — 286/286 in both. See UPSTREAM_BASELINE.md for the
exact record, which also covers the fresh-clone rebuild of this repository.

## GPU start-up and device evidence

`run-d3d12.bat` / `run-vulkan.bat` write `simu-d3d12.log` /
`simu-vulkan.log`. The line to look for is the device line
(`device driver=... name=... shader=...`) plus one `gpu3_shader` line per
shader blob ending in `OK`. Status: **CURRENTLY VERIFIED** on AMD Radeon
780M (both backends).

## Pixel identity (software = D3D12 = Vulkan)

The strongest claim and the most carefully scoped one. Procedure: the
renderer's frame-readback instrumentation captures the presented frame;
frames from the software renderer, D3D12 and Vulkan on the same scene are
compared byte for byte.

Result: 786,432/786,432 identical pixels (1024x768), tutorial64, zoom 1:1,
paused, thread counts 1–12, both GPU backends; ~100 negative controls
(deliberate mutations) prove the comparison harness detects what it claims
to detect.

Status: **PREVIOUSLY VERIFIED** (measured on the r12138 baseline; the
renderer, adapter and shader sources are unchanged between r12138 and this
tree — the rebase onto r12171 applied 56/56 commits with zero conflicts).
Not re-run on r12171.

## Performance

Median render work per frame on the validated scene only: 537–559 µs
(D3D12), 500–530 µs (Vulkan); vsync excluded; 350 samples per
configuration; AMD Radeon 780M. Status: **PREVIOUSLY VERIFIED** (r12138
baseline). No other scene, resolution or pakset has been measured.

## Platform status

| Item | Status |
| --- | --- |
| Windows build (CMake+MinGW), sdl3 + sdl2 | CURRENTLY VERIFIED |
| Windows regression suite, both backends | CURRENTLY VERIFIED |
| Windows GPU start-up, D3D12 + Vulkan | CURRENTLY VERIFIED |
| Pixel identity, 3 renderers | PREVIOUSLY VERIFIED (r12138) |
| Performance numbers | PREVIOUSLY VERIFIED (r12138) |
| Makefile build path | SOURCE-REVIEWED |
| MSVC project | NOT TESTED |
| Linux (build, run, sound) | SOURCE-REVIEWED / NOT TESTED |
| macOS platform layer | NOT TESTED |
| macOS GPU path | NOT SUPPORTED (no Metal shader output) |
| High-DPI beyond scale 1.00 | NOT TESTED |
