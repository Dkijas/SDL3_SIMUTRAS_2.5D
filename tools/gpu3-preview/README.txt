Simutrans SDL3 / GPU Renderer - Demo 4
======================================

This package contains an experimental GPU renderer for Simutrans, built on
the current Simutrans Standard source.

It is intended for testing and comparison only and is not an official
Simutrans release.

The same executable can run using:
  - Direct3D 12
  - Vulkan
  - the existing software renderer


WHAT IS NEW IN DEMO 4
---------------------

  - Updated to the current Simutrans Standard code base.

  - Much cheaper first-use sprite uploads. The first frame after a zoom
    change in a dense city used to stall for about half a second; that stall
    is now roughly a quarter of what it was. Steady-state drawing is
    unchanged.

  - Wider exact-rendering validation: ten zoom levels, both GPU backends,
    several sprite-atlas sizes and thread counts, all compared pixel for
    pixel against the software renderer.

Please read KNOWN_ISSUES.txt before measuring speed. In these benchmarks the
GPU path is still slower than the software renderer.


HOW TO START
------------

Double-click one of:

  Start-D3D12.bat        the GPU renderer on Direct3D 12
  Start-Vulkan.bat       the GPU renderer on Vulkan
  Start-Software.bat     the existing software renderer, for comparison

Please start it with one of those, not by running simutrans.exe directly.
Each launcher first clears any leftover SIMUTRANS_* and GPU3_* environment
variables, so a stale setting from another session cannot change what you are
testing, and then selects the renderer by name.

Each launcher writes a log next to itself - simu-d3d12.log, simu-vulkan.log,
simu-software.log. Please attach the log to any bug report: it is the only
place that says which backend was actually used.

To start straight into a saved game, drag the .sve file onto a launcher, or
run it from a command prompt:

  Start-D3D12.bat tutorial64.sve

The package ships save\tutorial64.sve, the game this renderer was validated
against.

Everything lives inside this folder. Settings and saved games are written
here too, not into your Documents folder, so deleting the folder removes the
preview completely. Nothing else on your machine is touched and nothing is
installed.


WHAT THIS IS, IN ONE PARAGRAPH
------------------------------

The simulation stays on the CPU. Simutrans worker threads prepare logical
rendering work; a single GPU-owner thread submits it through SDL_GPU.
Rasterization, texture sampling, palette processing, alpha and blending, and
the final composition are executed by Direct3D 12 or Vulkan.

The renderer is a reimplementation, not a wrapper: it was built to produce
the same picture the software renderer produces, and that is checked by
comparing the two frame by frame. On the validated scene - the bundled
tutorial save - the software renderer, Direct3D 12 and Vulkan produce
identical pixels at every one of the ten zoom levels, in 58 runs covering
both backends, five sprite-atlas sizes and 1 to 12 worker threads: 580
comparisons, zero differing pixels.

That is one scene. What this preview needs is everything else.


WHAT TO TEST
------------

Please try, in any order:

  - move around the map, scroll to the edges
  - zoom in and out
  - open and close windows, move them, stack them
  - follow a vehicle, open its window, watch it move
  - change the simulation speed, pause and unpause
  - use the construction tools: roads, rails, stations, bridges, tunnels
  - switch the underground views
  - save and load
  - resize the window, maximise it, go fullscreen and back
  - minimise and restore, alt-tab away and back
  - load one of your own saved games
  - if you have pak128 or another pakset, put it beside pak\ and try that too

Anything that looks wrong is worth reporting, including things that only look
slightly wrong: a missing shadow, a sprite drawn over something it should be
behind, text in the wrong place, a flicker.


IF SOMETHING LOOKS WRONG
------------------------

Please narrow it down before reporting. It takes two minutes and it is the
single most useful thing you can do:

  1. reproduce it on Direct3D 12
  2. try Vulkan
  3. try the software renderer
  4. report which of the three show it:
       - Direct3D 12 only
       - Vulkan only
       - both GPU renderers
       - all three, including software

"All three" almost always means the bug is in Simutrans itself and not in
this renderer. "One backend only" points at a driver or at that backend's
path. "Both GPU renderers, not software" is the interesting case and the one
this preview exists to find.


BUG REPORT TEMPLATE
-------------------

Backend:                (Direct3D 12 / Vulkan / software)
GPU:
Driver version:
Windows version:
Pakset:
Save:
Window resolution:
What I was doing:
Expected:
Observed:
Reproducible:          (always / sometimes / once)
Software renderer affected:
D3D12 affected:
Vulkan affected:
Screenshot:
Log file:              (simu-d3d12.log / simu-vulkan.log / simu-software.log)

For a report that needs numbers, Diagnostics-D3D12.bat and
Diagnostics-Vulkan.bat run the same thing with the renderer's own end-of-run
summary switched on. It changes nothing about what is drawn. Quit the game
normally or the summary is never written.


IF A BACKEND WILL NOT START
---------------------------

The GPU renderer does not fall back to software. If Direct3D 12 or Vulkan is
unavailable it says so and stops, on purpose: a renderer that quietly becomes
a different renderer would make every comparison meaningless. The reason is
in the log.

Vulkan needs a driver that provides it. On some machines only one of the two
backends is available, which is a valid result - please report it.


LICENCE, AND WHY THIS IS NOT FOR PASSING ON
-------------------------------------------

The Simutrans notices that came with the game are shipped unchanged:
copyright.txt, license.txt, license_squirrel.txt, readme.txt. Nothing in them
has been edited and no new licence text has been written for this package.

Two of those notices matter here. Simutrans's own copyright.txt says the game
"may not be sold or modified in any way without written permission by the
author", and this executable is a modified Simutrans. It also says individual
paksets may carry their own licence; the bundled pak64 has no separate licence
file of its own.

So: this package is for local testing by the person it was handed to. It is
not a release, it is not cleared for redistribution, and putting it on a
forum, a file host or a repository is a decision for the Simutrans authors to
make, not for this package to assume.


SEE ALSO
--------

KNOWN_ISSUES.txt   what is already known to be missing or fragile
VERSION.txt        exactly which revision this package was built from
SHA256SUMS.txt     checksums
MANIFEST.txt       every file in the package, with size and checksum
license.txt        Simutrans licence
copyright.txt      Simutrans copyright notice
