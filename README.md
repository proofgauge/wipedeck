# wipedeck

**Procedural broadcast & documentary video transitions** — eight CPU-only transitions (ink bleed, whip pan, film burn, parchment tear, iris shutter, split curtain, map fold, glitch slice) rendered between your own images/clips or the built-in documentary demo scenes. Exports MP4, GIF, PNG sequences and standalone **alpha-channel luma mattes** (RGBA PNG sequence or WebM VP9 with alpha) for use as transition stingers in any editor. Includes a local dark-mode web UI, `wipedeck studio`.

![wipedeck demo montage cycling through all eight transitions](docs/demo.gif)

---

## Proof Sheet

All eight transitions at keyframes t = 0.00, 0.25, 0.50, 0.75 and 1.00 (Scene A → Scene B).

![wipedeck proof sheet: 8 transitions × 5 keyframes](docs/proof-sheet.png)

---

## Transitions

| # | Transition | Look |
| --- | --- | --- |
| 01 | `ink-bleed` | Organic ink / watercolour luma-matte expansion with a feathered capillary edge and wet rim |
| 02 | `whip-pan` | Directional motion-blur streak with a slight RGB chromatic split |
| 03 | `film-burn` | Warm amber / crimson light-leak overexposure flare with gate grain |
| 04 | `parchment-tear` | Jagged fibrous paper-edge wipe with a drop shadow along the tear seam |
| 05 | `iris-shutter` | Mechanical six-blade camera aperture iris with a metallic rim |
| 06 | `split-curtain` | Dual-panel editorial slide reveal with a thin gold and white divider rule |
| 07 | `map-fold` | Crease / fold wipe with a mirrored parchment back, perspective taper and fold-line shading |
| 08 | `glitch-slice` | Horizontal scanline offsets, RGB channel shear and block corruption for investigative cuts |

Every transition is deterministic for a given `--seed`, starts exactly on Scene A and lands exactly on Scene B.

## Features

- **Sources**: two images (PNG/JPG/WebP…), two video clips (anything ffmpeg reads), built-in procedural scenes (`coast`, `city`, `desert`, `forest`), or any mix. Inputs are scaled and centre-cropped to the output frame.
- **Outputs**: `mp4` (H.264, CRF 16), `gif` (per-clip palette), `png-seq`, `matte` (RGBA PNG sequence luma matte) and `matte-webm` (VP9 with alpha).
- **Control**: duration, FPS, resolution, easing (`linear`, `ease-in-out`, `cubic`, `expo`, `back`), direction (`left`, `right`, `up`, `down`) and seed.
- **Pure CPU**: NumPy + Pillow for pixels, ffmpeg for encoding/decoding. No GPU, no network.

## Installation

```bash
pip install -e .
# with dev tools (pytest, ruff):
pip install -e ".[dev]"
```

Requires Python 3.11+. Install `ffmpeg` on `PATH` for MP4/GIF/WebM output and video-clip input.

## Quick Start

```bash
# Built-in documentary demo scenes, ink bleed, 1080p MP4
wipedeck render -t ink-bleed -o ink.mp4 --resolution 1920x1080

# Your own images or clips
wipedeck render -t parchment-tear -a shot_a.jpg -b shot_b.mp4 -o tear.mp4 --duration 1.0 --easing cubic

# Standalone alpha luma matte for your editor (RGBA PNG sequence)
wipedeck render -t iris-shutter -f matte -o iris_matte/ --direction up

# Alpha matte as WebM VP9 with alpha
wipedeck render -t film-burn -f matte-webm -o burn_stinger.webm

# Proof sheet and demo montage
wipedeck sheet -o docs/proof-sheet.png
wipedeck demo -o docs/demo.gif

# Interactive studio
wipedeck studio --open
```

## CLI Reference

```
wipedeck render [-t TRANSITION] [-a SRC_A] [-b SRC_B] [-o OUTPUT] [-f FORMAT]
                [--scene-a NAME] [--scene-b NAME] [--duration SEC] [--fps FPS]
                [--resolution WxH] [--easing NAME] [--direction DIR] [--seed N] [--json]
wipedeck sheet  [-o proof-sheet.png] [-a SRC_A] [-b SRC_B] [--easing NAME] [--direction DIR] [--seed N]
wipedeck demo   [-o demo.gif] [--fps N]
wipedeck studio [--host 127.0.0.1] [--port 8765] [--open]
wipedeck list
```

| Option | Default | Notes |
| --- | --- | --- |
| `-t, --transition` | `ink-bleed` | one of the eight transitions |
| `-a, --a` / `-b, --b` | built-in scenes | image, video clip, or `scene:<name>` |
| `-f, --format` | inferred from extension | `mp4`, `gif`, `png-seq`, `matte`, `matte-webm` |
| `--duration` | `1.2` | seconds |
| `--fps` | `30` | frames per second |
| `--resolution` | `1280x720` | even width and height |
| `--easing` | `ease-in-out` | `linear`, `ease-in-out`, `cubic`, `expo`, `back` |
| `--direction` | `left` | `left`, `right`, `up`, `down` |
| `--seed` | `7` | controls organic patterns and glitch slices |

### Choosing an output path

With no `-o`, `render` writes `transition.mp4` by default. Choosing `-f gif`
or `-f matte-webm` selects `transition.gif` or `transition.webm`. The two
sequence formats use separate folders, `transition-png-seq/` and
`transition-matte/`.

When supplying a filename, use `.mp4` for MP4, `.gif` for GIF and `.webm`
for VP9 alpha. Both the CLI and `render_to_file` reject conflicting file
extensions before starting a render. This prevents an accidental MP4
export from dropping the alpha channel. The demo also requires a `.gif`
filename. For still images, camera rotation and mirroring from EXIF are
applied in memory before scaling and centre cropping.

### Using the luma matte

In the matte output, alpha (and luma) is `0` where Scene A shows and `1` where Scene B shows. Put Scene B on the track above Scene A and apply the matte as a luma/alpha track matte; the transition then runs on your own footage at full quality.

Some VP9 decoders ignore WebM transparency. To inspect the actual alpha
channel, try this six-frame example in an empty folder with an FFmpeg
build that includes libvpx.

```sh
wipedeck render -t split-curtain -f matte-webm --duration 0.2 --fps 30 --resolution 320x180 --easing linear
ffmpeg -v error -c:v libvpx-vp9 -i transition.webm -vf alphaextract alpha-%02d.png
```

The first mask should look black and the last white, with a growing white
opening between them. Use the RGBA PNG sequence if an editor lacks VP9
alpha support or you need lossless masks.

## Python API

```python
from wipedeck import RenderSpec, render_frames, render_to_file

spec = RenderSpec(
    transition="split-curtain",
    source_a="shot_a.png",   # or None for the built-in scene
    source_b="shot_b.mp4",
    duration=1.0,
    fps=30,
    width=1920,
    height=1080,
    easing="cubic",
    direction="left",
    seed=7,
)
frames = render_frames(spec)                  # list of float32 RGB frames in [0, 1]
render_to_file(spec, "curtain.mp4")
render_to_file(spec, "curtain_matte/", "matte")
```

## wipedeck studio

`wipedeck studio --open` starts a local dark-mode web UI (Python standard library `http.server`, bound to `127.0.0.1`):

- transition picker for all eight transitions
- scrub slider and keyframe strip (t = 0, 0.25, 0.5, 0.75, 1) with live frame preview
- composite / alpha luma matte preview toggle, play button
- scene, easing, direction, seed, duration, FPS and export resolution controls
- one-click export of MP4, GIF, alpha matte WebM (VP9) and alpha matte PNG sequence (zip)

The preview and the five keys sample the nearest frame at the chosen
duration and FPS. For a six-frame transition the halfway key selects
frame 2, counting from zero. Exact ties use the even index. Playback can
skip samples while the CPU is busy. Scrub to inspect a specific position.

Studio loads one thumbnail at a time and gives the main preview priority.
Changing settings drops the remaining thumbnails from the previous view.
An image that is already rendering can finish, but it cannot replace a
thumbnail in the new strip. The preview server reuses at most two built-in
backgrounds at their current preview dimensions. Switching scenes or
dimensions replaces unused backgrounds. Exports render independently.

Studio keeps the long edge of previews and GIFs at most 960 pixels. For
example, selecting 1080 × 1920 produces a 540 × 960 preview and GIF,
with 180 × 320 thumbnails. MP4, alpha WebM and zipped PNG frames use the
selected 1080 × 1920 size. Procedural detail and grain may vary with
resolution. The CLI uses the requested size for GIFs as well.

## Development

```bash
ruff check .
pytest
```

## License

MIT License — Copyright (c) 2026 proofgauge.

## Using long video clips

For a one-second transition at 24 fps, Wipedeck uses the last 24 frames of A
and the first 24 frames of B after converting to the output frame rate.
If either clip is short, A holds its first frame at the start and B holds
its last frame at the end. The proof sheet shares one pair of prepared
inputs across all 40 cells.

Wipedeck scans A to count frames after rate conversion, then reads A again
to extract the tail. This takes time on long videos but also handles
variable frame rates. B only needs its opening frames. Errors beyond that
part of B may go undetected. Use seekable local files and keep them
unchanged during the render.

Each input uses at most `width × height × 3 × frame_count` bytes of
temporary RGB storage. For 24 frames at 1920 × 1080, allow about 285 MiB
for two sources together, plus space for the output, staged PNGs and
FFmpeg logs. `iter_frames` converts one pair at a time. Close the iterator
if you stop early. `render_frames` still collects the returned images in
memory. The demo writes frames incrementally and accepts 1 to 100 fps.

In one Linux test, the Python process peaked at 73 MiB, down from
2,505 MiB, for a 640 × 360 transition between two 12-second clips.
All 24 output frames had identical RGB bytes. The FFmpeg child processes
and temporary files are outside this measurement. Actual memory depends
on the resolution, transition and platform.

Run the following tests with FFmpeg on PATH to compare the windows with
full decodes, check short and variable-rate clips, and exercise failures.

```sh
python -m pytest -q tests/test_video_windows.py tests/test_clip_outputs.py
```

## Replacing an existing export

For MP4, GIF and alpha WebM transitions, choose a regular file in a writable directory with enough room for a new copy. The exporter prepares the replacement beside the destination. It only replaces the previous file after a successful write and a nonempty result. Symlinks and directory destinations are rejected for these file outputs. A nonempty file can still contain invalid media.

The proof sheet and demo GIF also use a temporary file before replacing
an existing output. Choose a destination separate from both sources.
Rendering rejects an output, sheet or numbered frame that aliases an input.

Covered entry points include `render_to_file`. Run `python -m pytest -q tests/test_output_commit.py` to exercise interrupted and successful writes.

## Replacing a PNG or matte sequence

Use a dedicated folder for each sequence. All frames are written in a staging
directory on the same filesystem. A new folder appears when rendering completes.
In an existing folder, new frames replace matching names one by one, with
backups for rollback after ordinary write errors. Extra numbered frames from
a longer previous render cause an error. Choose a fresh folder in that case.

Keep free space for the new sequence and backups. Avoid concurrent writers
and wait for the command to finish before reading the folder. Replacement in
an existing folder cannot protect against power loss or a second disk failure.

### Small screens

The Studio adapts its controls and preview to narrow windows. Resizing the page leaves the export dimensions unchanged.

To check the layout locally, start `wipedeck studio` on the loopback address.
With Node.js, Playwright and Chromium installed, run the command below in a
second terminal. Set `STUDIO_URL` to the local URL printed by Studio.
The test checks the actual page at eight widths from 320 to 1280 pixels,
scrubs a portrait split curtain, reads the mask and verifies the GIF size.
Set `STUDIO_BROWSER` to `chromium` (default), `firefox` or `webkit` with
the corresponding Playwright browser installed.
Playwright is only needed for this test.

```sh
node tests/check-studio.cjs "$STUDIO_URL"
```

For the file and preview regression checks, run
`python -m pytest -q tests/test_editor_exports.py` with FFmpeg on PATH.
