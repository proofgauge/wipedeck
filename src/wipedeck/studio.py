"""Local dark-mode Web UI for wipedeck (``wipedeck studio``), stdlib http.server only."""

from __future__ import annotations

import io
import json
import tempfile
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image

from wipedeck.easing import EASINGS
from wipedeck.render import RenderSpec, Source, _sample, render_frame_at, render_to_file, to_uint8
from wipedeck.scenes import SCENE_NAMES
from wipedeck.transitions import DIRECTIONS, TRANSITION_INFO

PREVIEW_W, PREVIEW_H = 960, 540

_STUDIO_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>wipedeck studio — Broadcast & Documentary Transitions</title>
<style>
:root { color-scheme: dark; }
  :root { --bg:#0b0d12; --panel:#12151d; --card:#181c26; --border:#28303f; --text:#eeeae2;
          --muted:#949bad; --gold:#d6aa5c; --gold2:#f0cc86; }
  * { box-sizing:border-box; }
  body { margin:0; font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
         background:var(--bg); color:var(--text); }
  header { display:flex; justify-content:space-between; align-items:center; padding:16px 26px;
           background:var(--panel); border-bottom:1px solid var(--border); }
  .brand { display:flex; align-items:baseline; gap:12px; }
  h1 { margin:0; font-size:19px; letter-spacing:.18em; font-weight:600; }
  .brand small { color:var(--muted); font-size:12px; letter-spacing:.04em; }
  .badge { font-size:12px; color:var(--gold2); background:#221c11; padding:5px 12px; border-radius:999px;
           border:1px solid #4a3b1e; letter-spacing:.04em; }
  main { display:grid; grid-template-columns: 320px minmax(0, 1fr); gap:20px; padding:20px 26px; max-width:1500px; margin:0 auto; }
  .panel { background:var(--panel); border:1px solid var(--border); border-radius:14px; padding:16px; }
  h2 { margin:0 0 10px; font-size:11px; letter-spacing:.16em; color:var(--muted); text-transform:uppercase; font-weight:600; }
  .tlist { display:flex; flex-direction:column; gap:6px; margin-bottom:18px; }
  .tbtn { text-align:left; padding:9px 12px; border-radius:9px; border:1px solid var(--border); background:var(--card);
          color:var(--text); cursor:pointer; font-size:13px; display:flex; gap:10px; align-items:center; }
  .tbtn .n { color:var(--gold); font-variant-numeric: tabular-nums; font-size:11px; width:18px; }
  .tbtn:hover { border-color:#4a5468; }
  .tbtn.active { border-color:var(--gold); background:#221d14; box-shadow: inset 0 0 0 1px #5a4722; }
  .control { margin-bottom:13px; }
  .control label { display:flex; justify-content:space-between; font-size:12px; color:var(--muted); margin-bottom:5px; }
  .control label strong { color:var(--text); font-weight:600; font-variant-numeric: tabular-nums; }
  select { width:100%; padding:8px 10px; border-radius:8px; border:1px solid var(--border); background:var(--card);
           color:var(--text); font-size:13px; }
  .row2 { display:grid; grid-template-columns:1fr 1fr; gap:10px; }
  input[type=range] { width:100%; accent-color:var(--gold); }
  input[type=number] { width:100%; padding:7px 9px; border-radius:8px; border:1px solid var(--border);
           background:var(--card); color:var(--text); }
  .stage { position:relative; background:#05070a; border:1px solid var(--border); border-radius:14px; overflow:hidden; }
  .stage img { display:block; width:100%; aspect-ratio:auto 16/9; max-height:70vh; object-fit:contain; background:#05070a; }
  .hud { position:absolute; left:14px; top:12px; display:flex; gap:8px; }
  .chip { font-size:11px; padding:4px 9px; border-radius:6px; background:rgba(8,10,14,.72); border:1px solid rgba(214,170,92,.35);
          color:var(--gold2); letter-spacing:.06em; }
  .scrub { margin-top:14px; padding:14px 16px; }
  .scrub .top { display:flex; justify-content:space-between; font-size:12px; color:var(--muted); margin-bottom:6px; }
  .keys { display:flex; justify-content:space-between; margin-top:4px; }
  .keys button { background:none; border:none; color:var(--muted); font-size:11px; cursor:pointer; padding:2px 4px; }
  .keys button:hover { color:var(--gold2); }
  .strip { display:grid; grid-template-columns:repeat(5, 1fr); gap:8px; margin-top:14px; }
  .strip figure { margin:0; min-width:0; }
  .strip img { width:100%; display:block; border-radius:7px; border:1px solid var(--border); cursor:pointer;
               aspect-ratio:auto 16/9; max-height:150px; object-fit:contain; }
  .strip figcaption { font-size:11px; color:var(--muted); text-align:center; margin-top:4px; }
  .actions { display:grid; grid-template-columns:1fr 1fr 1fr; gap:10px; margin-top:16px; }
  button.primary, button.secondary { padding:11px 12px; border-radius:9px; font-size:13px; cursor:pointer; font-weight:600; }
  button.primary { border:none; color:#1a1206; background:linear-gradient(90deg,#b98a3d,#e3bd74); }
  button.secondary { border:1px solid var(--border); background:var(--card); color:var(--text); }
  button:disabled { opacity:.55; cursor:progress; }
  .status { font-size:12px; color:var(--muted); margin-top:10px; min-height:18px; }
  .desc { font-size:12px; color:var(--muted); margin:12px 0 0; line-height:1.5; }
  .toggle { display:flex; gap:6px; margin-bottom:12px; }
  .toggle button { flex:1; padding:7px; border-radius:8px; border:1px solid var(--border); background:var(--card);
                   color:var(--muted); cursor:pointer; font-size:12px; }
  .toggle button.on { color:var(--gold2); border-color:var(--gold); }

@media (max-width: 900px) {
  header, .brand, .toggle, .hud, .scrub .top { flex-wrap: wrap; gap: 8px; }
  header, main { padding: 12px; }
  main { grid-template-columns: minmax(0, 1fr); }
  .row2 > *, input, select, .strip > *, .actions button { min-width: 0; }
  .status, .desc { overflow-wrap: anywhere; }
  .actions button { padding: 10px 6px; min-height: 42px; }
}
@media (max-width: 480px) {
  .strip { gap: 4px; }
  .keys { flex-wrap: wrap; gap: 4px; }
  .actions { grid-template-columns: 1fr; }
}
</style>
</head>
<body>
<header>
  <div class="brand"><h1>WIPEDECK STUDIO</h1><small>procedural broadcast &amp; documentary transitions</small></div>
  <span class="badge">8 transitions · CPU · alpha luma mattes</span>
</header>
<main>
  <section class="panel">
    <h2>Transition</h2>
    <div class="tlist" id="tlist"></div>
    <h2>Scenes</h2>
    <div class="row2">
      <div class="control"><label for="scene_a"><span>Scene A</span></label><select id="scene_a"></select></div>
      <div class="control"><label for="scene_b"><span>Scene B</span></label><select id="scene_b"></select></div>
    </div>
    <h2>Parameters</h2>
    <div class="control"><label for="easing"><span>Easing</span></label><select id="easing"></select></div>
    <div class="control"><label for="direction"><span>Direction</span></label><select id="direction"></select></div>
    <div class="control"><label for="seed"><span>Seed</span><strong id="v_seed">7</strong></label>
      <input id="seed" type="range" min="0" max="999" step="1" value="7" /></div>
    <div class="row2">
      <div class="control"><label for="duration"><span>Duration (s)</span></label><input id="duration" type="number" min="0.2" max="10" step="0.1" value="1.2" required /></div>
      <div class="control"><label for="fps"><span>FPS</span></label><select id="fps"><option>24</option><option selected>30</option><option>60</option></select></div>
    </div>
    <div class="control"><label for="resolution"><span>Export resolution</span></label><select id="resolution">
      <option value="1280x720" selected>1280 × 720 (HD)</option>
      <option value="1920x1080">1920 × 1080 (Full HD)</option>
      <option value="854x480">854 × 480</option>
      <option value="1080x1920">1080 × 1920 (Vertical)</option></select></div>
  </section>
  <section>
    <div class="stage">
      <img id="preview" alt="transition preview" />
      <div class="hud"><span class="chip" id="hud_name">ink-bleed</span><span class="chip" id="hud_t">t = 0.50</span></div>
    </div>
    <div class="panel scrub">
      <div class="toggle">
        <button id="m_comp" class="on">Composite</button>
        <button id="m_matte">Alpha luma matte</button>
      </div>
      <div class="top"><span>Scrub</span><strong id="v_t" style="color:var(--text)">0.50</strong></div>
      <input id="t" aria-label="Transition position" type="range" min="0" max="1" step="0.005" value="0.5" />
      <div class="keys" id="keys"></div>
      <div class="strip" id="strip"></div>
      <div class="actions">
        <button class="secondary" id="play">▶ Play</button>
        <button class="primary" id="exp_mp4">Export MP4</button>
        <button class="secondary" id="exp_gif">Export GIF (max 960 px)</button>
      </div>
      <div class="actions" style="grid-template-columns:1fr 1fr; margin-top:8px">
        <button class="secondary" id="exp_matte">Export alpha matte (WebM VP9)</button>
        <button class="secondary" id="exp_png">Export alpha matte (PNG sequence zip)</button>
      </div>
      <div class="status" id="status">Ready.</div>
      <p class="desc" id="desc"></p>
    </div>
  </section>
</main>
<script>
const S = { transition: "ink-bleed", t: 0.5, matte: false, playing: false };
let META = null, timer = null, loading = false, pending = false;
const $ = (id) => document.getElementById(id);

function params() {
  const q = new URLSearchParams({
    transition: S.transition, t: S.t.toFixed(4), easing: $("easing").value, direction: $("direction").value,
    seed: $("seed").value, scene_a: $("scene_a").value, scene_b: $("scene_b").value, matte: S.matte ? "1" : "0",
    duration: $("duration").value, fps: $("fps").value, resolution: $("resolution").value,
  });
  return q;
}
function refresh() {
  if (!$("duration").validity.valid) return;
  $("v_t").textContent = S.t.toFixed(2);
  // Render at most one full preview at a time and coalesce fast scrubs.
  if (loading) { pending = true; return; }
  loading = true;
  const img = new Image();
  img.onload = img.onerror = (event) => {
    loading = false;
    if (pending) { pending = false; refresh(); return; }
    if (event.type === "error") {
      if (S.playing) togglePlay();
      $("status").textContent = "Preview failed. Check your settings and try again.";
      loadNextTile();
      return;
    }
    img.id = "preview";
    img.alt = $("preview").alt;
    $("preview").replaceWith(img);
    $("hud_name").textContent = S.transition;
    $("hud_t").textContent = "t = " + S.t.toFixed(2);
    loadNextTile();
  };
  img.src = "/api/frame?" + params().toString();
}
const tiles = [];
let stripTimer = null, activeTile = null;
function loadNextTile() {
  // The server renders under a single lock. Leave the full preview ahead
  // of the strip and never queue five more requests on every adjustment.
  if (loading || activeTile || !tiles.length) return;
  const {slot, url} = tiles.shift();
  const img = new Image();
  activeTile = img;
  img.onload = img.onerror = event => {
    img.onload = img.onerror = null;
    activeTile = null;
    // A setting change removes the old slots while a tile is in flight.
    if (slot.isConnected) {
      if (event.type === "load") {
        img.alt = slot.alt;
        img.onclick = slot.onclick;
        slot.replaceWith(img);
      } else {
        slot.alt = "Preview unavailable";
      }
    }
    loadNextTile();
  };
  img.src = url;
}
function refreshStrip() {
  clearTimeout(stripTimer);
  tiles.length = 0;
  const strip = $("strip");
  strip.replaceChildren();
  stripTimer = setTimeout(() => {
    if (!$("duration").validity.valid) return;
    [0, 0.25, 0.5, 0.75, 1].forEach((t) => {
      const q = params(); q.set("t", t.toFixed(2)); q.set("small", "1");
      const fig = document.createElement("figure");
      const im = document.createElement("img");
      im.alt = "Preview at " + t.toFixed(2);
      im.onclick = () => { S.t = t; $("t").value = t; refresh(); };
      const cap = document.createElement("figcaption"); cap.textContent = "t = " + t.toFixed(2);
      fig.appendChild(im); fig.appendChild(cap); strip.appendChild(fig);
      tiles.push({slot: im, url: "/api/frame?" + q.toString()});
    });
    loadNextTile();
  }, 120);
}
function changed() { refresh(); refreshStrip(); }

async function init() {
  META = await (await fetch("/api/meta")).json();
  const list = $("tlist");
  META.transitions.forEach((tr, i) => {
    const b = document.createElement("button");
    b.className = "tbtn" + (tr.name === S.transition ? " active" : "");
    b.innerHTML = `<span class="n">${String(i + 1).padStart(2, "0")}</span><span>${tr.name}</span>`;
    b.onclick = () => {
      S.transition = tr.name;
      document.querySelectorAll(".tbtn").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      $("desc").textContent = tr.info;
      changed();
    };
    list.appendChild(b);
  });
  $("desc").textContent = META.transitions[0].info;
  const fill = (id, items, sel) => { items.forEach((v) => { const o = document.createElement("option"); o.value = v; o.textContent = v; if (v === sel) o.selected = true; $(id).appendChild(o); }); };
  fill("scene_a", META.scenes, "coast"); fill("scene_b", META.scenes, "city");
  fill("easing", META.easings, "ease-in-out"); fill("direction", META.directions, "left");
  ["scene_a", "scene_b", "easing", "direction", "fps", "resolution"].forEach((id) => $(id).onchange = changed);
  $("duration").oninput = changed;
  $("seed").oninput = () => { $("v_seed").textContent = $("seed").value; changed(); };
  $("t").oninput = () => { S.t = Number($("t").value); refresh(); };
  const keys = $("keys");
  [0, 0.25, 0.5, 0.75, 1].forEach((t) => { const b = document.createElement("button"); b.textContent = t.toFixed(2);
    b.onclick = () => { S.t = t; $("t").value = t; refresh(); }; keys.appendChild(b); });
  $("m_comp").onclick = () => { S.matte = false; $("m_comp").classList.add("on"); $("m_matte").classList.remove("on"); changed(); };
  $("m_matte").onclick = () => { S.matte = true; $("m_matte").classList.add("on"); $("m_comp").classList.remove("on"); changed(); };
  $("play").onclick = togglePlay;
  $("exp_mp4").onclick = () => exportAs("mp4");
  $("exp_gif").onclick = () => exportAs("gif");
  $("exp_matte").onclick = () => exportAs("matte-webm");
  $("exp_png").onclick = () => exportAs("matte-zip");
  changed();
}
function togglePlay() {
  if (!S.playing && !$("duration").reportValidity()) return;
  S.playing = !S.playing;
  $("play").textContent = S.playing ? "❚❚ Pause" : "▶ Play";
  if (!S.playing) { clearInterval(timer); return; }
  const start = performance.now();
  timer = setInterval(() => {
    if (loading || !$("duration").validity.valid) return;
    const dur = Number($("duration").value) * 1000;
    const e = ((performance.now() - start) % (dur + 700)) / dur;
    S.t = Math.min(1, e); $("t").value = S.t; refresh();
  }, 1000 / 15);
}
async function exportAs(fmt) {
  if (!$("duration").reportValidity()) return;
  if (S.playing) togglePlay();
  const btns = document.querySelectorAll(".actions button"); btns.forEach((b) => (b.disabled = true));
  $("status").textContent = "Rendering " + fmt + " …";
  try {
    const body = Object.fromEntries(params());
    body.format = fmt;
    const res = await fetch("/api/export", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    if (!res.ok) { throw new Error(await res.text()); }
    const blob = await res.blob();
    const cd = res.headers.get("Content-Disposition") || "";
    const name = (cd.match(/filename="([^"]+)"/) || [])[1] || ("wipedeck." + fmt);
    const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = name; a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 60000);
    $("status").textContent = "Exported " + name + " (" + (blob.size / 1024).toFixed(0) + " KB).";
  } catch (e) { $("status").textContent = "Export failed: " + e.message; }
  btns.forEach((b) => (b.disabled = false));
}
init();
</script>
</body>
</html>
"""


def _spec_from(q: dict, *, preview: bool = True) -> tuple[RenderSpec, float, bool, bool]:
    def one(key: str, default: str) -> str:
        v = q.get(key, default)
        return v[0] if isinstance(v, list) else str(v)

    default_size = f"{PREVIEW_W}x{PREVIEW_H}" if preview else "1280x720"
    try:
        w, h = map(int, one("resolution", default_size).lower().split("x"))
    except ValueError as exc:
        raise ValueError("resolution must look like 1280x720") from exc
    spec = RenderSpec(
        transition=one("transition", "ink-bleed"),
        scene_a=one("scene_a", "coast"),
        scene_b=one("scene_b", "city"),
        easing=one("easing", "ease-in-out"),
        direction=one("direction", "left"),
        seed=int(float(one("seed", "7"))),
        duration=float(one("duration", "1.2")),
        fps=float(one("fps", "30")),
        width=w,
        height=h,
    )
    if spec.scene_a not in SCENE_NAMES or spec.scene_b not in SCENE_NAMES:
        raise ValueError("unknown scene")
    spec.validate()
    # Use one scale for both axes. GIFs share the preview's size budget.
    if (preview or one("format", "") == "gif") and max(w, h) > PREVIEW_W:
        scale = PREVIEW_W / max(w, h)
        spec.width = 2 * round(w * scale / 2)
        spec.height = 2 * round(h * scale / 2)
        spec.validate()
    t = float(np.clip(float(one("t", "0.5")), 0.0, 1.0))
    return spec, t, one("matte", "0") == "1", one("small", "0") == "1"


class _PreviewScenes:
    """One server's current built-in stills, accessed under its render lock."""

    def __init__(self) -> None:
        self._sources: dict[tuple[str, int, int], Source] = {}

    def pair(self, spec: RenderSpec) -> tuple[Source, Source]:
        # Built-ins depend only on name and effective preview dimensions.
        # Evict first so replacing a pair never retains four full images.
        a = (spec.scene_a, spec.height, spec.width)
        b = (spec.scene_b, spec.height, spec.width)
        for key in self._sources.keys() - {a, b}:
            del self._sources[key]
        for key in (a, b):
            if key not in self._sources:
                name, height, width = key
                source = Source(None, height, width, spec.fps, name)
                assert source.still is not None
                source.still.setflags(write=False)
                self._sources[key] = source
        return self._sources[a], self._sources[b]


def render_preview_png(q: dict, *, _scenes: _PreviewScenes | None = None) -> bytes:
    spec, t, matte, small = _spec_from(q)
    if _scenes is None:
        rgb, m = render_frame_at(spec, t)
    else:
        rgb, m = _sample(spec, t, *_scenes.pair(spec))
    if matte:
        g = to_uint8(m)
        img = Image.fromarray(np.dstack([g, g, g]), "RGB")
    else:
        img = Image.fromarray(to_uint8(rgb), "RGB")
    if small:
        img.thumbnail((320, 320), Image.Resampling.LANCZOS, reducing_gap=None)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def meta() -> dict:
    return {
        "transitions": [{"name": k, "info": v} for k, v in TRANSITION_INFO.items()],
        "easings": list(EASINGS),
        "directions": list(DIRECTIONS),
        "scenes": list(SCENE_NAMES),
    }


def export_bytes(body: dict) -> tuple[bytes, str, str]:
    """Render an export and return (data, filename, content_type)."""
    import zipfile

    fmt = str(body.get("format", "mp4"))
    spec, _, _, _ = _spec_from({k: str(v) for k, v in body.items()}, preview=False)
    name = f"wipedeck-{spec.transition}"
    with tempfile.TemporaryDirectory(prefix="wipedeck-studio-") as tmp:
        d = Path(tmp)
        if fmt == "matte-zip":
            out = d / "matte"
            render_to_file(spec, out, "matte")
            zpath = d / f"{name}-matte.zip"
            with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
                for p in sorted(out.glob("*.png")):
                    zf.write(p, p.name)
            return zpath.read_bytes(), zpath.name, "application/zip"
        ext = {"mp4": "mp4", "gif": "gif", "matte-webm": "webm"}.get(fmt)
        if ext is None:
            raise ValueError(f"unknown export format {fmt!r}")
        out = d / f"{name}.{ext}"
        render_to_file(spec, out, fmt)
        ctype = {"mp4": "video/mp4", "gif": "image/gif", "webm": "video/webm"}[ext]
        suffix = "-matte" if fmt == "matte-webm" else ""
        return out.read_bytes(), f"{name}{suffix}.{ext}", ctype


def create_studio_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    lock = threading.Lock()
    scenes = _PreviewScenes()

    class Handler(BaseHTTPRequestHandler):
        server_version = "wipedeck-studio/1.0"

        def log_message(self, fmt: str, *args: object) -> None:  # quiet by default
            return

        def _send(self, data: bytes, ctype: str, status: int = 200, filename: str | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            if filename:
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            url = urlparse(self.path)
            try:
                if url.path in ("/", "/index.html"):
                    self._send(_STUDIO_HTML.encode("utf-8"), "text/html; charset=utf-8")
                elif url.path == "/api/meta":
                    self._send(json.dumps(meta()).encode(), "application/json")
                elif url.path == "/api/frame":
                    with lock:
                        png = render_preview_png(parse_qs(url.query), _scenes=scenes)
                    self._send(png, "image/png")
                else:
                    self._send(b"not found", "text/plain", HTTPStatus.NOT_FOUND)
            except (ValueError, KeyError) as exc:
                self._send(f"bad request: {exc}".encode(), "text/plain", HTTPStatus.BAD_REQUEST)

        def do_POST(self) -> None:
            url = urlparse(self.path)
            if url.path != "/api/export":
                self._send(b"not found", "text/plain", HTTPStatus.NOT_FOUND)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length) or b"{}")
                with lock:
                    data, filename, ctype = export_bytes(body)
                self._send(data, ctype, filename=filename)
            except (ValueError, KeyError, RuntimeError) as exc:
                self._send(f"bad request: {exc}".encode(), "text/plain", HTTPStatus.BAD_REQUEST)

    return ThreadingHTTPServer((host, port), Handler)


def run_studio(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = False) -> None:
    server = create_studio_server(host, port)
    url = f"http://{host}:{server.server_address[1]}/"
    print(f"wipedeck studio: {url}  (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
