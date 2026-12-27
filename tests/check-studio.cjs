// Run against an already started local Studio. Playwright is a test-only dependency.
const assert = require("node:assert/strict");
const { readFile } = require("node:fs/promises");
const { chromium, firefox, webkit } = require("playwright");

async function checkPortrait(page, strip) {
  await page.setViewportSize({width: 1280, height: 800});
  await page.locator(".tbtn", {hasText: "split-curtain"}).click();
  await page.selectOption("#easing", "linear");
  await page.fill("#duration", "0.3");
  await page.selectOption("#fps", "24");
  await page.selectOption("#resolution", "1080x1920");
  await page.click("#m_matte");
  await page.locator("#keys button").nth(1).click();
  // While the first thumbnail is pending, the main preview must still follow
  // the current settings. No other thumbnail should enter the render queue.
  await page.waitForFunction(() => {
    const img = document.getElementById("preview");
    if (!img.naturalWidth) return false;
    const q = new URL(img.src).searchParams;
    return q.get("resolution") === "1080x1920" && q.get("matte") === "1" &&
      Number(q.get("t")) === 0.25;
  }, null, {timeout: 90000});
  assert.equal(strip.requests, 1);
  strip.release();
  await page.waitForFunction(() => {
    const ready = (img, t) => {
      if (!img?.complete || !img.naturalWidth) return false;
      const q = new URL(img.src).searchParams;
      return q.get("resolution") === "1080x1920" && q.get("fps") === "24" &&
        q.get("duration") === "0.3" && q.get("matte") === "1" &&
        q.get("transition") === "split-curtain" && q.get("easing") === "linear" &&
        Number(q.get("t")) === t;
    };
    const strip = Array.from(document.querySelectorAll("#strip img"));
    return ready(document.getElementById("preview"), 0.25) &&
      strip.length === 5 && strip.every((img, i) => ready(img, i / 4));
  }, null, {timeout: 90000});
  assert.equal(strip.requests, 6, "One old tile and five current tiles");
  const result = await page.evaluate(() => {
    const preview = document.getElementById("preview");
    const canvas = document.createElement("canvas");
    canvas.width = preview.naturalWidth;
    canvas.height = 1;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(preview, 0, -Math.floor(preview.naturalHeight / 2));
    const pixels = ctx.getImageData(0, 0, canvas.width, 1).data;
    let revealed = 0;
    for (let i = 0; i < pixels.length; i += 4) if (pixels[i] > 127) revealed++;
    const size = img => [img.naturalWidth, img.naturalHeight, getComputedStyle(img).objectFit];
    return {preview: size(preview), strip: Array.from(document.querySelectorAll("#strip img"), size), revealed};
  });
  assert.deepEqual(result.preview, [540, 960, "contain"]);
  for (const tile of result.strip) assert.deepEqual(tile, [180, 320, "contain"]);
  // Seven frames. At t=0.25 the nearest frame is index 2, one third open.
  assert.equal(result.revealed, 186, "Unexpected split-curtain matte at the second key");

  const response = page.waitForResponse(res => new URL(res.url()).pathname === "/api/export",
    {timeout: 120000});
  const download = page.waitForEvent("download", {timeout: 120000});
  await page.click("#exp_gif");
  const exported = await response;
  assert.equal(exported.status(), 200);
  const file = await download;
  assert.equal(file.suggestedFilename(), "wipedeck-split-curtain.gif");
  const gif = await readFile(await file.path());
  assert.equal(gif.length, Number(exported.headers()["content-length"]));
  assert.match(gif.toString("ascii", 0, 6), /^GIF8[79]a$/);
  assert.deepEqual([gif.readUInt16LE(6), gif.readUInt16LE(8)], result.preview.slice(0, 2));
}

async function main() {
  const root = new URL(process.argv[2]);
  assert.equal(root.protocol, "http:");
  assert.equal(root.hostname, "127.0.0.1");
  const engine = process.env.STUDIO_BROWSER || "chromium";
  const engines = {chromium, firefox, webkit};
  assert.ok(Object.hasOwn(engines, engine), "Use chromium, firefox or webkit");
  const options = engine === "chromium" ? {executablePath: process.env.CHROMIUM_PATH} : {};
  const browser = await engines[engine].launch(options);
  try {
    const page = await browser.newPage();
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    await page.route("**/*", route =>
      new URL(route.request().url()).origin === root.origin ? route.continue() : route.abort());
    const strip = {requests: 0};
    const release = new Promise(resolve => { strip.release = resolve; });
    const thumbnail = url => url.origin === root.origin && url.pathname === "/api/frame" &&
      url.searchParams.get("small") === "1";
    await page.route(thumbnail, async route => {
      strip.requests++;
      if (strip.requests === 1) {
        const response = await route.fetch({timeout: 90000});
        await release;
        await route.fulfill({ response });
      } else {
        await route.continue();
      }
    });
    await Promise.all([
      page.waitForRequest(req => thumbnail(new URL(req.url())), {timeout: 90000}),
      page.goto(root.href, {waitUntil:"domcontentloaded"}),
    ]);
    for (const width of [1280, 900, 800, 768, 420, 390, 360, 320]) {
      await page.setViewportSize({width, height: 800});
      await page.evaluate(() => new Promise(resolve =>
        requestAnimationFrame(() => requestAnimationFrame(resolve))));
      const layout = await page.evaluate(() => {
        const controls = Array.from(document.querySelectorAll("button,select,input,textarea"))
          .filter(item => item.offsetWidth && item.offsetHeight);
        return {
          page: document.documentElement.scrollWidth,
          count: controls.length,
          outside: controls.filter(item => {
            const box = item.getBoundingClientRect();
            return box.left < -1 || box.right > window.innerWidth + 1;
          }).map(item => item.id || item.textContent.trim().slice(0, 40))
        };
      });
      assert.ok(layout.count > 0, "No controls rendered");
      assert.equal(layout.page, width, "Unexpected horizontal page scroll at " + width);
      assert.deepEqual(layout.outside, [], "Offscreen controls at " + width);
    }
    const unlabelled = await page.locator("input,select,textarea").evaluateAll(fields =>
      fields.filter(field => field.type !== "hidden" && !field.labels?.length &&
        !field.getAttribute("aria-label") && !field.getAttribute("aria-labelledby"))
        .map(field => field.id || field.tagName));
    assert.deepEqual(unlabelled, [], "Missing label");
    assert.deepEqual(errors, []);
    const schemes = await page.locator("select").evaluateAll(fields =>
      fields.map(field => getComputedStyle(field).colorScheme));
    assert.ok(schemes.length > 0, "Expected a native menu");
    assert.ok(schemes.every(s => s.split(" ").includes("dark")),
      "Use a dark native menu background with the light Studio text");
    await checkPortrait(page, strip);
    assert.deepEqual(errors, []);
    console.log("Studio passed at eight widths with a portrait preview and GIF in " + engine);
  } finally {
    await browser.close();
  }
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
