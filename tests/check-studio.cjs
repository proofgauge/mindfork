// Run against an already started local Studio. Playwright is a test-only dependency.
const assert = require("node:assert/strict");
const { chromium, firefox, webkit } = require("playwright");

async function checkLinks(page, enabled) {
  const preset = await page.locator("#preset").inputValue();
  for (const [selector, suffix] of [["#dlPng", ".png"], ["#dlJson", "-analysis.json"]]) {
    const link = page.locator(selector);
    assert.equal(await link.getAttribute("download"), enabled ? preset + suffix : null);
    assert.equal(await link.getAttribute("aria-disabled"), enabled ? null : "true");
    if (!enabled) assert.equal(await link.getAttribute("href"), null);
  }
}

function editorState(page) {
  return page.evaluate(() => ({
    url: location.href,
    documentTime: performance.timeOrigin,
    controls: Array.from(document.querySelectorAll("select,input"), el => [el.id, el.value]),
    preview: document.querySelector("#preview").currentSrc,
    hidden: document.querySelector("#preview").hidden,
    summary: document.querySelector("#stats").textContent
  }));
}

async function save(page, selector, filename) {
  const before = await editorState(page);
  await checkLinks(page, true);
  const [file] = await Promise.all([
    page.waitForEvent("download"),
    page.locator(selector).click()
  ]);
  assert.equal(file.suggestedFilename(), filename);
  const chunks = [];
  for await (const chunk of await file.createReadStream()) chunks.push(chunk);
  assert.equal(await file.failure(), null);
  assert.deepEqual(await editorState(page), before, "Export changed the open editor");
  await checkLinks(page, true);
  return Buffer.concat(chunks);
}

async function main() {
  const root = new URL(process.argv[2]);
  assert.equal(root.protocol, "http:");
  assert.equal(root.hostname, "127.0.0.1");
  const engine = process.env.STUDIO_BROWSER || "chromium";
  const type = { chromium, firefox, webkit }[engine];
  assert.ok([chromium, firefox, webkit].includes(type), "Unsupported STUDIO_BROWSER");
  const browser = await type.launch(type === chromium ? {executablePath: process.env.CHROMIUM_PATH} : {});
  try {
    const page = await browser.newPage();
    const ready = () => page.waitForFunction(() => {
      const image = document.querySelector("#preview");
      return !image.hidden && image.complete && image.naturalWidth === 960 &&
        image.naturalHeight === 600 && document.querySelector("#dlPng").hasAttribute("href") &&
        document.querySelector("#dlJson").hasAttribute("href");
    });
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    await page.route("**/*", route =>
      new URL(route.request().url()).origin === root.origin ? route.continue() : route.abort());
    await page.goto(root.href, {waitUntil:"domcontentloaded"});
    await page.waitForLoadState("networkidle", {timeout:12000}).catch(() => {});
    for (const width of [1280, 900, 800, 768, 420, 390, 360, 320]) {
      await page.setViewportSize({width, height: 800});
      await page.waitForFunction(w => innerWidth === w, width);
      await page.evaluate(() => new Promise(resolve =>
        requestAnimationFrame(() => requestAnimationFrame(resolve))));
      const layout = await page.evaluate(() => {
        const controls = Array.from(document.querySelectorAll("button,select,input,textarea,a[href]"))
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
      await page.waitForFunction(() => document.getElementById("preview").naturalWidth > 0 &&
        document.getElementById("stats").textContent.includes("PRESET:"));
      if (width <= 760) {
        const nav = page.getByRole("navigation");
        await nav.getByText("Preview", {exact:true}).click();
        await page.waitForFunction(() => {
          const box = document.querySelector("#preview").getBoundingClientRect();
          return box.top >= 42 && box.top < innerHeight && box.width >= innerWidth - 30;
        });
        await nav.getByText("Settings", {exact:true}).click();
        await page.waitForFunction(() => {
          const top = document.querySelector("#preset").getBoundingClientRect().top;
          return top >= 42 && top < innerHeight;
        });
      }
    }
    await ready();
    await checkLinks(page, true);
    const download = page.locator("#dlJson");
    const before = await download.getAttribute("href");
    assert.equal(await page.locator("#v_plasticity").textContent(), "0.12");
    assert.equal(await page.locator("#v_noise").textContent(), "0.04");
    assert.equal(await page.locator("#seed").inputValue(), "7");

    // A quick edit before the first response must use the newly selected values.
    const changed = await page.locator("#preset").evaluate(preset => {
      const original = preset.value;
      preset.selectedIndex = 1;
      preset.dispatchEvent(new Event("input", {bubbles: true}));
      // Range values can serialize as "0" or "0.0". Seeds must retain all digits.
      const values = {
        noise: document.getElementById("noise").valueAsNumber,
        plasticity: document.getElementById("plasticity").valueAsNumber,
        seed: document.getElementById("seed").value
      };
      preset.value = original;
      preset.dispatchEvent(new Event("input", {bubbles: true}));
      return values;
    });
    assert.deepEqual(changed, {noise: 0.02, plasticity: 0, seed: "11"});
    await ready();
    const range = page.locator('input[type="range"]:enabled').first();
    await range.evaluate(element => {
      for (let index = 0; index < 5; index++) {
        element.stepUp();
        element.dispatchEvent(new Event("input", {bubbles:true}));
      }
      assertPending();
      function assertPending() {
        for (const link of document.querySelectorAll("#dlPng,#dlJson")) {
          if (link.hasAttribute("href") || link.hasAttribute("download") ||
              link.getAttribute("aria-disabled") !== "true") throw Error("Stale download");
        }
      }
    });
    await page.waitForFunction(() => document.querySelector("#dlJson").hasAttribute("href"));
    assert.notEqual(await download.getAttribute("href"), before);
    await page.locator("#resetBtn").click();
    await page.waitForFunction(() => document.querySelector("#dlJson").hasAttribute("href"));
    assert.equal(await download.getAttribute("href"), before);
    await page.route("**/api/analyze?**", route => route.abort(), {times:1});
    await range.press("ArrowRight");
    await page.getByText("Preview unavailable.", {exact:false}).waitFor();
    assert.equal(await download.getAttribute("href"), null);
    await checkLinks(page, false);
    await page.locator("#retryBtn").click();
    await ready();
    await checkLinks(page, true);
    assert.equal(await range.evaluate(input => input.valueAsNumber), 1.05);
    await page.locator("#resetBtn").click();
    await page.waitForFunction(() => document.querySelector("#dlPng").hasAttribute("href"));
    await page.locator("#seed").fill("-1");
    assert.equal(await download.getAttribute("href"), null);
    assert.equal(await page.locator("#dlPng").getAttribute("href"), null);
    await checkLinks(page, false);

    const response = page.waitForResponse(res => {
      const url = new URL(res.url());
      return url.pathname === "/api/render.png" && url.searchParams.get("progress") === "0.25";
    });
    await page.evaluate(() => {
      for (const [id, value] of [["seed", "23"], ["progress", "25"]]) {
        const input = document.getElementById(id);
        input.value = value;
        input.dispatchEvent(new Event("input", {bubbles: true}));
      }
    });
    const preview = await (await response).body();
    await ready();
    assert.equal(await page.locator("#v_progress").textContent(), "25%");
    const png = await save(page, "#dlPng", "twin-attractor-fork.png");
    assert.ok(png.equals(preview), "Export must match the partial preview");
    const data = JSON.parse(await save(page, "#dlJson", "twin-attractor-fork-analysis.json"));
    assert.equal(data.seed, 23);
    assert.equal(data.sample_indices[0], 0);
    assert.equal(data.sample_indices.at(-1), data.steps - 1);
    assert.equal(data.trajectory_a.length, data.sample_indices.length);
    await page.locator("#resetBtn").click();
    await ready();
    await checkLinks(page, true);
    assert.equal(await download.getAttribute("href"), before);
    assert.equal(await page.locator("#seed").inputValue(), "7");
    assert.equal(await page.locator("#v_progress").textContent(), "100%");
    assert.deepEqual(errors, []);
    const schemes = await page.locator("select").evaluateAll(fields =>
      fields.map(field => getComputedStyle(field).colorScheme));
    assert.ok(schemes.length > 0, "Expected a native menu");
    assert.ok(schemes.every(s => s.split(" ").includes("dark")),
      "Use a dark native menu background with the light Studio text");
    console.log(engine + " passed at eight widths with editing, partial PNG and full JSON checks");
  } finally {
    await browser.close();
  }
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
