// End-to-end check in Chromium. Usage: node tests/browser.mjs <site url> <output folder>
import { createRequire } from "node:module";
import { mkdirSync } from "node:fs";
const { chromium } = createRequire(process.env.PLAYWRIGHT_FROM ?? import.meta.url)("playwright");
const [url, out] = process.argv.slice(2);
mkdirSync(out, { recursive: true });
const browser = await chromium.launch(process.env.CHROME ? { executablePath: process.env.CHROME } : {});
const context = await browser.newContext({ viewport: { width: 1440, height: 900 }, acceptDownloads: true, permissions: ["clipboard-read", "clipboard-write"] });
const page = await context.newPage();
page.setDefaultTimeout(8000);
const problems = [];
page.on("pageerror", (e) => problems.push(`page error: ${e.message}`));
page.on("console", (m) => { if (m.type() === "error" && !/fonts\.g|ERR_|api\/results|404/.test(m.text())) problems.push(`console: ${m.text()}`); });
const check = (ok, text) => { console.log(ok ? "ok " : "BAD", text); if (!ok) problems.push(text); };
const shot = (name) => page.screenshot({ path: `${out}/${name}.png` });
const button = (name) => page.getByRole("button", { name, exact: true });
const validate = () => button("Validate and download").click();
const valid = async () => { await validate(); const ok = await button("Download .py").isEnabled(); await button("Keep editing").click(); return ok; };
const save = async (name) => { await validate(); const [d] = await Promise.all([page.waitForEvent("download"), button("Download .py").click()]); await d.saveAs(`${out}/${name}`); return d.suggestedFilename(); };
const fact = (name) => page.locator(".facts div").filter({ has: page.locator("dt", { hasText: name }) }).locator("dd").innerText();
const blocks = () => page.locator(".block").count();

await page.goto(`${url}/designer/index.html`, { waitUntil: "load" });
await page.waitForSelector(".block");
await page.waitForTimeout(500);
check(await blocks() === 4, "starter model has four blocks");
await shot("1-start");
await page.locator(".designer").evaluate((e) => scrollTo(0, e.getBoundingClientRect().top + scrollY - 78)); // the whole canvas in view

// Click a layer: it goes in before the prediction. Then drag one in and wire it by hand.
await page.locator(".palette-item", { hasText: "Dropout" }).first().click();
check(await blocks() === 5 && await valid(), "clicking a layer inserts it and keeps the model valid");
await page.locator("#p-rate").fill("0");
await page.getByRole("tab", { name: "Keras code" }).click();
await page.locator(".cm-scroller").evaluate((e) => e.scrollTo(0, e.scrollHeight / 2));
await page.waitForTimeout(200);
check((await page.locator(".cm-content").innerText()).includes("rate=0, "), "a dropout of 0 stays 0");
await page.getByRole("tab", { name: /Settings/ }).click();
await page.locator(".palette-item", { hasText: "Softplus (U-Net)" }).scrollIntoViewIfNeeded();
const dense = page.locator(".palette-item", { hasText: "Fully connected layer" });
await dense.dragTo(page.locator(".canvas"), { targetPosition: { x: 640, y: 330 } });
check(await blocks() === 6 && !await valid(), "a dropped, unconnected layer blocks the download");
await shot("2-unconnected");
await validate();
check(await page.locator(".checks .failed").count() >= 2 && /not ready/.test(await page.locator(".validate h2").innerText()), "validation lists what is wrong");
await shot("2-invalid");
await button("Keep editing").click();
const at = async (text, side) => { const b = await page.locator(".block", { hasText: text }).locator(`.react-flow__handle-${side}`).boundingBox(); return [b.x + b.width / 2, b.y + b.height / 2]; };
const wire = async (a, b) => { await page.mouse.move(...await at(a, "bottom")); await page.mouse.down(); const t = await at(b, "top"); await page.mouse.move(t[0] - 20, t[1] - 20, { steps: 6 }); await page.mouse.move(...t, { steps: 4 }); await page.mouse.up(); };
await wire("Dropout", "Dense");
await wire("Dense", "Prediction");
check(await valid(), "wiring by hand makes it valid again");
await page.locator("#model-name").fill("Hand made 1");
await button("Tidy").click();
check(await save("handmade.py") === "Hand_made_1.py", "download uses the model name");
await button("Undo").click(); await button("Undo").click();
check(await page.locator("#model-name").inputValue() === "MyModel", "undo restores the name");
await page.locator(".block", { hasText: "Dense" }).click();
await page.keyboard.press("Delete");
check(await blocks() === 5 && await valid(), "deleting a block closes the gap");

// The input follows the user's own data.
check((await page.locator(".data-warning").innerText()).includes("last column"), "a warning explains the data format");
await validate();
await page.locator("#validate-channels").fill("256");
check(await page.locator(".checks .passed").count() === 5 && (await page.locator(".validate").innerText()).includes("257 columns"), "validation follows the number of channels");
await shot("2-valid");
await button("Keep editing").click();
check(await page.locator("#length").inputValue() === "256", "the number of channels is kept");
await page.getByRole("tab", { name: "Benchmark models" }).click();
await page.locator(".palette-item.model", { hasText: "IPA" }).click();
await page.waitForTimeout(400);
await page.locator("#length").fill("5");
await validate();
check(await button("Download .py").isDisabled() && (await page.locator(".checks .failed").allInnerTexts()).join().includes(":"), "too few channels for a layer is caught");
await shot("2-short");
await button("Keep editing").click();
await page.locator("#length").fill("700");

// Several datasets have the same number of channels: the picked one must stay shown.
const datasets = await page.evaluate(() => window.NIRBENCH_DATA.datasets.map((d) => [d.id, d.features]));
const select = page.getByLabel("Use the length of a benchmark dataset");
let kept = 0, plotted = 0;
await page.locator(".react-flow__pane").click({ position: { x: 20, y: 200 } }); // nothing selected
for (const [id, features] of datasets) {
  await select.selectOption(id);
  if (await select.inputValue() === id && await page.locator("#length").inputValue() === String(features)) kept++;
  await page.waitForSelector(".spectrum polyline");
  if ((await page.locator(".spectrum polyline").getAttribute("points")).split(" ").length === features) plotted++;
}
check(kept === datasets.length, `${kept} of ${datasets.length} datasets stay selected`);
check(plotted === datasets.length, `${plotted} of ${datasets.length} mean spectra are drawn`);
const tenth = datasets.find(([id]) => id.startsWith("10-"))[0];
await select.selectOption(tenth);
await page.waitForTimeout(700);
await page.reload(); await page.waitForSelector(".block");
check(await select.inputValue() === tenth, "dataset 10 stays selected after a reload");

// Two kernel widths in parallel, with one block.
await button("New").click();
await page.waitForTimeout(600); // the view moves to the new model
await page.getByRole("tab", { name: "Layers" }).click();
await page.locator(".block", { hasText: "Conv1D" }).click();
await page.keyboard.press("Delete");
await page.locator(".block", { hasText: "Spectrum" }).click();
await page.waitForSelector(".block.selected");
await page.locator(".palette-item", { hasText: "Multi-scale Conv1D" }).click();
await page.locator("#p-kernel_sizes").fill("7, 7");
check(/each kernel width once/.test(await page.locator(".inspector .notice").innerText()), "repeated kernel widths are explained");
await page.locator("#p-kernel_sizes").fill("7, 31");
await page.locator("#p-filters").fill("8");
check(await fact("Receptive field") === "7, 31 channels" && await fact("Output shape") === "(174, 16)", "the multi-scale block shows a receptive field per branch");
check(await page.locator(".spectrum .seen").count() === 2 && /31 channels.*nm/.test((await page.locator(".seen-range").allInnerTexts()).join()), `the spectrum highlights them: ${(await page.locator(".seen-range").allInnerTexts()).join("; ")}`);
await shot("8-multi");
const left = await page.locator(".spectrum .seen").first().getAttribute("x");
await page.locator(".place input").fill("20");
check(await page.locator(".spectrum .seen").first().getAttribute("x") !== left, "the highlight moves along the spectrum");
await page.locator(".palette-item", { hasText: "Largest value in each window" }).click();
await page.locator(".palette-item", { hasText: "1D convolution along the spectrum" }).click();
await page.locator("#p-kernel_size").fill("5");
check(await fact("Receptive field") === "40 channels", "a later convolution counts the layers before it");
await shot("8-deep");
await page.locator(".react-flow__pane").click({ position: { x: 20, y: 200 } });
check(await fact("Convolutional receptive fields") === "7, 31, 40 channels" && await fact("Benchmark compatibility") === "30/30 datasets", "the overview lists receptive fields and compatibility");
await shot("8-overview");
await page.locator("#model-name").fill("cnn");
await validate();
const command = page.locator(".command code");
check(await command.innerText() === `python benchmark_newmodel.py --model-file cnn.py --dataset ${tenth}`, "the benchmark command uses the model name and dataset");
await button("Copy command").click();
check(await page.evaluate(() => navigator.clipboard.readText()) === await command.innerText(), "the command is copied");
check(/reproduces the architecture and parameter count/.test(await page.locator(".checks").innerText()), "validation does not claim trained weights");
await shot("8-command");
await page.locator("#benchmark-task").selectOption("");
check(await command.innerText() === "python benchmark_newmodel.py --model-file cnn.py", "the command can run all 30 tasks");
await button("Keep editing").click();
await save("cnn.py");
const count = await blocks();
await page.locator("input[type=file]").setInputFiles(`${out}/cnn.py`);
await page.waitForTimeout(400);
check(await blocks() === count && await page.locator(".block", { hasText: "Multi-scale" }).count() === 1, "a downloaded multi-scale block opens as one block");
await page.locator("#length").fill("300"); await page.locator("#length").fill("174");
check(await select.inputValue() === "", "a typed length does not guess a dataset");
await page.locator("#length").fill("700");
await page.getByRole("tab", { name: "Benchmark models" }).click();

// Every benchmark model from the assets folder.
await page.getByRole("tab", { name: "Benchmark models" }).click();
const names = await page.locator(".palette-item.model b").allInnerTexts();
check(names.length === 14, `${names.length} benchmark models listed`);
for (const name of names) {
  await page.locator(".palette-item.model").filter({ has: page.locator("b", { hasText: new RegExp(`^${name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}$`) }) }).click();
  await page.waitForFunction(() => !document.querySelector(".palette-item.model:disabled"));
  await page.waitForTimeout(350);
  const failed = await page.locator(".message.failed").count();
  check(!failed && await valid(), `${name}: ${await blocks()} blocks, ${await fact("Benchmark compatibility")}, receptive fields ${name === "SpectraTr" ? "none (no convolution)" : await fact("Convolutional receptive fields")}`);
  const file = await save(`models/${name.replace(/\W+/g, "_")}.py`);
  check(!(await page.evaluate(() => window.NIRBENCH_DATA.models.map((m) => m.id))).includes(file.replace(/\.py$/, "")), `${name}: ${file} does not reuse a built-in benchmark name`);
  if (["DeepSpectra", "SpectralUNet", "MarkSpectra"].includes(name)) await shot(`3-${name}`);
}

// Open a downloaded file again, and refuse bad ones.
await page.locator("input[type=file]").setInputFiles(`${out}/handmade.py`);
await page.waitForTimeout(400);
check(await blocks() === 6 && await page.locator("#model-name").inputValue() === "Hand_made_1", "a downloaded file opens again");
await page.locator("input[type=file]").setInputFiles({ name: "bad.py", mimeType: "text/x-python", buffer: Buffer.from("def build_model(n):\n    while True:\n        pass\n") });
await page.waitForTimeout(400);
check(await page.locator(".message.failed").count() === 1 && await blocks() === 6, `a bad file is refused and the design stays: ${await page.locator(".message").innerText()}`);
await page.getByRole("tab", { name: "Keras code" }).click();
await shot("4-code");

// Deep link, reload, and links from the main page.
await page.goto(`${url}/index.html`, { waitUntil: "load" });
await page.locator("#models").scrollIntoViewIfNeeded();
await page.waitForTimeout(700);
await shot("5-site-models");
check(await page.getByText("Open in designer").count() === 14, "14 model cards link to the designer");
await page.getByRole("link", { name: "Open SCNet in the model designer" }).click();
await page.waitForFunction(() => document.querySelectorAll(".block").length === 16);
await page.waitForTimeout(700);
await page.locator(".block", { hasText: "Concatenate" }).click();
await shot("6-scnet");
await page.reload(); await page.waitForSelector(".block");
check(await blocks() === 16, "a reload keeps the design");
await page.setViewportSize({ width: 390, height: 844 });
await page.waitForTimeout(300);
await page.screenshot({ path: `${out}/7-phone.png`, fullPage: true });
check(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), "no sideways scrolling on a phone");
await browser.close();
console.log(problems.length ? `PROBLEMS\n${problems.join("\n")}` : "all browser checks passed");
process.exit(problems.length ? 1 : 0);
