// Run with an installed Pi runtime: node --test test-approval.mjs
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { after, test } from "node:test";
import { visibleWidth } from "@earendil-works/pi-tui";
import { showApprovalPrompt } from "./approval-prompt.ts";

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "amc-approval-test-"));
process.env.PI_CODING_AGENT_DIR = tmp;
process.env.XDG_STATE_HOME = tmp;
const { default: extension, DEFAULTS, LOG_FILE } = await import("./index.ts");
after(() => fs.rmSync(tmp, { recursive: true, force: true }));

const keys = { up: "up", down: "down", pageUp: "pageUp", pageDown: "pageDown", select: "confirm", escape: "cancel" };
const kb = {
  matches: (data, id) => id === `tui.select.${keys[data]}`,
  getKeys: (id) => Object.keys(keys).filter((key) => id === `tui.select.${keys[key]}`),
};
const choices = ["Allow once", "Allow for this session", "Block", "Allow example for this session", "Always allow example"];
const title = "Auto mode: allow bash? [Stage 1 rule]";
const prompt = { title, choices, details: "模型理由\n" + "example argument ".repeat(140) + "final-argument", timeoutMs: 60_000 };

function ui() {
  const tui = { terminal: { rows: 24 }, requestRender() {} };
  const theme = { fg: (_color, text) => text, bold: (text) => text };
  const mounted = Promise.withResolvers();
  return {
    mounted: mounted.promise,
    opens: 0,
    notify() {},
    custom(factory, options) {
      this.opens++;
      assert.equal(options.blocked.kind, "question");
      return new Promise((resolve) => mounted.resolve(factory(tui, theme, kb, resolve)));
    },
  };
}

function guard(timeoutMs) {
  const handlers = {};
  const display = ui();
  extension({ on: (event, handler) => { handlers[event] = handler; }, registerCommand() {} }, {
    log: true, decider: [], promptTimeoutMs: timeoutMs, rules: { ...DEFAULTS.rules, ask: ["niri msg output *"] },
  });
  return {
    display,
    ask: (signal) => handlers.tool_call({ toolName: "bash", input: { command: "niri msg output test" } },
      { cwd: tmp, mode: "tui", hasUI: true, ui: display, signal }),
  };
}

for (const width of [60, 80]) test(`approval dialog keeps header and choices visible at ${width}x24`, async (t) => {
  let now = 0;
  t.mock.method(performance, "now", () => now);
  const display = ui();
  const answer = showApprovalPrompt({ ui: display }, prompt);
  const dialog = await display.mounted;
  try {
    const first = dialog.render(width);
    assert.match(first.find((line) => line.includes(title)), /60s$/);
    assert.ok(first.length < 24 && first.every((line) => visibleWidth(line) <= width));
    for (const choice of choices) assert.ok(first.some((line) => line.trim().replace(/^→ /, "") === choice));
    assert.ok(first.some((line) => line.includes("模型理由")));
    assert.ok(!first.some((line) => line.includes("final-argument")));
    for (let i = 0; i < 100; i++) dialog.handleInput("pageDown");
    now = 1001;
    const last = dialog.render(width);
    assert.match(last.find((line) => line.includes(title)), /59s$/);
    assert.ok(last.some((line) => line.includes("final-argument")));
    dialog.handleInput("down");
    dialog.handleInput("select");
    assert.deepEqual(await answer, { kind: "choice", choice: "Allow for this session" });
  } finally { dialog.dispose(); }
});

test("TUI deadline blocks and is logged as timeout", async () => {
  const { ask } = guard(25);
  const result = await ask();
  assert.equal(result.block, true);
  assert.match(result.reason, /got no answer/);
  assert.equal(JSON.parse(fs.readFileSync(LOG_FILE, "utf8").trim().split("\n").at(-1)).by, "timeout");
});

test("approval at the deadline is a timeout even if the timer has not fired yet", async (t) => {
  let now = 0;
  t.mock.method(performance, "now", () => now);
  const display = ui();
  const answer = showApprovalPrompt({ ui: display }, prompt);
  const dialog = await display.mounted;
  now = 60_000;
  dialog.handleInput("select");
  assert.deepEqual(await answer, { kind: "timeout" });
});

test("untimed dialog has no seconds; Escape and cancellation are not timeouts", async () => {
  const { display, ask } = guard(0);
  const first = ask();
  const queued = new AbortController();
  const second = ask(queued.signal);
  const dialog = await display.mounted;
  queued.abort();
  assert.doesNotMatch(dialog.render(80).find((line) => line.includes("Auto mode")), /\d+s$/);
  dialog.handleInput("escape");
  assert.match((await first).reason, /user blocked/);
  assert.match((await second).reason, /prompt was cancelled/);
  assert.equal(display.opens, 1);
});
