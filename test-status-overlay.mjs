import assert from "node:assert/strict";
import test from "node:test";
import { visibleWidth } from "@earendil-works/pi-tui";
import {
  AutomodeFooterComponent,
  chooseOverlayOption,
  showStatusOverlay,
} from "./status-overlay.ts";

const stripAnsi = (s) => s.replace(/\x1b\[[0-9;]*m/g, "");

const theme = {
  fg: (color, text) => `<${color}>${text}</${color}>`,
  bg: (color, text) => (color === "toolPendingBg" ? `\x1b[48;5;236m${text}\x1b[49m` : text),
  bold: (text) => text,
};

const plainTheme = {
  fg: (_color, text) => text,
  bg: (_color, text) => text,
  bold: (text) => text,
};

const kb = {
  matches(data, action) {
    if (action === "tui.select.cancel") return data === "\x1b";
    if (action === "tui.select.confirm") return data === "\r";
    if (action === "tui.select.up") return data === "\x1b[A";
    if (action === "tui.select.down") return data === "\x1b[B";
    if (action === "tui.select.pageUp") return data === "\x1b[5~";
    if (action === "tui.select.pageDown") return data === "\x1b[6~";
    if (action === "app.model.select") return data === "\x0c";
    return false;
  },
};

function makeSnapshot(overrides = {}) {
  return {
    enabled: true,
    rulesSummary: "none (no UI: asks blocked, prompts: block after 1 minute)",
    deciders: [
      { label: "2. Command", text: "python3 classify.py, running (allow < 0.1, llm 0.1-0.8, ask >= 0.8)" },
      { label: "3. LLM", text: "opendesign/claude-haiku-5.5, via Pi (two-stage, thinking: low)" },
    ],
    pipelineSummary: "1. Rules → 2. Command → 3. LLM",
    stage3Summary: "opendesign/claude-haiku-5.5 (two-stage, thinking: low)",
    stage3ModelLabel: "(opendesign) claude-haiku-5.5",
    stage3ModelShort: "claude-haiku-5.5",
    thinkingLevel: "low",
    sessionSummary: "3 allowed by rule, 1 by model, 0 asked, 0 blocked",
    sessionCompact: "3 rule · 1 model · 0 asked · 0 blocked",
    configPath: "~/.pi/agent/extensions/pi-automode-classifier/config.json",
    logPath: "~/.local/state/pi-automode-classifier/decisions.jsonl",
    ...overrides,
  };
}

function makeHarness(usePlainTheme = true) {
  let active = null;
  let renders = 0;
  const tui = {
    terminal: { rows: 40, columns: 120 },
    requestRender() {
      renders++;
    },
  };
  const ctx = {
    hasUI: true,
    mode: "tui",
    cwd: "/Users/elephant/Developer/projects/pi-plugins/pi-automode-classifier",
    model: { provider: "opendesign", id: "deepseek-v4.1-flash", contextWindow: 1_000_000 },
    getContextUsage: () => ({ percent: 14.1, contextWindow: 1_000_000 }),
    sessionManager: {
      getBranch: () => [],
      getSessionName: () => "",
    },
    ui: {
      custom(factory) {
        return new Promise((resolve) => {
          active = factory(tui, usePlainTheme ? plainTheme : theme, kb, (val) => {
            active = null;
            resolve(val);
          });
        });
      },
    },
  };
  return {
    ctx,
    get active() {
      return active;
    },
    get renders() {
      return renders;
    },
  };
}

test("toggle overlay renders rounded borders with 2-column horizontal padding and auto-closes", async () => {
  const h = makeHarness(true);
  const donePromise = showStatusOverlay(h.ctx, {
    mode: "toggle",
    autoCloseMs: 60,
    callbacks: {
      getSnapshot: async () => makeSnapshot({ enabled: true }),
      onToggleEnabled: async () => false,
      onPickModel: async () => {},
      onPickThinking: async () => {},
    },
  });

  await new Promise((r) => setTimeout(r, 5));
  assert.ok(h.active, "overlay component should be mounted");

  const width = 76;
  const lines = h.active.render(width);
  assert.ok(lines[0].startsWith("╭") && lines[0].endsWith("╮"));
  assert.ok(lines.at(-1).startsWith("╰") && lines.at(-1).endsWith("╯"));
  assert.ok(lines[0].includes("Auto mode · ON"));
  assert.ok(lines[0].includes("active · 1s"));
  // Top and bottom blank padding lines + 2-column left/right padding on body lines.
  assert.equal(lines[1], `│${" ".repeat(width - 2)}│`);
  assert.equal(lines.at(-2), `│${" ".repeat(width - 2)}│`);
  assert.ok(lines[2].startsWith("│  Pipeline"), `expected 2-column left pad, got: ${lines[2]}`);
  assert.ok(lines[2].endsWith("  │"), `expected 2-column right pad, got: ${lines[2]}`);
  for (const line of lines) {
    assert.equal(visibleWidth(line), width);
  }

  await donePromise;
  assert.equal(h.active, null, "overlay should auto-close after timeout");
});

test("toggle overlay supports manual dismiss and 'd' expansion to status mode", async () => {
  const h = makeHarness(true);
  const p1 = showStatusOverlay(h.ctx, {
    mode: "toggle",
    autoCloseMs: 5000,
    callbacks: {
      getSnapshot: async () => makeSnapshot({ enabled: false }),
      onToggleEnabled: async () => true,
      onPickModel: async () => {},
      onPickThinking: async () => {},
    },
  });
  await new Promise((r) => setTimeout(r, 5));
  h.active.handleInput("\r");
  await p1;
  assert.equal(h.active, null);

  const p2 = showStatusOverlay(h.ctx, {
    mode: "toggle",
    autoCloseMs: 5000,
    callbacks: {
      getSnapshot: async () => makeSnapshot({ enabled: true }),
      onToggleEnabled: async () => false,
      onPickModel: async () => {},
      onPickThinking: async () => {},
    },
  });
  await new Promise((r) => setTimeout(r, 5));
  h.active.handleInput("d");
  const lines = h.active.render(80);
  assert.ok(lines[0].includes("Auto mode · Status"));
  assert.ok(lines[0].includes("● ON"));
  assert.ok(lines.at(-1).includes("Space Toggle · m Model · t Thinking · Esc Close"));
  h.active.handleInput("\x1b");
  await p2;
});

test("status overlay toggles ON/OFF via Space and mouse click, and triggers model/thinking pickers", async () => {
  const h = makeHarness(true);
  let state = makeSnapshot({ enabled: true });
  let modelPicked = 0;
  let thinkingPicked = 0;

  const p = showStatusOverlay(h.ctx, {
    mode: "status",
    callbacks: {
      getSnapshot: async () => ({ ...state }),
      onToggleEnabled: async () => {
        state = { ...state, enabled: !state.enabled };
        return state.enabled;
      },
      onPickModel: async () => {
        modelPicked++;
        state = { ...state, stage3ModelLabel: "(google) gemini-3.5-flash-lite", stage3ModelShort: "gemini-3.5-flash-lite" };
      },
      onPickThinking: async () => {
        thinkingPicked++;
        state = { ...state, thinkingLevel: "high" };
      },
    },
  });
  await new Promise((r) => setTimeout(r, 5));

  const width = 96;
  let lines = h.active.render(width);
  assert.ok(lines[0].includes("● ON"));

  // Space toggles OFF
  h.active.handleInput(" ");
  await new Promise((r) => setTimeout(r, 10));
  lines = h.active.render(width);
  assert.ok(lines[0].includes("● OFF"));

  // Click top-right badge toggles back ON
  const badgeX = lines[0].indexOf("● OFF") + 1;
  h.active.handleMouse({ type: "click", button: "left", x: badgeX, y: 0, screenX: badgeX, screenY: 0, width, height: lines.length });
  await new Promise((r) => setTimeout(r, 10));
  lines = h.active.render(width);
  assert.ok(lines[0].includes("● ON"));

  // 'm' and 't' shortcuts
  h.active.handleInput("m");
  await new Promise((r) => setTimeout(r, 10));
  assert.equal(modelPicked, 1);
  lines = h.active.render(width);
  assert.ok(lines.at(-1).includes("(google) gemini-3.5-flash-lite • low"));

  h.active.handleInput("t");
  await new Promise((r) => setTimeout(r, 10));
  assert.equal(thinkingPicked, 1);
  lines = h.active.render(width);
  assert.ok(lines.at(-1).includes("(google) gemini-3.5-flash-lite • high"));

  // Click bottom-right model vs thinking hitboxes
  const bottom = lines.at(-1);
  const modelX = bottom.indexOf("(google)") + 2;
  const thinkX = bottom.lastIndexOf("high") + 1;
  h.active.handleMouse({ type: "click", button: "left", x: modelX, y: lines.length - 1, screenX: modelX, screenY: lines.length - 1, width, height: lines.length });
  await new Promise((r) => setTimeout(r, 10));
  assert.equal(modelPicked, 2);

  h.active.handleMouse({ type: "click", button: "left", x: thinkX, y: lines.length - 1, screenX: thinkX, screenY: lines.length - 1, width, height: lines.length });
  await new Promise((r) => setTimeout(r, 10));
  assert.equal(thinkingPicked, 2);

  h.active.handleInput("q");
  await p;
});

test("chooseOverlayOption filters searchable options and returns selected index", async () => {
  const h = makeHarness(true);
  const p = chooseOverlayOption(h.ctx, "Stage 3 Model", ["session (follow session model)", "opendesign/claude-haiku-5.5", "google/gemini-3.5-flash-lite"], true, 0);
  await new Promise((r) => setTimeout(r, 5));
  const rendered = h.active.render(60);
  assert.ok(rendered[0].includes("Stage 3 Model"));
  for (const ch of "gemini") h.active.handleInput(ch);
  h.active.handleInput("\r");
  const idx = await p;
  assert.equal(idx, 2);
});

test("AutomodeFooterComponent puts ensemble on left and automode • on/off flush-right on line 3 in dim gray", () => {
  let enabled = true;
  const footerData = {
    getGitBranch: () => "main",
    getExtensionStatuses: () => new Map([["ensemble", "ensemble: 1 waiting for a decision"]]),
    onBranchChange: () => () => {},
  };
  const h = makeHarness(false);
  const comp = new AutomodeFooterComponent(
    { requestRender() {} },
    theme,
    footerData,
    h.ctx,
    () => enabled,
    () => "high",
  );

  const width = 90;
  let lines = comp.render(width);
  assert.equal(lines.length, 3);

  const line3Plain = stripAnsi(lines[2]);
  assert.ok(line3Plain.startsWith("<dim>ensemble: 1 waiting for a decision</dim>"), `left status missing: ${line3Plain}`);
  assert.ok(line3Plain.endsWith("<dim>automode • on</dim>"), `right badge should use dim + dot separator: ${line3Plain}`);
  assert.ok(!line3Plain.includes("automode:"), "footer must use '•', not ':'");

  enabled = false;
  lines = comp.render(width);
  assert.ok(lines[2].endsWith("<dim>automode • off</dim>"));
  comp.dispose();
});

test("AutomodeFooterComponent joins multiple extension statuses with │, omits │ for one status, and truncates on narrow terminals", () => {
  let enabled = true;
  let statuses = new Map([
    ["ensemble", "ensemble • 1 running"],
    ["smart-compact", "• 71% · cleanup available"],
  ]);
  const footerData = {
    getGitBranch: () => "main",
    getExtensionStatuses: () => statuses,
    onBranchChange: () => () => {},
  };
  const h = makeHarness(false);
  const comp = new AutomodeFooterComponent(
    { requestRender() {} },
    theme,
    footerData,
    h.ctx,
    () => enabled,
    () => "high",
  );

  // Two statuses: joined by dim " │ ", both texts preserved verbatim, right badge unchanged.
  let lines = comp.render(120);
  const twoPlain = stripAnsi(lines[2]);
  assert.ok(
    twoPlain.startsWith("<dim>ensemble • 1 running</dim><dim> │ </dim><dim>• 71% · cleanup available</dim>"),
    `expected │ separator between statuses, got: ${twoPlain}`,
  );
  assert.ok(twoPlain.endsWith("<dim>automode • on</dim>"));

  enabled = false;
  lines = comp.render(120);
  assert.ok(stripAnsi(lines[2]).endsWith("<dim>automode • off</dim>"));

  // Single status: no vertical bar separator.
  statuses = new Map([["ensemble", "ensemble • 1 running"]]);
  lines = comp.render(120);
  const onePlain = stripAnsi(lines[2]);
  assert.ok(onePlain.startsWith("<dim>ensemble • 1 running</dim>"));
  assert.ok(!onePlain.includes("│"), `single status should not contain │, got: ${onePlain}`);

  // Narrow terminal: truncates cleanly without exceeding width.
  statuses = new Map([
    ["ensemble", "ensemble • 1 running"],
    ["smart-compact", "• 71% · cleanup available"],
  ]);
  const narrowComp = new AutomodeFooterComponent(
    { requestRender() {} },
    plainTheme,
    footerData,
    h.ctx,
    () => true,
    () => "high",
  );
  const narrowWidth = 40;
  const narrowLines = narrowComp.render(narrowWidth);
  for (const line of narrowLines) {
    assert.ok(visibleWidth(line) <= narrowWidth, `line exceeded width ${narrowWidth}: ${line}`);
  }
  assert.ok(narrowLines[2].startsWith("ensemble • 1 running │ "));

  narrowComp.dispose();
  comp.dispose();
});

test("AutomodeFooterComponent renders cost, (sub), cache hit rate, (auto), reasoning/non-reasoning models, and provider count", () => {
  const footerData = {
    getGitBranch: () => "main",
    getExtensionStatuses: () => new Map(),
    getAvailableProviderCount: () => 2,
    onBranchChange: () => () => {},
  };

  // Case 1: API-billed reasoning model with cost, cache hit rate, (auto), and multiple providers
  const apiCtx = {
    hasUI: true,
    mode: "tui",
    cwd: "/Users/elephant/Developer/projects/pi-plugins/pi-automode-classifier",
    model: { provider: "openai", id: "gpt-6.3-astra", contextWindow: 272_000, reasoning: true },
    modelRegistry: { isUsingOAuth: () => false },
    getContextUsage: () => ({ percent: 22.4, contextWindow: 272_000 }),
    sessionManager: {
      getBranch: () => [
        { message: { role: "assistant", usage: { input: 100_000, output: 20_000, cacheRead: 900_000, cacheWrite: 0, cost: { total: 0.425 } } } },
        { message: { role: "assistant", usage: { input: 50_000, output: 10_000, cacheRead: 450_000, cacheWrite: 0, cost: { total: 0.2 } } } },
      ],
      getSessionName: () => "",
    },
  };
  const apiComp = new AutomodeFooterComponent({ requestRender() {} }, plainTheme, footerData, apiCtx, () => false, () => "medium");
  const apiLines = apiComp.render(120);
  assert.ok(apiLines[1].includes("↑150k ↓30k R1.4M CH90.0% $0.625 22.4%/272k (auto)"), `unexpected line 2: ${apiLines[1]}`);
  assert.ok(apiLines[1].endsWith("(openai) gpt-6.3-astra • medium"), `unexpected model right: ${apiLines[1]}`);
  apiComp.dispose();

  // Case 2: OAuth subscription model shows (sub), thinking off shows "thinking off", autoCompactionEnabled=false omits (auto)
  const subCtx = {
    ...apiCtx,
    autoCompactionEnabled: false,
    modelRegistry: { isUsingOAuth: () => true },
  };
  const subComp = new AutomodeFooterComponent({ requestRender() {} }, plainTheme, footerData, subCtx, () => true, () => "off");
  const subLines = subComp.render(120);
  assert.ok(subLines[1].includes("$0.625 (sub) 22.4%/272k"), `expected (sub) without (auto), got: ${subLines[1]}`);
  assert.ok(!subLines[1].includes("(auto)"), `auto should be omitted when disabled: ${subLines[1]}`);
  assert.ok(subLines[1].endsWith("(openai) gpt-6.3-astra • thinking off"), `expected thinking off: ${subLines[1]}`);
  subComp.dispose();

  // Case 3: Non-reasoning model with single provider omits thinking level and (provider) prefix
  const singleProviderData = { ...footerData, getAvailableProviderCount: () => 1 };
  const plainModelCtx = {
    ...apiCtx,
    model: { provider: "deepseek", id: "deepseek-flash", contextWindow: 128_000, reasoning: false },
  };
  const plainComp = new AutomodeFooterComponent({ requestRender() {} }, plainTheme, singleProviderData, plainModelCtx, () => false, () => "low");
  const plainLines = plainComp.render(120);
  assert.ok(plainLines[1].endsWith("deepseek-flash"), `non-reasoning single-provider model should omit provider and thinking: ${plainLines[1]}`);
  assert.ok(!plainLines[1].includes("(deepseek)"), `single provider should omit (deepseek): ${plainLines[1]}`);
  assert.ok(!plainLines[1].includes("• low"), `non-reasoning model should omit thinking: ${plainLines[1]}`);
  plainComp.dispose();
});
