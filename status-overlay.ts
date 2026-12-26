import { homedir } from "node:os";
import { isAbsolute, relative, resolve, sep } from "node:path";
import type { ExtensionContext, Theme } from "@earendil-works/pi-coding-agent";
import {
  Input,
  Key,
  matchesKey,
  truncateToWidth,
  visibleWidth,
  wrapTextWithAnsi,
  type Component,
  type OverlayOptions,
  type TUI,
  type TuiMouseEvent,
} from "@earendil-works/pi-tui";

export type StatusOverlayMode = "toggle" | "status";

export interface StatusSnapshot {
  enabled: boolean;
  configError?: string;
  rulesSummary: string;
  deciders: { label: string; text: string }[];
  pipelineSummary: string;
  stage3Summary: string;
  stage3ModelLabel: string;
  stage3ModelShort: string;
  thinkingLevel: string;
  sessionSummary: string;
  sessionCompact: string;
  configPath: string;
  logPath: string;
}

export interface StatusOverlayCallbacks {
  getSnapshot: () => Promise<StatusSnapshot>;
  onToggleEnabled: () => Promise<boolean>;
  onPickModel: (ctx: ExtensionContext) => Promise<void>;
  onPickThinking: (ctx: ExtensionContext) => Promise<void>;
}

const ALL_THINKING_LEVELS = ["off", "minimal", "low", "medium", "high", "xhigh", "max"] as const;

let aiModelsPromise: Promise<{
  getSupportedThinkingLevels?: (model: unknown) => string[];
  clampThinkingLevel?: (model: unknown, level: string) => string;
}> | undefined;

async function loadAiModels() {
  aiModelsPromise ??= import("@earendil-works/pi-ai/models").catch(() => ({}));
  return aiModelsPromise;
}

export async function supportedThinkingLevelsFor(model: unknown): Promise<string[]> {
  if (!model || typeof model !== "object") return [...ALL_THINKING_LEVELS];
  const mod = await loadAiModels();
  if (typeof mod.getSupportedThinkingLevels === "function") {
    try {
      const levels = mod.getSupportedThinkingLevels(model);
      if (Array.isArray(levels) && levels.length > 0) return levels;
    } catch {
      // Fall back to reasoning flag inspection below.
    }
  }
  const reasoning = Boolean((model as { reasoning?: unknown }).reasoning);
  return reasoning ? [...ALL_THINKING_LEVELS] : ["off"];
}

export async function clampThinkingLevelFor(model: unknown, level: string): Promise<string> {
  if (!model || typeof model !== "object") return level;
  const mod = await loadAiModels();
  if (typeof mod.clampThinkingLevel === "function") {
    try {
      const clamped = mod.clampThinkingLevel(model, level);
      if (typeof clamped === "string" && clamped) return clamped;
    } catch {
      // Fall back to supported-level check below.
    }
  }
  const supported = await supportedThinkingLevelsFor(model);
  if (supported.includes(level)) return level;
  return supported[0] ?? "off";
}

// ---- Overlay surface & border primitives (aligned with pi-btw / pi-visor) ----

export function getSurfaceBg(theme: Theme): string {
  if (typeof theme.bg !== "function") return "";
  const sample = theme.bg("toolPendingBg", "\0");
  const idx = sample.indexOf("\0");
  return idx > 0 ? sample.slice(0, idx) : "";
}

export function applySurfaceBg(line: string, bg: string): string {
  if (!bg) return line;
  const patched = line.replace(/\x1b\[([0-9;]*)m/g, (match, params: string) => {
    if (params === "") return match + bg;
    const codes = params.split(";");
    let resetsBg = false;
    for (let i = 0; i < codes.length; i++) {
      const c = Number(codes[i]);
      if (c === 0 || c === 49) {
        resetsBg = true;
      } else if (c === 48) {
        resetsBg = false;
        if (codes[i + 1] === "5") i += 2;
        else if (codes[i + 1] === "2") i += 4;
      } else if ((c >= 40 && c <= 47) || (c >= 100 && c <= 107)) {
        resetsBg = false;
      }
    }
    return resetsBg ? match + bg : match;
  });
  return bg + patched + "\x1b[49m";
}

export function renderInlineBorderRule(
  width: number,
  leftCorner: string,
  rightCorner: string,
  leftLabel: string,
  rightLabel: string,
  paintBorder: (text: string) => string,
  surfaceBg = "",
): { line: string; rightStart: number; rightEnd: number } {
  const gutter = 1;
  const span = Math.max(0, width - 2 * gutter);
  const leftW = leftLabel ? visibleWidth(leftLabel) : 0;
  const rightW = rightLabel ? visibleWidth(rightLabel) : 0;
  const leftBlockW = leftW > 0 ? 1 + 1 + leftW + 1 : 0;
  const rightBlockW = rightW > 0 ? 1 + rightW + 1 + 1 : 0;

  let useLeft = leftW > 0;
  let useRight = rightW > 0;
  if (useLeft && useRight && leftBlockW + rightBlockW + 1 > span) useLeft = false;
  if (useRight && rightBlockW > span) useRight = false;
  if (useLeft && !useRight && leftBlockW > span) useLeft = false;

  const lCorner = paintBorder(leftCorner);
  const rCorner = paintBorder(rightCorner);

  let middle: string;
  let rightStart = Infinity;
  let rightEnd = -1;

  if (useLeft && useRight) {
    const fill = Math.max(1, span - leftBlockW - rightBlockW);
    middle = paintBorder("─ ") + leftLabel + paintBorder(` ${"─".repeat(fill)} `) + rightLabel + paintBorder(" ─");
    rightStart = gutter + leftBlockW + fill + 1;
    rightEnd = rightStart + rightW;
  } else if (useLeft) {
    const fill = Math.max(0, span - leftBlockW);
    middle = paintBorder("─ ") + leftLabel + paintBorder(` ${"─".repeat(fill)}`);
  } else if (useRight) {
    const fill = Math.max(0, span - rightBlockW);
    middle = paintBorder(`${"─".repeat(fill)} `) + rightLabel + paintBorder(" ─");
    rightStart = gutter + fill + 1;
    rightEnd = rightStart + rightW;
  } else {
    middle = paintBorder("─".repeat(span));
  }

  const raw = lCorner + middle + rCorner;
  return { line: surfaceBg ? applySurfaceBg(raw, surfaceBg) : raw, rightStart, rightEnd };
}

export function frameOverlayContent(
  line: string,
  innerWidth: number,
  edge: string,
  padX: number,
  surfaceBg = "",
): string {
  let fitted = line;
  let cells = visibleWidth(fitted);
  if (cells > innerWidth) {
    fitted = truncateToWidth(fitted, innerWidth, "…");
    cells = visibleWidth(fitted);
  }
  const pad = padX > 0 ? " ".repeat(padX) : "";
  const framed = edge + pad + fitted + " ".repeat(Math.max(0, innerWidth - cells)) + pad + edge;
  return surfaceBg ? applySurfaceBg(framed, surfaceBg) : framed;
}

// ---- Nested overlay picker (aligned with pi-btw chooseOverlayOption) ----

export async function chooseOverlayOption(
  ctx: ExtensionContext,
  title: string,
  options: string[],
  searchable = false,
  initialIndex = 0,
): Promise<number | undefined> {
  return ctx.ui.custom<number | undefined>(
    (tui, theme, kb, done) => {
      const input = new Input();
      let selected = Math.max(0, Math.min(initialIndex, Math.max(0, options.length - 1)));
      const matches = () => {
        const needle = input.getValue().trim().toLowerCase();
        return options
          .map((label, i) => ({ label, i }))
          .filter(({ label }) => !needle || label.toLowerCase().includes(needle));
      };
      return {
        get focused() {
          return input.focused;
        },
        set focused(value: boolean) {
          input.focused = value && searchable;
        },
        invalidate() {
          input.invalidate();
        },
        handleInput(data: string) {
          const items = matches();
          if (kb.matches(data, "tui.select.cancel")) return done(undefined);
          if (kb.matches(data, "tui.select.confirm") || data === "\n") {
            if (items[selected]) done(items[selected].i);
            return;
          }
          if (kb.matches(data, "tui.select.up") || (!searchable && data === "k")) {
            selected = Math.max(0, selected - 1);
          } else if (kb.matches(data, "tui.select.down") || (!searchable && data === "j")) {
            selected = Math.min(Math.max(0, items.length - 1), selected + 1);
          } else if (searchable) {
            input.handleInput(data);
            selected = 0;
          }
          tui.requestRender();
        },
        render(width: number) {
          const padX = Math.min(2, Math.max(0, Math.floor((width - 6) / 2)));
          const inner = Math.max(1, width - 2 - 2 * padX);
          const surfaceBg = getSurfaceBg(theme);
          const paintBorder = (text: string) => theme.fg("borderMuted", text);
          const edge = paintBorder("│");
          const frame = (text: string) => frameOverlayContent(text, inner, edge, padX, surfaceBg);
          const blank = frame("");
          const top = renderInlineBorderRule(
            width,
            "╭",
            "╮",
            truncateToWidth(theme.fg("text", theme.bold(title)), Math.max(1, width - 6), "…"),
            "",
            paintBorder,
            surfaceBg,
          ).line;
          const hint = truncateToWidth(theme.fg("muted", "↑↓ select · ↵ confirm · Esc cancel"), Math.max(0, width - 6), "");
          const bottom = renderInlineBorderRule(width, "╰", "╯", hint, "", paintBorder, surfaceBg).line;
          const allMatches = matches();
          selected = Math.max(0, Math.min(selected, Math.max(0, allMatches.length - 1)));
          const maxVisible = 8;
          const start = Math.max(0, Math.min(selected - Math.floor(maxVisible / 2), Math.max(0, allMatches.length - maxVisible)));
          const visible = allMatches.slice(start, start + maxVisible);
          return [
            top,
            blank,
            ...(searchable ? [...input.render(inner).map(frame), blank] : []),
            ...visible.map(({ label }, i) => {
              const isSelected = i + start === selected;
              return frame(theme.fg(isSelected ? "accent" : "text", `${isSelected ? "›" : " "} ${label}`));
            }),
            ...(visible.length ? [] : [frame(theme.fg("muted", "No matches"))]),
            blank,
            bottom,
          ];
        },
      };
    },
    { overlay: true, overlayOptions: { width: 60, anchor: "center" } },
  );
}

// ---- Main status & toggle overlay ----

function formatKvRows(
  theme: Theme,
  rows: { label: string; value: string; color?: "text" | "muted" | "warning" | "success" }[],
  innerWidth: number,
  labelWidth = 14,
): string[] {
  const out: string[] = [];
  const effectiveLabel = Math.min(labelWidth, Math.max(8, Math.floor(innerWidth * 0.32)));
  const valueWidth = Math.max(1, innerWidth - effectiveLabel);
  for (const row of rows) {
    if (!row.label && !row.value) {
      out.push("");
      continue;
    }
    const rawLabel = row.label.length >= effectiveLabel ? `${row.label.slice(0, effectiveLabel - 1)} ` : row.label.padEnd(effectiveLabel);
    const styledLabel = theme.fg("muted", rawLabel);
    const valueText = row.color && row.color !== "text" ? theme.fg(row.color, row.value) : theme.fg("text", row.value);
    const wrapped = wrapTextWithAnsi(valueText, valueWidth);
    const contPad = " ".repeat(effectiveLabel);
    wrapped.forEach((seg, idx) => {
      out.push(idx === 0 ? styledLabel + seg : contPad + seg);
    });
  }
  return out;
}

function buildBodyLines(theme: Theme, snapshot: StatusSnapshot, mode: StatusOverlayMode, innerWidth: number): string[] {
  if (mode === "toggle") {
    const rows: { label: string; value: string; color?: "text" | "muted" | "warning" | "success" }[] = [
      ...(snapshot.configError ? [{ label: "Config error", value: snapshot.configError, color: "warning" as const }] : []),
      {
        label: "Pipeline",
        value: snapshot.enabled ? snapshot.pipelineSummary : "Paused for this session (classifier cache cleared)",
        color: snapshot.enabled ? "text" : "muted",
      },
      { label: "Stage 3", value: snapshot.stage3Summary, color: "text" },
      { label: "Session", value: snapshot.sessionCompact, color: "muted" },
    ];
    return formatKvRows(theme, rows, innerWidth, 12);
  }

  const rows: { label: string; value: string; color?: "text" | "muted" | "warning" | "success" }[] = [
    ...(snapshot.configError ? [{ label: "Config error", value: snapshot.configError, color: "warning" as const }] : []),
    { label: "1. Rules", value: snapshot.rulesSummary, color: "text" },
    ...snapshot.deciders.map((d) => ({ label: d.label, value: d.text, color: "text" as const })),
    { label: "", value: "" },
    { label: "Session", value: snapshot.sessionSummary, color: "text" },
    { label: "Config", value: snapshot.configPath, color: "muted" },
    { label: "Log", value: snapshot.logPath, color: "muted" },
  ];
  return formatKvRows(theme, rows, innerWidth, 15);
}

export async function showStatusOverlay(
  ctx: ExtensionContext,
  options: {
    mode: StatusOverlayMode;
    autoCloseMs?: number;
    callbacks: StatusOverlayCallbacks;
  },
): Promise<void> {
  let snapshot = await options.callbacks.getSnapshot();
  let mode: StatusOverlayMode = options.mode;
  const overlayOptions: OverlayOptions = {
    width: "70%",
    minWidth: 36,
    anchor: "center",
    margin: { top: 1, left: 2, right: 2 },
  };

  return ctx.ui.custom<void>(
    (tui, theme, kb, done) => {
      let closed = false;
      let busy = false;
      let scrollOffset = 0;
      let viewportRows = 1;
      let cachedWidth = 0;
      let cachedBody: string[] = [];
      let topRightStart = Infinity;
      let topRightEnd = -1;
      let bottomRow = -1;
      let modelStartX = Infinity;
      let modelEndX = -1;
      let thinkingStartX = Infinity;

      const autoMs = mode === "toggle" ? (options.autoCloseMs ?? 5000) : 0;
      let deadline: number | undefined = autoMs > 0 ? performance.now() + autoMs : undefined;
      let timer: ReturnType<typeof setTimeout> | undefined;

      const clearTimer = () => {
        if (timer !== undefined) {
          clearTimeout(timer);
          timer = undefined;
        }
        deadline = undefined;
      };

      const finish = () => {
        if (closed) return;
        closed = true;
        clearTimer();
        done();
      };

      const remaining = () => (deadline === undefined ? Infinity : deadline - performance.now());

      const tick = () => {
        if (closed || deadline === undefined) return;
        const ms = remaining();
        if (ms <= 0) return finish();
        tui.requestRender();
        const nextTickMs = Math.max(50, Math.ceil(ms - (Math.ceil(ms / 1000) - 1) * 1000));
        timer = setTimeout(tick, nextTickMs);
      };

      if (deadline !== undefined) tick();

      const invalidateBody = () => {
        cachedWidth = 0;
      };

      const refreshSnapshot = async () => {
        snapshot = await options.callbacks.getSnapshot();
        invalidateBody();
        if (!closed) tui.requestRender();
      };

      const runAsyncAction = (fn: () => Promise<void>) => {
        if (busy || closed) return;
        busy = true;
        clearTimer();
        void fn()
          .then(() => refreshSnapshot())
          .finally(() => {
            busy = false;
            if (!closed) tui.requestRender();
          });
      };

      const clampScroll = () => {
        const maxOffset = Math.max(0, cachedBody.length - viewportRows);
        scrollOffset = Math.max(0, Math.min(scrollOffset, maxOffset));
      };

      const scrollBy = (delta: number) => {
        clearTimer();
        scrollOffset += delta;
        clampScroll();
        tui.requestRender();
      };

      return {
        dispose() {
          closed = true;
          clearTimer();
        },
        invalidate() {
          invalidateBody();
        },
        handleMouse(event: TuiMouseEvent) {
          if (closed || busy) return;
          if (event.type === "wheel") {
            if (event.wheelDelta) scrollBy(event.wheelDelta);
            return {
              handled: true as const,
              render: true,
              target: {
                component: this as unknown as Component,
                originX: event.screenX - event.x,
                originY: event.screenY - event.y,
                width: event.width,
                height: event.height,
              },
            };
          }
          if (event.type !== "click" || event.button !== "left") return;
          if (mode === "status" && event.y === 0 && event.x >= topRightStart && event.x < topRightEnd) {
            runAsyncAction(async () => {
              await options.callbacks.onToggleEnabled();
            });
            return {
              handled: true as const,
              render: true,
              target: {
                component: this as unknown as Component,
                originX: event.screenX - event.x,
                originY: event.screenY - event.y,
                width: event.width,
                height: event.height,
              },
            };
          }
          if (mode === "status" && event.y === bottomRow && event.x >= modelStartX && event.x < modelEndX) {
            if (event.x >= thinkingStartX) {
              runAsyncAction(() => options.callbacks.onPickThinking(ctx));
            } else {
              runAsyncAction(() => options.callbacks.onPickModel(ctx));
            }
            return {
              handled: true as const,
              render: true,
              target: {
                component: this as unknown as Component,
                originX: event.screenX - event.x,
                originY: event.screenY - event.y,
                width: event.width,
                height: event.height,
              },
            };
          }
          return undefined;
        },
        handleInput(data: string) {
          if (closed || busy) return;
          if (mode === "toggle") {
            if (kb.matches(data, "tui.select.cancel") || kb.matches(data, "tui.select.confirm") || data === "\n" || data === " " || data === "q" || data === "Q") {
              return finish();
            }
            if (data === "d" || data === "D") {
              clearTimer();
              mode = "status";
              scrollOffset = 0;
              invalidateBody();
              tui.requestRender();
              return;
            }
            if (kb.matches(data, "tui.select.up") || data === "k") return scrollBy(-1);
            if (kb.matches(data, "tui.select.down") || data === "j") return scrollBy(1);
            return;
          }

          // Status mode
          if (kb.matches(data, "tui.select.cancel") || data === "q" || data === "Q") return finish();
          if (data === " ") {
            runAsyncAction(async () => {
              await options.callbacks.onToggleEnabled();
            });
            return;
          }
          if (data === "m" || data === "M" || kb.matches(data, "app.model.select")) {
            runAsyncAction(() => options.callbacks.onPickModel(ctx));
            return;
          }
          if (data === "t" || data === "T") {
            runAsyncAction(() => options.callbacks.onPickThinking(ctx));
            return;
          }
          if (kb.matches(data, "tui.select.up") || data === "k") return scrollBy(-1);
          if (kb.matches(data, "tui.select.down") || data === "j") return scrollBy(1);
          if (kb.matches(data, "tui.select.pageUp") || matchesKey(data, Key.pageUp)) return scrollBy(-Math.max(1, viewportRows - 1));
          if (kb.matches(data, "tui.select.pageDown") || matchesKey(data, Key.pageDown)) return scrollBy(Math.max(1, viewportRows - 1));
        },
        render(width: number) {
          const padX = Math.min(2, Math.max(0, Math.floor((width - 6) / 2)));
          const inner = Math.max(1, width - 2 - 2 * padX);
          if (inner !== cachedWidth) {
            cachedWidth = inner;
            cachedBody = buildBodyLines(theme, snapshot, mode, inner);
          }

          const maxBodyRows = Math.max(3, Math.floor(tui.terminal.rows * 0.72) - 4);
          viewportRows = Math.min(cachedBody.length, maxBodyRows);
          clampScroll();
          const scrollable = cachedBody.length > viewportRows;
          const visibleBody = cachedBody.slice(scrollOffset, scrollOffset + viewportRows);

          const surfaceBg = getSurfaceBg(theme);
          const paintBorder = (text: string) => theme.fg("borderMuted", text);
          const edge = paintBorder("│");
          const frame = (text: string) => frameOverlayContent(text, inner, edge, padX, surfaceBg);
          const blank = frame("");

          let topLeft: string;
          let topRight: string;
          if (mode === "toggle") {
            const stateBadge = theme.fg(snapshot.enabled ? "success" : "warning", snapshot.enabled ? "ON" : "OFF");
            topLeft = `${theme.fg("text", theme.bold("Auto mode"))}${theme.fg("muted", " · ")}${stateBadge}`;
            const secs = deadline === undefined ? "" : ` · ${Math.max(1, Math.ceil(remaining() / 1000))}s`;
            topRight = theme.fg("muted", `${snapshot.enabled ? "active" : "paused"}${secs}`);
          } else {
            topLeft = `${theme.fg("text", theme.bold("Auto mode"))}${theme.fg("muted", " · Status")}`;
            topRight = theme.fg(snapshot.enabled ? "success" : "warning", snapshot.enabled ? "● ON" : "● OFF");
          }

          const top = renderInlineBorderRule(width, "╭", "╮", topLeft, topRight, paintBorder, surfaceBg);
          topRightStart = top.rightStart;
          topRightEnd = top.rightEnd;

          const leftHintText =
            mode === "toggle"
              ? `${scrollable ? "↑↓ Scroll · " : ""}Enter / Esc Close · d Details`
              : `${scrollable ? "↑↓ Scroll · " : ""}Space Toggle · m Model · t Thinking · Esc Close`;
          const compactLeftHint =
            mode === "toggle" ? "Enter / Esc · d Details" : "Space · m Model · t Think · Esc";

          const span = Math.max(0, width - 2);
          const maxRightWidth = Math.max(1, width - 6);
          const fullModel = `${snapshot.stage3ModelLabel} • ${snapshot.thinkingLevel}`;
          const shortModel = `${snapshot.stage3ModelShort} • ${snapshot.thinkingLevel}`;
          const fitsBoth = (left: string, right: string) => visibleWidth(left) + 3 + visibleWidth(right) + 3 + 1 <= span;

          let chosenLeft = leftHintText;
          let rightPlain: string;
          if (fitsBoth(leftHintText, fullModel)) {
            rightPlain = fullModel;
          } else if (fitsBoth(leftHintText, shortModel)) {
            rightPlain = shortModel;
          } else if (fitsBoth(compactLeftHint, shortModel)) {
            chosenLeft = compactLeftHint;
            rightPlain = shortModel;
          } else {
            chosenLeft = compactLeftHint;
            rightPlain =
              visibleWidth(shortModel) <= maxRightWidth
                ? shortModel
                : truncateToWidth(snapshot.stage3ModelShort, maxRightWidth, "…");
          }

          const bottom = renderInlineBorderRule(
            width,
            "╰",
            "╯",
            theme.fg("muted", chosenLeft),
            theme.fg("muted", rightPlain),
            paintBorder,
            surfaceBg,
          );
          bottomRow = 1 + 1 + visibleBody.length + 1;
          modelStartX = bottom.rightStart;
          modelEndX = bottom.rightEnd;
          thinkingStartX =
            (rightPlain === fullModel || rightPlain === shortModel) && Number.isFinite(bottom.rightStart)
              ? bottom.rightEnd - visibleWidth(snapshot.thinkingLevel)
              : Infinity;

          return [top.line, blank, ...visibleBody.map(frame), blank, bottom.line];
        },
      };
    },
    { overlay: true, overlayOptions },
  );
}

// ---- Persistent right-aligned footer badge (automode • on / automode • off) ----

interface FooterDataSubset {
  getGitBranch(): string | null;
  getExtensionStatuses(): ReadonlyMap<string, string>;
  getAvailableProviderCount?: () => number;
  onBranchChange(callback: () => void): () => void;
}

function formatFooterTokens(count: number): string {
  if (count < 1000) return String(count);
  if (count < 10_000) return `${(count / 1000).toFixed(1)}k`;
  if (count < 1_000_000) return `${Math.round(count / 1000)}k`;
  if (count < 10_000_000) return `${(count / 1_000_000).toFixed(1)}M`;
  return `${Math.round(count / 1_000_000)}M`;
}

function formatFooterCwd(cwd: string, home = homedir()): string {
  if (!home) return cwd;
  const resolvedCwd = resolve(cwd);
  const resolvedHome = resolve(home);
  const rel = relative(resolvedHome, resolvedCwd);
  const insideHome = rel === "" || (rel !== ".." && !rel.startsWith(`..${sep}`) && !isAbsolute(rel));
  if (!insideHome) return cwd;
  return rel === "" ? "~" : `~${sep}${rel}`;
}

function sanitizeSingleLine(text: string): string {
  return text.replace(/[\r\n\t]/g, " ").replace(/ +/g, " ").trim();
}

export function alignLeftRight(left: string, right: string, width: number): string {
  const cleanWidth = Math.max(1, width);
  let safeLeft = left;
  let leftW = visibleWidth(safeLeft);
  if (leftW > cleanWidth) {
    safeLeft = truncateToWidth(safeLeft, cleanWidth, "…");
    leftW = visibleWidth(safeLeft);
  }
  const rightW = visibleWidth(right);
  const minGap = leftW > 0 && rightW > 0 ? 2 : 0;
  if (leftW + minGap + rightW <= cleanWidth) {
    const gap = Math.max(0, cleanWidth - leftW - rightW);
    return `${safeLeft}${" ".repeat(gap)}${right}`;
  }
  const availRight = cleanWidth - leftW - minGap;
  if (availRight > 0) {
    const truncRight = truncateToWidth(right, availRight, "");
    const gap = Math.max(0, cleanWidth - leftW - visibleWidth(truncRight));
    return `${safeLeft}${" ".repeat(gap)}${truncRight}`;
  }
  return safeLeft;
}

interface UsageLike {
  input?: number;
  output?: number;
  cacheRead?: number;
  cacheWrite?: number;
  cost?: { total?: number };
}

function summarizeBranchTokens(ctx: ExtensionContext): {
  input: number;
  output: number;
  cacheRead: number;
  cacheWrite: number;
  cost: number;
} {
  let input = 0;
  let output = 0;
  let cacheRead = 0;
  let cacheWrite = 0;
  let cost = 0;
  try {
    const branch = (ctx.sessionManager?.getBranch?.() ?? []) as { message?: { role?: string; usage?: UsageLike } }[];
    for (const entry of branch) {
      const u = entry?.message?.role === "assistant" ? entry.message.usage : undefined;
      if (!u) continue;
      if (typeof u.input === "number") input += u.input;
      if (typeof u.output === "number") output += u.output;
      if (typeof u.cacheRead === "number") cacheRead += u.cacheRead;
      if (typeof u.cacheWrite === "number") cacheWrite += u.cacheWrite;
      if (typeof u.cost?.total === "number" && Number.isFinite(u.cost.total)) cost += u.cost.total;
    }
  } catch {
    // Ignore stale session manager during shutdown.
  }
  return { input, output, cacheRead, cacheWrite, cost };
}

function isAutoCompactionEnabled(ctx: ExtensionContext): boolean {
  const raw = ctx as {
    autoCompactionEnabled?: boolean;
    settingsManager?: { getCompactionEnabled?: () => boolean };
  };
  if (typeof raw.autoCompactionEnabled === "boolean") return raw.autoCompactionEnabled;
  if (typeof raw.settingsManager?.getCompactionEnabled === "function") {
    return Boolean(raw.settingsManager.getCompactionEnabled());
  }
  return true;
}

export class AutomodeFooterComponent implements Component {
  private readonly tui: TUI;
  private readonly theme: Theme;
  private readonly footerData: FooterDataSubset;
  private readonly ctx: ExtensionContext;
  private readonly isEnabled: () => boolean;
  private readonly getSessionThinking?: () => string;
  private readonly unsubscribeBranch: () => void;
  private disposed = false;

  constructor(
    tui: TUI,
    theme: Theme,
    footerData: FooterDataSubset,
    ctx: ExtensionContext,
    isEnabled: () => boolean,
    getSessionThinking?: () => string,
  ) {
    this.tui = tui;
    this.theme = theme;
    this.footerData = footerData;
    this.ctx = ctx;
    this.isEnabled = isEnabled;
    this.getSessionThinking = getSessionThinking;
    this.unsubscribeBranch = footerData.onBranchChange(() => this.tui.requestRender());
  }

  invalidate(): void {}

  dispose(): void {
    this.disposed = true;
    this.unsubscribeBranch();
  }

  render(width: number): string[] {
    if (this.disposed) return [];
    let pwd = "~";
    let sessionName: string | undefined;
    let contextUsage: ReturnType<NonNullable<ExtensionContext["getContextUsage"]>> | undefined;
    let model: ExtensionContext["model"] | undefined;
    let thinking = "low";
    try {
      pwd = formatFooterCwd(this.ctx.cwd ?? process.cwd());
      sessionName = this.ctx.sessionManager?.getSessionName?.();
      contextUsage = this.ctx.getContextUsage?.();
      model = this.ctx.model;
      thinking = this.getSessionThinking?.() || (this.ctx as { thinkingLevel?: string }).thinkingLevel || "low";
    } catch {
      return [];
    }

    const branch = this.footerData.getGitBranch();
    if (branch) pwd = `${pwd} (${branch})`;
    const cleanSessionName = sessionName ? sanitizeSingleLine(sessionName) : "";
    const pwdText = cleanSessionName ? `${pwd} • ${cleanSessionName}` : pwd;
    const pwdLine = truncateToWidth(this.theme.fg("dim", pwdText), width, this.theme.fg("dim", "…"));

    const totals = summarizeBranchTokens(this.ctx);
    const tokenParts: string[] = [];
    if (totals.input > 0) tokenParts.push(`↑${formatFooterTokens(totals.input)}`);
    if (totals.output > 0) tokenParts.push(`↓${formatFooterTokens(totals.output)}`);
    if (totals.cacheRead > 0) tokenParts.push(`R${formatFooterTokens(totals.cacheRead)}`);
    if (totals.cacheWrite > 0) tokenParts.push(`W${formatFooterTokens(totals.cacheWrite)}`);
    const cacheDenom = totals.input + totals.cacheRead + totals.cacheWrite;
    if (totals.cacheRead > 0 && cacheDenom > 0) {
      tokenParts.push(`CH${((totals.cacheRead / cacheDenom) * 100).toFixed(1)}%`);
    }
    const reg = this.ctx.modelRegistry as { isUsingOAuth?: (m: unknown) => boolean } | undefined;
    const usingSubscription = Boolean(model && reg?.isUsingOAuth?.(model));
    if (totals.cost > 0 || usingSubscription) {
      tokenParts.push(`$${totals.cost.toFixed(3)}${usingSubscription ? " (sub)" : ""}`);
    }

    const contextWindow = contextUsage?.contextWindow ?? model?.contextWindow ?? 0;
    const contextPctVal = contextUsage?.percent ?? 0;
    const contextPct =
      contextUsage?.percent !== null && contextUsage?.percent !== undefined
        ? contextPctVal.toFixed(1)
        : "?";
    const baseContextDisplay =
      contextWindow > 0
        ? `${contextPct === "?" ? "?" : `${contextPct}%`}/${formatFooterTokens(contextWindow)}`
        : "";
    const contextDisplay =
      baseContextDisplay && isAutoCompactionEnabled(this.ctx)
        ? `${baseContextDisplay} (auto)`
        : baseContextDisplay;

    const styledContext = !contextDisplay
      ? ""
      : contextPctVal > 90
        ? this.theme.fg("error", contextDisplay)
        : contextPctVal > 70
          ? this.theme.fg("warning", contextDisplay)
          : this.theme.fg("dim", contextDisplay);

    const statsLeft = [tokenParts.length ? this.theme.fg("dim", tokenParts.join(" ")) : "", styledContext].filter(Boolean).join(" ");

    const modelName = model?.id || "no-model";
    let rightBase = modelName;
    if (model?.reasoning) {
      rightBase = `${modelName} • ${thinking === "off" ? "thinking off" : thinking}`;
    }
    const providerCount = this.footerData.getAvailableProviderCount?.();
    const showProvider = Boolean(model?.provider) && (providerCount === undefined || providerCount > 1);
    const modelRight = this.theme.fg("dim", showProvider ? `(${model!.provider}) ${rightBase}` : rightBase);
    const statsLine = alignLeftRight(statsLeft, modelRight, width);

    const statuses = this.footerData.getExtensionStatuses();
    const leftParts: string[] = [];
    for (const [, val] of Array.from(statuses.entries()).sort(([a], [b]) => a.localeCompare(b))) {
      const clean = sanitizeSingleLine(val);
      if (!clean) continue;
      leftParts.push(/\x1b\[/.test(clean) ? clean : this.theme.fg("dim", clean));
    }
    const bottomLeft = leftParts.join(this.theme.fg("dim", " │ "));
    const bottomRight = this.theme.fg("dim", this.isEnabled() ? "automode • on" : "automode • off");
    const bottomLine = alignLeftRight(bottomLeft, bottomRight, width);

    return [pwdLine, statsLine, bottomLine];
  }
}

export interface FooterController {
  requestRender: () => void;
  dispose: () => void;
}

export function installAutomodeFooter(
  ctx: ExtensionContext,
  isEnabled: () => boolean,
  getSessionThinking?: () => string,
): FooterController | undefined {
  if (!ctx.hasUI || ctx.mode !== "tui" || typeof ctx.ui.setFooter !== "function") return undefined;
  let activeTui: TUI | undefined;
  let activeComp: AutomodeFooterComponent | undefined;
  ctx.ui.setFooter((tui, theme, footerData) => {
    activeTui = tui;
    activeComp = new AutomodeFooterComponent(tui, theme, footerData as FooterDataSubset, ctx, isEnabled, getSessionThinking);
    return {
      render: (w: number) => activeComp!.render(w),
      invalidate: () => activeComp!.invalidate(),
      dispose: () => {
        if (activeTui === tui) activeTui = undefined;
        activeComp?.dispose();
        activeComp = undefined;
      },
    };
  });
  return {
    requestRender() {
      activeTui?.requestRender();
    },
    dispose() {
      activeTui = undefined;
      activeComp?.dispose();
      activeComp = undefined;
      try {
        ctx.ui.setFooter?.(undefined);
      } catch {
        // Ignore stale ExtensionContext during shutdown.
      }
    },
  };
}
