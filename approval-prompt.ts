import type { ExtensionContext } from "@earendil-works/pi-coding-agent";
import { Key, SelectList, matchesKey, truncateToWidth, visibleWidth, wrapTextWithAnsi } from "@earendil-works/pi-tui";

export type ApprovalAnswer = { kind: "choice"; choice: string } | { kind: "timeout" | "cancelled" | "dismissed" };

// Keep line breaks, but make terminal controls visible rather than executing them in the dialog.
const displayText = (text: string) => text.replace(/[\x00-\x09\x0b-\x1f\x7f-\x9f]/g, (c) => `\\x${c.charCodeAt(0).toString(16).padStart(2, "0")}`);

export function showApprovalPrompt(
  ctx: ExtensionContext,
  prompt: { title: string; details: string; choices: string[]; timeoutMs: number },
): Promise<ApprovalAnswer> {
  const { title, choices, timeoutMs } = prompt;
  const cleanTitle = displayText(title);
  const details = displayText(prompt.details);
  return ctx.ui.custom<ApprovalAnswer>((tui, theme, kb, done) => {
    const accent = (text: string) => theme.fg("accent", text);
    const muted = (text: string) => theme.fg("muted", text);
    const list = new SelectList(choices.map((choice) => ({ value: choice, label: displayText(choice) })), choices.length, {
      selectedPrefix: accent, selectedText: accent, description: muted, scrollInfo: muted, noMatch: muted,
    }, { truncatePrimary: ({ text, maxWidth }) => truncateToWidth(text, Math.max(1, maxWidth)) });
    let selected = 0;
    let offset = 0;
    let detailRows = 1;
    let detailWidth = 0;
    let lines: string[] = [];
    let closed = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const deadline = timeoutMs > 0 ? performance.now() + timeoutMs : undefined;
    const timerWidth = deadline === undefined ? 0 : `${Math.ceil(timeoutMs / 1000)}s`.length + 1;
    const remaining = () => deadline === undefined ? Infinity : deadline - performance.now();
    const dispose = () => {
      closed = true;
      clearTimeout(timer);
      ctx.signal?.removeEventListener("abort", cancel);
    };
    const finish = (answer: ApprovalAnswer) => {
      if (closed) return;
      dispose();
      done(answer);
    };
    const cancel = () => finish({ kind: "cancelled" });
    const tick = () => {
      if (closed) return;
      const ms = remaining();
      if (ms <= 0) return finish({ kind: "timeout" });
      tui.requestRender();
      timer = setTimeout(tick, Math.ceil(ms - (Math.ceil(ms / 1000) - 1) * 1000));
    };
    if (ctx.signal?.aborted) cancel();
    else {
      ctx.signal?.addEventListener("abort", cancel, { once: true });
      if (deadline !== undefined) tick();
    }

    const clampOffset = () => { offset = Math.max(0, Math.min(offset, lines.length - detailRows)); };
    const pageUp = "tui.select.pageUp";
    const pageDown = "tui.select.pageDown";
    const pageUpKey = kb.getKeys(pageUp)[0];
    const pageDownKey = kb.getKeys(pageDown)[0];
    const pageHint = (key: string) => key === Key.pageUp ? "PgUp" : key === Key.pageDown ? "PgDn" : key;
    return {
      capturesViewportInput: true,
      dispose,
      invalidate() { detailWidth = 0; },
      render(width) {
        const inner = Math.max(1, width - 2);
        const titleWidth = Math.max(0, inner - timerWidth);
        if (inner !== detailWidth) {
          detailWidth = inner;
          lines = wrapTextWithAnsi(visibleWidth(cleanTitle) > titleWidth ? `${cleanTitle}\n${details}` : details, inner);
        }
        // Keep the dialog compact in Pi's inline editor slot, leaving room for the surrounding dock.
        detailRows = Math.max(1, tui.terminal.rows - choices.length - 13);
        clampOffset();
        const seconds = deadline === undefined ? "" : `${Math.max(0, Math.ceil(remaining() / 1000))}s`;
        const headline = truncateToWidth(cleanTitle, titleWidth);
        const header = seconds ? `${headline}${" ".repeat(Math.max(0, inner - visibleWidth(headline) - seconds.length))}${seconds}` : headline;
        const scroll = lines.length > detailRows ? `  ${pageHint(pageUpKey ?? Key.pageUp)}/${pageHint(pageDownKey ?? Key.pageDown)} details` : "";
        const help = `↑↓ navigate  ${kb.getKeys("tui.select.confirm")[0] ?? "Enter"} select  ${kb.getKeys("tui.select.cancel")[0] ?? "Esc"} cancel${scroll}`;
        const border = theme.fg("border", "─".repeat(width));
        const pad = (line: string) => truncateToWidth(` ${line}`, width, "");
        return [border, "", pad(accent(theme.bold(header))), ...lines.slice(offset, offset + detailRows).map(pad), "",
          ...list.render(inner).map(pad), pad(muted(help)), border];
      },
      handleInput(key) {
        if (closed) return;
        if (ctx.signal?.aborted) return cancel();
        if (remaining() <= 0) return finish({ kind: "timeout" });
        if (kb.matches(key, "tui.select.cancel")) return finish({ kind: "dismissed" });
        if (kb.matches(key, "tui.select.confirm") || key === "\n") return finish({ kind: "choice", choice: choices[selected] });
        if (kb.matches(key, "tui.select.up") || key === "k") selected = Math.max(0, selected - 1);
        else if (kb.matches(key, "tui.select.down") || key === "j") selected = Math.min(choices.length - 1, selected + 1);
        else if (kb.matches(key, pageUp) || (!pageUpKey && matchesKey(key, Key.pageUp))) offset -= detailRows;
        else if (kb.matches(key, pageDown) || (!pageDownKey && matchesKey(key, Key.pageDown))) offset += detailRows;
        else if (kb.matches(key, "app.tools.expand")) ctx.ui.setToolsExpanded(!ctx.ui.getToolsExpanded());
        else return;
        list.setSelectedIndex(selected);
        clampOffset();
        tui.requestRender();
      },
    };
  }, { blocked: { kind: "question", message: title } });
}
