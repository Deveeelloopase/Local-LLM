"""
local_llm_client/web/web_ui.py — Embedded Web UI for Local LLM Cloud  v1.0.0

Modern single‑page application with streaming chat, conversation persistence,
model management, syntax highlighting, robust retry/resume capabilities,
and a fully accessible, responsive interface.

KNOWN CAVEAT (server-side, out of scope for this drop)
──────────────────────────────────────────────────────
The web UI sends `X-Session-ID: <cid>` unsigned. The server rejects unsigned
sessions and falls back to its own cookie-session UUID. Consequence: after a
browser reload, `resume-by-conv_id` may fail because the server stores the
checkpoint under a different session id. Fix is in (api_server.py):
make `get_session_id()` accept unsigned X-Session-ID as a conversation id in
a controlled mode (`security.require_signed_sessions: false`). The web UI
behavior is correct as-is — this header IS the right thing to send.

version = 1.0.0
"""

HTML = r"""<!DOCTYPE html>
<html lang="en" data-theme="dark" data-compact="true">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Local LLM Cloud</title>
<link rel="icon" href="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'><text y='.9em' font-size='90'>⚡</text></svg>">
<style>
/* ═══════════════════════════════════════ RESET + BASE */
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
html { height: 100%; font-size: 15px; }
:root {
  --content-max-w: min(1400px, 94vw);
}
body {
       height: 100vh; overflow: hidden;
       font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'Inter', system-ui, sans-serif;
       background: #0d0d0d; color: #e8e8e8;
       display: flex;
}
::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-thumb { background: #2a2a2a; border-radius: 4px; }
::-webkit-scrollbar-thumb:hover { background: #383838; }
::-webkit-scrollbar-track { background: transparent; }
[data-theme="light"] {
       --bg-main: #fafafa; --bg-sidebar: #fff; --bg-chat: #fff; --bg-bubble: #f0f0f0;
       --text-primary: #1a1a1a; --text-secondary: #555; --border-color: #ddd;
       --accent: #7c3aed;
}
#sidebar {
       width: 260px; min-width: 260px;
       background: #111; border-right: 1px solid #1e1e1e;
       display: flex; flex-direction: column;
       transition: width .22s ease, min-width .22s ease;
       overflow: hidden;
}
#sidebar.closed { width: 0; min-width: 0; border-right: none; }
.sb-head {
       padding: 14px 12px 10px; border-bottom: 1px solid #1e1e1e;
       display: flex; align-items: center; gap: 8px; flex-shrink: 0;
}
.sb-logo { font-weight: 700; font-size: 13px; color: #a78bfa; flex: 1; white-space: nowrap; overflow: hidden; }
#btn-new {
       background: #1e1e1e; border: 1px solid #2e2e2e; color: #ccc;
       border-radius: 7px; padding: 5px 11px; font-size: 12px;
       cursor: pointer; white-space: nowrap; transition: all .15s;
       display: flex; align-items: center; gap: 5px;
}
#btn-new:hover { background: #2a2a2a; color: #fff; border-color: #3e3e3e; }
.sb-search {
       padding: 8px 12px; border-bottom: 1px solid #1a1a1a; flex-shrink: 0;
}
#hist-search {
       width: 100%; background: #161616; border: 1px solid #222;
       color: #e8e8e8; border-radius: 6px; padding: 6px 10px;
       font-size: 12px; font-family: inherit; outline: none;
}
#hist-search:focus { border-color: #7c3aed; }
#hist-list { flex: 1; overflow-y: auto; padding: 4px 0; }
.hi {
       display: flex; align-items: center; gap: 6px;
       padding: 7px 12px; font-size: 13px; color: #888;
       cursor: pointer; border-radius: 6px; margin: 1px 6px;
       transition: all .12s; white-space: nowrap; overflow: hidden;
       user-select: none;
}
.hi:hover { background: #1c1c1c; color: #e8e8e8; }
.hi.active { background: #1e1535; color: #c4b5fd; }
.hi-title { flex: 1; overflow: hidden; text-overflow: ellipsis; font-size: 12px; }
.hi-time { font-size: 10px; color: #444; flex-shrink: 0; }
.hi-del { opacity: 0; flex-shrink: 0; padding: 2px 5px; border-radius: 4px;
                font-size: 13px; color: #555; transition: all .12s; }
.hi:hover .hi-del { opacity: 1; }
.hi-del:hover { color: #f87171 !important; background: #2a1515; }
.sb-foot {
       padding: 10px 12px; border-top: 1px solid #1a1a1a;
       flex-shrink: 0;
}
.sb-stat { font-size: 11px; color: #444; line-height: 1.9; }
.sb-stat .sv { color: #666; }
#main { flex: 1; display: flex; flex-direction: column; overflow: hidden; min-width: 0; }
#topbar {
       height: 54px; background: #111; border-bottom: 1px solid #1e1e1e;
       display: flex; align-items: center; gap: 10px; padding: 0 14px;
       flex-shrink: 0; z-index: 10;
}
#btn-sb {
       background: none; border: none; color: #555; font-size: 19px;
       cursor: pointer; padding: 5px 7px; border-radius: 7px; line-height: 1;
       transition: all .12s;
}
#btn-sb:hover { background: #1e1e1e; color: #e8e8e8; }
#tb-title { font-weight: 600; font-size: 14px; flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
#model-sel {
       background: #171717; border: 1px solid #2a2a2a; color: #e8e8e8;
       border-radius: 8px; padding: 6px 10px; font-size: 12px; font-family: inherit;
       cursor: pointer; outline: none; max-width: 200px;
       transition: border-color .15s;
}
#model-sel:focus { border-color: #7c3aed; }
#model-sel option { background: #171717; }
#model-sel option.loading { color: #f59e0b; }
#model-sel option.error { color: #f87171; }
.status-badge {
       display: flex; align-items: center; gap: 6px; font-size: 12px; color: #666;
       background: #161616; border: 1px solid #222; border-radius: 20px; padding: 4px 10px;
       flex-shrink: 0; white-space: nowrap;
       cursor: pointer;
}
.status-badge:hover { background: #1e1e1e; border-color: #3e3e3e; }
.dot { width: 7px; height: 7px; border-radius: 50%; flex-shrink: 0; }
.dot.on  { background: #22c55e; }
.dot.off { background: #ef4444; }
.dot.busy { background: #f59e0b; animation: pulse 1s ease-in-out infinite; }
@keyframes pulse { 0%,100%{opacity:1; transform: scale(1)} 50%{opacity:.35; transform: scale(1.1);} }
#btn-sys {
       background: none; border: 1px solid #222; color: #555; border-radius: 7px;
       padding: 5px 9px; font-size: 12px; cursor: pointer; transition: all .12s;
       white-space: nowrap;
}
#btn-sys:hover, #btn-sys.on { background: #1e1535; color: #a78bfa; border-color: #4c1d95; }
.timeout-select {
       background: #171717; border: 1px solid #2a2a2a; color: #e8e8e8;
       border-radius: 8px; padding: 5px 8px; font-size: 11px; cursor: pointer;
       margin-left: 8px;
}
#btn-settings, #btn-theme, #btn-thinking, #btn-internal, #btn-compact {
       background: none; border: 1px solid #222; color: #555; border-radius: 7px;
       padding: 5px 9px; font-size: 12px; cursor: pointer; transition: all .12s;
       white-space: nowrap;
}
#btn-theme, #btn-compact { display: none; }
@media(min-width:601px){#btn-theme, #btn-compact { display: flex; align-items: center; gap: 4px; }}
#btn-settings:hover, #btn-settings.on, #btn-theme:hover, #btn-thinking:hover, #btn-thinking.on,
#btn-internal:hover, #btn-internal.on, #btn-compact:hover, #btn-compact.on {
       background: #1e1535; color: #a78bfa; border-color: #4c1d95;
}
#offline-bar {
       display: none;
       background: #2c1a1a;
       border-bottom: 1px solid #7f1a1a;
       color: #fca5a5;
       padding: 8px 16px;
       font-size: 12px;
       text-align: center;
       flex-shrink: 0;
}
#offline-bar.show { display: block; }
#offline-bar button {
       background: #222;
       border: 1px solid #444;
       color: #ccc;
       margin-left: 12px;
       padding: 2px 8px;
       border-radius: 4px;
       cursor: pointer;
}
#offline-bar button:hover { background: #333; color: #fff; }
#chat { flex: 1; overflow-y: auto; padding: 20px 0; scroll-behavior: smooth; }
#empty {
       height: 100%; display: flex; flex-direction: column;
       align-items: center; justify-content: center; gap: 18px;
       text-align: center; padding: 40px;
}
.emp-icon { font-size: 52px; opacity: .12; }
.emp-title { font-size: 22px; font-weight: 700; color: #e8e8e8; }
.emp-sub { font-size: 14px; color: #555; max-width: 400px; line-height: 1.65; }
.cards {
       display: grid; grid-template-columns: repeat(2, 1fr);
       gap: 10px; max-width: 560px; width: 100%;
}
.card {
       background: #161616; border: 1px solid #222; border-radius: 10px;
       padding: 14px 16px; text-align: left; cursor: pointer; font-size: 13px;
       color: #888; line-height: 1.45; transition: all .15s;
}
.card:hover { border-color: #7c3aed; background: #1a1530; color: #e8e8e8; }
.card-title { display: block; font-weight: 600; color: #e8e8e8; margin-bottom: 3px; }
.row { max-width: var(--content-max-w); margin: 0 auto; padding: 3px 20px; animation: fadein .18s ease; }
@keyframes fadein { from{opacity:0;transform:translateY(5px)} to{opacity:1;transform:none} }
.row.user { display: flex; justify-content: flex-end; }
.row.assistant { display: flex; justify-content: flex-start; }
/* compact default; Comfortable opt-in via [data-compact="false"] */
.bub {
       max-width: 92%; padding: 11px 18px; font-size: 15px; line-height: 1.5;
       border-radius: 16px; position: relative;
}
[data-compact="false"] .bub { line-height: 1.68; }
.bub.user {
       background: #2d1f63; color: #e8dcff;
       border-bottom-right-radius: 4px;
}
.bub.assistant {
       background: #161616; color: #e8e8e8;
       border: 1px solid #222; border-bottom-left-radius: 4px;
}
.bub.assistant.interrupted {
       border-color: #f59e0b;
       background: #1f1a0f;
}
.bub.assistant strong { color: #c4b5fd; }
.bub.assistant em     { color: #93c5fd; font-style: italic; }
.bub.assistant a      { color: #818cf8; }
.bub.assistant h1,.bub.assistant h2,.bub.assistant h3,
.bub.assistant h4 { color: #e8e8e8; font-weight: 600; margin: 14px 0 5px; }
.bub.assistant h1 { font-size: 1.22em; border-bottom: 1px solid #222; padding-bottom: 6px; }
.bub.assistant h2 { font-size: 1.12em; }
.bub.assistant h3 { font-size: 1.03em; }
/* compact default paragraph spacing */
.bub.assistant p { margin: 0 0 .35em; }
.bub.assistant p:first-child { margin-top: 0; }
.bub.assistant p:last-child  { margin-bottom: 0; }
.bub.assistant p:empty { min-height: .6em; margin: 0; }
.bub.assistant ul,.bub.assistant ol { padding-left: 22px; margin: .25em 0; }
.bub.assistant li { margin: 1px 0; }
[data-compact="false"] .bub.assistant p { margin: 6px 0; }
[data-compact="false"] .bub.assistant ul,[data-compact="false"] .bub.assistant ol { margin: 6px 0; }
[data-compact="false"] .bub.assistant li { margin: 3px 0; }
.bub.assistant blockquote {
       border-left: 3px solid #7c3aed; padding-left: 14px; color: #888; margin: 8px 0;
}
.bub.assistant hr { border: none; border-top: 1px solid #222; margin: 12px 0; }
.bub.assistant table {
       border-collapse: collapse; width: 100%; font-size: 13px; margin: 10px 0;
}
.bub.assistant th { background: #1e1e1e; color: #c4b5fd; font-weight: 600; }
.bub.assistant th,.bub.assistant td {
       border: 1px solid #2a2a2a; padding: 6px 10px; text-align: left;
}
.bub.assistant tr:nth-child(even) td { background: #131313; }
.bub.assistant .inline-code {
       background: #0e0e0e; border: 1px solid #2a2a2a; border-radius: 4px;
       padding: 1px 5px; font-family: 'SF Mono','Fira Code','Cascadia Code',monospace;
       font-size: 13px; color: #7dd3fc;
}
.bub.assistant pre.code-block {
       background: #0a0a0a; border: 1px solid #262626; border-radius: 10px;
       margin: 10px 0; overflow: hidden; position: relative;
       box-shadow: 0 1px 3px rgba(0,0,0,.3);
}
.pre-head {
       display: flex; align-items: center; justify-content: space-between;
       padding: 7px 8px 7px 14px; background: #151515; border-bottom: 1px solid #232323;
}
.pre-lang { font-size: 11px; color: #666; font-family: monospace; text-transform: uppercase; letter-spacing: .03em; }
.pre-actions { display: flex; gap: 4px; }
.pre-btn {
       background: none; border: 1px solid transparent; color: #666; border-radius: 6px;
       padding: 4px 9px; font-size: 11px; cursor: pointer; transition: all .12s;
       display: flex; align-items: center; gap: 5px; font-family: inherit;
}
.pre-btn:hover { background: #202020; color: #e8e8e8; border-color: #333; }
.pre-btn.ok { color: #22c55e; }
.bub.assistant code.hl-code {
       display: block; padding: 13px 15px; background: none; border: none;
       font-family: 'SF Mono','Fira Code','Cascadia Code',monospace;
       font-size: 13px; line-height: 1.6; color: #e2e8f0;
       overflow-x: auto; white-space: pre; tab-size: 4;
}
.tok-c { color: #6b7280; font-style: italic; }
.tok-s { color: #86efac; }
.tok-n { color: #7dd3fc; }
.tok-k { color: #c4b5fd; font-weight: 600; }
.tok-f { color: #93c5fd; }
.cursor {
       display: inline-block; width: 2px; height: 1em; margin-left: 1px;
       background: #a78bfa; vertical-align: text-bottom;
       animation: blink .8s step-end infinite;
}
@keyframes blink { 50%{opacity:0} }
.think-row { max-width: 800px; margin: 0 auto; padding: 6px 20px; }
.think-block {
       margin: 8px 0 4px 0; border: 1px solid #2a3a2a; border-radius: 8px;
       background: #0f1a0f; overflow: hidden; font-size: 13px;
}
.think-header {
       display: flex; align-items: center; gap: 8px;
       padding: 8px 14px; cursor: pointer; color: #6dbf6d;
       user-select: none;
}
.think-header:hover { background: #162516; }
.think-icon { font-size: 16px; }
.think-toggle { margin-left: auto; font-size: 11px; transition: transform .2s; }
.think-toggle.think-done { color: #444; }
.think-body {
       max-height: 0; overflow: hidden; transition: max-height .3s ease;
       padding: 0 14px; color: #5a8a5a; white-space: pre-wrap;
       font-family: monospace; font-size: 12px; line-height: 1.5;
}
.think-block.open .think-body { max-height: 600px; padding: 8px 14px 12px; }
.think-block.open .think-toggle:not(.think-done) { transform: rotate(180deg); }
.rsn-block { margin: 0 0 10px 0; border-left: 3px solid #8b949e; padding: 2px 0 2px 12px; opacity: .95; }
.rsn-head { display: flex; align-items: center; gap: 8px; cursor: pointer; user-select: none; font: 600 12px/1.4 system-ui, sans-serif; color: #8b949e; letter-spacing: .02em; }
.rsn-head .rsn-meta { font-weight: 400; opacity: .8; }
.rsn-head .rsn-caret { margin-left: auto; transition: transform .15s; }
.rsn-block:not(.open) .rsn-caret { transform: rotate(-90deg); }
.rsn-body { display: none; margin-top: 6px; font: italic 13px/1.55 Georgia, 'Times New Roman', serif; color: #8b949e; white-space: pre-wrap; word-break: break-word; max-height: 40vh; overflow-y: auto; }
.rsn-block.open .rsn-body { display: block; }
.think-dots {
       display: inline-flex; gap: 5px; padding: 11px 14px;
       background: #161616; border: 1px solid #222; border-radius: 16px; border-bottom-left-radius: 4px;
}
.think-dots span {
       width: 6px; height: 6px; background: #444; border-radius: 50%;
       animation: dot-bounce 1.2s ease-in-out infinite;
}
.think-dots span:nth-child(2) { animation-delay: .18s; }
.think-dots span:nth-child(3) { animation-delay: .36s; }
@keyframes dot-bounce { 0%,80%,100%{transform:scale(.6);opacity:.4} 40%{transform:scale(1);opacity:1} }
.acts { display: flex; gap: 4px; margin-top: 7px; opacity: 0; transition: opacity .15s; }
.row:hover .acts { opacity: 1; }
.act {
       background: none; border: 1px solid #1e1e1e; color: #555; border-radius: 6px;
       padding: 4px 9px; font-size: 11px; cursor: pointer;
       display: flex; align-items: center; gap: 4px; transition: all .12s;
}
.act:hover { background: #1e1e1e; color: #e8e8e8; border-color: #333; }
.act.ok { color: #22c55e; border-color: #22c55e; }
.act.continue { color: #f59e0b; border-color: #f59e0b; }
.act.continue:hover { background: #2a1f0f; color: #fbbf24; border-color: #fbbf24; }
.act.retry { color: #3b82f6; }
.act.retry:hover { border-color: #3b82f6; background: #1e2847; }
#thinking-indicator {
       display: none;
       background: none; border: none; padding: 0; margin: 0;
       color: #a78bfa; font-size: 11px;
       align-items: center; gap: 4px;
       flex-shrink: 0; white-space: nowrap; order: -1;
}
#thinking-indicator.show { display: inline-flex; }
#thinking-indicator .dots { display: inline-flex; gap: 2px; align-items: center; }
#thinking-indicator .dots span {
       width: 3px; height: 3px; background: #a78bfa; border-radius: 50%;
       animation: dot-think 1s ease-in-out infinite;
}
#thinking-indicator .dots span:nth-child(2) { animation-delay: 0.15s; }
#thinking-indicator .dots span:nth-child(3) { animation-delay: 0.3s; }
@keyframes dot-think {
       0%, 60%, 100% { transform: scale(0.6); opacity: 0.5; }
       30% { transform: scale(1); opacity: 1; }
}
#work-row { display: flex; padding: 6px 18px 2px; }
#work-row .work-card {
  display: inline-flex; align-items: center; gap: 12px; min-width: 190px;
  background: #161616; border: 1px solid #222; border-radius: 16px;
  border-bottom-left-radius: 4px; padding: 10px 14px; color: #bdbdbd; font-size: 12px;
}
#work-row .think-dots { padding: 0; background: none; border: none; }
#work-row .think-dots span { background: #a78bfa; width: 7px; height: 7px; }
#work-row .work-meta { display: flex; flex-direction: column; gap: 5px; min-width: 150px; }
#work-row .work-label { font-weight: 600; letter-spacing: .01em; }
#work-row .work-sub { color: #777; font-variant-numeric: tabular-nums; }
#work-row .work-bar { height: 3px; border-radius: 3px; background: #262626; overflow: hidden; }
#work-row .work-bar > i { display: block; height: 100%; width: 0%; background: #a78bfa; transition: width .6s ease; }
#work-row .work-bar.indet > i { width: 35%; animation: work-slide 1.4s ease-in-out infinite; }
@keyframes work-slide { 0% { margin-left: -35%; } 100% { margin-left: 100%; } }
@media (prefers-reduced-motion: reduce) {
  #work-row .think-dots span, #work-row .work-bar.indet > i { animation: none; }
}
#stats {
       height: 28px; background: #0d0d0d; border-top: 1px solid #161616;
       display: flex; align-items: center; padding: 0 18px; gap: 18px;
       font-size: 11px; color: #333; flex-shrink: 0; font-variant-numeric: tabular-nums;
       flex-wrap: nowrap;
}
#stats .sv { color: #555; transition: color .3s; }
#stats.live .sv { color: #888; }
#stats-right { margin-left: auto; font-size: 10px; color: #333; display: flex; align-items: center; gap: 10px; }
.token-bar {
       display: inline-flex; align-items: center; gap: 8px;
       background: #161616; border-radius: 12px; padding: 2px 8px;
       font-size: 10px;
}
.token-bar .fill {
       width: 50px; height: 4px; background: #2a2a2a; border-radius: 2px; overflow: hidden;
}
.token-bar .fill > div {
       height: 100%; background: #7c3aed; width: 0%; transition: width .2s;
}
#instant-tps { display: none; background: #1e1e1e; border-radius: 12px; padding: 2px 8px; font-size: 10px; color: #a78bfa; white-space: nowrap; }
#instant-tps.show { display: inline-flex; align-items: center; gap: 4px; }
#composer { border-top: 1px solid #161616; padding: 12px 18px 14px; background: #0d0d0d; flex-shrink: 0; }
#sys-wrap { max-width: var(--content-max-w); margin: 0 auto 10px; display: none; animation: fadein .15s ease; }
#sys-wrap.show { display: block; }
#sys-in {
       width: 100%; background: #161616; border: 1px solid #222; color: #e8e8e8;
       border-radius: 9px; padding: 9px 12px; font-size: 13px; font-family: inherit;
       resize: vertical; min-height: 56px; outline: none; line-height: 1.5;
}
#sys-in:focus { border-color: #7c3aed; }
#sys-in::placeholder { color: #333; }
#input-row {
       max-width: var(--content-max-w); margin: 0 auto;
       display: flex; gap: 8px; align-items: flex-end;
       background: #161616; border: 1px solid #222; border-radius: 14px;
       padding: 9px 12px 9px 16px; transition: border-color .15s;
}
#input-row:focus-within { border-color: #7c3aed; box-shadow: 0 0 0 2px rgba(124,58,237,.12); }
#prompt {
       flex: 1; background: none; border: none; outline: none;
       color: #e8e8e8; font-size: 15px; font-family: inherit;
       resize: none; min-height: 22px; max-height: 200px; overflow-y: auto;
       line-height: 1.55;
}
#prompt::placeholder { color: #333; }
.btn-icon {
       flex-shrink: 0; border: none; border-radius: 9px;
       width: 37px; height: 37px; display: flex; align-items: center; justify-content: center;
       cursor: pointer; transition: all .15s; font-size: 16px;
}
#btn-send-stop { background: #7c3aed; color: #fff; }
#btn-send-stop:hover:not(:disabled) { background: #6d28d9; transform: scale(1.06); }
#btn-send-stop:disabled { background: #1e1e1e; color: #333; cursor: not-allowed; transform: none; }
#send-icon, #stop-icon { width: 16px; height: 16px; fill: currentColor; }
.hint { max-width: var(--content-max-w); margin: 6px auto 0; font-size: 11px; color: #282828; text-align: center; }
#toast-container {
       position: fixed; bottom: 20px; left: 50%; transform: translateX(-50%);
       z-index: 10000; display: flex; flex-direction: column; gap: 8px; pointer-events: none;
}
.toast {
       padding: 10px 18px; border-radius: 8px; font-size: 13px; font-family: inherit;
       pointer-events: auto; animation: slideUp .25s ease; max-width: 480px; text-align: center;
       box-shadow: 0 4px 20px rgba(0,0,0,0.5);
}
.toast.info    { background: #1e1535; color: #a78bfa; border: 1px solid #7c3aed; }
.toast.success { background: #1a2c1a; color: #22c55e; border: 1px solid #22c55e; }
.toast.warning { background: #2c1f0f; color: #f59e0b; border: 1px solid #f59e0b; }
.toast.error   { background: #2c1a1a; color: #f87171; border: 1px solid #ef4444; }
@keyframes slideUp { from{opacity:0;transform:translateY(12px)} to{opacity:1;transform:none} }
#settings-modal {
       display: none; position: fixed; top: 0; left: 0; width: 100%; height: 100%;
       background: rgba(0,0,0,0.85); backdrop-filter: blur(4px); z-index: 1000;
       align-items: center; justify-content: center;
}
#settings-modal.show { display: flex; }
#settings-modal .modal-box {
       background: #111; border: 1px solid #333; border-radius: 16px;
       width: 450px; max-width: 90%; padding: 24px;
       box-shadow: 0 25px 50px -12px rgba(0,0,0,0.5);
}
#settings-modal h3 { margin: 0 0 20px 0; color: #a78bfa; font-weight: 600; font-size: 1.4rem; }
#settings-modal label { display: block; margin-bottom: 8px; font-size: 13px; color: #aaa; }
#settings-modal input[type="password"] {
       width: 100%; background: #1e1e1e; border: 1px solid #333; color: #e8e8e8;
       border-radius: 8px; padding: 10px 12px; font-size: 13px; font-family: monospace; outline: none;
}
#settings-modal input[type="password"]:focus { border-color: #7c3aed; }
#settings-modal .help-text { font-size: 11px; color: #666; margin-top: 6px; }
#settings-modal .key-stats {
       background: #1a1a1a; border-radius: 8px; padding: 10px 12px;
       font-size: 12px; font-family: monospace; color: #aaa; margin-top: 12px;
}
#settings-modal .modal-actions { display: flex; gap: 12px; justify-content: flex-end; margin-top: 20px; }
#settings-modal .btn-primary {
       background: #7c3aed; border: none; color: white; padding: 8px 16px;
       border-radius: 8px; cursor: pointer; font-weight: 500;
}
#settings-modal .btn-primary:hover { background: #6d28d9; }
#settings-modal .btn-secondary {
       background: #222; border: 1px solid #333; color: #ccc; padding: 8px 16px;
       border-radius: 8px; cursor: pointer;
}
#settings-modal .btn-secondary:hover { background: #2a2a2a; }
@media (max-width: 600px) {
       #sidebar { display: none; }
       .cards { grid-template-columns: 1fr; }
       .bub { max-width: 96%; }
       #topbar { padding: 0 10px; gap: 6px; }
       #model-sel { max-width: 130px; }
       #settings-modal .modal-box { width: 95%; }
}
/* ═══════════ Local LLM Cloud — display upgrade 1.0.0 (appended; overrides earlier rules) ═══════════ */
:root {
  --md-font: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', 'Helvetica Neue', system-ui, sans-serif;
  --md-mono: 'JetBrains Mono', 'Fira Code', 'Cascadia Code', 'SF Mono', ui-monospace, Menlo, Consolas, monospace;
  --md-h: #f3f0ff; --md-fg: #e6e6ea; --md-dim: #9a9aa6; --md-line: #26262e;
  --md-code-bg: #0b0b10; --md-head-bg: #14141b; --md-accent: #a78bfa; --md-accent2: #38bdf8;
  --md-ok: #34d399; --md-warn: #fbbf24; --md-link: #7dd3fc;
  --md-tk-c: #6b7280; --md-tk-s: #86efac; --md-tk-n: #fdba74; --md-tk-k: #c4b5fd; --md-tk-f: #7dd3fc;
}
[data-theme="light"] {
  --md-h: #1e1b4b; --md-fg: #1f2937; --md-dim: #6b7280; --md-line: #e5e7eb;
  --md-code-bg: #f8f8fb; --md-head-bg: #eeeef5; --md-accent: #6d28d9; --md-accent2: #0369a1;
  --md-ok: #059669; --md-warn: #b45309; --md-link: #0369a1;
  --md-tk-c: #6b7280; --md-tk-s: #15803d; --md-tk-n: #c2410c; --md-tk-k: #6d28d9; --md-tk-f: #0369a1;
}

/* ── typography ── */
.bub.assistant { font-family: var(--md-font); line-height: 1.68; letter-spacing: .005em; font-feature-settings: 'cv11','ss01'; -webkit-font-smoothing: antialiased; overflow-wrap: anywhere; }
.bub.assistant p { margin: 0 0 .75em; }
.bub.assistant p:last-child { margin-bottom: 0; }
.bub.assistant strong { color: var(--md-h); font-weight: 650; }
.bub.assistant em { font-style: italic; color: inherit; }
.bub.assistant del { opacity: .6; }
.bub.assistant a { color: var(--md-link); text-decoration: underline; text-decoration-color: color-mix(in srgb, var(--md-link) 40%, transparent); text-underline-offset: 3px; transition: text-decoration-color .15s, color .15s; }
.bub.assistant a:hover { text-decoration-color: currentColor; }
.bub.assistant h1, .bub.assistant h2, .bub.assistant h3, .bub.assistant h4, .bub.assistant h5, .bub.assistant h6 {
  color: var(--md-h); font-weight: 700; line-height: 1.3; margin: 1.15em 0 .45em; letter-spacing: -.01em; }
.bub.assistant h1 { font-size: 1.55em; padding-bottom: .3em; border-bottom: 1px solid var(--md-line); }
.bub.assistant h2 { font-size: 1.28em; padding-bottom: .22em; border-bottom: 1px solid var(--md-line); }
.bub.assistant h3 { font-size: 1.1em; color: var(--md-accent); }
.bub.assistant h4 { font-size: 1em; color: var(--md-accent2); }
.bub.assistant h5, .bub.assistant h6 { font-size: .9em; text-transform: uppercase; letter-spacing: .06em; color: var(--md-dim); }
.bub.assistant > :first-child { margin-top: 0; }
.bub.assistant hr { border: 0; height: 1px; margin: 1.2em 0; background: linear-gradient(90deg, transparent, var(--md-line) 15%, var(--md-line) 85%, transparent); }
.md-gap { display: block; }

/* ── lists ── */
.bub.assistant ul, .bub.assistant ol { margin: .2em 0 .8em; padding-left: 1.5em; }
.bub.assistant li { margin: .28em 0; padding-left: .15em; }
.bub.assistant li > ul, .bub.assistant li > ol { margin: .25em 0 .3em; }
.bub.assistant ul > li::marker { color: var(--md-accent); }
.bub.assistant ul ul > li::marker { color: var(--md-accent2); }
.bub.assistant ol > li::marker { color: var(--md-accent); font-weight: 600; font-variant-numeric: tabular-nums; }
.bub.assistant li > .li-t { display: inline; }
.bub.assistant li > pre.md-code { margin: .5em 0; }
.bub.assistant li.task { list-style: none; margin-left: -1.3em; }
.bub.assistant li.task .chk { display: inline-block; width: 1.2em; color: var(--md-dim); }
.bub.assistant li.task.done .chk { color: var(--md-ok); }
.bub.assistant li.task.done .li-t { opacity: .65; text-decoration: line-through; text-decoration-color: var(--md-dim); }

/* ── quotes ── */
.bub.assistant blockquote { margin: .8em 0; padding: .5em .9em .5em 1em; border-left: 3px solid var(--md-accent);
  background: color-mix(in srgb, var(--md-accent) 7%, transparent); border-radius: 0 8px 8px 0; color: var(--md-dim); }
.bub.assistant blockquote p:last-child { margin-bottom: 0; }
.bub.assistant blockquote blockquote { border-left-color: var(--md-accent2); background: transparent; }

/* ── tables ── */
.md-table-wrap { overflow-x: auto; margin: .9em 0; border: 1px solid var(--md-line); border-radius: 10px; }
.bub.assistant table.markdown-table { border-collapse: separate; border-spacing: 0; width: 100%; margin: 0; font-size: .92em; font-variant-numeric: tabular-nums; }
.bub.assistant table.markdown-table th { position: sticky; top: 0; background: var(--md-head-bg); color: var(--md-h); font-weight: 650; white-space: nowrap; }
.bub.assistant table.markdown-table th, .bub.assistant table.markdown-table td { border: 0; border-bottom: 1px solid var(--md-line); padding: .5em .85em; vertical-align: top; }
.bub.assistant table.markdown-table tr:last-child td { border-bottom: 0; }
.bub.assistant table.markdown-table tbody tr:nth-child(even) td { background: color-mix(in srgb, var(--md-accent) 4%, transparent); }
.bub.assistant table.markdown-table tbody tr:hover td { background: color-mix(in srgb, var(--md-accent) 9%, transparent); }

/* ── inline code ── */
.bub.assistant .inline-code { font-family: var(--md-mono); font-size: .875em; color: var(--md-link); background: color-mix(in srgb, var(--md-accent) 10%, var(--md-code-bg));
  border: 1px solid var(--md-line); border-radius: 6px; padding: .1em .42em; white-space: break-spaces; font-variant-ligatures: none; }

/* ── code blocks ── */
.bub.assistant pre.code-block.md-code { background: var(--md-code-bg); border: 1px solid var(--md-line); border-radius: 12px; margin: .9em 0; overflow: hidden;
  box-shadow: 0 1px 2px rgba(0,0,0,.25), 0 8px 24px -12px rgba(0,0,0,.45); position: relative; }
.md-code .pre-head { display: flex; align-items: center; gap: 10px; padding: 6px 8px 6px 14px; background: var(--md-head-bg); border-bottom: 1px solid var(--md-line); position: sticky; top: 0; z-index: 1; }
.md-code .pre-lang { font-family: var(--md-mono); font-size: 11px; font-weight: 600; letter-spacing: .06em; text-transform: uppercase; color: var(--md-accent);
  background: color-mix(in srgb, var(--md-accent) 14%, transparent); padding: 2px 8px; border-radius: 999px; }
.md-code .pre-meta { font-size: 11px; color: var(--md-dim); flex: 1; font-variant-numeric: tabular-nums; }
.md-code .pre-actions { display: flex; gap: 4px; opacity: .75; transition: opacity .15s; }
.md-code:hover .pre-actions, .md-code:focus-within .pre-actions { opacity: 1; }
.md-code .pre-btn { background: transparent; border: 1px solid var(--md-line); color: var(--md-dim); border-radius: 7px; padding: 3px 10px; font-size: 11px; font-weight: 500; cursor: pointer; font-family: var(--md-font); transition: background .12s, color .12s, border-color .12s; }
.md-code .pre-btn:hover { background: color-mix(in srgb, var(--md-accent) 14%, transparent); color: var(--md-h); border-color: var(--md-accent); }
.md-code .pre-btn:focus-visible { outline: 2px solid var(--md-accent); outline-offset: 1px; }
.md-code .pre-btn.on { color: var(--md-accent); border-color: var(--md-accent); }
.md-code .pre-btn.ok { color: var(--md-ok); border-color: var(--md-ok); }
.bub.assistant .md-code code.hl-code { display: block; padding: 14px 16px; font-family: var(--md-mono); font-size: 13px; line-height: 1.65; color: var(--md-fg); background: none; border: 0;
  white-space: pre; overflow-x: auto; tab-size: 4; -moz-tab-size: 4; font-variant-ligatures: none; user-select: text; }
.md-code.wrap code.hl-code { white-space: pre-wrap; overflow-wrap: anywhere; }
.tok-c { color: var(--md-tk-c); font-style: italic; }
.tok-s { color: var(--md-tk-s); }
.tok-n { color: var(--md-tk-n); }
.tok-k { color: var(--md-tk-k); font-weight: 600; }
.tok-f { color: var(--md-tk-f); }

/* ── small screens + motion ── */
@media (max-width: 640px) {
  .md-code .pre-meta { display: none; }
  .md-code .pre-head { padding-left: 10px; }
  .bub.assistant code.hl-code { font-size: 12px; padding: 12px; }
}
@media (prefers-reduced-motion: reduce) { .bub.assistant a, .md-code .pre-btn, .md-code .pre-actions { transition: none; } }
@media print { .md-code .pre-actions { display: none; } .md-code code.hl-code { white-space: pre-wrap; } }
</style>
</head>
<body>
<div id="sidebar">
       <div class="sb-head">
         <span class="sb-logo">⚡ Local LLM Cloud</span>
         <button id="btn-new" onclick="newChat()">
           <svg width="11" height="11" viewBox="0 0 24 24" fill="currentColor"><path d="M19 13h-6v6h-2v-6H5v-2h6V5h2v6h6v2z"/></svg>
           New
         </button>
       </div>
       <div class="sb-search">
         <input id="hist-search" type="text" placeholder="Search conversations…" oninput="filterHistory()">
       </div>
       <div id="hist-list"></div>
       <div class="sb-foot">
         <div class="sb-stat" id="sb-stat">Connecting…</div>
         <div class="sb-stat" id="sb-limits" style="font-size:10px;color:#444;margin-top:2px"></div>
         <div style="margin-top:4px;display:flex;gap:4px">
           <button onclick="exportConv()" style="background:#1e1e1e;border:1px solid #333;color:#888;border-radius:5px;padding:2px 8px;font-size:10px;cursor:pointer" title="Export current conversation as JSON">Export</button>
           <button onclick="importConv()" style="background:#1e1e1e;border:1px solid #333;color:#888;border-radius:5px;padding:2px 8px;font-size:10px;cursor:pointer" title="Import a conversation from JSON file">Import</button>
         </div>
       </div>
</div>
<div id="main">
       <div id="topbar">
         <button id="btn-sb" onclick="toggleSb()" title="Toggle sidebar">☰</button>
         <span id="tb-title">New Conversation</span>
         <select id="model-sel" onchange="saveModel()" title="Select model">
           <option value="">Loading models...</option>
         </select>
         <div class="status-badge" id="status-badge" onclick="showStatusHelp()" title="Click for details">
           <div class="dot" id="dot"></div>
           <span id="status-txt">Connecting…</span>
         </div>
         <button id="btn-sys" onclick="toggleSys()" title="System prompt">⚙ System</button>
         <button id="btn-thinking" onclick="toggleThinkingMode()" title="Toggle thinking mode">💭 Thinking OFF</button>
         <select id="timeout-sel" class="timeout-select" title="Idle timeout: abort if no data arrives for this long (client-side only)">
           <option value="60">1 min</option>
           <option value="120">2 min</option>
           <option value="300" selected>5 min</option>
           <option value="600">10 min</option>
           <option value="0">No timeout</option>
         </select>
         <button id="btn-compact" onclick="toggleCompact()" title="Toggle Compact/Comfortable message spacing">📐 Compact</button>
         <button id="btn-theme" onclick="toggleTheme()" title="Toggle dark/light theme">🌓</button>
         <button id="btn-settings" onclick="showSettings()" title="API Key Settings">⚙ Key</button>
         <button id="btn-internal" onclick="toggleInternalModels()" title="Show internal/draft models for debugging">🔍 Internal OFF</button>
       </div>
       <div id="offline-bar"></div>
       <div id="chat"></div>
       <div id="thinking-indicator">
         💭 Model thinking<span class="dots"><span></span><span></span><span></span></span>
       </div>
       <div id="stats">
         <span>⚡ <span class="sv" id="st-tps">—</span> tok/s</span>
         <span>⏱ <span class="sv" id="st-ttft">—</span> TTFT</span>
         <span>📨 <span class="sv" id="st-tok">0</span> tokens</span>
         <span>⏳ <span class="sv" id="st-ela">—</span></span>
         <span>🏁 <span class="sv" id="st-fin">—</span></span>
         <div id="stats-right"></div>
       </div>
       <div id="composer">
         <div id="sys-wrap">
           <textarea id="sys-in" placeholder="System prompt — sets the AI personality and behaviour (optional). Persists across messages."></textarea>
         </div>
         <div id="input-row">
           <textarea id="prompt" rows="1" placeholder="Message the AI… (Enter to send, Shift+Enter for new line)" maxlength="32000"></textarea>
           <button class="btn-icon" id="btn-send-stop" onclick="sendOrStop()" title="Send message or stop generation">
             <svg id="send-icon" viewBox="0 0 24 24"><path d="M2.01 21L23 12 2.01 3 2 10l15 2-15 2z"/></svg>
             <svg id="stop-icon" style="display:none;" viewBox="0 0 24 24"><path d="M6 4h12v12H6z"/></svg>
           </button>
         </div>
         <div class="hint">Enter to send · Shift+Enter for new line · Esc to stop · Ctrl+E export · Ctrl+I import</div>
       </div>
</div>
<div id="settings-modal">
       <div class="modal-box">
         <h3>🔑 API Key Settings</h3>
         <div style="margin-bottom:20px;">
           <label for="api-key-input">API Key</label>
           <input id="api-key-input" type="password" placeholder="Enter your API key (min 10 chars)">
           <div class="help-text">Leave empty to keep current key. Key is stored locally in your browser.</div>
         </div>
         <div style="margin-bottom:20px;">
           <label for="temp-input">Temperature — <span id="temp-val">0.7</span></label>
           <input id="temp-input" type="range" min="0" max="2" step="0.1" value="0.7"
                  style="width:100%" oninput="onTempInput(this.value)">
           <div class="help-text">Lower = more focused/deterministic. Higher = more creative/varied. Applies to your next message.</div>
         </div>
         <div style="margin-bottom:20px;">
           <label>Message spacing</label>
           <div style="display:flex; gap:8px; margin-top:6px;">
             <button type="button" class="btn-secondary" id="btn-compact-on"
                     onclick="setCompact(true)" style="flex:1">Compact</button>
             <button type="button" class="btn-secondary" id="btn-compact-off"
                     onclick="setCompact(false)" style="flex:1">Comfortable</button>
           </div>
           <div class="help-text">Compact removes visible blank lines between paragraphs. Comfortable restores the spacing. Persists in your browser.</div>
         </div>
         <div style="margin-bottom:20px;">
           <label>Rate Limits &amp; Usage</label>
           <div class="key-stats" id="key-stats">Loading...</div>
         </div>
         <div class="modal-actions">
          <button class="btn-secondary" id="close-settings-btn">Cancel</button>
          <button class="btn-primary" id="save-key-btn">Save</button>
         </div>
       </div>
</div>
<div id="toast-container"></div>
<script>
// ════════════════════════════════════════════════════════════ LOG
const log = {
       warn: (msg, err) => console.warn(`[UI] ${msg}`, err || ''),
       info: (msg, data) => console.info(`[UI] ${msg}`, data || ''),
       error: (msg, err) => console.error(`[UI] ${msg}`, err || '')
};

// ════════════════════════════════════════════════════════════ STATE
const BASE     = location.origin;
const LS_H     = 'llmc_hist_v6';
const LS_M     = 'llmc_model';
const LS_S     = 'llmc_sys';
const LS_KEY   = 'llmc_api_key';
const LS_THINK = 'llmc_thinking_mode';
const LS_TEMP  = 'llmc_temperature';
const LS_THEME = 'llmc_theme';
const LS_INTERNAL = 'llmc_show_internal';
const LS_COMPACT = 'llmc_compact';
const MAX_CONV = 50;

let busy    = false;
let ctrl    = null;
let currentStreamAborted = false;
let cid     = null;
let convs   = {};
let online  = false;
let modelContextLength = 2048;
let currentModelId = '';
let thinkingModeEnabled = false;
try { thinkingModeEnabled = localStorage.getItem(LS_THINK) === 'true'; } catch (_) {}
let currentTemperature = 0.7;
try {
       const storedTemp = parseFloat(localStorage.getItem(LS_TEMP));
       if (!isNaN(storedTemp) && storedTemp >= 0 && storedTemp <= 2) currentTemperature = storedTemp;
} catch(_) {}
let turnCounter = 0;
let turnRequests = {};
let serverAvgTps = 0;
let modelStates = {};
let modelRefreshInterval = null;
let apiKey = null;
try {
       const storedKey = localStorage.getItem(LS_KEY);
       if (storedKey) { apiKey = storedKey; log.info('API key loaded from localStorage'); }
} catch (_) {}
if (!apiKey && window.__API_KEY__) { apiKey = window.__API_KEY__; log.info('API key loaded from server (static)'); }
function getApiKey() { return apiKey || null; }
function setApiKey(key) {
       apiKey = key;
       if (key) { try { localStorage.setItem(LS_KEY, key); log.info('API key saved to localStorage'); } catch (_) { log.warn('Could not save key to localStorage'); } }
       else     { try { localStorage.removeItem(LS_KEY); log.info('API key removed from localStorage'); } catch (_) {} }
}
let interruptionInfo = null;
let showInternalModels = false;
try {
       const stored = localStorage.getItem(LS_INTERNAL);
       if (stored !== null) showInternalModels = JSON.parse(stored);
} catch (_) {}
let allModels = [];
let recentTps = [];
const RECENT_TPS_WINDOW_MS = 5 * 60 * 1000;

// ════════════════════════════════════════════════════════════  COMPACT TOGGLE
function getCompact() {
  try {
    const v = localStorage.getItem(LS_COMPACT);
    if (v === null) return true;
    return v === 'true';
  } catch (_) { return true; }
}
function applyCompactUI() {
  const compact = getCompact();
  document.documentElement.setAttribute('data-compact', compact ? 'true' : 'false');
  const btn = document.getElementById('btn-compact');
  if (btn) { btn.textContent = compact ? '📐 Compact' : '↔ Comfortable'; btn.classList.toggle('on', compact); }
  const onBtn  = document.getElementById('btn-compact-on');
  const offBtn = document.getElementById('btn-compact-off');
  if (onBtn)  onBtn.style.borderColor  = compact ? '#7c3aed' : '';
  if (offBtn) offBtn.style.borderColor = compact ? '' : '#7c3aed';
}
function setCompact(compact) {
  try { localStorage.setItem(LS_COMPACT, String(compact)); } catch (_) {}
  applyCompactUI();
  document.querySelectorAll('.bub.assistant').forEach(bub => {
    const mc = bub.querySelector('.mc');
    if (!mc || !mc.dataset.raw) return;
    mc.innerHTML = md(mc.dataset.raw, getCompact() ? 0 : 'preserve');
  });
  toast(compact ? '✅ Compact spacing' : '✅ Comfortable spacing', 'info', 1500);
}
function toggleCompact() { setCompact(!getCompact()); }

// ════════════════════════════════════════════════════════════ COMPACTOR (JS)

// ════════════════════════════════════════════════════════════ FOOTER
const STATS_SOURCE_VALUES = new Set(['server', 'chunks', 'estimate', 'unknown']);

function _fmtDurationMs(ms) {
  if (!ms || ms <= 0) return '—';
  if (ms < 1000) return Math.round(ms) + 'ms';
  const s = ms / 1000;
  if (s < 10) return s.toFixed(1) + 's';
  return Math.round(s) + 's';
}
function _fmtNum2dp(x) {
  if (!x || x <= 0) return '0';
  return String(parseFloat(x.toFixed(2)));
}
function _fmtTokens(n) {
  if (!n || n <= 0) return '0';
  if (n < 1000) return String(n);
  if (n < 1000000) return n.toLocaleString();
  return (n / 1000000).toFixed(2) + 'M';
}
// Always one decimal — "2.00" must show as "2.0", not "2". `_fmtNum2dp`
// used `parseFloat(x.toFixed(2))` → `String()`, which drops trailing
// zeros, so an exact-integer TPS displayed as "2". One decimal is the
// right precision for a live measurement (three significant digits is
// false precision on a 1-3 tok/s box).
function _fmtTps1dp(t) {
  if (!t || t <= 0) return '—';
  return Number(t).toFixed(1) + '/s';
}
function _fmtTps(t) {
  if (!t || t <= 0) return '—';
  return _fmtNum2dp(t) + '/s';
}
function formatFooterSegments(stats) {
  const src = stats && stats.stats_source && STATS_SOURCE_VALUES.has(stats.stats_source) ? stats.stats_source : 'unknown';
  const uncertain = (src === 'chunks' || src === 'estimate');
  const marker = uncertain ? '~' : '';
  const hasNums = src !== 'unknown';
  const s = stats || {};
  const segs = [];
  segs.push({ label: 'TTFT', value: _fmtDurationMs(s.ttft_ms || 0), uncertain: false });
  if (src === 'server' && Number(s.prefill_tps) > 0
      && Number(s.prompt_tokens || 0) > Number(s.cached_prompt_tokens || 0)) {
    const newPrompt = Number(s.prompt_tokens) - Number(s.cached_prompt_tokens);
    segs.push({ label: 'prefill', value: _fmtTokens(newPrompt) + ' tok @ ' + _fmtTps1dp(s.prefill_tps), uncertain: false });
  }
  if (hasNums && Number(s.completion_tokens) > 0) {
    const cnt = marker + _fmtTokens(s.completion_tokens);
    if (Number(s.decode_tps) > 0) {
      segs.push({ label: 'decode', value: cnt + ' tok @ ' + _fmtTps1dp(s.decode_tps), uncertain });
    } else {
      segs.push({ label: 'decode', value: cnt + ' tok', uncertain });
    }
  } else {
    segs.push({ label: 'decode', value: '—', uncertain: false });
  }
  if (Number(s.total_ms) > 0) segs.push({ label: 'total', value: _fmtDurationMs(s.total_ms), uncertain: false });
  segs.push({ label: 'finish', value: String(s.finish_reason || 'unknown'), uncertain: false });
  return segs;
}
function formatFooter(stats) {
  const src = stats && stats.stats_source && STATS_SOURCE_VALUES.has(stats.stats_source) ? stats.stats_source : 'unknown';
  const segs = formatFooterSegments(stats);
  const parts = [];
  for (const seg of segs) {
    if (seg.label === 'finish') parts.push('finish=' + seg.value);
    else parts.push(seg.label + ' ' + seg.value);
  }
  let body = parts.join(' · ');
  if (src === 'chunks' || src === 'estimate') body += ' (est.)';
  return body;
}

// ════════════════════════════════════════════════════════════ STATS
async function fetchRequestStats(requestId) {
  if (!requestId) return null;
  try {
    const headers = { 'Content-Type': 'application/json' };
    if (apiKey) headers['X-API-Key'] = apiKey;
    const resp = await fetch(BASE + '/v1/requests/' + encodeURIComponent(requestId) + '/stats', {
      headers, signal: AbortSignal.timeout(5000), cache: 'no-store',
    });
    if (resp.status === 404) return null;
    if (!resp.ok) return null;
    return await resp.json();
  } catch (e) {
    log.warn('fetchRequestStats(' + requestId + ') failed:', e.message);
    return null;
  }
}
function buildStatsFromChunks(state) {
  const now = performance.now();
  const startTs = state.startTs || now;
  const firstTs = state.firstTs;
  const lastTs = state.lastTs || now;
  const chunkCount = state.chunkCount || 0;
  const ttftMs = firstTs ? Math.max(0, firstTs - startTs) : 0;
  const totalMs = Math.max(0, lastTs - startTs);
  const decodeMs = Math.max(0, totalMs - ttftMs);
  const decodeTps = (decodeMs > 50 && chunkCount > 1) ? (chunkCount - 1) / (decodeMs / 1000) : 0;
  return {
    id: state.requestId || '',
    completion_tokens: chunkCount,
    ttft_ms: Math.round(ttftMs * 100) / 100,
    decode_ms: Math.round(decodeMs * 100) / 100,
    decode_tps: Math.round(decodeTps * 1000) / 1000,
    total_ms: Math.round(totalMs * 100) / 100,
    finish_reason: state.finishReason || 'stop',
    stats_source: 'chunks',
  };
}
async function finalizeStreamStats(state) {
  if (state.requestId) {
    const serverStats = await fetchRequestStats(state.requestId);
    if (serverStats) {
      return Object.assign({}, serverStats, { stats_source: serverStats.stats_source || 'server' });
    }
  }
  return buildStatsFromChunks(state);
}
function recordRecentTps(tps) {
  if (!tps || tps <= 0) return;
  const now = Date.now();
  recentTps.push({ ts: now, tps: tps });
  const cutoff = now - RECENT_TPS_WINDOW_MS;
  recentTps = recentTps.filter(r => r.ts >= cutoff);
}
function recentTpsAvg() {
  if (!recentTps.length) return 0;
  const now = Date.now();
  const cutoff = now - RECENT_TPS_WINDOW_MS;
  const windowed = recentTps.filter(r => r.ts >= cutoff);
  if (!windowed.length) return 0;
  return windowed.reduce((s, r) => s + r.tps, 0) / windowed.length;
}
function updateStatusTpsTooltip() {
  const el = document.getElementById('st-tps');
  if (!el) return;
  const avg5 = recentTpsAvg();
  const parts = [];
  if (avg5 > 0) parts.push('last 5 min: ' + avg5.toFixed(2) + ' tok/s');
  if (serverAvgTps > 0) parts.push('server avg: ' + serverAvgTps.toFixed(2) + ' tok/s');
  el.parentElement.title = parts.length ? parts.join(' · ') : 'no recent samples';
}
function updateStatusTpsFromStats(stats) {
  const fin = document.getElementById('st-fin');
  if (fin) {
    fin.textContent = (stats && stats.finish_reason) ? String(stats.finish_reason) : '—';
    try { fin.parentElement.title = stats ? formatFooter(stats) : ''; } catch (_) {}
  }
  const el = document.getElementById('st-tps');
  if (!el) return;
  if (!stats) { el.textContent = '—'; return; }
  const tps = Number(stats.decode_tps) || 0;
  if (tps <= 0) { el.textContent = '—'; return; }
  const marker = (stats.stats_source === 'chunks' || stats.stats_source === 'estimate') ? '~' : '';
  el.textContent = marker + Number(tps).toFixed(1);
  el.parentElement.classList.add('live');
  recordRecentTps(tps);
  updateStatusTpsTooltip();
}

// ════════════════════════════════════════════════════════════ RUNTIME LIMITS
const DEFAULT_LIMITS = {
  version: '1.0.0', tier: 'small', hardware_profile: 'unknown', backend: 'cpu',
  model_id: '', model_size_mb: 0, context_length: 2048, context_safety_tokens: 256,
  min_response_tokens: 64, segment_size: 512, max_segments: 200,
  recommended_response_tokens: 1024, recommended_resume_chunk: 192,
  recommended_idle_timeout_s: 300, recommended_n_parallel: 1,
  measured_tps: 0.0, target_tps: 8.0, effective_tps: 8.0,
  vram_total_mb: 0, vram_free_mb: 0, ram_total_mb: 0, ram_free_mb: 0,
};
let runtimeLimits = Object.assign({}, DEFAULT_LIMITS);
let _timeoutAutoApplied = false;
let _limitsFetchInFlight = false;

async function fetchLimits() {
  if (_limitsFetchInFlight) return;
  if (!online) { log.info('fetchLimits: skipped (offline)'); return; }
  _limitsFetchInFlight = true;
  try {
    const headers = { 'Content-Type': 'application/json' };
    if (apiKey) headers['X-API-Key'] = apiKey;
    const resp = await fetch(BASE + '/v1/runtime/limits', { method: 'GET', headers, signal: AbortSignal.timeout(5000), cache: 'no-store' });
    if (!resp.ok) { log.warn('Runtime limits fetch HTTP', resp.status); return; }
    const data = await resp.json();
    if (!data || typeof data !== 'object') return;
    runtimeLimits = Object.assign({}, DEFAULT_LIMITS, data);
    log.info('Runtime limits:', runtimeLimits);
    applyRuntimeLimits();
  } catch (err) { log.warn('Runtime limits fetch failed:', err.message); }
  finally { _limitsFetchInFlight = false; }
}
function applyRuntimeLimits() {
  if (!_timeoutAutoApplied) {
    const sel = document.getElementById('timeout-sel');
    if (sel) {
      const rec = Number(runtimeLimits.recommended_idle_timeout_s) || 300;
      const opts = Array.from(sel.options).map(o => Number(o.value)).filter(v => v > 0);
      if (opts.length) {
        const closest = opts.reduce((best, v) => Math.abs(v - rec) < Math.abs(best - rec) ? v : best, opts[0]);
        sel.value = String(closest);
        _timeoutAutoApplied = true;
        log.info('Idle timeout auto-set to', closest, 's (server recommended', rec, 's)');
      }
    }
  }
  const lm = document.getElementById('sb-limits');
  if (lm) {
    try {
      lm.innerHTML = '<span style="color:#666">' + esc(runtimeLimits.tier || '?') + '</span> · ' +
        (Number(runtimeLimits.effective_tps) || 0).toFixed(1) + ' tps · ' +
        'chunk=' + (Number(runtimeLimits.recommended_resume_chunk) || 0) + ' · ' +
        'ctx=' + (Number(runtimeLimits.context_length) || 0);
    } catch (_) { lm.textContent = ''; }
  }
}

// ════════════════════════════════════════════════════════════ HEARTBEAT FRAMES
class FrameFilter {
  constructor() { this.carry = ''; }
  push(s) {
    const buf = this.carry + s; this.carry = '';
    const frames = []; let out = '', i = 0;
    while (i < buf.length) {
      const o = buf.indexOf('\x1f', i);
      if (o < 0) { out += buf.slice(i); break; }
      out += buf.slice(i, o);
      const c = buf.indexOf('\x1e', o + 1);
      if (c < 0) {
        if (buf.length - o > 4096) { out += buf.slice(o); }
        else { this.carry = buf.slice(o); }
        break;
      }
      const body = buf.slice(o + 1, c);
      if (body.startsWith('STATUS:')) { try { frames.push(JSON.parse(body.slice(7))); } catch (e) {} }
      i = c + 1;
    }
    return { text: out, frames };
  }
}
let _workTimer = null, _workT0 = 0, _workFrame = null;
function _fmtDur(s) { s = Math.max(0, Math.round(s)); return s < 60 ? s + 's' : Math.floor(s / 60) + 'm ' + (s % 60) + 's'; }
function showWorkIndicator(label) {
  hideWorkIndicator();
  const chat = document.getElementById('chat'); if (!chat) return;
  const row = document.createElement('div'); row.id = 'work-row';
  row.setAttribute('role', 'status'); row.setAttribute('aria-live', 'polite');
  row.innerHTML = '<div class="work-card"><div class="think-dots"><span></span><span></span><span></span></div>' +
    '<div class="work-meta"><div class="work-label"></div><div class="work-bar indet"><i></i></div><div class="work-sub"></div></div></div>';
  chat.appendChild(row); chat.scrollTop = chat.scrollHeight;
  _workT0 = performance.now(); _workFrame = null;
  row.querySelector('.work-label').textContent = label || 'Working…';
  _workTimer = setInterval(updateWorkIndicator, 1000); updateWorkIndicator();
}
function updateWorkIndicator(frame) {
  if (frame) _workFrame = frame;
  const row = document.getElementById('work-row'); if (!row) return;
  const f = _workFrame || {};
  const el = (performance.now() - _workT0) / 1000;
  const bar = row.querySelector('.work-bar'), fill = bar.querySelector('i');
  let label = 'Working…', sub = _fmtDur(el);
  if (f.phase === 'prefill' && f.total > 0) {
    const pct = Math.min(99, Math.round(100 * f.done / f.total));
    label = 'Reading your prompt… ' + pct + '%';
    sub = f.done + ' / ' + f.total + ' tokens' + (f.reused ? ' (' + f.reused + ' cached)' : '') + ' · ' + _fmtDur(el);
    bar.classList.remove('indet'); fill.style.width = pct + '%';
  } else if (f.phase === 'decode') { label = 'Starting to write…'; }
  else if (f.phase === 'queued') { label = 'Waiting for the model…'; }
  row.querySelector('.work-label').textContent = label;
  row.querySelector('.work-sub').textContent = sub;
}
function hideWorkIndicator() {
  if (_workTimer) { clearInterval(_workTimer); _workTimer = null; }
  const row = document.getElementById('work-row'); if (row) row.remove();
}

// ════════════════════════════════════════════════════════════ STREAM MARKERS
// In-band outcome of a stream, e.g. [⚡TRUNCATED:tokens=40] or
// [⚡ERROR:internal:tokens=3:ref=ab12]. Never part of the reply text.
const STREAM_MARKER_RE = /\[⚡(TRUNCATED|INTERRUPTED|STALLED|ERROR):([^\]]*?)tokens=(\d+)(?::ref=([\w-]*))?[^\]]*\]/;
const STREAM_MARKER_ALL_RE = new RegExp(STREAM_MARKER_RE.source, 'g');
// error text older servers and stored chats appended to a reply
const LEGACY_ERROR_RE = /\s*\[Error:[^\]]*\]\s*$/i;
const ERROR_NOTICES = {
    busy: 'The server is busy. Retry in a few seconds.',
    prompt_too_long: "This conversation no longer fits the model's context. Shorten the message or start a new chat.",
    unsupported: 'This request uses a feature that continuous batching does not support.',
    memory: 'The server is low on memory. Retry shortly.',
    internal: 'Generation stopped on the server. Retry or continue.'
};
const NO_CONTINUE_CODES = ['prompt_too_long', 'unsupported'];
function parseStreamMarker(text) {
    if (!text) return null;
    const m = String(text).match(STREAM_MARKER_RE);
    if (!m) return null;
    return { kind: m[1], code: (m[2] || '').replace(/:+$/, ''), tokens: parseInt(m[3], 10), ref: m[4] || '' };
}
function stripStreamMarker(text) { return String(text || '').replace(STREAM_MARKER_ALL_RE, '').replace(LEGACY_ERROR_RE, '').trim(); }
// A marker can arrive glued to the last word: keep the word, return both.
function splitStreamToken(token) {
    const marker = parseStreamMarker(token);
    return marker ? { marker, text: token.replace(STREAM_MARKER_ALL_RE, '') } : { marker: null, text: token };
}
function errorNotice(marker) {
    const msg = ERROR_NOTICES[marker && marker.code] || ERROR_NOTICES.internal;
    return msg + (marker && marker.ref ? ` (ref ${marker.ref})` : '');
}
function addStreamNote(bub, text) {
    if (!bub) return;
    bub.querySelectorAll(':scope > .stream-note').forEach(el => el.remove());
    const note = document.createElement('div');
    note.className = 'stream-note'; note.setAttribute('role', 'status');
    note.style.color = '#f59e0b'; note.style.fontSize = '12px'; note.style.marginTop = '8px';
    note.textContent = text;
    const acts = bub.querySelector(':scope > .acts');
    if (acts) bub.insertBefore(note, acts); else bub.appendChild(note);
}
// What goes into conversation storage: reply text, with reasoning kept apart.
function assistantMsg(content, think) {
    const msg = { role: 'assistant', content: content || '' };
    if (think) msg.think = think;
    return msg;
}
// What goes to the server: roles and text only, newest max_history_messages.
function wireMessages(msgs) {
    const limit = Number(runtimeLimits.max_history_messages) || 100;
    return (msgs || []).filter(m => m && m.content).slice(-limit)
        .map(m => ({ role: m.role, content: m.role === 'assistant' ? stripStreamMarker(m.content) : m.content }))
        .filter(m => m.content);
}

async function parseErrorBody(resp) {
    let raw = '', code = null, message = null;
    try { raw = await resp.text(); } catch (_) { return { code: null, message: null, raw: '' }; }
    if (raw) {
        try {
            const parsed = JSON.parse(raw);
            if (parsed && typeof parsed === 'object') {
                if (parsed.error) {
                    if (typeof parsed.error === 'string') { message = parsed.error; }
                    else if (typeof parsed.error === 'object') { code = parsed.error.code || null; message = parsed.error.message || null; }
                } else if (typeof parsed.detail === 'string') { message = parsed.detail; }
                else if (parsed.detail) { try { message = JSON.stringify(parsed.detail).slice(0, 300); } catch (_) { message = String(parsed.detail).slice(0, 300); } }
                else if (typeof parsed.message === 'string') { message = parsed.message; }
            }
        } catch (_) {}
    }
    return { code, message, raw };
}

// ════════════════════════════════════════════════════════════ THEME
let currentTheme = 'dark';
function applyTheme(t) { document.documentElement.setAttribute('data-theme', t); currentTheme = t; localStorage.setItem(LS_THEME, t); }
function toggleTheme() { applyTheme(currentTheme === 'dark' ? 'light' : 'dark'); }
(function initTheme() {
       const saved = localStorage.getItem(LS_THEME);
       if (saved) applyTheme(saved);
       else if (window.matchMedia && window.matchMedia('(prefers-color-scheme: light)').matches) applyTheme('light');
})();

// ════════════════════════════════════════════════════════════ TOAST
function toast(msg, type='info', duration=3000) {
       const c = document.getElementById('toast-container');
       const t = document.createElement('div');
       t.className = `toast ${type}`; t.textContent = msg;
       c.appendChild(t);
       setTimeout(() => { t.style.opacity='0'; t.style.transition='opacity .3s'; setTimeout(()=>t.remove(),300) }, duration);
}

// ════════════════════════════════════════════════════════════ MODAL MANAGER
const ModalManager = {
       modalOpen: false,
       init() {
         const modal = document.getElementById('settings-modal');
         const closeBtn = document.getElementById('close-settings-btn');
         const saveBtn = document.getElementById('save-key-btn');
         if (!modal || !closeBtn || !saveBtn) { log.error('Modal elements not found!'); return; }
         modal.addEventListener('click', (e) => { if (e.target === modal) this.close(); });
         closeBtn.addEventListener('click', () => { this.close(); });
         saveBtn.addEventListener('click', () => { this.saveKey(); });
         document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && this.modalOpen) this.close(); });
         log.info('ModalManager initialized');
       },
       open() {
         const modal = document.getElementById('settings-modal');
         if (!modal) return;
         this.modalOpen = true;
         modal.classList.add('show');
         const input = document.getElementById('api-key-input');
         if (input) {
           if (apiKey) {
             const masked = apiKey.length > 8 ? apiKey.substring(0, 4) + '•'.repeat(apiKey.length - 8) + apiKey.substring(apiKey.length - 4) : '••••••••';
             input.value = masked; input.setAttribute('data-has-key', 'true'); input.placeholder = 'Leave empty to keep current key';
           } else {
             input.value = ''; input.removeAttribute('data-has-key'); input.placeholder = 'Enter your API key (min 10 chars)';
           }
           input.focus(); input.select();
         }
         this.loadKeyStats();
         const tempInput = document.getElementById('temp-input');
         const tempLabel = document.getElementById('temp-val');
         if (tempInput) tempInput.value = currentTemperature;
         if (tempLabel) tempLabel.textContent = currentTemperature.toFixed(1);
         applyCompactUI();
         log.info('Settings modal opened');
       },
       close() {
         const modal = document.getElementById('settings-modal');
         if (!modal) return;
         this.modalOpen = false;
         modal.classList.remove('show');
         log.info('Settings modal closed');
       },
       async saveKey() {
         const input = document.getElementById('api-key-input');
         const saveBtn = document.getElementById('save-key-btn');
         if (!input || !saveBtn) return;
         const newKey = input.value.trim();
         const hasExistingKey = input.getAttribute('data-has-key') === 'true';
         if (hasExistingKey && newKey.includes('•')) { this.close(); return; }
         if (!newKey && hasExistingKey) { setApiKey(null); toast('✅ API key removed', 'success'); this.close(); return; }
         if (!newKey) { toast('❌ API Key cannot be empty', 'error'); input.focus(); return; }
         if (newKey.length < 10) { toast('❌ API Key too short (min 10 characters)', 'error'); input.focus(); return; }
         if (newKey.length > 256) { toast('❌ API Key too long (max 256 characters)', 'error'); return; }
         saveBtn.disabled = true;
         const originalText = saveBtn.textContent;
         saveBtn.textContent = '⏳ Validating...';
         try {
           const resp = await fetch(BASE + '/v1/me', { method: 'GET', headers: { 'X-API-Key': newKey, 'Content-Type': 'application/json' }, signal: AbortSignal.timeout(5000) });
           if (!resp.ok) {
             if (resp.status === 401 || resp.status === 403) { toast('❌ Invalid API Key (authentication failed)', 'error'); input.focus(); return; }
             throw new Error(`Server error: HTTP ${resp.status}`);
           }
           const data = await resp.json();
           if (!data || typeof data !== 'object') throw new Error('Invalid server response');
           setApiKey(newKey);
           toast('✅ API key saved and validated!', 'success');
           try { await loadModels(); log.info('Models reloaded with new key'); } catch (e) { log.warn('Models reload failed, but key is saved:', e); }
           this.close();
         } catch (err) {
           log.error('saveKey error:', err);
           if (err.name === 'AbortError') { toast('⏱ Validation timeout – key saved anyway (server unreachable)', 'warning'); setApiKey(newKey); this.close(); }
           else if (err.message.includes('HTTP')) { toast(`❌ ${err.message}`, 'error'); }
           else { toast(`❌ Failed: ${err.message || 'Unknown error'}`, 'error'); }
         } finally { saveBtn.disabled = false; saveBtn.textContent = originalText; }
       },
       async loadKeyStats() {
         const statsDiv = document.getElementById('key-stats');
         if (!statsDiv) return;
         if (!apiKey) { statsDiv.textContent = 'No key configured'; return; }
         try {
           const resp = await fetch(BASE + '/v1/me', { headers: { 'X-API-Key': apiKey, 'Content-Type': 'application/json' }, signal: AbortSignal.timeout(3000) });
           if (resp.ok) {
             const data = await resp.json();
             statsDiv.innerHTML = `Rate Limit: ${data.rate_limit_rps || 'N/A'} req/s<br>Capacity: ${data.rate_limit_capacity || 'N/A'}<br>Total Requests: ${data.total_requests || 0}<br>Total Tokens: ${data.total_tokens || 0}`;
           } else { statsDiv.textContent = 'Failed to load stats'; }
         } catch (err) { statsDiv.textContent = 'Error loading stats'; }
       }
};
function toggleInternalModels() {
       showInternalModels = !showInternalModels;
       try { localStorage.setItem(LS_INTERNAL, JSON.stringify(showInternalModels)); } catch(_) {}
       const btn = document.getElementById('btn-internal');
       if (btn) { btn.textContent = showInternalModels ? '🔍 Internal ON' : '🔍 Internal OFF'; btn.classList.toggle('on', showInternalModels); }
       loadModels();
       toast(showInternalModels ? '✅ Internal models visible' : '✅ Internal models hidden', 'info', 2000);
}
function isDraft(modelInfo) { return modelInfo && modelInfo.tags && modelInfo.tags.includes('draft'); }
function filterUserModels(models) { if (showInternalModels) return models; return models.filter(m => !isDraft(m)); }
async function fetchMetrics() {
       if (!online) return;
       try {
         const headers = { 'Content-Type': 'application/json' };
         if (apiKey) headers['X-API-Key'] = apiKey;
         const resp = await fetch(BASE + '/v1/metrics', { method: 'GET', headers, signal: AbortSignal.timeout(5000) });
         if (resp.ok) {
           const data = await resp.json();
           let newAvg = null;
           if (data.engine && typeof data.engine.avg_tps === 'number') newAvg = data.engine.avg_tps;
           else if (typeof data.avg_tps === 'number') newAvg = data.avg_tps;
           if (newAvg !== null && newAvg > 0) { serverAvgTps = newAvg; updateStatusTpsTooltip(); }
         }
       } catch (err) { log.warn('Metrics fetch failed:', err.message); }
}
function showInstantTps(instantTps, uncertain) {
       let el = document.getElementById('instant-tps');
       if (!el) {
         const statsRight = document.getElementById('stats-right'); if (!statsRight) return;
         el = document.createElement('div'); el.id = 'instant-tps';
         el.innerHTML = '📈 <span id="instant-tps-val">0.0</span> tok/s';
         statsRight.prepend(el);
       }
       const valSpan = document.getElementById('instant-tps-val');
       if (valSpan) { const marker = uncertain ? '~' : ''; valSpan.textContent = marker + instantTps.toFixed(1); }
       el.classList.add('show');
}
function hideInstantTps() { const el = document.getElementById('instant-tps'); if (el) el.classList.remove('show'); }
function onTempInput(val) {
       const v = Math.max(0, Math.min(2, parseFloat(val) || 0.7));
       currentTemperature = v;
       const label = document.getElementById('temp-val'); if (label) label.textContent = v.toFixed(1);
       try { localStorage.setItem(LS_TEMP, String(v)); } catch(_) {}
}
function toggleThinkingMode() {
       thinkingModeEnabled = !thinkingModeEnabled;
       try { localStorage.setItem(LS_THINK, JSON.stringify(thinkingModeEnabled)); } catch (e) {}
       const btn = document.getElementById('btn-thinking');
       if (btn) {
         if (thinkingModeEnabled) { btn.textContent = '💭 Thinking ON'; btn.classList.add('on'); btn.title = 'Model will show thinking/reasoning (Qwen3 only)'; }
         else { btn.textContent = '💭 Thinking OFF'; btn.classList.remove('on'); btn.title = 'Model will not show thinking/reasoning'; }
       }
       toast(thinkingModeEnabled ? '✅ Thinking mode ON - Model will show internal reasoning' : '✅ Thinking mode OFF - No internal reasoning', 'info', 2000);
}
function showThinkingIndicator() { const el = document.getElementById('thinking-indicator'); if (el && thinkingModeEnabled && busy) el.classList.add('show'); }
function hideThinkingIndicator() { const el = document.getElementById('thinking-indicator'); if (el) el.classList.remove('show'); }
function updateThinkingStats(parsed) {
       if (!parsed || !parsed.has_thinking) return;
       const statsRight = document.getElementById('stats-right'); if (!statsRight) return;
       let thinkStats = statsRight.querySelector('#think-stats');
       if (!thinkStats) { thinkStats = document.createElement('span'); thinkStats.id = 'think-stats'; thinkStats.title = 'Model thinking tokens (internal reasoning)'; statsRight.appendChild(thinkStats); }
       thinkStats.innerHTML = `💭 <span class="sv">${parsed.thinking_tokens}</span> think`;
}
function updateStats(response) {
       if (!response || typeof response !== 'object') return;
       const ttft_ms = response.ttft_ms || 0;
       const total_time_s = response.total_time_s || 0;
       const tokens = response.usage?.completion_tokens || response.tokens_gen || 0;
       const ttftEl = document.getElementById('st-ttft'); if (ttftEl) ttftEl.textContent = ttft_ms > 0 ? Math.round(ttft_ms) + 'ms' : '—';
       const tokEl = document.getElementById('st-tok'); if (tokEl) tokEl.textContent = tokens || 0;
       const elaEl = document.getElementById('st-ela'); if (elaEl) elaEl.textContent = total_time_s > 0 ? total_time_s.toFixed(1) + 's' : '—';
       if (response.model_thinking_active || response.has_thinking) { showThinkingIndicator(); setTimeout(hideThinkingIndicator, 3000); }
       if (response.thinking_tokens && response.thinking_tokens > 0) {
         updateThinkingStats({ has_thinking: true, thinking_tokens: response.thinking_tokens, thinking_type: response.thinking_type || 'internal' });
       }
       const statsEl = document.getElementById('stats'); if (statsEl) statsEl.classList.toggle('live', (response.tps || 0) > 0);
}

// ════════════════════════════════════════════════════════════ STORAGE
function save()  {
       try { localStorage.setItem(LS_H, JSON.stringify(convs)); return; } catch(_){}
       // quota exceeded: reasoning is the expendable part
       try { localStorage.setItem(LS_H, JSON.stringify(convs, (k, v) => k === 'think' ? undefined : v)); } catch(_){}
}
function load()  { try { const r=localStorage.getItem(LS_H); if(r) convs=JSON.parse(r); } catch(_){} }
function curConv() { return cid && convs[cid] ? convs[cid] : null; }
function ensureConv() {
       if (!cid || !convs[cid]) { cid = newConvId(); convs[cid] = { title: 'New Conversation', msgs: [], ts: Date.now() }; save(); }
       return convs[cid];
}

// ════════════════════════════════════════════════════════════ HISTORY UI
function renderHistory(filter='') {
       const ul = document.getElementById('hist-list');
       const fl = filter.toLowerCase();
       const items = Object.entries(convs).filter(([,c]) => !fl || c.title.toLowerCase().includes(fl)).sort(([,a],[,b]) => b.ts - a.ts).slice(0, MAX_CONV);
       if (!items.length) { ul.innerHTML = '<div style="padding:14px 16px;font-size:12px;color:#333;text-align:center">' + (fl ? 'No matches' : 'No conversations yet') + '</div>'; return; }
       ul.innerHTML = items.map(([id, c]) => {
         const active = id === cid ? ' active' : '';
         const t = relTime(c.ts);
         return '<div class="hi'+active+'" data-id="'+id+'" onclick="loadConv(\''+id+'\')" title="'+esc(c.title)+'">' +
'<span class="hi-title">'+esc(c.title.slice(0,52))+'</span>' +
'<span class="hi-time">'+t+'</span>' +
'<span class="hi-del" onclick="delConv(event,\''+id+'\')" title="Delete">✕</span>' + '</div>';
       }).join('');
}
function relTime(ts) {
       const diff = Date.now() - ts;
       if (diff < 60000) return 'now';
       if (diff < 3600000) return Math.floor(diff/60000) + 'm';
       if (diff < 86400000) return Math.floor(diff/3600000) + 'h';
       return Math.floor(diff/86400000) + 'd';
}
function filterHistory() { renderHistory(document.getElementById('hist-search').value); }
function loadConv(id) {
       if (busy) return;
       cid = id; const c = convs[id]; if (!c) return;
       const chat = document.getElementById('chat'); chat.innerHTML = '';
       c.msgs.forEach(m => appendMsg(m.role, m.content, false, null, m.think));
       document.getElementById('tb-title').textContent = c.title;
       renderHistory(document.getElementById('hist-search').value);
       chat.scrollTop = chat.scrollHeight;
}
function delConv(e, id) { e.stopPropagation(); delete convs[id]; save(); if (id === cid) newChat(); else renderHistory(document.getElementById('hist-search').value); }
function newChat() {
       if (busy) return;
       cid = newConvId(); convs[cid] = { title: 'New Conversation', msgs: [], ts: Date.now() }; save();
       showEmpty(); document.getElementById('tb-title').textContent = 'New Conversation';
       renderHistory(document.getElementById('hist-search').value);
}
function exportConv() {
       const c = curConv(); if (!c) { toast('No conversation to export','warning'); return; }
       const blob = new Blob([JSON.stringify(c,null,2)],{type:'application/json'});
       const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = `conversation-${cid}.json`; a.click();
       toast('✅ Conversation exported','success',1500);
}
function importConv() {
       const input = document.createElement('input'); input.type = 'file'; input.accept = '.json';
       input.onchange = async () => {
         const file = input.files[0]; if (!file) return;
         try {
           const text = await file.text(); const data = JSON.parse(text);
           if (!data.msgs || !Array.isArray(data.msgs)) { toast('❌ Invalid conversation file','error'); return; }
           const newId = newConvId(); convs[newId] = { title: data.title || 'Imported', msgs: data.msgs, ts: Date.now() };
           save(); cid = newId; loadConv(newId); toast('✅ Conversation imported','success');
         } catch(e) { toast('❌ Failed to import: ' + e.message,'error'); }
       };
       input.click();
}
function showEmpty() {
       document.getElementById('chat').innerHTML =
'<div id="empty">' +
'<div class="emp-icon">⚡</div>' +
'<div class="emp-title">Local LLM Cloud</div>' +
'<div class="emp-sub">Your private AI, running entirely on your hardware. No cloud, no fees, no data leaves your machine.</div>' +
'<div class="cards">' +
'<div class="card" onclick="starter(this)"><span class="card-title">📝 Write & Edit</span>Draft emails, essays, or creative content</div>' +
'<div class="card" onclick="starter(this)"><span class="card-title">💻 Code Assistant</span>Debug, explain, refactor, or write code</div>' +
'<div class="card" onclick="starter(this)"><span class="card-title">🔍 Research & Analysis</span>Summarise, explain, or break down any topic</div>' +
'<div class="card" onclick="starter(this)"><span class="card-title">🛡 Security Agent</span>Analyse logs, assess threats, review configs</div>' +
'</div></div>';
}
function starter(card) {
       if (busy) return;
       const map = {
'Write & Edit':        `Help me write a professional email to my team about an upcoming sprint deadline. I need to communicate that we need to extend by one week.`,
'Code Assistant':      `Review this Python function and suggest improvements:
def process(data):
         result = []
         for i in range(len(data)):
             if data[i] > 0:
                 result.append(data[i] * 2)
         return result`,
'Research & Analysis': `Give me a comprehensive explanation of how large language models work — covering tokenization, transformer architecture, attention mechanisms, and training. Make it detailed enough for a software engineer.`,
'Security Agent':      `Analyse these server logs for security threats and provide a detailed threat assessment:
2024-01-15 03:42:17 WARN Failed login from 192.168.1.105 user=admin
2024-01-15 03:42:19 WARN Failed login from 192.168.1.105 user=root
2024-01-15 03:42:21 WARN Failed login from 192.168.1.105 user=administrator`,
       };
       const title = card.querySelector('.card-title').textContent.replace(/[📝💻🔍🛡]/g,'').trim();
       document.getElementById('prompt').value = map[title] || title;
       autoResize(); send();
}

// ════════════════════════════════════════════════════════════ SERVER STATUS
// Consecutive health-check failures before we mark the server offline.
// Rationale: the 10 s polling interval * 3 = 30 s, which is comfortably
// longer than a systemd restart (~25 s on this deployment). One HTTP
// 429/503 from the server's rate limiter, or one missed poll while the
// event loop is stalled for 11 s on a long prefill, must NOT flip the
// UI offline — the server is fine; the *signal* was momentarily bad.
let _healthFailures = 0;
const HEALTH_FAILURES_BEFORE_OFFLINE = 3;

async function checkStatus() {
    try {
        const r = await fetch(BASE + '/health', {
            signal: AbortSignal.timeout(4000),
            headers: { 'Content-Type': 'application/json' },
            cache: 'no-cache',
        });

        if (!r.ok) {
            // Server responded but not 2xx. That means the server is
            // ALIVE — the failure is transient (rate limit, still
            // starting up, upstream proxy 502). Show degraded, not
            // offline, and count toward the offline threshold so a
            // persistent 5xx still eventually flips.
            _healthFailures++;
            window.__SERVER_HEALTH_STATUS__ = 'degraded';
            if (_healthFailures >= HEALTH_FAILURES_BEFORE_OFFLINE) {
                setOnline(false);
            } else {
                setOnline(true);
                const st = document.getElementById('status-txt');
                if (st) st.textContent = `Degraded (${r.status})`;
                const dot = document.getElementById('dot');
                if (dot) dot.className = 'dot busy';
            }
            return;
        }

        const d = await r.json();
        const isHealthy = d.status === 'ok';
        window.__SERVER_HEALTH_STATUS__ = d.health_status || d.status || 'unknown';

        if (isHealthy) {
            _healthFailures = 0;
            window.__SERVER_LAST_SEEN__ = new Date().toLocaleTimeString();
            setOnline(true);
        } else {
            // 200 with non-ok status: model still loading, breaker open,
            // DB degraded — server is up. Show degraded.
            _healthFailures++;
            if (_healthFailures >= HEALTH_FAILURES_BEFORE_OFFLINE) {
                setOnline(false);
            } else {
                setOnline(true);
                const st = document.getElementById('status-txt');
                if (st) st.textContent = 'Degraded';
                const dot = document.getElementById('dot');
                if (dot) dot.className = 'dot busy';
            }
        }
    } catch (err) {
        // fetch threw: network error, timeout, connection refused,
        // DNS failure — the only class of failure that genuinely
        // justifies "offline". Count toward the threshold.
        _healthFailures++;
        log.warn('Health check network error:', err.message, 'failures:', _healthFailures);
        if (_healthFailures >= HEALTH_FAILURES_BEFORE_OFFLINE) {
            setOnline(false);
        } else {
            const st = document.getElementById('status-txt');
            if (st) st.textContent = `Reconnecting (${_healthFailures})`;
            const dot = document.getElementById('dot');
            if (dot) dot.className = 'dot busy';
        }
    }
}
function setOnline(v) {
       online = v;
       const dot = document.getElementById('dot');
       const txt = document.getElementById('status-txt');
       const bar = document.getElementById('offline-bar');
       if (v) {
         dot.className = 'dot on'; txt.textContent = 'Online';
         if (bar) { bar.classList.remove('show'); bar.innerHTML = ''; }
       } else {
         dot.className = 'dot off'; txt.textContent = 'Offline';
         if (bar) {
           const dismissId = `banner-${Date.now()}`;
           bar.innerHTML = `<span>⚠️ Cannot connect to the Local LLM Cloud server.</span><button id="${dismissId}-retry">⟳ Retry</button><button id="${dismissId}-dismiss">✕ Dismiss</button>`;
           bar.classList.add('show');
           document.getElementById(`${dismissId}-retry`)?.addEventListener('click', () => { checkStatus(); toast('🔄 Checking connection...', 'info', 2000); });
           document.getElementById(`${dismissId}-dismiss`)?.addEventListener('click', () => { bar.classList.remove('show'); });
         }
       }
       if (!busy) updateUIStates();
}
function showStatusHelp() {
       if (online) {
         if (Object.values(modelStates).some(s => s === 'loading')) toast('🔄 Models are loading...', 'info', 3000);
         else toast('✅ Server is online and ready', 'success', 3000);
       } else { toast('❌ Server offline. Please check your connection.', 'error', 6000); }
}
function updateUIStates() {
       const hasModels = Object.values(modelStates).some(s => s === 'ready');
       const canSend = online && hasModels && !busy;
       const btn = document.getElementById('btn-send-stop');
       const sendIcon = document.getElementById('send-icon');
       const stopIcon = document.getElementById('stop-icon');
       if (busy) { btn.title = 'Stop generation'; sendIcon.style.display = 'none'; stopIcon.style.display = 'block'; btn.style.background = '#ef4444'; }
       else { btn.title = 'Send message'; sendIcon.style.display = 'block'; stopIcon.style.display = 'none'; btn.style.background = '#7c3aed'; }
       btn.disabled = !online && !busy;
       document.getElementById('btn-sys').disabled = !online;
       document.getElementById('btn-settings').disabled = !online;
       document.getElementById('model-sel').disabled = !online;
       document.getElementById('timeout-sel').disabled = !online;
}

// ════════════════════════════════════════════════════════════ MODEL LOADING
let modelLoadController = null;
let modelLoading        = false;
async function loadModels() {
       if (modelLoadController) { modelLoadController.abort(); await new Promise(resolve => setTimeout(resolve, 50)); }
       if (modelLoading) return;
       modelLoading = true;
       try { await fetchModelsWithRetry(0); }
       finally { modelLoading = false; modelLoadController = null; }
}
async function fetchModelsWithRetry(attemptNum = 0, last503Time = 0) {
       const controller = new AbortController();
       modelLoadController = controller;
       const timeoutMs = attemptNum === 0 ? 12000 : Math.min(20000, 12000 + attemptNum * 2000);
       const timeoutId = setTimeout(() => controller.abort(), timeoutMs);
       const headers = { "Content-Type": "application/json" };
       if (apiKey) headers["X-API-Key"] = apiKey;
       try {
         document.getElementById('model-sel').innerHTML = '<option value="">⏳ Loading...</option>';
         document.getElementById('sb-stat').innerHTML = '<div style="color:#f59e0b">Attempt ' + (attemptNum + 1) + '...</div>';
         const r = await fetch(BASE + '/v1/models', { signal: controller.signal, headers, cache: 'no-cache' });
         if (r.ok) {
           const d = await r.json();
           const models = (d.data || []).filter(m => m.id);
           allModels = models;
           modelStates = {};
           models.forEach(m => { modelStates[m.id] = m.status || 'ready'; });
           renderModelSelect(models);
           const userModels = filterUserModels(models);
           const statsHtml = userModels.map(m => `<div>${esc(m.id)} <span class="sv">${m.gpu_layers || 0}GPU / ${m.vram_mb || 0}MB${m.context_length ? ' · ctx=' + m.context_length : ''} (${m.status || 'ready'})</span></div>`).join('') + `<div style="color:#333;font-size:10px;margin-top:4px">${new Date().toLocaleTimeString()}</div>`;
           document.getElementById('sb-stat').innerHTML = statsHtml;
           updateUIStates();
           stopModelRefresh();
           if (Object.values(modelStates).some(s => s === 'loading')) startModelRefresh();
           fetchLimits();
           return true;
         }
         if (r.status === 503) {
           const now = Date.now();
           if (last503Time > 0 && (now - last503Time) > 300000) { document.getElementById('model-sel').innerHTML = '<option value="">❌ Load timeout</option>'; document.getElementById('sb-stat').innerHTML = '<div style="color:#f87171">Models loading timeout - check server</div>'; return false; }
           last503Time = now; const waitMs = 30000;
           document.getElementById('model-sel').innerHTML = '<option value="">⏳ Models loading...</option>';
           document.getElementById('sb-stat').innerHTML = '<div style="color:#f59e0b">Waiting ' + (waitMs/1000) + 's...</div>';
           await new Promise(r => setTimeout(r, waitMs));
           if (modelLoadController && !modelLoadController.signal.aborted) return fetchModelsWithRetry(0, last503Time);
           return false;
         }
         if (!r.ok) throw new Error(`HTTP ${r.status} ${r.statusText}`);
       } catch (e) {
         if (e.name === 'AbortError') {
           if (attemptNum < 3) { await new Promise(r => setTimeout(r, 1000 + attemptNum * 1000)); return fetchModelsWithRetry(attemptNum + 1, last503Time); }
           document.getElementById('model-sel').innerHTML = '<option value="">❌ Load timeout</option>';
           document.getElementById('sb-stat').innerHTML = '<div style="color:#f87171">Load timeout - check server/network</div>';
           return false;
         }
         log.error('Model load error:', e.message);
         if (attemptNum < 3) {
           const backoff = Math.min(1000 * Math.pow(2, attemptNum), 16000);
           document.getElementById('model-sel').innerHTML = '<option value="">⏳ Retrying...</option>';
           document.getElementById('sb-stat').innerHTML = `<div style="color:#f59e0b">Attempt ${attemptNum+1}/3...</div>`;
           await new Promise(r => setTimeout(r, backoff));
           return fetchModelsWithRetry(attemptNum + 1, last503Time);
         }
         document.getElementById('model-sel').innerHTML = '<option value="">❌ Load failed</option>';
         document.getElementById('sb-stat').innerHTML = '<div style="color:#f87171">Load failed - refresh to retry</div>';
         return false;
       } finally { clearTimeout(timeoutId); }
}
function renderModelSelect(models) {
       const sel = document.getElementById('model-sel'); if (!sel) return;
       const userModels = filterUserModels(models);
       const readyModels = userModels.filter(m => m.status === 'ready');
       const loadingModels = userModels.filter(m => m.status === 'loading');
       const errorModels = userModels.filter(m => m.status === 'error');
       let savedModel = localStorage.getItem(LS_M) || '';
       if (!showInternalModels) { const savedInfo = allModels.find(m => m.id === savedModel); if (savedInfo && isDraft(savedInfo)) savedModel = ''; }
       let defaultModel = readyModels.find(m => m.id === savedModel);
       if (!defaultModel && readyModels.length > 0) defaultModel = readyModels[0];
       if (defaultModel && typeof defaultModel.context_length === 'number') modelContextLength = defaultModel.context_length;
       currentModelId = defaultModel ? defaultModel.id : '';
       let html = '';
       const hasAnyReady = readyModels.length > 0;
       if (hasAnyReady) html += '<option value="__smart__">🤖 Auto-Router</option>';
       readyModels.forEach(m => {
         const isDraftModel = isDraft(m);
         const suffix = (showInternalModels && isDraftModel) ? ' (draft)' : '';
         html += `<option value="${esc(m.id)}"${m.id === savedModel ? ' selected' : ''}>${esc(m.id)}${suffix} (ready)</option>`;
       });
       loadingModels.forEach(m => { html += `<option value="${esc(m.id)}" disabled class="loading">${esc(m.id)} (loading...)</option>`; });
       errorModels.forEach(m => { html += `<option value="${esc(m.id)}" disabled class="error">${esc(m.id)} (error)</option>`; });
       if (!hasAnyReady && loadingModels.length === 0) html = '<option value="">❌ No models available</option>';
       sel.innerHTML = html;
}
function startModelRefresh() {
       stopModelRefresh();
       modelRefreshInterval = setInterval(async () => {
         try {
           const resp = await fetch(BASE + '/v1/models', { signal: AbortSignal.timeout(5000), headers: apiKey ? { 'X-API-Key': apiKey } : {}, cache: 'no-cache' });
           if (resp.ok) {
             const d = await resp.json();
             const models = (d.data || []).filter(m => m.id);
             allModels = models;
             const anyLoading = models.some(m => m.status === 'loading');
             modelStates = {};
             models.forEach(m => { modelStates[m.id] = m.status || 'ready'; });
             renderModelSelect(models); updateUIStates();
             if (!anyLoading) stopModelRefresh();
           }
         } catch (e) {}
       }, 5000);
}
function stopModelRefresh() { if (modelRefreshInterval) { clearInterval(modelRefreshInterval); modelRefreshInterval = null; } }
function saveModel() {
       const sel = document.getElementById('model-sel'); const selectedId = sel.value;
       if (selectedId === '__smart__') { localStorage.setItem(LS_M, selectedId); updateUIStates(); setTimeout(fetchLimits, 500); return; }
       if (!showInternalModels) {
         const modelInfo = allModels.find(m => m.id === selectedId);
         if (modelInfo && isDraft(modelInfo)) {
           toast('⚠️ Draft models are hidden. Enable "Internal" to select this model.', 'warning', 4000);
           const prev = localStorage.getItem(LS_M);
           const prevInfo = allModels.find(m => m.id === prev);
           if (prev && prev !== selectedId && (!prevInfo || !isDraft(prevInfo))) sel.value = prev;
           else { const firstReady = allModels.find(m => m.status === 'ready' && !isDraft(m)); sel.value = firstReady ? firstReady.id : '__smart__'; }
           updateUIStates(); return;
         }
       }
       localStorage.setItem(LS_M, selectedId); updateUIStates(); setTimeout(fetchLimits, 500);
}

// ════════════════════════════════════ TEXT FILTERING
function filterThinkingAndMetaText(chunk) {
    chunk = chunk.replace(/\[end of text\]/gi, '');
    chunk = chunk.replace(/<\|(?:eot_id|end_of_text|begin_of_text|end_header_id|end|user|assistant|system|im_start|im_end|endoftext)\|>/g, '');
    chunk = chunk.replace(/<\|start_header_id\|>[^<]*<\|end_header_id\|>/g, '');
    if (chunk.trim() === '⏸ Stopped by user' || chunk.trim() === 'Stopped by user') return '';
    return chunk;
}

// ════════════════════════════════════════ STREAM PARSER
class RobustStreamParser {
    constructor() { this.buffer = ''; this.inThinkingBlock = false; this.think = ''; this.answered = false; }
    static _find(buf, tags) {
        let best = -1, len = 0;
        for (const t of tags) { const i = buf.indexOf(t); if (i >= 0 && (best < 0 || i < best)) { best = i; len = t.length; } }
        return best < 0 ? null : { idx: best, len };
    }
    push(chunk) {
        this.buffer += chunk;
        const results = [];
        while (this.buffer.length > 0) {
            if (this.inThinkingBlock) {
                const c = RobustStreamParser._find(this.buffer, ['</think>', '</thinking>']);
                // a server marker can arrive while reasoning is still open: it is not reasoning
                const m = this.buffer.match(STREAM_MARKER_RE);
                if (m && (!c || m.index < c.idx)) {
                    this.think += this.buffer.substring(0, m.index);
                    results.push(m[0]);
                    this.buffer = this.buffer.substring(m.index + m[0].length);
                    continue;
                }
                if (c) { this.think += this.buffer.substring(0, c.idx); this.buffer = this.buffer.substring(c.idx + c.len).replace(/^\s+/, ''); this.inThinkingBlock = false; continue; }
                // hold back what could still become a closing tag or a marker
                const open = this.buffer.lastIndexOf('[⚡');
                const tail = this.buffer.length - open;
                const keep = open >= 0 && tail <= 160 ? Math.max(16, tail) : 16;
                if (this.buffer.length > keep) { this.think += this.buffer.slice(0, -keep); this.buffer = this.buffer.slice(-keep); }
                break;
            }
            // once the answer has started, tags are ordinary text (e.g. in code)
            const orphan = this.answered ? null : RobustStreamParser._find(this.buffer, ['</think>', '</thinking>']);
            const opener = this.answered ? null : RobustStreamParser._find(this.buffer, ['<think>', '<thinking>']);
            if (orphan && (!opener || orphan.idx < opener.idx)) {
                if (orphan.idx > 0) results.push(this.buffer.substring(0, orphan.idx));
                this.buffer = this.buffer.substring(orphan.idx + orphan.len).replace(/^\s+/, '');
                continue;
            }
            const o = opener;
            if (o && !this.buffer.substring(0, o.idx).trim()) { this.buffer = this.buffer.substring(o.idx + o.len).replace(/^\n+/, ''); this.inThinkingBlock = true; continue; }
            const spaceIdx = this.buffer.search(/\s/);
            if (spaceIdx === -1) { if (this.buffer.length > 100) { results.push(this.buffer); this.buffer = ''; } else { break; } }
            else {
                const token = this.buffer.substring(0, spaceIdx);
                const rest = this.buffer.substring(spaceIdx).match(/^(\s+)/)[0];
                if (token) results.push(token);
                results.push(rest);
                this.buffer = this.buffer.substring(spaceIdx + rest.length);
            }
        }
        const out = results.filter(t => t !== '');
        // blank lines before the first word of an answer are template noise
        if (!this.answered) while (out.length && !out[0].trim()) out.shift();
        if (out.some(t => t.trim())) this.answered = true;
        return out;
    }
    flush() { if (this.inThinkingBlock && this.buffer) this.think += this.buffer; const out = (!this.inThinkingBlock && this.buffer) ? [this.buffer] : []; this.buffer = ''; return out; }
}

// Reasoning panel: separate, muted, collapsible, always ABOVE the answer.
// Uses textContent (never innerHTML): model output is untrusted.
function paintThinkBlock(mc, parser, answerStarted) {
    if (!mc || !mc.parentNode || !parser || !parser.think) return;
    let blk = mc.parentNode.querySelector(':scope > .rsn-block');
    if (!blk) {
        blk = document.createElement('div');
        blk.className = 'rsn-block open';
        const head = document.createElement('div'); head.className = 'rsn-head';
        const lab = document.createElement('span'); lab.textContent = '💭 Reasoning';
        const meta = document.createElement('span'); meta.className = 'rsn-meta';
        const car = document.createElement('span'); car.className = 'rsn-caret'; car.textContent = '▾';
        head.append(lab, meta, car);
        const body = document.createElement('div'); body.className = 'rsn-body';
        blk.append(head, body);
        head.addEventListener('click', () => { blk.dataset.user = '1'; blk.classList.toggle('open'); });
        mc.parentNode.insertBefore(blk, mc);
    }
    blk.querySelector('.rsn-body').textContent = parser.think;
    blk.querySelector('.rsn-meta').textContent = ' · ' + parser.think.length + ' chars';
    if (answerStarted && !blk.dataset.user && !blk.dataset.folded) { blk.dataset.folded = '1'; blk.classList.remove('open'); }
}

// token budget pre-check only. NOT for display.
function estimateTokens(text) { return Math.max(1, Math.ceil((text || '').length / 3.0)); }

function updateTokenIndicator(used, total) {
       const rightSpan = document.getElementById('stats-right');
       if (!rightSpan) return;
       const instant = rightSpan.querySelector('#instant-tps');
       const pct = total ? (used / total) * 100 : 0;
       const warn = pct > 85 ? '#ef4444' : (pct > 70 ? '#f59e0b' : '#7c3aed');
       rightSpan.innerHTML = `<div class="token-bar" title="Token usage (est): ${used} / ${total}"><span>~${used}/${total}</span><div class="fill"><div style="width:${Math.min(100, pct)}; background:${warn}"></div></div></div>`;
       if (instant) rightSpan.prepend(instant);
}

// ════════════════════════════════════════════════════════════ MARKDOWN
function esc(s) {
       return String(s||'').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;').replace(/'/g,'&#39;');
}
function sanitizeAssistantResponse(raw) {
       let cleaned = raw;
       const userAssistantPattern = /^User:[\s\S]*?Assistant:/i;
       if (userAssistantPattern.test(cleaned)) {
         const parts = cleaned.split(/Assistant:/i);
         if (parts.length > 1) cleaned = parts.slice(1).join('Assistant:').trim();
       }
       cleaned = cleaned.replace(/^Assistant:\s*/i, '');
       return cleaned;
}
const HL_RULES = {
       python: { comment: /#.*/, string: /(\x22\x22\x22[\s\S]*?\x22\x22\x22|\x27\x27\x27[\s\S]*?\x27\x27\x27|f?"(?:[^"\\]|\\.)*"|f?'(?:[^'\\]|\\.)*')/, number: /\b\d+\.?\d*\b/, keyword: /\b(?:def|class|import|from|as|return|if|elif|else|for|while|try|except|finally|with|yield|lambda|pass|break|continue|and|or|not|in|is|None|True|False|self|async|await|raise|global|nonlocal|del|assert)\b/, fn: /\b([A-Za-z_]\w*)(?=\()/ },
       javascript: { comment: /\/\/.*|\/\*[\s\S]*?\*\//, string: /(`(?:[^`\\]|\\.)*`|"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')/, number: /\b\d+\.?\d*\b/, keyword: /\b(?:function|const|let|var|return|if|else|for|while|try|catch|finally|class|extends|new|this|import|export|from|as|default|async|await|yield|typeof|instanceof|in|of|null|undefined|true|false|switch|case|break|continue|throw|static|get|set)\b/, fn: /\b([A-Za-z_$]\w*)(?=\()/ },
       ruby: { comment: /#.*/, string: /("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'|%[qwQWRr]?[^a-zA-Z0-9\s][\s\S]*?[^a-zA-Z0-9\s])/, number: /\b\d+\.?\d*\b/, keyword: /\b(?:def|class|module|require|include|extend|attr_accessor|attr_reader|attr_writer|if|elsif|else|unless|case|when|for|while|until|begin|rescue|ensure|raise|return|yield|super|self|nil|true|false|and|or|not|in|do|end)\b/, fn: /\b([A-Za-z_]\w*)(?=\()/ },
       go: { comment: /\/\/.*|\/\*[\s\S]*?\*\//, string: /(`(?:[^`\\]|\\.)*`|"(?:[^"\\]|\\.)*")/, number: /\b\d+\.?\d*\b/, keyword: /\b(?:package|import|func|var|const|type|struct|interface|map|chan|go|select|defer|if|else|for|range|switch|case|default|break|continue|fallthrough|return|goto|make|new|append|copy|len|cap|close|delete|panic|recover|interface|nil|true|false|iota)\b/, fn: /\b([A-Za-z_]\w*)(?=\()/ },
       rust: { comment: /\/\/.*|\/\*[\s\S]*?\*\//, string: /("[^"\\]*(?:\\.[^"\\]*)*"|'[^'\\]*(?:\\.[^'\\]*)*')/, number: /\b\d+\.?\d*\b/, keyword: /\b(?:fn|pub|struct|enum|impl|trait|use|mod|extern|static|mut|let|match|if|else|for|while|loop|return|break|continue|async|await|unsafe|macro_rules|type|where|self|Self|super|true|false|None|Some|Ok|Err)\b/, fn: /\b([A-Za-z_]\w*)(?=\()/ },
       c: { comment: /\/\/.*|\/\*[\s\S]*?\*\//, string: /"(?:[^"\\]|\\.)*"/, number: /\b\d+\.?\d*\b/, keyword: /\b(?:int|char|float|double|void|long|short|unsigned|signed|const|volatile|static|extern|inline|restrict|struct|union|enum|typedef|sizeof|if|else|for|while|do|switch|case|default|break|continue|return|goto|main)\b/, fn: /\b([A-Za-z_]\w*)(?=\()/ },
       cpp: { comment: /\/\/.*|\/\*[\s\S]*?\*\//, string: /"(?:[^"\\]|\\.)*"/, number: /\b\d+\.?\d*\b/, keyword: /\b(?:int|char|float|double|void|long|short|unsigned|signed|const|volatile|static|extern|inline|restrict|struct|union|enum|typedef|class|namespace|using|template|typename|this|new|delete|friend|virtual|override|final|public|private|protected|if|else|for|while|do|switch|case|default|break|continue|return|goto|main)\b/, fn: /\b([A-Za-z_]\w*)(?=\()/ },
       java: { comment: /\/\/.*|\/\*[\s\S]*?\*\//, string: /"(?:[^"\\]|\\.)*"/, number: /\b\d+\.?\d*\b/, keyword: /\b(?:class|interface|enum|extends|implements|import|package|public|private|protected|static|final|abstract|synchronized|volatile|transient|native|strictfp|if|else|for|while|do|switch|case|default|break|continue|return|throw|throws|try|catch|finally|new|this|super|instanceof|boolean|byte|char|short|int|long|float|double|void|true|false|null)\b/, fn: /\b([A-Za-z_]\w*)(?=\()/ },
       php: { comment: /\/\/.*|\/\*[\s\S]*?\*\//, string: /("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')/, number: /\b\d+\.?\d*\b/, keyword: /\b(?:function|class|interface|trait|use|namespace|extends|implements|public|private|protected|static|final|abstract|if|else|elseif|for|foreach|while|do|switch|case|default|break|continue|return|throw|try|catch|finally|new|this|parent|self|echo|print|die|exit|isset|unset|empty|array|list|callable|int|float|string|bool|true|false|null)\b/, fn: /\b([A-Za-z_]\w*)(?=\()/ },
       json: { comment: /(?!)x/, string: /"(?:[^"\\]|\\.)*"/, number: /\b-?\d+\.?\d*\b/, keyword: /\b(?:true|false|null)\b/, fn: /(?!)x/ },
       bash: { comment: /#.*/, string: /("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')/, number: /\b\d+\b/, keyword: /\b(?:if|then|else|elif|fi|for|while|do|done|case|esac|function|return|export|local|echo|exit|in|set|source)\b|(?:^|\s)(?:-{1,2}[A-Za-z][\w-]*)/, fn: /\b(?:pip|python3?|npm|node|git|curl|wget|sudo|apt|apt-get|systemctl|docker|cd|ls|mkdir|rm|cp|mv|chmod|chown)\b/ },
       sql: { comment: /--.*|\/\*[\s\S]*?\*\//, string: /'(?:[^'\\]|\\.)*'/, number: /\b\d+\.?\d*\b/, keyword: /\b(?:SELECT|FROM|WHERE|INSERT|INTO|VALUES|UPDATE|SET|DELETE|CREATE|TABLE|ALTER|DROP|JOIN|LEFT|RIGHT|INNER|OUTER|ON|AS|AND|OR|NOT|NULL|IS|IN|LIKE|GROUP|BY|ORDER|HAVING|LIMIT|DISTINCT|UNION|ALL|EXISTS|CASE|WHEN|THEN|END|PRIMARY|KEY|FOREIGN|REFERENCES|DEFAULT)\b/i, fn: /\b([A-Za-z_]\w*)(?=\()/ },
       yaml: { comment: /#.*/, string: /("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')/, number: /\b\d+\.?\d*\b/, keyword: /\b(?:true|false|null|yes|no)\b/i, fn: /(?!)x/ },
       html: { comment: /<!--[\s\S]*?-->/, string: /("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')/, number: /(?!)x/, keyword: /<\/?[a-zA-Z][\w-]*|\/?>/, fn: /(?!)x/ },
       css: { comment: /\/\*[\s\S]*?\*\//, string: /("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')/, number: /\b\d+\.?\d*(?:px|em|rem|%|s|ms|vh|vw)?\b/, keyword: /[.#]?[a-zA-Z-]+(?=\s*[:{])/, fn: /(?!)x/ },
};
HL_RULES.py = HL_RULES.python;
HL_RULES.js = HL_RULES.javascript; HL_RULES.jsx = HL_RULES.javascript;
HL_RULES.ts = HL_RULES.javascript; HL_RULES.typescript = HL_RULES.javascript; HL_RULES.tsx = HL_RULES.javascript;
HL_RULES.sh = HL_RULES.bash; HL_RULES.shell = HL_RULES.bash; HL_RULES.zsh = HL_RULES.bash;
HL_RULES.yml = HL_RULES.yaml;
function stripGroups(src) { return src.replace(/\((?!\?)/g, '(?:'); }
function highlight(code, lang) {
       const rules = HL_RULES[(lang||'').toLowerCase()];
       if (!rules) {
           const combined = new RegExp(`(?<C>${stripGroups(/\/\/.*|\#.*|\/\*[\s\S]*?\*\//.source)})|(?<S>${stripGroups(/("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')/.source)})|(?<N>${stripGroups(/\b-?\d+\.?\d*\b/.source)})`, 'g');
           let out = '', last = 0, m;
           while ((m = combined.exec(code)) !== null) {
               out += esc(code.slice(last, m.index));
               const g = m.groups || {};
               if      (g.C !== undefined) out += '<span class="tok-c">'+esc(g.C)+'</span>';
               else if (g.S !== undefined) out += '<span class="tok-s">'+esc(g.S)+'</span>';
               else if (g.N !== undefined) out += '<span class="tok-n">'+esc(g.N)+'</span>';
               else out += esc(m[0]);
               last = combined.lastIndex;
               if (m.index === combined.lastIndex) combined.lastIndex++;
           }
           out += esc(code.slice(last));
           return out;
       }
       const hasI = [rules.comment, rules.string, rules.keyword].some(r => r.flags.includes('i'));
       const combined = new RegExp(
         `(?<C>${stripGroups(rules.comment.source)})|(?<S>${stripGroups(rules.string.source)})|`+
         `(?<N>${stripGroups(rules.number.source)})|(?<K>${stripGroups(rules.keyword.source)})|`+
         `(?<F>${stripGroups(rules.fn.source)})`, 'g' + (hasI ? 'i' : ''));
       let out = '', last = 0, m;
       while ((m = combined.exec(code)) !== null) {
         out += esc(code.slice(last, m.index));
         const g = m.groups || {};
         if      (g.C !== undefined) out += '<span class="tok-c">'+esc(g.C)+'</span>';
         else if (g.S !== undefined) out += '<span class="tok-s">'+esc(g.S)+'</span>';
         else if (g.N !== undefined) out += '<span class="tok-n">'+esc(g.N)+'</span>';
         else if (g.K !== undefined) out += '<span class="tok-k">'+esc(g.K)+'</span>';
         else if (g.F !== undefined) out += '<span class="tok-f">'+esc(g.F)+'</span>';
         else out += esc(m[0]);
         last = combined.lastIndex;
         if (m.index === combined.lastIndex) combined.lastIndex++;
       }
       out += esc(code.slice(last));
       return out;
}
function langToExt(lang) {
       const map = { python:'py', py:'py', javascript:'js', js:'js', jsx:'jsx', typescript:'ts', ts:'ts', tsx:'tsx', bash:'sh', sh:'sh', shell:'sh', zsh:'sh', json:'json', sql:'sql', yaml:'yaml', yml:'yaml', html:'html', css:'css', markdown:'md', md:'md', c:'c', cpp:'cpp', 'c++':'cpp', java:'java', go:'go', rust:'rs', rb:'rb', ruby:'ruby', php:'php', xml:'xml', text:'txt', plaintext:'txt' };
       return map[(lang||'').toLowerCase()] || 'txt';
}

// md() accepts maxBlank parameter (0 = compact, N = allow N blanks,
// "preserve" = each line its own <p>, blanks become empty <p>).
function md(text, maxBlank = 0) {
       if (!text) return '';
       let s = sanitizeAssistantResponse(String(text));
       const codeBlocks = [];
       s = s.replace(/```([^\n]*)\n([\s\S]*?)```/g, (_, lang, code) => {
         const idx = codeBlocks.length;
         codeBlocks.push({ lang: (lang||'').trim(), code: code.replace(/\n$/,'') });
         return '\x00' + idx + '\x01';
       });
       const inlineCode = [];
       s = s.replace(/`([^`\n]+)`/g, (_, code) => { const idx = inlineCode.length; inlineCode.push(code); return '\x00' + idx + '\x02'; });
       s = esc(s);
       s = s.replace(/^######\s+(.+)$/gm,'<h6>$1</h6>');
       s = s.replace(/^#####\s+(.+)$/gm, '<h5>$1</h5>');
       s = s.replace(/^####\s+(.+)$/gm,  '<h4>$1</h4>');
       s = s.replace(/^###\s+(.+)$/gm,   '<h3>$1</h3>');
       s = s.replace(/^##\s+(.+)$/gm,    '<h2>$1</h2>');
       s = s.replace(/^#\s+(.+)$/gm,     '<h1>$1</h1>');
       s = s.replace(/^---+$/gm, '<hr>');
       s = s.replace(/^&gt;\s?(.+)$/gm, '<blockquote>$1</blockquote>');
       s = s.replace(/^(\|.+\|\s*\n\|[-:| ]+\|\s*\n(?:\|.+\|\s*\n?)+)/gm, t => {
         const rows = t.trim().split('\n').filter(r => r.trim());
         if (rows.length < 2) return t;
         const head = rows[0]; const body = rows.slice(2);
         const ths = head.split('|').slice(1,-1).map(c => '<th>' + esc(c.trim()) + '</th>').join('');
         if (!ths) return t;
         const trs = body.map(r => { const cells = r.split('|').slice(1,-1).map(c => '<td>' + esc(c.trim()) + '</td>').join(''); return '<tr>' + cells + '</tr>'; }).join('');
         return '<table class="markdown-table"><thead><tr>' + ths + '</tr></thead><tbody>' + trs + '</tbody></table>';
       });
       s = s.replace(/(?:^|\n)([-*+]\s+.+(?:\n(?:[-*+]\s+.+|[ \t]+.+))*)/gm, m => {
         const lines = m.split('\n').filter(l => l.trim());
         const items = lines.map(l => '<li>' + l.replace(/^[-*+]\s+/, '') + '</li>').join('');
         return '\n<ul>'+items+'</ul>';
       });
       s = s.replace(/(?:^|\n)((?:\d+\.\s+.+(?:\n(?:\d+\.\s+.+|[ \t]+.+))*)|(?:\d+\.\s+.+))/gm, m => {
         const lines = m.split('\n').filter(l => l.trim());
         const items = lines.map(l => '<li>' + l.replace(/^\d+\.\s+/, '') + '</li>').join('');
         return '\n<ol>'+items+'</ol>';
       });
       s = s.replace(/\*\*\*(.+?)\*\*\*/g, '<strong><em>$1</em></strong>');
       s = s.replace(/\*\*(.+?)\*\*/g,     '<strong>$1</strong>');
       s = s.replace(/__(.+?)__/g,         '<strong>$1</strong>');
       s = s.replace(/\*([^*\n]+)\*/g,      '<em>$1</em>');
       s = s.replace(/_([^_\n]+)_/g,        '<em>$1</em>');
       s = s.replace(/~~(.+?)~~/g,          '<del>$1</del>');
       s = s.replace(/\[([^\]]+)\]\(([^)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');

       // blank-line handling per maxBlank
       if (maxBlank === 'preserve') {
         // Keep newlines; empty lines become empty <p>
       } else {
         // Collapse 2+ newlines to at most (1 + maxBlank) newlines
         const n = Math.max(0, Math.min(10, Number(maxBlank) || 0));
         const repl = '\n'.repeat(1 + n);
         s = s.replace(/\n{2,}/g, repl);
       }

       const parts = s.split('\n');
       s = parts.map(p => {
         p = p.trim();
         if (!p) return maxBlank === 'preserve' ? '<p></p>' : '';
         if (/^<(h[1-6]|hr|ul|ol|table|blockquote)/.test(p)) return p;
         if (/^\x00\d+\x01$/.test(p)) return p;
         return '<p>' + p.replace(/\n/g, '<br>') + '</p>';
       }).join('\n');
       s = s.replace(/\x00(\d+)\x02/g, (_, idx) => '<code class="inline-code">' + esc(inlineCode[parseInt(idx)]) + '</code>');
       s = s.replace(/\x00(\d+)\x01/g, (_, idx) => {
         const {lang, code} = codeBlocks[parseInt(idx)];
         const displayLang = lang || 'text';
         const id = 'cb' + Math.random().toString(36).slice(2,8);
         const highlighted = highlight(code, lang);
         return '<pre class="code-block"><div class="pre-head"><span class="pre-lang">'+esc(displayLang)+'</span><div class="pre-actions"><button class="pre-btn" onclick="copyCode(this,\''+id+'\')" id="'+id+'" title="Copy code"><svg width="12" height="12" viewBox="0 0 24 24" fill="currentColor"><path d="M16 1H4c-1.1 0-2 .9-2 2v14h2V3h12V1zm3 4H8c-1.1 0-2 .9-2 2v14c0 1.1.9 2 2 2h11c1.1 0 2-.9 2-2V7c0-1.1-.9-2-2-2zm0 16H8V7h11v14z"/></svg><span>Copy</span></button><button class="pre-btn" onclick="downloadCode(\''+id+'\',\''+esc(displayLang)+'\')" title="Download as file"><svg width="12" height="12" viewBox="0 0 24 24" fill="currentColor"><path d="M19 9h-4V3H9v6H5l7 7 7-7zM5 18v2h14v-2H5z"/></svg><span>Download</span></button></div></div><code class="hl-code" data-lang="'+esc(displayLang)+'" id="data-'+id+'" data-raw="'+esc(code)+'">'+highlighted+'</code></pre>';
       });
       s = s.replace(/<p>\s*<\/p>/g,'');
       return s;
}

function validateMessageContent(content, role) {
       if (!content) return null;
       const trimmed = String(content).trim();
       if (!trimmed || trimmed.length === 0) return null;
       if (/^[\s.,!?;:\-—–—""''""*#@]+$/.test(trimmed)) return null;
       return trimmed;
}
function escapeHtml(text) { const div = document.createElement('div'); div.textContent = text; return div.innerHTML; }

// ════════════════════════════════════════════════════════════
// UNIFIED BUBBLE DOM CONTRACT
// Every assistant/user bubble MUST be: .bub.<role> > .mc + .acts.
// ════════════════════════════════════════════════════════════
function buildBubble(role, turnId) {
    const row = document.createElement('div');
    row.className = 'row ' + role;
    if (turnId) row.setAttribute('data-turn-id', turnId);
    const bub = document.createElement('div');
    bub.className = 'bub ' + role;
    const mc = document.createElement('div');
    mc.className = 'mc';
    bub.appendChild(mc);
    const acts = document.createElement('div');
    acts.className = 'acts';
    bub.appendChild(acts);
    row.appendChild(bub);
    return { row, bub, mc, acts };
}
function makeCopyRetryActions(turnId) {
    return '<button class="act" onclick="copyMsg(this)" title="Copy"><svg width="12" height="12" viewBox="0 0 24 24" fill="currentColor"><path d="M16 1H4c-1.1 0-2 .9-2 2v14h2V3h12V1zm3 4H8c-1.1 0-2 .9-2 2v14c0 1.1.9 2 2 2h11c1.1 0 2-.9 2-2V7c0-1.1-.9-2-2-2zm0 16H8V7h11v14z"/></svg>Copy</button>' +
        '<button class="act retry" onclick="retryTurn(\'' + (turnId || '') + '\')" title="Retry this response"><svg width="12" height="12" viewBox="0 0 24 24" fill="currentColor"><path d="M17.65 6.35A7.958 7.958 0 0012 4c-4.42 0-7.99 3.58-7.99 8s3.57 8 7.99 8c3.73 0 6.84-2.55 7.73-6h-2.08A5.99 5.99 0 0112 18c-3.31 0-6-2.69-6-6s2.69-6 6-6c1.66 0 3.14.69 4.22 1.78L13 11h7V4l-2.35 2.35z"/></svg>Retry</button>';
}
function makeCopyRetryContinueActions(turnId) {
    return makeCopyRetryActions(turnId) +
        '<button class="act continue" onclick="resumeTurn(\'' + (turnId || '') + '\')" title="Continue from interruption"><svg width="12" height="12" viewBox="0 0 24 24" fill="currentColor"><path d="M8 5v14l11-7z"/></svg>Continue</button>';
}
function appendErrorCard(errorMsg, title = '❌ Error', turnId = null) {
       const chat = document.getElementById('chat'); if (!chat) return;
       const { row, bub, mc, acts } = buildBubble('assistant', turnId);
       bub.style.borderColor = '#ef4444'; bub.style.background = '#2a1a1a'; bub.classList.add('error-card');
       mc.innerHTML = `<strong>${escapeHtml(title)}</strong><br/>${escapeHtml(errorMsg)}`;
       if (turnId) {
           acts.innerHTML = '<button class="act retry" onclick="retryTurn(\'' + turnId + '\')" title="Retry this response"><svg width="12" height="12" viewBox="0 0 24 24" fill="currentColor"><path d="M17.65 6.35A7.958 7.958 0 0012 4c-4.42 0-7.99 3.58-7.99 8s3.57 8 7.99 8c3.73 0 6.84-2.55 7.73-6h-2.08A5.99 5.99 0 0112 18c-3.31 0-6-2.69-6-6s2.69-6 6-6c1.66 0 3.14.69 4.22 1.78L13 11h7V4l-2.35 2.35z"/></svg>Retry</button>';
       }
       chat.appendChild(row); chat.scrollTop = chat.scrollHeight;
       log.error(`Error card shown: ${errorMsg}`);
}
function appendMsg(role, content, animate=true, turnId=null, think='') {
       const chat = document.getElementById('chat'); if (!chat) return;
       if (role === 'assistant') {
         content = String(content || '').replace(LEGACY_ERROR_RE, '');
         if (!content && think) content = '_(reasoning only, no answer)_';
       }
       const validatedContent = validateMessageContent(content, role);
       if (!validatedContent && role === 'assistant' && !animate) {
         appendErrorCard('Assistant returned an empty response. Please try again.', '❌ Error', turnId);
         return;
       }
       const displayContent = validatedContent || (animate ? '' : '[No response]');
       const empty = document.getElementById('empty'); if (empty) empty.remove();
       // The server resumes only the newest reply, so once the conversation
       // moves on, older "Continue" buttons would splice text into the wrong one.
       if (role === 'user') chat.querySelectorAll('.act.continue').forEach(b => b.remove());
       const { row, bub, mc, acts } = buildBubble(role, turnId);
       mc.dataset.raw = displayContent;
       if (role === 'user') { mc.innerHTML = esc(displayContent).replace(/\n/g,'<br>'); }
       else { mc.innerHTML = md(displayContent, getCompact() ? 0 : 'preserve'); }
       if (role === 'assistant' && !animate) {
         const isInterrupted = content && (content.includes('[Response interrupted') || content.includes('⚡INTERRUPTED') || content.includes('⚡TRUNCATED') || content.includes('⚡STALLED'));
         if (isInterrupted) { bub.classList.add('interrupted'); acts.innerHTML = makeCopyRetryContinueActions(turnId); }
         else { acts.innerHTML = makeCopyRetryActions(turnId); }
       } else if (role === 'user') {
         acts.innerHTML = '<button class="act" onclick="copyMsg(this)" title="Copy"><svg width="12" height="12" viewBox="0 0 24 24" fill="currentColor"><path d="M16 1H4c-1.1 0-2 .9-2 2v14h2V3h12V1zm3 4H8c-1.1 0-2 .9-2 2v14c0 1.1.9 2 2 2h11c1.1 0 2-.9 2-2V7c0-1.1-.9-2-2-2zm0 16H8V7h11v14z"/></svg>Copy</button>' +
           '<button class="act retry" onclick="retryUserTurn(\'' + (turnId || '') + '\')" title="Retry this request"><svg width="12" height="12" viewBox="0 0 24 24" fill="currentColor"><path d="M17.65 6.35A7.958 7.958 0 0012 4c-4.42 0-7.99 3.58-7.99 8s3.57 8 7.99 8c3.73 0 6.84-2.55 7.73-6h-2.08A5.99 5.99 0 0112 18c-3.31 0-6-2.69-6-6s2.69-6 6-6c1.66 0 3.14.69 4.22 1.78L13 11h7V4l-2.35 2.35z"/></svg>Retry</button>';
       }
       chat.appendChild(row);
       if (role === 'assistant' && think) paintThinkBlock(mc, { think: think }, true);
       if (animate) chat.scrollTop = chat.scrollHeight;
       return mc;
}

// ════════════════════════════════════════════════════════════ CLIPBOARD
function copyToClipboard(text) {
    if (navigator.clipboard && window.isSecureContext) { return navigator.clipboard.writeText(text); }
    return new Promise((resolve, reject) => {
        try {
            const ta = document.createElement('textarea');
            ta.value = text; ta.setAttribute('readonly', ''); ta.style.position = 'fixed'; ta.style.top = '0'; ta.style.left = '-9999px';
            const container = document.querySelector('#settings-modal.show') || document.activeElement?.closest?.('#settings-modal.show') || document.body;
            container.appendChild(ta); ta.focus(); ta.select(); ta.setSelectionRange(0, text.length);
            const ok = document.execCommand('copy'); container.removeChild(ta);
            if (ok) resolve(); else reject(new Error('execCommand returned false'));
        } catch (e) { reject(e); }
    });
}
function copyMsg(btn) {
       const row = btn.closest('.row');
       const turnId = row ? row.getAttribute('data-turn-id') : null;
       const isAssistant = row && row.classList.contains('assistant');
       let text = null;
       if (isAssistant && turnId && turnRequests[turnId] && turnRequests[turnId].rawMarkdown) text = turnRequests[turnId].rawMarkdown;
       if (!text && row) { const mcEl = row.querySelector('.mc'); if (mcEl && mcEl.dataset && mcEl.dataset.raw) text = mcEl.dataset.raw; }
       if (!text && row) { const mcEl = row.querySelector('.mc'); text = mcEl ? (mcEl.textContent || '') : ''; }
       if (!text) { toast('Nothing to copy', 'warning'); return; }
       copyToClipboard(text).then(() => { btn.classList.add('ok'); setTimeout(() => btn.classList.remove('ok'), 2000); }).catch(err => { toast('❌ Copy failed: ' + (err.message || 'unknown'), 'error'); });
}
function copyCode(btn, id) {
       const el = document.getElementById('data-' + id);
       const code = el ? (el.getAttribute('data-raw') ?? el.textContent) : '';
       if (!code) { toast('Nothing to copy', 'warning'); return; }
       copyToClipboard(code).then(() => {
         btn.classList.add('ok'); const label = btn.querySelector('span'); if (label) label.textContent = 'Copied!';
         setTimeout(() => { btn.classList.remove('ok'); if (label) label.textContent = 'Copy'; }, 2000);
       }).catch(err => { toast('❌ Copy failed: ' + (err.message || 'unknown'), 'error'); });
}
function downloadCode(id, lang) {
       const el = document.getElementById('data-' + id);
       const code = el ? (el.getAttribute('data-raw') ?? el.textContent) : '';
       if (!code) return;
       const ext = langToExt(lang);
       const blob = new Blob([code], { type: 'text/plain;charset=utf-8' });
       const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = `snippet-${id}.${ext}`;
       document.body.appendChild(a); a.click(); a.remove();
       setTimeout(() => URL.revokeObjectURL(a.href), 1000);
       toast(`✅ Downloaded snippet-${id}.${ext}`, 'success', 1800);
}

// ════════════════════════════════════════════════════════════
// RESUME (CONTINUE) FUNCTION
// ════════════════════════════════════════════════════════════
let resumeInProgress = false;
async function resumeTurn(turnId) {
       if (busy || resumeInProgress || !online) { toast('Cannot resume – server offline or busy', 'warning'); return; }
       const turnEl = document.querySelector(`.row.assistant[data-turn-id="${turnId}"]`);
       if (!turnEl) { toast('No message to resume', 'error'); return; }
       let later = turnEl.nextElementSibling;
       while (later && !later.classList.contains('row')) later = later.nextElementSibling;
       if (later) { toast('Only the latest reply can be continued', 'warning', 3000); return; }
       const mc = turnEl.querySelector('.mc'); if (!mc) { toast('Message body not found', 'error'); return; }
       const convId = cid; if (!convId) { toast('No conversation ID', 'error'); return; }
       let state = turnRequests[turnId];
       if (!state || !state.interruption) {
         const conv = curConv();
         let userIdx = -1;
         try {
           const chatEl = document.getElementById('chat');
           const allRows = Array.from(chatEl.querySelectorAll('.row'));
           const myIdx = allRows.indexOf(turnEl);
           let userRowsSeen = 0;
           for (let i = 0; i <= myIdx && i < allRows.length; i++) { if (allRows[i].classList.contains('user')) userRowsSeen++; }
           if (conv && userRowsSeen > 0) {
             let seen = 0;
             for (let i = 0; i < conv.msgs.length; i++) { if (conv.msgs[i].role === 'user') { seen++; if (seen === userRowsSeen) { userIdx = i; break; } } }
           }
         } catch (_) {}
         const rawNow = mc.dataset.raw || mc.textContent || '';
         state = { turnIndex: userIdx, rawMarkdown: rawNow, interruption: { kind: 'INTERRUPTED', tokens: 0 }, params: { modelId: currentModelId, temperature: currentTemperature, maxTokens: null } };
         turnRequests[turnId] = state;
         log.info('resumeTurn: reconstructed missing state for', turnId);
       }
       const stored = curConv()?.msgs?.[state.turnIndex + 1];
       const storedThink = state.think || (stored && stored.role === 'assistant' && stored.think) || '';
       const cleanContent = stripStreamMarker(mc.dataset.raw || (storedThink ? '' : mc.textContent) || '');
       turnEl.querySelectorAll('.stream-note').forEach(el => el.remove());
       turnEl.querySelector('.bub.assistant')?.classList.remove('error-card');
       const ctxLimit = Number(runtimeLimits.context_length) || modelContextLength || 2048;
       const remaining = 0;
       const acts = turnEl.querySelector('.acts');
       if (acts) { const contBtn = acts.querySelector('.act.continue'); if (contBtn) contBtn.remove(); const retryBtn = acts.querySelector('.act.retry'); if (retryBtn) retryBtn.disabled = true; }
       mc.dataset.raw = cleanContent;
       mc.innerHTML = md(cleanContent, getCompact() ? 0 : 'preserve') || esc(cleanContent);
       if (cleanContent && !mc.innerHTML.endsWith(' ')) mc.innerHTML += ' ';
       const cursorSpan = document.createElement('span'); cursorSpan.className = 'cursor'; mc.appendChild(cursorSpan);
       if (ctrl) { try { ctrl.abort(); } catch (_) {} }
       ctrl = new AbortController(); const controller = ctrl;
       currentStreamAborted = false; resumeInProgress = true; busy = true;
       updateUIStates(); showThinkingIndicator();
       const timeoutVal = getTimeoutSeconds();
       let timeoutId = null;
       const resetStreamIdleTimer = () => {
         if (timeoutId) clearTimeout(timeoutId);
         if (timeoutVal > 0) timeoutId = setTimeout(() => { if (ctrl) { try { ctrl.abort(); } catch (_) {} } }, timeoutVal * 1000);
       };
       resetStreamIdleTimer();
       // track stats for the resume SSE stream
       const statsState = { requestId: null, startTs: performance.now(), firstTs: null, lastTs: null, chunkCount: 0, finishReason: 'stop' };
       try {
         const body = { conv_id: convId, max_tokens: remaining, stream: true, temperature: currentTemperature, model: state.params?.modelId || currentModelId || undefined, no_think: !thinkingModeEnabled, history_mode: 'replace' };
         const headers = buildRequestHeaders();
         const resp = await fetch(BASE + '/v1/chat/resume', { method: 'POST', headers, body: JSON.stringify(body), signal: controller.signal });
         const rid = resp.headers.get('X-Request-ID');
         if (rid) statsState.requestId = rid;
         const serverPromptTokens = parseInt(resp.headers.get('X-Prompt-Tokens') || '0', 10);
         if (serverPromptTokens > 0) updateTokenIndicator(serverPromptTokens, ctxLimit);
         if (!resp.ok) {
           const errInfo = await parseErrorBody(resp);
           const retryHdr = resp.headers.get('Retry-After');
           const retrySec = (retryHdr && !isNaN(parseInt(retryHdr))) ? parseInt(retryHdr) : 5;
           if (resp.status === 503) {
             if (errInfo.code === 'pool_degraded') toast('❌ Server workers are degraded — cannot resume. Check server logs.', 'error', 6000);
             else if (errInfo.code === 'queue_deadline_exceeded') toast('❌ Server queue is saturated. Try resuming again shortly.', 'warning', 4000);
             else if (errInfo.code === 'model_starting') toast(`⏳ Model is starting. Try resume again in ~${retrySec}s.`, 'warning', 5000);
             else toast(`Model not ready — ${errInfo.message || 'please wait'}`, 'warning', 4000);
           } else if (resp.status === 404) toast(`❌ Not found: ${errInfo.message || 'No checkpoint for this conversation'}`, 'error', 6000);
           else if (resp.status === 403) toast('Invalid API key. Update it in settings (⚙ Key).', 'error');
           else if (resp.status === 413) toast(`Prompt exceeds context: ${errInfo.message || errInfo.raw.slice(0, 200)}`, 'error', 6000);
           else if (resp.status === 429) toast('Rate limited — please wait before resuming', 'warning', 4000);
           else toast(`Resume failed (HTTP ${resp.status}): ${errInfo.message || errInfo.raw.slice(0, 200)}`, 'error', 6000);
           cursorSpan.remove();
           if (acts) { const retryBtn = acts.querySelector('.act.retry'); if (retryBtn) retryBtn.disabled = false; }
           return;
         }
         const reader = resp.body.getReader(); const decoder = new TextDecoder();
         let fullText = cleanContent; let hasContent = false;
         const parser = new RobustStreamParser(); let resumeMarker = null; let sseBuf = '';
         // continue where the reply was: still reasoning, or already answering
         parser.think = storedThink; parser.answered = !!cleanContent;
         parser.inThinkingBlock = !cleanContent && !!storedThink;
         const thinkBefore = parser.think.length;
         const paintNow = () => { paintThinkBlock(mc, parser, !!fullText); mc.dataset.raw = fullText; mc.innerHTML = md(fullText, getCompact() ? 0 : 'preserve') || esc(fullText); mc.appendChild(cursorSpan); const chatEl = document.getElementById('chat'); if (chatEl) chatEl.scrollTop = chatEl.scrollHeight; };
         const consumeToken = (text) => {
           if (!text) return;
           const split = splitStreamToken(text);
           if (split.marker) { resumeMarker = split.marker; text = split.text; if (!text) return; }
           if (/^\s*\[(Response interrupted|Generation paused)[^\]]*\]\s*$/.test(text)) { resumeMarker = resumeMarker || { kind: 'INTERRUPTED', tokens: 0 }; return; }
           if (/^\s*\[Error:[^\]]*\]\s*$/.test(text)) { resumeMarker = resumeMarker || { kind: 'ERROR', code: 'internal', tokens: 0 }; return; }
           const filtered = filterThinkingAndMetaText(text);
           if (filtered) {
             fullText += filtered; hasContent = true;
             const now = performance.now();
             if (statsState.firstTs === null) statsState.firstTs = now;
             statsState.lastTs = now; statsState.chunkCount += 1;
             paintNow();
           }
         };
         while (true) {
           let chunk; try { chunk = await reader.read(); } catch (e) { if (controller.signal.aborted) break; throw e; }
           if (chunk.done) break;
           resetStreamIdleTimer();
           sseBuf += decoder.decode(chunk.value, { stream: true });
           let sep;
           while ((sep = sseBuf.indexOf('\n\n')) !== -1) {
             let rawFrame = sseBuf.slice(0, sep); sseBuf = sseBuf.slice(sep + 2);
             rawFrame = rawFrame.replace(/\r/g, '');
             const dataLines = [];
             for (const line of rawFrame.split('\n')) { if (line.startsWith('data:')) dataLines.push(line.slice(5).replace(/^ /, '')); }
             if (!dataLines.length) continue;
             const data = dataLines.join('\n');
             if (data === '[DONE]') continue;
             let obj; try { obj = JSON.parse(data); } catch (_) { continue; }
             if (obj && typeof obj === 'object' && obj.error) { log.warn('Resume stream error frame:', obj.error); continue; }
             const choice = obj?.choices?.[0]; if (!choice) continue;
             if (choice.finish_reason === 'interrupted') resumeMarker = resumeMarker || { kind: 'INTERRUPTED', tokens: 0 };
             if (choice.finish_reason) statsState.finishReason = choice.finish_reason;
             const delta = choice.delta?.content ?? '';
             if (delta) { for (const token of parser.push(delta)) consumeToken(token); if (parser.inThinkingBlock) paintThinkBlock(mc, parser, !!fullText); }
           }
         }
         for (const token of parser.flush()) consumeToken(token);
         cursorSpan.remove();
         if (LEGACY_ERROR_RE.test(fullText)) { fullText = fullText.replace(LEGACY_ERROR_RE, ''); resumeMarker = resumeMarker || { kind: 'ERROR', code: 'internal', tokens: 0 }; mc.dataset.raw = fullText; mc.innerHTML = md(fullText, getCompact() ? 0 : 'preserve'); }
         if (parser.think) paintThinkBlock(mc, parser, !!fullText);
         if (parser.think.length > thinkBefore) hasContent = true;
         // finalize stats and render details
         const resumeStats = await finalizeStreamStats(statsState);
         updateStatusTpsFromStats(resumeStats);
         if (hasContent && (fullText || parser.think)) {
           const conv = curConv();
           if (conv && typeof state.turnIndex === 'number' && state.turnIndex >= 0) {
             if (conv.msgs[state.turnIndex + 1]) conv.msgs[state.turnIndex + 1] = assistantMsg(fullText, parser.think);
             else conv.msgs.push(assistantMsg(fullText, parser.think));
             save();
           }
           const bub = turnEl.querySelector('.bub.assistant'); if (bub) bub.classList.remove('interrupted');
           if (acts) acts.innerHTML = resumeMarker ? makeCopyRetryContinueActions(turnId) : makeCopyRetryActions(turnId);
           state.rawMarkdown = fullText;
           state.interruption = resumeMarker ? { kind: resumeMarker.kind, tokens: resumeMarker.tokens } : null;
           state.think = parser.think;
           if (resumeMarker && resumeMarker.kind === 'ERROR') {
             addStreamNote(bub, '⚠️ ' + errorNotice(resumeMarker));
             if (acts && NO_CONTINUE_CODES.includes(resumeMarker.code)) acts.innerHTML = makeCopyRetryActions(turnId);
           } else if (resumeMarker) {
             window.__autoResume = window.__autoResume || {};
             const _arN = (window.__autoResume[turnId] = (window.__autoResume[turnId] || 0) + 1);
             const _willAuto = ((resumeMarker.kind === 'TRUNCATED' || resumeMarker.kind === 'STALLED') && !currentStreamAborted && _arN <= 3);
             if (_willAuto) { toast(`⚠️ Still ${resumeMarker.kind.toLowerCase()} — auto-continuing…`, 'warning', 2500); setTimeout(() => resumeTurn(turnId), 400); }
             else { toast('⚠️ Still cut off — click Continue again', 'warning', 2500); }
           } else { toast('✅ Resumed successfully', 'success', 2500); }
         } else {
           if (acts && !acts.querySelector('.act.continue')) acts.innerHTML = makeCopyRetryContinueActions(turnId);
           if (resumeMarker && resumeMarker.kind === 'ERROR') addStreamNote(turnEl.querySelector('.bub.assistant'), '⚠️ ' + errorNotice(resumeMarker));
           else toast('⚠️ No additional content received from resume', 'warning');
         }
       } catch (e) {
         try { cursorSpan.remove(); } catch (_) {}
         if (controller.signal.aborted) {
           if (currentStreamAborted) toast('⏸ Resuming was stopped', 'info');
           else if (timeoutVal > 0) toast(`⏱ Resume timed out after ${timeoutVal}s — click Continue to try again`, 'warning', 5000);
           else toast('⏸ Resuming was stopped', 'info');
         } else {
           log.error('Resume error:', e);
           toast('❌ Resume failed: ' + (e.message || 'unknown error'), 'error');
         }
       } finally {
         if (timeoutId) clearTimeout(timeoutId);
         resumeInProgress = false; busy = false;
         if (ctrl === controller) ctrl = null;
         updateUIStates(); hideThinkingIndicator();
       }
}

// ══════════════════════════════════════ AUTO-RESIZE
function autoResize() {
       const ta = document.getElementById('prompt');
       ta.style.height = 'auto';
       ta.style.height = Math.min(ta.scrollHeight, 200) + 'px';
}
document.getElementById('prompt').addEventListener('input', autoResize);
document.getElementById('prompt').addEventListener('keydown', e => {
       // `!e.isComposing`: during Chinese / Japanese / Korean IME input,
       // Enter confirms the current candidate word rather than sending
       // the message. Without this check, an IME user's first Enter
       // sends a half-typed message and the composition is lost.
       if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
           e.preventDefault();
           send();
       } else if (e.key === 'Escape') {
           stopGen();
       }
});
document.addEventListener('keydown', e => {
       if ((e.ctrlKey || e.metaKey) && e.key === 'e') { e.preventDefault(); exportConv(); }
       if ((e.ctrlKey || e.metaKey) && e.key === 'i') { e.preventDefault(); importConv(); }
});

function showSettings() { ModalManager.open(); }
function newConvId() {
       const b = new Uint8Array(16); crypto.getRandomValues(b);
       return 'c' + Array.from(b, x => x.toString(16).padStart(2, '0')).join('');
}
function buildRequestHeaders() {
       const headers = { 'Content-Type': 'application/json' };
       if (apiKey) headers['X-API-Key'] = apiKey;
       if (cid) headers['X-Conversation-ID'] = cid;
       return headers;
}
function getTimeoutSeconds() {
       const sel = document.getElementById('timeout-sel'); if (!sel) return 300;
       const value = parseInt(sel.value, 10);
       return value > 0 ? value : 0;
}

// ════════════════════════════════════════════════════════════
// Retry primitives
// ════════════════════════════════════════════════════════════
function buildMessages(conv, upToIndex) {
    const out = [];
    const sys = document.getElementById('sys-in').value.trim();
    if (sys) out.push({ role: 'system', content: sys });
    out.push(...wireMessages(conv.msgs.slice(0, Math.min(upToIndex, conv.msgs.length))));
    return out;
}
async function retryTurn(turnId) {
    if (busy || !online) { toast('Cannot retry: server offline or busy', 'warning'); return; }
    const state = turnRequests[turnId];
    if (!state) { toast('No retry data for this turn', 'error'); return; }
    const conv = curConv(); if (!conv) return;
    if (conv.msgs.length > state.turnIndex + 1) conv.msgs.splice(state.turnIndex + 1);
    const oldBubble = document.querySelector(`.row.assistant[data-turn-id="${turnId}"]`);
    if (oldBubble) oldBubble.remove();
    document.querySelectorAll('.row.assistant.error-card').forEach(el => el.remove());
    state.interruption = null;
    const messages = buildMessages(conv, state.turnIndex + 1);
    await streamReply(turnId, messages, state.params, true);
}
async function retryUserTurn(turnId) {
    if (busy || !online) { toast('Cannot retry: busy or offline', 'warning'); return; }
    const state = turnRequests[turnId];
    if (!state) { toast('No retry data for this turn', 'error'); return; }
    const conv = curConv(); if (!conv) return;
    if (conv.msgs.length > state.turnIndex + 1) conv.msgs.splice(state.turnIndex + 1);
    const oldBubble = document.querySelector(`.row.assistant[data-turn-id="${turnId}"]`);
    if (oldBubble) oldBubble.remove();
    document.querySelectorAll('.row.assistant.error-card').forEach(el => el.remove());
    const messages = buildMessages(conv, state.turnIndex + 1);
    state.interruption = null;
    await streamReply(turnId, messages, state.params, true);
}

// ════════════════════════════════════════════════════════════
// streamReply — shared streaming implementation
// ════════════════════════════════════════════════════════════
async function streamReply(turnId, messages, params, isRetry) {
    const sel = document.getElementById('model-sel').value;
    const smart = sel === '__smart__';
    const ep = smart ? '/v1/chat/smart' : '/v1/chat/stream';
    const readyModels = allModels.filter(m => m.status === 'ready');
    const userReadyModels = filterUserModels(readyModels);
    let modelId = params.modelId;
    if (smart) { if (userReadyModels.length > 0) modelId = userReadyModels[0].id; else { toast('No user‑ready models available', 'error'); return; } }
    if (!modelId) modelId = currentModelId;
    const CTX_TOTAL    = Number(runtimeLimits.context_length) || modelContextLength || 2048;
    const SAFETY       = Number(runtimeLimits.context_safety_tokens) || 256;
    const MIN_RESPONSE = Number(runtimeLimits.min_response_tokens) || 64;
    const responseBudget = (typeof params.maxTokens === 'number' && params.maxTokens > 0) ? params.maxTokens : 0;

    if (ctrl) ctrl.abort();
    ctrl = new AbortController();
    currentStreamAborted = false;
    const timeoutVal = getTimeoutSeconds();
    let timeoutId = null;
    let idleTimedOut = false;
    const resetStreamIdleTimer = () => {
        if (timeoutId) clearTimeout(timeoutId);
        if (timeoutVal > 0) timeoutId = setTimeout(() => { idleTimedOut = true; if (ctrl) { try { ctrl.abort(); } catch (_) {} } }, timeoutVal * 1000);
    };
    resetStreamIdleTimer();
    busy = true; updateUIStates(); showThinkingIndicator(); showWorkIndicator('Sending…');
    const frameFilter = new FrameFilter();
    const t0 = performance.now();
    let tok = 0, ttft = 0, full = '', first = true;
    let assistantRow = null; let bubElement = null; let mcElement = null;
    let parser = new RobustStreamParser();
    let loadRetryCount = 0;
    const MAX_LOAD_RETRIES = 3;
    // stats state
    const statsState = { requestId: null, startTs: t0, firstTs: null, lastTs: null, chunkCount: 0, finishReason: 'stop' };
    // blank lines are collapsed only at display time (md), never in the stored text
    const useCompactor = getCompact();
    let renderRaf = 0;
    const paintNow = () => {
        renderRaf = 0;
        paintThinkBlock(mcElement, parser, !!full);
        if (mcElement) {
            mcElement.dataset.raw = full;
            mcElement.innerHTML = md(full, useCompactor ? 0 : 'preserve') || esc(full);
        }
        const chatEl = document.getElementById('chat'); if (chatEl) chatEl.scrollTop = chatEl.scrollHeight;
    };
    const scheduleStreamRender = () => {
        if (renderRaf) return;
        renderRaf = (typeof requestAnimationFrame === 'function') ? requestAnimationFrame(paintNow) : setTimeout(paintNow, 50);
    };

    const executeRequest = async (retryAfter = 0) => {
        if (retryAfter > 0) await new Promise(resolve => setTimeout(resolve, retryAfter * 1000));
        try {
            const headers = buildRequestHeaders();
            const body = {
                messages: messages,
                max_tokens: responseBudget,
                temperature: params.temperature,
                stream: true,
                no_think: !thinkingModeEnabled,
                history_mode: "replace",
            };
            if (!modelId) { appendErrorCard('No ready model selected. Pick a model and retry.', '❌ Error', turnId); return; }
            body.model = modelId;
            const r = await fetch(BASE + ep, { method: 'POST', headers: headers, body: JSON.stringify(body), signal: ctrl.signal });
            // capture X-Request-ID
            const rid = r.headers.get('X-Request-ID');
            if (rid) statsState.requestId = rid;
            const serverPromptTokens = parseInt(r.headers.get('X-Prompt-Tokens') || '0', 10);
            if (serverPromptTokens > 0) updateTokenIndicator(serverPromptTokens, CTX_TOTAL);

            if (!r.ok) {
                const errInfo = await parseErrorBody(r);
                const retryHdr = r.headers.get('Retry-After');
                const retrySec = (retryHdr && !isNaN(parseInt(retryHdr))) ? parseInt(retryHdr) : 5;
                if (r.status === 503) {
                    if (errInfo.code === 'model_starting' || errInfo.code === null) {
                        loadRetryCount++;
                        if (loadRetryCount > MAX_LOAD_RETRIES) { appendErrorCard(`❌ Model did not become ready after ${MAX_LOAD_RETRIES} retries. Check the server logs.`, '❌ Error', turnId); return; }
                        await executeRequest(retrySec); return;
                    }
                    if (errInfo.code === 'pool_degraded') { appendErrorCard('❌ Server workers are failing repeatedly. Check server logs.', '❌ Error', turnId); return; }
                    if (errInfo.code === 'queue_deadline_exceeded') { appendErrorCard('❌ Server request queue is saturated.', '❌ Error', turnId); return; }
                    appendErrorCard(`❌ Server temporarily unavailable: ${errInfo.message || 'try again shortly'}`, '❌ Error', turnId); return;
                }
                if (r.status === 404) { appendErrorCard(`❌ Not found: ${errInfo.message || errInfo.raw.slice(0, 200) || 'unknown resource'}`, '❌ Error'); return; }
                if (r.status === 403) { appendErrorCard('Invalid API key. Please update in settings (⚙ Key).', '❌ Error', turnId); return; }
                if (r.status === 429) { appendErrorCard(`❌ Rate limited${errInfo.message ? ': ' + errInfo.message : ''}. Please wait.`, '❌ Error', turnId); return; }
                if (r.status === 413) { appendErrorCard(`Prompt exceeds context: ${errInfo.message || errInfo.raw.slice(0, 300)}`, '❌ Error', turnId); return; }
                if (r.status === 400 || r.status === 409) { const tag = r.status === 400 ? 'Bad request' : 'Conflict'; appendErrorCard(`❌ ${tag}: ${errInfo.message || errInfo.raw.slice(0, 200)}`, '❌ Error', turnId); return; }
                appendErrorCard(`Server error ${r.status}: ${errInfo.message || errInfo.raw.slice(0, 300)}`, '❌ Error', turnId); return;
            }
            if (!assistantRow) {
                const built = buildBubble('assistant', turnId);
                assistantRow = built.row; bubElement = built.bub; mcElement = built.mc;
                bubElement.setAttribute('data-streaming', 'true');
                document.getElementById('chat').appendChild(assistantRow);
            }
            const reader = r.body.getReader(); const decoder = new TextDecoder();
            let hasContent = false; let interrupted = false;
            let interruptTokens = 0; let interruptKind = "INTERRUPTED";
            let errorMarker = null;
            parser = new RobustStreamParser();
            const takeMarker = (token) => {
                const split = splitStreamToken(token);
                if (split.marker) {
                    interrupted = true; interruptTokens = split.marker.tokens; interruptKind = split.marker.kind;
                    if (split.marker.kind === 'ERROR') errorMarker = split.marker;
                }
                return split.text;
            };
            while (true) {
                let chunk; try { chunk = await reader.read(); } catch (e) { if (ctrl.signal.aborted) break; throw e; }
                if (chunk.done) break;
                resetStreamIdleTimer();
                const raw = decoder.decode(chunk.value, { stream: true });
                const ff = frameFilter.push(raw);
                for (const fr of ff.frames) updateWorkIndicator(fr);
                const s = ff.text;
                if (!s) continue;
                const _toks = parser.push(s);
                if (parser.think) { hideWorkIndicator(); scheduleStreamRender(); }
                for (const token of _toks) {
                    const filtered = filterThinkingAndMetaText(takeMarker(token));
                    if (filtered) {
                        const now = performance.now();
                        if (first) {
                            ttft = Math.round(now - t0); first = false;
                            hideWorkIndicator();
                        }
                        if (statsState.firstTs === null) statsState.firstTs = now;
                        statsState.lastTs = now;
                        full += filtered;
                        statsState.chunkCount += 1;
                        // use exact chunk count for token display
                        tok = statsState.chunkCount;
                        hasContent = true;
                        scheduleStreamRender();
                        const ela_s = (now - t0) / 1000;
                        const instantTps = (statsState.chunkCount - 1) / Math.max(ela_s - (ttft / 1000), 0.01);
                        showInstantTps(instantTps, true);
                        document.getElementById('st-ttft').textContent = ttft + 'ms';
                        document.getElementById('st-tok').textContent = tok;
                        document.getElementById('st-ela').textContent = ela_s.toFixed(1) + 's';
                    }
                }
            }
            for (const token of parser.flush()) {
                const filtered = filterThinkingAndMetaText(takeMarker(token));
                if (filtered) {
                    if (first) { ttft = Math.round(performance.now() - t0); first = false; }
                    full += filtered;
                    statsState.chunkCount += 1;
                    tok = statsState.chunkCount;
                    if (mcElement) {
                        mcElement.dataset.raw = full;
                        mcElement.innerHTML = md(full, useCompactor ? 0 : 'preserve') || esc(full);
                    }
                    const chatEl = document.getElementById('chat'); if (chatEl) chatEl.scrollTop = chatEl.scrollHeight;
                }
            }
            hideInstantTps();
            if (LEGACY_ERROR_RE.test(full)) {
                full = full.replace(LEGACY_ERROR_RE, '');
                interrupted = true; interruptKind = 'ERROR';
                errorMarker = errorMarker || { kind: 'ERROR', code: 'internal', tokens: tok, ref: '' };
            }
            const think = parser.think;
            if (think) hasContent = true;          // reasoning alone is content
            paintNow();
            // finalize stats and render details
            const streamStats = await finalizeStreamStats(statsState);
            updateStatusTpsFromStats(streamStats);

            if (ctrl.signal.aborted) {
                if (bubElement) {
                    bubElement.removeAttribute('data-streaming'); bubElement.classList.add('interrupted');
                    if (!hasContent) {
                        full = currentStreamAborted ? '⏸ Stopped by user' : (idleTimedOut ? `⏱ No data from the server for ${timeoutVal}s.` : '⚠️ Connection closed before any content arrived. Press Retry.');
                        bubElement.classList.add('error-card');
                        if (mcElement) mcElement.textContent = full;
                        if (!currentStreamAborted) {
                            const acts0 = bubElement.querySelector('.acts') || document.createElement('div');
                            acts0.className = 'acts'; acts0.innerHTML = makeCopyRetryContinueActions(turnId); bubElement.appendChild(acts0);
                        }
                    } else {
                        const note = document.createElement('div');
                        note.style.color = '#f59e0b'; note.style.fontSize = '12px'; note.style.marginTop = '8px';
                        note.textContent = '⏸ Generation stopped (partial content) — click Continue to resume from checkpoint';
                        bubElement.appendChild(note);
                        const acts = bubElement.querySelector('.acts') || document.createElement('div');
                        acts.className = 'acts'; acts.innerHTML = makeCopyRetryContinueActions(turnId); bubElement.appendChild(acts);
                    }
                }
                if (hasContent && full !== '⏸ Stopped by user') {
                    turnRequests[turnId] = turnRequests[turnId] || {};
                    turnRequests[turnId].turnIndex = params.turnIndex;
                    turnRequests[turnId].params = params;
                    turnRequests[turnId].think = think;
                    turnRequests[turnId].rawMarkdown = full;
                    turnRequests[turnId].interruption = { kind: 'INTERRUPTED', tokens: tok };
                    const convObj = curConv();
                    if (convObj && typeof params.turnIndex === 'number') { convObj.msgs.push(assistantMsg(full, think)); save(); }
                }
                if (timeoutId && timeoutVal > 0 && !currentStreamAborted) toast(`⏱ Request timed out after ${timeoutVal}s. Partial content preserved. Click Continue to resume.`, 'warning', 6000);
                return;
            }
            if (interrupted) {
                const cleanFull = stripStreamMarker(full);
                const failed = interruptKind === 'ERROR';
                const canContinue = !(failed && NO_CONTINUE_CODES.includes(errorMarker.code));
                if (cleanFull || hasContent) {
                    if (bubElement) {
                        bubElement.removeAttribute('data-streaming'); bubElement.classList.add('interrupted');
                        if (mcElement) { mcElement.dataset.raw = cleanFull; mcElement.innerHTML = md(cleanFull, useCompactor ? 0 : 'preserve') || esc(cleanFull); }
                        const kindLabel = interruptKind === "TRUNCATED" ? "truncated (token limit reached)" : interruptKind === "STALLED" ? "stalled" : "interrupted";
                        addStreamNote(bubElement, failed ? '⚠️ ' + errorNotice(errorMarker)
                            : `⚠️ Response ${kindLabel} after ${interruptTokens} tokens. Click "Continue" to resume.`);
                        const acts = bubElement.querySelector('.acts') || document.createElement('div');
                        acts.className = 'acts'; acts.innerHTML = canContinue ? makeCopyRetryContinueActions(turnId) : makeCopyRetryActions(turnId); bubElement.appendChild(acts);
                    }
                    turnRequests[turnId] = turnRequests[turnId] || {};
                    turnRequests[turnId].turnIndex = params.turnIndex;
                    turnRequests[turnId].params = params;
                    turnRequests[turnId].think = think;
                    turnRequests[turnId].rawMarkdown = cleanFull;
                    turnRequests[turnId].interruption = { kind: interruptKind, tokens: interruptTokens };
                    const convObj = curConv();
                    if (convObj) { convObj.msgs.push(assistantMsg(cleanFull, think)); save(); }
                    if (failed) return;                    // no automatic retries after a failure
                    window.__autoResume = window.__autoResume || {};
                    const _arN = (window.__autoResume[turnId] = (window.__autoResume[turnId] || 0) + 1);
                    const _willAuto = ((interruptKind === 'TRUNCATED' || interruptKind === 'STALLED') && !currentStreamAborted && _arN <= 3);
                    if (_willAuto) { toast(`⚠️ Response ${interruptKind.toLowerCase()} — auto-continuing…`, 'warning', 2500); setTimeout(() => resumeTurn(turnId), 400); }
                    else { toast(`⚠️ Response ${interruptKind.toLowerCase()} — click Continue to resume`, 'warning', 5000); }
                } else {
                    if (assistantRow) assistantRow.remove();
                    appendErrorCard(failed ? errorNotice(errorMarker) : `Response ${interruptKind.toLowerCase()} before any content was generated. Please retry.`, '⚠️ Not completed', turnId);
                }
                return;
            }
            const isErrorToken = /^\[(request timed out|error|stream cancelled|cancelled|Error:[^\]]*)\]$/i.test(full);
            if (!hasContent && !isErrorToken) {
                // Empty stream (connection dropped before any token): retry the
                // same turn ONCE automatically; a second empty reply shows the card.
                window.__autoRetryEmpty = window.__autoRetryEmpty || {};
                const _ar = (window.__autoRetryEmpty[turnId] = (window.__autoRetryEmpty[turnId] || 0) + 1);
                if (_ar <= 1 && !currentStreamAborted) {
                    if (assistantRow) assistantRow.remove();
                    toast('Empty response — retrying once…', 'warning', 2500);
                    setTimeout(() => retryTurn(turnId), 300);
                    return;
                }
            }
            if (!hasContent || isErrorToken) {
                if (assistantRow) assistantRow.remove();
                appendErrorCard(isErrorToken ? full.replace(/^\[|\]$/g,'') : 'Received empty response from model. Please try again.', '❌ Error', turnId);
                return;
            }
            if (assistantRow && bubElement) {
                bubElement.removeAttribute('data-streaming');
                if (mcElement) { mcElement.dataset.raw = full; mcElement.innerHTML = md(full, useCompactor ? 0 : 'preserve') || esc(full); }
                const acts = bubElement.querySelector('.acts') || document.createElement('div');
                acts.className = 'acts'; acts.innerHTML = makeCopyRetryActions(turnId); bubElement.appendChild(acts);
            }
            if (!full) addStreamNote(bubElement, 'The model stopped while still reasoning, without an answer. Press Retry.');
            turnRequests[turnId] = turnRequests[turnId] || {};
            turnRequests[turnId].turnIndex = params.turnIndex;
            turnRequests[turnId].params = params;
            turnRequests[turnId].think = think;
            turnRequests[turnId].rawMarkdown = full;
            const conv = curConv();
            if (conv) { conv.msgs.push(assistantMsg(full, think)); save(); }
        } catch (e) {
            if (ctrl.signal.aborted || currentStreamAborted) { return; }
            log.error('Stream error:', e);
            if (assistantRow) assistantRow.remove();
            appendErrorCard(e.message || 'Network error. Please check your connection.', '❌ Error', turnId);
        } finally {
            if (timeoutId) clearTimeout(timeoutId);
            busy = false; ctrl = null; updateUIStates();
            hideThinkingIndicator(); hideWorkIndicator(); hideInstantTps();
        }
    };
    await executeRequest();
}

// ════════════════════════════════════════════════════════════
// send() — the primary entry point
// ════════════════════════════════════════════════════════════
async function send() {
    // Refuse visibly when busy. The previous version returned silently —
    // the most-reported UI bug was "I press Enter and nothing happens".
    if (busy) {
        toast('⏳ Still generating — press Stop first', 'warning', 2500);
        return;
    }
    // Do NOT block on `!online`. The offline flag is derived from a 10-s
    // poll and can be stale: a request sent during the 2–3 failure window
    // before we mark offline should still be attempted. If the server
    // really is unreachable, `streamReply` surfaces a clear error toast
    // and the health poller updates the badge within seconds.
    if (!online) {
        toast('📡 Reconnecting — sending anyway…', 'warning', 2500);
        // Kick a health check now rather than waiting for the next 10 s tick.
        checkStatus();
    }

    const selVal = document.getElementById('model-sel').value;
    const readyModels = allModels.filter(m => m.status === 'ready');
    const userReadyModels = filterUserModels(readyModels);
    const hasReady = userReadyModels.length > 0;
    if (selVal !== '__smart__') {
        const selectedInfo = allModels.find(m => m.id === selVal);
        if (!selectedInfo || selectedInfo.status !== 'ready' || (isDraft(selectedInfo) && !showInternalModels)) {
            toast('⚠️ Selected model is not ready. Please choose another.', 'warning', 4000);
            return;
        }
    } else {
        if (!hasReady) {
            toast('⚠️ No ready models. The auto‑router cannot select a model.', 'warning', 4000);
            return;
        }
    }
    const ta = document.getElementById('prompt');
    const text = ta.value.trim();
    if (!text) {
        toast('❌ Message cannot be empty', 'error', 2000);
        return;
    }
    ta.value = '';
    ta.style.height = 'auto';
    const conv = ensureConv();
    conv.msgs.push({ role: 'user', content: text });
    conv.ts = Date.now();
    if (conv.msgs.filter(m => m.role === 'user').length === 1) {
        conv.title = text.slice(0, 50) + (text.length > 50 ? '…' : '');
        document.getElementById('tb-title').textContent = conv.title;
    }
    save();
    renderHistory(document.getElementById('hist-search').value);
    const turnId = 'turn_' + Date.now() + '_' + Math.random().toString(36).slice(2, 6);
    const turnIndex = conv.msgs.length - 1;
    appendMsg('user', text, false, turnId);
    const sel = document.getElementById('model-sel').value;
    const smart = sel === '__smart__';
    let modelId = sel;
    if (smart) {
        if (userReadyModels.length > 0) modelId = userReadyModels[0].id;
        else { toast('No user‑ready models available', 'error'); return; }
    }
    const sys = document.getElementById('sys-in').value.trim();
    const CTX_TOTAL = Number(runtimeLimits.context_length) || modelContextLength || 2048;
    const messages = [];
    if (sys) messages.push({ role: 'system', content: sys });
    messages.push(...wireMessages(conv.msgs));
    const used = Math.min(CTX_TOTAL, messages.reduce((n, m) => n + estimateTokens(m.content) + 8, 20));
    const responseBudget = 0;
    updateTokenIndicator(used, CTX_TOTAL);
    const params = { modelId: modelId, temperature: currentTemperature, maxTokens: responseBudget, turnIndex: turnIndex };
    turnRequests[turnId] = { turnIndex: turnIndex, rawMarkdown: '', interruption: null, params: params };
    await streamReply(turnId, messages, params, false);
}

function stopGen() {
       if (!ctrl) return;
       currentStreamAborted = true;
       ctrl.abort();
       setTimeout(() => { if (busy) { busy = false; updateUIStates(); hideThinkingIndicator(); hideInstantTps(); } }, 5000);
}
function sendOrStop() { if (busy) stopGen(); else send(); }

let systemPromptEnabled = false;
const LS_SYS_ENABLED = 'llmc_sys_enabled';
try { const stored = localStorage.getItem(LS_SYS_ENABLED); systemPromptEnabled = stored ? JSON.parse(stored) : false; } catch(_) { systemPromptEnabled = false; }
function toggleSys() {
       systemPromptEnabled = !systemPromptEnabled;
       try { localStorage.setItem(LS_SYS_ENABLED, JSON.stringify(systemPromptEnabled)); } catch(_) {}
       const sysWrap = document.getElementById('sys-wrap');
       const btn = document.getElementById('btn-sys');
       if (systemPromptEnabled) { sysWrap.classList.add('show'); btn.classList.add('on'); btn.style.color = '#a78bfa'; }
       else { sysWrap.classList.remove('show'); btn.classList.remove('on'); btn.style.color = '#555'; }
}
function toggleSb() { document.getElementById('sidebar').classList.toggle('closed'); }
window.addEventListener('beforeunload', () => { busy = false; if (ctrl) ctrl.abort(); });

// ════════════════════════════════════════════════════════════ INIT
function init() {
       load(); renderHistory(); ensureConv();
       applyCompactUI();
       checkStatus(); loadModels(); fetchLimits();
       setInterval(checkStatus, 10000);
       setInterval(loadModels, 60000);
       setInterval(fetchMetrics, 15000);
       setInterval(fetchLimits, 60000);
       if (systemPromptEnabled) {
         const sysWrap = document.getElementById('sys-wrap');
         const btn = document.getElementById('btn-sys');
         if (sysWrap) sysWrap.classList.add('show');
         if (btn) { btn.classList.add('on'); btn.style.color = '#a78bfa'; }
       }
       const sys_text = localStorage.getItem('llmc_sys_text');
       if (sys_text) document.getElementById('sys-in').value = sys_text;
       document.getElementById('sys-in').addEventListener('change', e => { localStorage.setItem('llmc_sys_text', e.target.value); });
       const btnThinking = document.getElementById('btn-thinking');
       if (btnThinking) { btnThinking.textContent = thinkingModeEnabled ? '💭 Thinking ON' : '💭 Thinking OFF'; btnThinking.classList.toggle('on', thinkingModeEnabled); }
       const internalBtn = document.getElementById('btn-internal');
       if (internalBtn) { internalBtn.textContent = showInternalModels ? '🔍 Internal ON' : '🔍 Internal OFF'; internalBtn.classList.toggle('on', showInternalModels); }
       ModalManager.init();
       log.info('UI initialized');
}
if (document.readyState === 'loading') { document.addEventListener('DOMContentLoaded', init); } else { init(); }
</script>
<script>
/* ═══════════ Local LLM Cloud — Markdown renderer 1.0.0 ═══════════
   Overrides the global md(src, blankMode) declared earlier in this page.
   - Parses blocks line by line (fences incl. unterminated/streaming, headings,
     nested lists, task lists, tables with alignment, blockquotes, rules).
   - Escapes everything FIRST; links accept only http/https/mailto/tel/relative.
   - No inline event handlers; copy/save/wrap use one delegated click handler.
   - "> " noise: a reply that is mostly quoted (Granite style) is un-quoted.
   - snake_case_names, "2 * 3 * 4" and math never turn into italics. */
(function () {
  'use strict';
  if (typeof esc !== 'function') { return; }

  // ── language aliases for the existing highlighter ───────────────────────
  try {
    if (typeof HL_RULES === 'object' && HL_RULES) {
      const al = {
        kotlin: 'java', scala: 'java', swift: 'java', cs: 'java', csharp: 'java', dart: 'java',
        golang: 'go', rs: 'rust', h: 'c', hpp: 'cpp', cc: 'cpp', cxx: 'cpp', 'c++': 'cpp',
        toml: 'yaml', ini: 'yaml', conf: 'yaml', env: 'yaml', dockerfile: 'yaml',
        makefile: 'bash', make: 'bash', console: 'bash', terminal: 'bash', fish: 'bash',
        'shell-session': 'bash', jsonc: 'json', json5: 'json', mjs: 'javascript', cjs: 'javascript',
        xml: 'html', svg: 'html', vue: 'html', scss: 'css', less: 'css', postgres: 'sql',
        postgresql: 'sql', mysql: 'sql', sqlite: 'sql', rb: 'ruby', node: 'javascript'
      };
      Object.keys(al).forEach(function (k) { if (!HL_RULES[k] && HL_RULES[al[k]]) HL_RULES[k] = HL_RULES[al[k]]; });
    }
  } catch (_) { /* highlighter is optional */ }

  const EXT = { python: 'py', py: 'py', javascript: 'js', js: 'js', typescript: 'ts', ts: 'ts', tsx: 'tsx', jsx: 'jsx',
    bash: 'sh', sh: 'sh', shell: 'sh', zsh: 'sh', json: 'json', yaml: 'yml', yml: 'yml', html: 'html', css: 'css',
    sql: 'sql', go: 'go', rust: 'rs', rs: 'rs', java: 'java', c: 'c', cpp: 'cpp', 'c++': 'cpp', cs: 'cs', csharp: 'cs',
    php: 'php', ruby: 'rb', rb: 'rb', kotlin: 'kt', swift: 'swift', lua: 'lua', toml: 'toml', xml: 'xml', md: 'md',
    markdown: 'md', diff: 'diff', dockerfile: 'Dockerfile', text: 'txt', '': 'txt' };
  function extFor(lang) {
    lang = String(lang || '').toLowerCase();
    if (EXT[lang]) return EXT[lang];
    if (typeof langToExt === 'function') { try { const e = langToExt(lang); if (e) return e; } catch (_) {} }
    return 'txt';
  }

  // ── safety helpers ───────────────────────────────────────────────────────
  const CTRL = /[\u0000-\u0008\u000b-\u001f\u007f\u0080-\u009f\u202a-\u202e\u2066-\u2069\ue000-\ue002]/g;
  function cleanSrc(s) { return String(s == null ? '' : s).replace(/\r\n?/g, '\n').replace(CTRL, '').replace(/\t/g, '    '); }
  function safeUrl(u) {
    u = String(u || '').trim();
    if (u.charAt(0) === '<' && u.charAt(u.length - 1) === '>') u = u.slice(1, -1);
    const probe = u.replace(/[\u0000-\u0020\u007f-\u009f\u00ad\u200b-\u200f\u2028\u2029\ufeff]+/g, '');
    if (!probe) return '';
    const m = /^([a-z][a-z0-9+.-]*):/i.exec(probe);
    if (m) { return /^(https?|mailto|tel)$/i.test(m[1]) ? probe : ''; }
    if (/^\/\//.test(probe)) return '';
    return probe;
  }

  // ── inline ────────────────────────────────────────────────────────────────
  const PH0 = '\ue000', PH1 = '\ue001';
  function inline(text) {
    const stash = [];
    function hold(html) { stash.push(html); return PH0 + (stash.length - 1) + PH1; }
    let s = String(text);
    // code spans (longest backtick run wins)
    s = s.replace(/(`+)(?!`)([\s\S]*?[^`])\1(?!`)/g, function (_, __, body) {
      return hold('<code class="inline-code">' + esc(body.replace(/^ (.*\S.*) $/, '$1')) + '</code>');
    });
    // backslash escapes
    s = s.replace(/\\([\\`*_{}\[\]()#+\-.!|~>])/g, function (_, c) { return hold(esc(c)); });
    // links [text](url "title")
    s = s.replace(/\[([^\]\n]+)\]\((<[^>\n]+>|[^)\s\n]+)(?:\s+"[^"\n]*")?\)/g, function (_, label, url) {
      const u = safeUrl(url);
      if (!u) return label;
      return hold('<a href="' + esc(u) + '" target="_blank" rel="noopener noreferrer nofollow">' + inline(label) + '</a>');
    });
    // bare URLs
    s = s.replace(/(^|[\s(])((?:https?:\/\/)[^\s<>"']+[^\s<>"'.,;:!?)\]])/g, function (_, pre, url) {
      const u = safeUrl(url);
      return u ? pre + hold('<a href="' + esc(u) + '" target="_blank" rel="noopener noreferrer nofollow">' + esc(url) + '</a>') : pre + url;
    });
    s = esc(s);
    s = s.replace(/\*\*\*(?=[^\s*])([^\n]*?[^\s*])\*\*\*/g, '<strong><em>$1</em></strong>');
    s = s.replace(/\*\*(?=\S)([^\n]*?\S)\*\*/g, '<strong>$1</strong>');
    s = s.replace(/(?<![\w])__(?=\S)([^\n]*?\S)__(?![\w])/g, '<strong>$1</strong>');
    s = s.replace(/(?<![\w*])\*(?=[^\s*])([^*\n]*?[^\s*])\*(?![\w*])/g, '<em>$1</em>');
    s = s.replace(/(?<![\w])_(?=[^\s_])([^_\n]*?[^\s_])_(?![\w])/g, '<em>$1</em>');
    s = s.replace(/~~(?=\S)([^\n]*?\S)~~/g, '<del>$1</del>');
    s = s.replace(/&lt;br\s*\/?&gt;/gi, '<br>');
    s = s.replace(/( {2,}|\\)\n/g, '<br>').replace(/\n/g, '<br>');
    // restore stash (may be nested: loop until stable, bounded)
    for (let i = 0; i < 4 && s.indexOf(PH0) >= 0; i++) {
      s = s.replace(new RegExp(PH0 + '(\\d+)' + PH1, 'g'), function (_, n) { return stash[+n] != null ? stash[+n] : ''; });
    }
    return s;
  }

  // ── code block html ───────────────────────────────────────────────────────
  function codeHtml(lang, code, closed) {
    lang = String(lang || '').trim().toLowerCase().replace(/[^a-z0-9_+#.-]/g, '').slice(0, 24);
    let body;
    try { body = (typeof highlight === 'function') ? highlight(code, lang) : esc(code); } catch (_) { body = esc(code); }
    const n = code === '' ? 0 : code.split('\n').length;
    return '<pre class="code-block md-code" data-lang="' + esc(lang) + '">' +
      '<div class="pre-head"><span class="pre-lang">' + esc(lang || 'text') + '</span>' +
      '<span class="pre-meta">' + n + (n === 1 ? ' line' : ' lines') + (closed ? '' : ' \u2026') + '</span>' +
      '<div class="pre-actions">' +
      '<button type="button" class="pre-btn" data-act="wrap" title="Toggle line wrap">Wrap</button>' +
      '<button type="button" class="pre-btn" data-act="copy" title="Copy code"><span>Copy</span></button>' +
      '<button type="button" class="pre-btn" data-act="save" title="Save as file"><span>Save</span></button>' +
      '</div></div><code class="hl-code" data-raw="' + esc(code) + '">' + body + '</code></pre>';
  }

  // ── block parser ──────────────────────────────────────────────────────────
  const RE_FENCE = /^( {0,3})(`{3,}|~{3,})[ ]*([^`\n]*)$/;
  const RE_HR = /^ {0,3}([-*_])(?: *\1){2,} *$/;
  const RE_H = /^ {0,3}(#{1,6})[ ]+(.*?)(?:[ ]+#+)?[ ]*$/;
  const RE_LI = /^( *)([-*+]|\d{1,9}[.)])[ ]+(.*)$/;
  const RE_TSEP = /^\s*\|?\s*:?-{1,}:?\s*(\|\s*:?-{1,}:?\s*)*\|?\s*$/;

  function splitRow(line) {
    let s = line.trim();
    if (s.charAt(0) === '|') s = s.slice(1);
    if (s.charAt(s.length - 1) === '|' && s.charAt(s.length - 2) !== '\\') s = s.slice(0, -1);
    const cells = []; let cur = '';
    for (let i = 0; i < s.length; i++) {
      const c = s.charAt(i);
      if (c === '\\' && s.charAt(i + 1) === '|') { cur += '|'; i++; continue; }
      if (c === '|') { cells.push(cur.trim()); cur = ''; } else cur += c;
    }
    cells.push(cur.trim());
    return cells;
  }

  function unwrapQuotes(lines) {
    let inF = false, fch = '', flen = 0, quoted = 0, total = 0;
    for (const l of lines) {
      const m = RE_FENCE.exec(l);
      if (inF) { if (m && m[2].charAt(0) === fch && m[2].length >= flen && !m[3].trim()) inF = false; continue; }
      if (m) { inF = true; fch = m[2].charAt(0); flen = m[2].length; continue; }
      if (!l.trim()) continue;
      total++;
      if (/^ {0,3}>/.test(l)) quoted++;
    }
    if (total < 1 || quoted < 1) return lines;
    const first = lines.find(function (l) { return l.trim(); });
    if (!/^ {0,3}>/.test(first || '')) return lines;
    if (quoted / total < 0.6) return lines;
    inF = false;
    return lines.map(function (l) {
      const m = RE_FENCE.exec(l);
      if (inF) { if (m && m[2].charAt(0) === fch && m[2].length >= flen && !m[3].trim()) inF = false; return l; }
      if (m) { inF = true; fch = m[2].charAt(0); flen = m[2].length; return l; }
      return l.replace(/^ {0,3}> ?/, '');
    });
  }

  function renderList(items, ordered, start) {
    const tag = ordered ? 'ol' : 'ul';
    let h = '<' + tag + (ordered && start > 1 ? ' start="' + start + '"' : '') + '>';
    for (const it of items) {
      let task = '';
      let first = it.parts[0];
      if (first && first.t === 'p') {
        const tm = /^\[([ xX])\][ ]+/.exec(first.text);
        if (tm) { task = tm[1] === ' ' ? 'todo' : 'done'; first.text = first.text.slice(tm[0].length); }
      }
      h += '<li' + (task ? ' class="task ' + task + '"' : '') + '>';
      if (task) h += '<span class="chk" aria-hidden="true">' + (task === 'done' ? '\u2611' : '\u2610') + '</span> ';
      for (const p of it.parts) {
        if (p.t === 'p') h += '<span class="li-t">' + inline(p.text) + '</span>';
        else if (p.t === 'code') h += codeHtml(p.lang, p.body, p.closed);
        else if (p.t === 'list') h += renderList(p.items, p.ordered, p.start);
      }
      h += '</li>';
    }
    return h + '</' + tag + '>';
  }

  function parse(lines, depth) {
    const out = [];
    let i = 0;
    while (i < lines.length) {
      const line = lines[i];
      if (!line.trim()) { let b = 0; while (i < lines.length && !lines[i].trim()) { b++; i++; } if (out.length && b > 1) out.push({ gap: b - 1 }); continue; }
      // fence
      let m = RE_FENCE.exec(line);
      if (m) {
        const fch = m[2].charAt(0), flen = m[2].length, ind = m[1].length;
        const lang = (m[3].trim().split(/\s+/)[0] || '').replace(/^[{.]+|[}]+$/g, '');
        const body = []; i++; let closed = false;
        while (i < lines.length) {
          const c = RE_FENCE.exec(lines[i]);
          if (c && c[2].charAt(0) === fch && c[2].length >= flen && !c[3].trim()) { closed = true; i++; break; }
          body.push(ind ? lines[i].replace(new RegExp('^ {0,' + ind + '}'), '') : lines[i]); i++;
        }
        out.push({ html: codeHtml(lang, body.join('\n'), closed) });
        continue;
      }
      // heading
      m = RE_H.exec(line);
      if (m) { const n = m[1].length; out.push({ html: '<h' + n + '>' + inline(m[2]) + '</h' + n + '>' }); i++; continue; }
      // hr
      if (RE_HR.test(line)) { out.push({ html: '<hr>' }); i++; continue; }
      // blockquote
      if (/^ {0,3}>/.test(line) && depth < 6) {
        const q = [];
        while (i < lines.length && (/^ {0,3}>/.test(lines[i]) || (lines[i].trim() && q.length && !/^( {0,3}(#|`{3}|~{3}|[-*+] |\d+[.)] ))/.test(lines[i]) && !/^ {0,3}>/.test(lines[i]) && false))) {
          q.push(lines[i].replace(/^ {0,3}> ?/, '')); i++;
        }
        out.push({ html: '<blockquote>' + render(parse(q, depth + 1)) + '</blockquote>' });
        continue;
      }
      // table
      if (line.indexOf('|') >= 0 && i + 1 < lines.length && lines[i + 1].indexOf('-') >= 0 && RE_TSEP.test(lines[i + 1]) && lines[i + 1].indexOf('|') >= 0) {
        const head = splitRow(line), sep = splitRow(lines[i + 1]);
        const al = sep.map(function (c) { c = c.trim(); return c.charAt(0) === ':' && c.slice(-1) === ':' ? 'center' : c.slice(-1) === ':' ? 'right' : ''; });
        i += 2; const rows = [];
        while (i < lines.length && lines[i].trim() && lines[i].indexOf('|') >= 0) { rows.push(splitRow(lines[i])); i++; }
        const n = head.length;
        const cell = function (tag, c, k) { return '<' + tag + (al[k] ? ' style="text-align:' + al[k] + '"' : '') + '>' + inline(c || '') + '</' + tag + '>'; };
        let h = '<div class="md-table-wrap"><table class="markdown-table"><thead><tr>' + head.map(function (c, k) { return cell('th', c, k); }).join('') + '</tr></thead><tbody>';
        rows.forEach(function (r) { let tr = '<tr>'; for (let k = 0; k < n; k++) tr += cell('td', r[k], k); h += tr + '</tr>'; });
        out.push({ html: h + '</tbody></table></div>' });
        continue;
      }
      // list
      m = RE_LI.exec(line);
      if (m) {
        const res = parseList(lines, i);
        out.push({ html: res.html }); i = res.next; continue;
      }
      // paragraph
      const para = [line.replace(/^ +/, '')]; i++;
      while (i < lines.length && lines[i].trim() && !RE_FENCE.test(lines[i]) && !RE_H.test(lines[i]) && !RE_HR.test(lines[i]) &&
             !/^ {0,3}>/.test(lines[i]) && !RE_LI.test(lines[i]) &&
             !(lines[i].indexOf('|') >= 0 && i + 1 < lines.length && RE_TSEP.test(lines[i + 1]) && lines[i + 1].indexOf('|') >= 0)) {
        para.push(lines[i].replace(/^ +/, '')); i++;
      }
      out.push({ html: '<p>' + inline(para.join('\n')) + '</p>' });
    }
    return out;
  }

  function parseList(lines, i0) {
    // root list + nested via indentation stack
    const root = { indent: -1, items: [], ordered: false, start: 1, parent: null };
    let stack = [];
    let i = i0;
    let lastItem = null;
    while (i < lines.length) {
      const line = lines[i];
      const m = RE_LI.exec(line);
      if (!line.trim()) {
        // blank: continue the list only if the next non-blank line is a list item or an indented continuation
        let j = i; while (j < lines.length && !lines[j].trim()) j++;
        if (j >= lines.length) break;
        const nx = lines[j];
        if (RE_LI.test(nx) || (/^ {2,}\S/.test(nx) && lastItem)) { i = j; continue; }
        break;
      }
      if (m) {
        const ind = m[1].length, ord = /\d/.test(m[2].charAt(0));
        const hash = RE_HR.test(line);
        if (hash) break;
        while (stack.length && ind < stack[stack.length - 1].indent) stack.pop();
        let top = stack[stack.length - 1];
        if (!top || ind > top.indent) {
          const L = { indent: ind, items: [], ordered: ord, start: ord ? parseInt(m[2], 10) : 1 };
          if (top && lastItem) lastItem.parts.push({ t: 'list', items: L.items, ordered: ord, start: L.start });
          else if (!top) { root.items = L.items; root.ordered = ord; root.start = L.start; }
          stack.push(L); top = L;
        } else if (top.ordered !== ord && ind === top.indent) {
          if (stack.length === 1) break;           // a different list type at root level ends this list
          stack.pop();
          const parent = stack[stack.length - 1];
          const L = { indent: ind, items: [], ordered: ord, start: ord ? parseInt(m[2], 10) : 1 };
          if (parent && parent.lastItem) parent.lastItem.parts.push({ t: 'list', items: L.items, ordered: ord, start: L.start });
          stack.push(L); top = L;
        }
        const item = { parts: [{ t: 'p', text: m[3] }] };
        top.items.push(item); top.lastItem = item; lastItem = item;
        for (let k = 0; k < stack.length - 1; k++) { /* keep parents' lastItem for nesting */ }
        i++; continue;
      }
      // fenced code inside an item
      const fm = RE_FENCE.exec(line);
      if (fm && lastItem && fm[1].length >= 1) {
        const fch = fm[2].charAt(0), flen = fm[2].length, ind = fm[1].length;
        const lang = (fm[3].trim().split(/\s+/)[0] || '').replace(/^[{.]+|[}]+$/g, '');
        const body = []; i++; let closed = false;
        while (i < lines.length) {
          const c = RE_FENCE.exec(lines[i]);
          if (c && c[2].charAt(0) === fch && c[2].length >= flen && !c[3].trim()) { closed = true; i++; break; }
          body.push(lines[i].replace(new RegExp('^ {0,' + ind + '}'), '')); i++;
        }
        lastItem.parts.push({ t: 'code', lang: lang, body: body.join('\n'), closed: closed });
        continue;
      }
      // continuation text (indented, or lazy)
      if (lastItem && (/^ {2,}\S/.test(line) || (!RE_H.test(line) && !RE_HR.test(line) && !/^ {0,3}>/.test(line) && !/^ {0,3}(`{3}|~{3})/.test(line) && !/^\S.*\|/.test(line)))) {
        const lp = lastItem.parts[lastItem.parts.length - 1];
        if (lp && lp.t === 'p') lp.text += '\n' + line.trim();
        else lastItem.parts.push({ t: 'p', text: line.trim() });
        i++; continue;
      }
      break;
    }
    return { html: renderList(root.items, root.ordered, root.start), next: i };
  }

  function render(blocks, blankMode) {
    let h = '';
    for (const b of blocks) {
      if (b.gap) { if (blankMode === 'preserve') h += '<div class="md-gap" style="height:' + Math.min(b.gap, 3) * 0.7 + 'em"></div>'; else if (typeof blankMode === 'number' && blankMode > 0) h += '<div class="md-gap" style="height:' + Math.min(b.gap, blankMode, 3) * 0.7 + 'em"></div>'; }
      else h += b.html;
    }
    return h;
  }

  window.md = function md(src, blankMode) {
    if (src == null || src === '') return '';
    let raw = String(src);
    if (typeof sanitizeAssistantResponse === 'function') { try { raw = sanitizeAssistantResponse(raw); } catch (_) {} }
    let lines = cleanSrc(raw).split('\n');
    while (lines.length && !lines[0].trim()) lines.shift();
    while (lines.length && !lines[lines.length - 1].trim()) lines.pop();
    if (!lines.length) return '';
    lines = unwrapQuotes(lines);
    return render(parse(lines, 0), blankMode);
  };
  // keep a handle for debugging / tests
  window.md.version = '1.0.0';

  // ── delegated actions: copy / save / wrap (no inline handlers) ──────────
  function flash(btn, text) {
    const s = btn.querySelector('span'); const old = s ? s.textContent : btn.textContent;
    btn.classList.add('ok'); if (s) s.textContent = text; else btn.textContent = text;
    setTimeout(function () { btn.classList.remove('ok'); if (s) s.textContent = old; else btn.textContent = old; }, 1600);
  }
  function copyText(t) {
    if (typeof copyToClipboard === 'function') return copyToClipboard(t);
    if (navigator.clipboard && navigator.clipboard.writeText) return navigator.clipboard.writeText(t);
    return new Promise(function (res, rej) {
      try { const ta = document.createElement('textarea'); ta.value = t; ta.style.position = 'fixed'; ta.style.opacity = '0';
        document.body.appendChild(ta); ta.select(); const ok = document.execCommand('copy'); ta.remove(); ok ? res() : rej(new Error('copy blocked')); }
      catch (e) { rej(e); }
    });
  }
  if (!window.__mdActionsBound) {
    window.__mdActionsBound = true;
    document.addEventListener('click', function (ev) {
      const btn = ev.target && ev.target.closest ? ev.target.closest('.md-code [data-act]') : null;
      if (!btn) return;
      const pre = btn.closest('.md-code'); const code = pre && pre.querySelector('code.hl-code');
      if (!code) return;
      const raw = code.getAttribute('data-raw') != null ? code.getAttribute('data-raw') : code.textContent;
      const act = btn.getAttribute('data-act');
      if (act === 'copy') { copyText(raw).then(function () { flash(btn, 'Copied'); }).catch(function () { flash(btn, 'Failed'); }); }
      else if (act === 'wrap') { pre.classList.toggle('wrap'); btn.classList.toggle('on'); }
      else if (act === 'save') {
        const lang = pre.getAttribute('data-lang') || ''; const ext = extFor(lang);
        const name = ext === 'Dockerfile' ? 'Dockerfile' : 'snippet.' + ext;
        const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([raw], { type: 'text/plain;charset=utf-8' }));
        a.download = name; document.body.appendChild(a); a.click(); a.remove(); setTimeout(function () { URL.revokeObjectURL(a.href); }, 1000);
        flash(btn, 'Saved');
      }
    });
  }
})();
</script>
</body>
</html>
"""
