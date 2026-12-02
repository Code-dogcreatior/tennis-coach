// Shared UI pieces for index.html and annotate.html: toasts, confirm / prompt dialogs, drag-and-drop file zones,
// the whole-page drop overlay and the light/dark switch. Exposed as window.UI; nothing leaks into the global scope
// (both pages declare their own `$`).
(function () {
  "use strict";
  const q = (s, r = document) => r.querySelector(s);
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const store = {
    get(k) { try { return localStorage.getItem(k); } catch (_) { return null; } },
    set(k, v) { try { v === null ? localStorage.removeItem(k) : localStorage.setItem(k, v); } catch (_) { /* storage may be unavailable */ } },
  };

  // ------------------------------------------------------------------ theme (before first paint as far as possible)
  const saved = store.get("theme");
  if (saved === "light" || saved === "dark") document.documentElement.dataset.theme = saved;
  const isDark = () => document.documentElement.dataset.theme === "dark" ||
    (!document.documentElement.dataset.theme && matchMedia("(prefers-color-scheme: dark)").matches);
  function themeButton() {
    const h = q("header"); if (!h || q(".theme-btn", h)) return;
    const b = document.createElement("button");
    b.type = "button"; b.className = "theme-btn";
    const paint = () => { b.textContent = isDark() ? "☀" : "☾"; b.title = isDark() ? "切换到浅色" : "切换到深色"; b.setAttribute("aria-label", b.title); };
    b.onclick = () => {
      const next = isDark() ? "light" : "dark";
      document.documentElement.dataset.theme = next; store.set("theme", next); paint();
      window.dispatchEvent(new Event("themechange"));
    };
    paint(); h.appendChild(b);
  }

  // ------------------------------------------------------------------ toasts
  const ICON = { success: "✓", error: "✕", warn: "!", info: "i" };
  function toast(message, opts = {}) {
    if (typeof opts === "string") opts = { type: opts };
    const type = opts.type || "info";
    const duration = opts.duration ?? (type === "error" ? 7000 : 3800);
    let box = q(".toasts");
    if (!box) { box = document.createElement("div"); box.className = "toasts"; box.setAttribute("aria-live", "polite"); document.body.appendChild(box); }
    const el = document.createElement("div");
    el.className = `toast ${type}`; el.setAttribute("role", type === "error" ? "alert" : "status");
    el.innerHTML = `<span class="t-ic">${ICON[type] || "i"}</span>
      <div class="t-body">${opts.title ? `<div class="t-title">${esc(opts.title)}</div>` : ""}${esc(message)}</div>
      <button class="t-x" type="button" aria-label="关闭">×</button>
      ${duration > 0 ? `<span class="t-bar" style="animation-duration:${duration}ms"></span>` : ""}`;
    let gone = false;
    const close = () => { if (gone) return; gone = true; el.classList.add("out"); setTimeout(() => el.remove(), 320); };
    q(".t-x", el).onclick = close;
    if (duration > 0) q(".t-bar", el).addEventListener("animationend", close);
    box.appendChild(el);
    while (box.children.length > 5) box.firstElementChild.remove();
    return close;
  }

  // ------------------------------------------------------------------ dialogs
  function dialog({ title, message = "", ok = "确定", cancel = "取消", danger = false, input = null }) {
    return new Promise((resolve) => {
      const d = document.createElement("dialog");
      d.className = "ui-dialog" + (danger ? " danger" : "");
      d.innerHTML = `<form method="dialog">
        <div class="d-body"><span class="d-ic">${danger ? "!" : input ? "✎" : "?"}</span>
          <div class="d-title">${esc(title)}</div><div class="d-msg">${esc(message)}</div>
          ${input ? `<input class="d-input" type="text" placeholder="${esc(input.placeholder || "")}" value="${esc(input.value || "")}">` : ""}</div>
        <div class="d-actions"><button type="button" class="d-cancel">${esc(cancel)}</button><button type="submit" class="d-ok">${esc(ok)}</button></div></form>`;
      document.body.appendChild(d);
      let result = input ? null : false;
      const inp = q(".d-input", d);
      q(".d-cancel", d).onclick = () => d.close();
      q("form", d).onsubmit = (e) => {
        if (inp && input.required && !inp.value.trim()) { e.preventDefault(); inp.focus(); return; }
        result = inp ? inp.value.trim() : true;
      };
      d.addEventListener("click", (e) => { if (e.target === d) d.close(); });   // click on the backdrop
      d.addEventListener("close", () => { d.remove(); resolve(result); });
      d.showModal();
      (inp || (danger ? q(".d-cancel", d) : q(".d-ok", d))).focus();
    });
  }
  const confirm = (o) => dialog(typeof o === "string" ? { title: o } : o);
  const prompt = (o) => dialog({ ...o, input: { placeholder: o.placeholder, value: o.value, required: o.required } });

  // ------------------------------------------------------------------ drop zones
  const UP = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 16V4M6 10l6-6 6 6"/><path d="M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3"/></svg>`;
  const OK = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M5 12.5l4.5 4.5L19 7.5"/></svg>`;
  const size = (n) => n >= 1 << 30 ? `${(n / (1 << 30)).toFixed(2)} GB` : n >= 1 << 20 ? `${(n / (1 << 20)).toFixed(1)} MB` : `${Math.max(1, Math.round(n / 1024))} KB`;
  function enhance(input) {
    if (input.closest(".dropzone")) return;
    const z = document.createElement("div");
    z.className = "dropzone";
    input.parentNode.insertBefore(z, input);
    z.innerHTML = `<span class="dz-icon">${UP}</span><span class="dz-text"><span class="dz-title"></span><span class="dz-sub"></span></span>`;
    z.appendChild(input);
    const paint = () => {
      const f = input.files && input.files[0];
      z.classList.toggle("has-file", !!f);
      q(".dz-icon", z).innerHTML = f ? OK : UP;
      q(".dz-title", z).textContent = f ? f.name : "拖入视频，或点击选择";
      q(".dz-sub", z).textContent = f ? `${size(f.size)} · 点击可更换` : "mp4 / mov / webm 等，只在本机处理";
      z.title = f ? f.name : "";
    };
    input.addEventListener("change", paint);
    input.form && input.form.addEventListener("reset", () => setTimeout(paint));
    input._dzPaint = paint;
    ["dragenter", "dragover"].forEach((t) => z.addEventListener(t, () => z.classList.add("over")));
    ["dragleave", "drop"].forEach((t) => z.addEventListener(t, () => z.classList.remove("over")));
    paint();
  }
  const isVideo = (f) => /^video\//.test(f.type) || /\.(mp4|mov|m4v|webm|avi|mkv)$/i.test(f.name);
  function put(input, file) {
    const dt = new DataTransfer(); dt.items.add(file); input.files = dt.files;
    input.dispatchEvent(new Event("change", { bubbles: true }));
    const z = input.closest(".dropzone");
    if (z) { z.classList.remove("flash"); void z.offsetWidth; z.classList.add("flash"); }
  }
  // the zone a file dropped anywhere on the page goes to: a visible one, else one inside a closed <details>
  function target() {
    const all = [...document.querySelectorAll(".dropzone input[type=file]")].filter((i) => !i.closest(".tab:not(.active)"));
    return all.find((i) => i.offsetParent !== null) || all.find((i) => i.closest("details")) || null;
  }
  const label = (input) => input.dataset.dropLabel || "上传框";
  function pageDrop() {
    const ov = document.createElement("div");
    ov.className = "drop-overlay";
    ov.innerHTML = `<div class="do-card"><span class="logo do-ball"></span><b></b><span>只放进上传框，不会自动开始；选好选项后再点上传</span></div>`;
    document.body.appendChild(ov);
    let depth = 0;
    const hasFiles = (e) => [...(e.dataTransfer?.types || [])].includes("Files");
    const hide = () => { depth = 0; ov.classList.remove("show"); };
    window.addEventListener("dragenter", (e) => {
      if (!hasFiles(e)) return;
      depth++;
      const t = target(); if (!t) return;
      q("b", ov).textContent = `松开即可放入「${label(t)}」`;
      ov.classList.add("show");
    });
    window.addEventListener("dragleave", (e) => { if (hasFiles(e) && --depth <= 0) hide(); });
    window.addEventListener("dragover", (e) => { if (hasFiles(e)) e.preventDefault(); });
    window.addEventListener("drop", (e) => {
      if (!hasFiles(e)) return;
      e.preventDefault(); hide();
      const f = e.dataTransfer.files[0], t = target();
      if (!f || !t) return;
      if (!isVideo(f)) { toast(`「${f.name}」不是视频文件`, "error"); return; }
      const det = t.closest("details"); if (det) det.open = true;
      put(t, f);
      t.closest(".dropzone").scrollIntoView({ behavior: "smooth", block: "center" });
      toast(`已放入「${label(t)}」：${f.name}`, { type: "success", title: "文件已就位" });
    });
  }

  // ------------------------------------------------------------------ busy buttons
  function busy(btn, on, text) {
    if (!btn) return;
    if (on) { btn._label = btn._label ?? btn.textContent; btn.disabled = true; btn.classList.add("is-loading"); if (text) btn.textContent = text; }
    else { btn.disabled = false; btn.classList.remove("is-loading"); if (btn._label !== undefined) { btn.textContent = btn._label; delete btn._label; } }
  }

  function init() {
    themeButton();
    document.querySelectorAll("input[type=file]").forEach(enhance);
    pageDrop();
  }
  document.readyState === "loading" ? document.addEventListener("DOMContentLoaded", init) : init();
  window.UI = { toast, confirm, prompt, busy, isDark };
})();
