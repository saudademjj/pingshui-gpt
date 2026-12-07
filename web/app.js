/* ============================================================
   留白 · Mini-GPT 唐诗生成  —  frontend logic
   ============================================================ */
const $ = (id) => document.getElementById(id);
const FMT_NAMES = { "5jj": "五言绝句", "7jj": "七言绝句", "5lv": "五言律诗", "7lv": "七言律诗", "": "自由" };

/* ---------- 匿名客户端标识 ---------- */
function getClientId() {
  let id = localStorage.getItem("poem_client_id");
  if (!id) {
    id = "c_" + Math.random().toString(36).slice(2, 10) + Date.now().toString(36).slice(-4);
    localStorage.setItem("poem_client_id", id);
  }
  return id;
}
const CLIENT_ID = getClientId();

/* ---------- 主题 ---------- */
(function initTheme() {
  const saved = localStorage.getItem("poem_theme");
  const prefersDark = window.matchMedia("(prefers-color-scheme: dark)").matches;
  document.documentElement.setAttribute("data-theme", saved || (prefersDark ? "dark" : "light"));
})();
$("theme-toggle").addEventListener("click", () => {
  const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", next);
  localStorage.setItem("poem_theme", next);
});

/* ---------- 滑块联动 ---------- */
[
  ["temperature", "temp-val", v => Number(v).toFixed(2)],
  ["top_k", "topk-val", v => v],
  ["top_p", "topp-val", v => Number(v).toFixed(2)],
  ["repetition_penalty", "rep-val", v => Number(v).toFixed(2)],
  ["max_new_tokens", "len-val", v => v],
].forEach(([id, valId, fn]) => {
  const s = $(id), val = $(valId);
  if (s && val) { val.textContent = fn(s.value); s.addEventListener("input", () => val.textContent = fn(s.value)); }
});

/* ---------- 调律面板 ---------- */
$("tune-toggle").addEventListener("click", () => {
  const t = $("tune");
  t.hidden = !t.hidden;
  $("tune-toggle").classList.toggle("active", !t.hidden);
});

/* ---------- 格式 ---------- */
document.querySelectorAll(".form").forEach(tab => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".form").forEach(t => t.classList.remove("active"));
    tab.classList.add("active");
    CURRENT_FMT = tab.dataset.value;
    $("rubric-fmt").textContent = FMT_NAMES[CURRENT_FMT] || "自由";
  });
});
let CURRENT_FMT = "5jj";

/* ---------- 横竖排 ---------- */
const out = $("output");
$("orient-toggle").addEventListener("click", (e) => {
  const isVert = out.classList.toggle("vertical");
  out.classList.toggle("horizontal", !isVert);
  e.target.textContent = isVert ? "横" : "竖";
  fitPoem();
});

/* ---------- 模型信息 ---------- */
let CURRENT_VERSION = "";
async function loadInfo() {
  try {
    const r = await fetch("/api/info"); if (!r.ok) throw 0;
    const info = await r.json();
    CURRENT_VERSION = info.version || "";
    const loss = (info.val_loss == null) ? "" : ` · loss ${info.val_loss}`;
    $("model-info").textContent = `${info.version} · ${info.params_M}M · ctx${info.block_size} · ${info.device}${loss}`;
  } catch (e) { $("model-info").textContent = "模型未就绪"; }
}

/* ---------- 渲染 ---------- */
let current = null;

/* 仅在句末标点（。！？；）断句，逗号保留在句内 */
function splitToPhrases(text) {
  const clean = (text || "").replace(/\s+/g, "");
  if (!clean) return [];
  const m = clean.match(/[^。！？；]+[。！？；]?/g);
  return m ? m.map(s => s.trim()).filter(Boolean) : [clean];
}

function showSeal(delayMs = 600) {
  const s = $("seal");
  s.classList.remove("show"); void s.offsetWidth;
  s.style.animationDelay = delayMs + "ms";
  s.classList.add("show");
}
function hideSeal() { $("seal").classList.remove("show"); }

function renderPoem(text) {
  out.classList.remove("loading", "error", "is-empty", "done");
  out.innerHTML = "";
  const phrases = splitToPhrases(text);
  LAST_PHRASES = phrases;
  phrases.forEach((ph, i) => {
    const div = document.createElement("div");
    div.className = "poem-line";
    div.style.setProperty("--i", i);
    div.textContent = ph;
    out.appendChild(div);
  });
  document.body.dataset.empty = "false";
  fitPoem();
  // 入场动画全部结束后再启用悬停聚焦，避免与逐句浮现冲突造成闪烁
  const total = phrases.length * 170 + 900;
  clearTimeout(renderPoem._t);
  renderPoem._t = setTimeout(() => out.classList.add("done"), total);
  // 钤印在最后一句浮现后盖下
  showSeal(Math.max(400, phrases.length * 170 + 300));
}

/* 竖排时按可用高度自适应字号，保证最长一句（含标点）完整不被裁切 */
function fitPoem() {
  if (!out.classList.contains("vertical")) { out.style.removeProperty("--poem-fs"); return; }
  const lines = [...out.querySelectorAll(".poem-line")];
  if (!lines.length) return;
  const maxChars = Math.max(...LAST_PHRASES.map(p => p.length), 1);
  const paper = document.getElementById("paper");
  // 可用高度：宣纸内净高减去上下内边距余量
  const avail = paper.clientHeight - 24;
  // 每字所占 ≈ fontSize *（line-height 1.04 + letter-spacing 0.2em）≈ 1.24~1.3
  let fs = avail / (maxChars * 1.3);
  fs = Math.max(15, Math.min(fs, 34));   // 15–34px 之间
  out.style.setProperty("--poem-fs", fs + "px");
}
let LAST_PHRASES = [];
let _resizeT;
window.addEventListener("resize", () => { clearTimeout(_resizeT); _resizeT = setTimeout(fitPoem, 120); }, { passive: true });

/* ---------- 生成 ---------- */
async function generate() {
  const prompt = $("prompt").value.trim();
  if (!prompt) {
    out.className = "poem is-empty " + (out.classList.contains("horizontal") ? "horizontal" : "vertical");
    out.innerHTML = '<p class="empty-hint">先落一句<br><span>起笔</span></p>';
    return;
  }

  const fmt = CURRENT_FMT || null;
  $("rubric-fmt").textContent = FMT_NAMES[CURRENT_FMT] || "自由";

  const payload = {
    prompt, format: fmt,
    strategy: $("strategy").value,
    temperature: parseFloat($("temperature").value),
    top_k: parseInt($("top_k").value),
    top_p: parseFloat($("top_p").value),
    repetition_penalty: parseFloat($("repetition_penalty").value),
    max_new_tokens: parseInt($("max_new_tokens").value),
    client_id: CLIENT_ID,
  };

  const btn = $("generate-btn");
  btn.disabled = true; btn.querySelector("span").textContent = "运笔";
  out.classList.add("loading", "is-empty"); out.classList.remove("error");
  out.innerHTML = '<div class="brush">墨</div>';
  $("meta").textContent = "";
  $("stage-rubric").hidden = true; $("stage-rubric").classList.remove("show");
  $("poem-acts").hidden = true; $("poem-acts").classList.remove("show");
  hideSeal();

  try {
    const r = await fetch("/api/generate", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload),
    });
    if (!r.ok) {
      const d = await r.json().catch(() => ({}));
      const msg = r.status === 429 ? "落笔太急，请稍候片刻" : (d.detail || `HTTP ${r.status}`);
      throw new Error(msg);
    }
    const data = await r.json();
    current = { id: data.id, text: data.text, pretty: data.pretty || data.text, favorite: false, prompt };
    renderPoem(current.text);

    // 上方格律细注
    $("rubric-fmt").textContent = data.format ? FMT_NAMES[data.format] : "自由";
    const okEl = $("rubric-ok");
    if (data.format) { okEl.textContent = data.format_ok ? "合律" : "破律"; okEl.className = "rubric-sep" + (data.format_ok ? " ok" : ""); }
    else { okEl.textContent = ""; }
    $("stage-rubric").hidden = false;
    requestAnimationFrame(() => $("stage-rubric").classList.add("show"));

    // 下方操作
    $("poem-acts").hidden = false;
    requestAnimationFrame(() => $("poem-acts").classList.add("show"));
    $("fav-btn").classList.remove("active"); $("fav-btn").textContent = "藏";
    $("meta").textContent = `${data.tokens} 字 · ${data.elapsed_ms} ms · ${payload.strategy}`;
    refreshStats();
  } catch (e) {
    out.classList.remove("loading"); out.classList.add("error", "is-empty");
    const errP = document.createElement("p");
    errP.className = "empty-hint";
    errP.style.color = "var(--seal)";
    errP.textContent = e && e.message ? e.message : "生成失败";
    out.replaceChildren(errP);
    hideSeal();
  } finally {
    btn.disabled = false; btn.querySelector("span").textContent = "挥毫";
  }
}
$("generate-btn").addEventListener("click", generate);
$("prompt").addEventListener("keydown", e => { if (e.key === "Enter") generate(); });

/* ---------- 复制 ---------- */
$("copy-btn").addEventListener("click", async () => {
  if (!current) return;
  try { await navigator.clipboard.writeText(current.pretty); $("copy-btn").textContent = "已录"; setTimeout(() => $("copy-btn").textContent = "录", 1300); }
  catch (e) { $("copy-btn").textContent = "失败"; setTimeout(() => $("copy-btn").textContent = "录", 1300); }
});

/* ---------- 收藏 ---------- */
$("fav-btn").addEventListener("click", async () => {
  if (!current || current.id == null) return;
  const next = !current.favorite;
  try {
    const r = await fetch(`/api/history/${current.id}/favorite`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ favorite: next, client_id: CLIENT_ID }),
    });
    if (!r.ok) throw 0;
    current.favorite = next;
    $("fav-btn").classList.toggle("active", next); $("fav-btn").textContent = next ? "已藏" : "藏";
    refreshStats();
    if (drawer.classList.contains("open")) loadHistory(true);
  } catch (e) {}
});

/* ============================================================
   诗笺导出为图片
   ============================================================ */
const EXPORT_THEMES = {
  rice:   { bg1: "#efe7d5", bg2: "#e6dcc6", ink: "#22201b", sub: "#8a7f6a", seal: "#b4361f", sealText: "#faf2e4" },
  dark:   { bg1: "#1b1813", bg2: "#13110d", ink: "#ece4d3", sub: "#8f836d", seal: "#d8503a", sealText: "#1b1813" },
  indigo: { bg1: "#2a3a4a", bg2: "#1f2c39", ink: "#f0ece0", sub: "#9fb0bd", seal: "#d8503a", sealText: "#f0ece0" },
};
let exportTheme = "rice";

function drawPaper() {
  if (!current) return;
  // 等字体就绪再绘制，避免 fallback 字形或印章只剩圆点
  if (document.fonts && document.fonts.ready) {
    document.fonts.ready.then(_drawPaper);
  } else {
    _drawPaper();
  }
}

function _drawPaper() {
  if (!current) return;
  const cv = $("export-canvas");
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height;
  const t = EXPORT_THEMES[exportTheme];
  const serif = '"Noto Serif SC","Songti SC","STSong",serif';

  // 背景：竖向渐变 + 轻微暗角
  const g = ctx.createLinearGradient(0, 0, 0, H);
  g.addColorStop(0, t.bg1); g.addColorStop(1, t.bg2);
  ctx.fillStyle = g; ctx.fillRect(0, 0, W, H);

  // 淡墨晕染：数团柔和墨晕，营造宣纸渗墨质感
  drawInkWash(ctx, W, H, t);

  const vg = ctx.createRadialGradient(W/2, H*0.42, H*0.18, W/2, H*0.5, H*0.74);
  vg.addColorStop(0, "rgba(0,0,0,0)"); vg.addColorStop(1, "rgba(0,0,0,0.07)");
  ctx.fillStyle = vg; ctx.fillRect(0, 0, W, H);

  // 纸纹噪点
  drawGrain(ctx, W, H);

  // 双层细描边（装裱感）
  ctx.strokeStyle = withAlpha(t.ink, 0.20); ctx.lineWidth = 2;
  ctx.strokeRect(54, 54, W - 108, H - 108);
  ctx.strokeStyle = withAlpha(t.ink, 0.10); ctx.lineWidth = 1;
  ctx.strokeRect(68, 68, W - 136, H - 136);

  const phrases = LAST_PHRASES.length ? LAST_PHRASES : splitToPhrases(current.text);
  const fmtName = ($("rubric-fmt").textContent || "").trim();

  // 顶部细注：格律
  if (fmtName) {
    ctx.fillStyle = withAlpha(t.sub, 0.95);
    ctx.font = `300 34px ${serif}`;
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.save(); ctx.translate(W/2, 158);
    spaced(ctx, fmtName, 20); ctx.restore();
  }

  // 竖排诗体：列从右往左，列等高居中，间距疏朗
  const maxChars = Math.max(...phrases.map(p => [...p].length), 1);
  const n = phrases.length;
  const topY = 250, botY = H - 320;
  const colH = botY - topY;                       // 正文可用高度
  const colSpan = W - 320;                          // 正文可用宽度
  // 字号：同时受"最长列高度"与"列数宽度"约束，取较小者，留出疏朗间距
  const CHAR_RATIO = 1.62;                           // 字间距 / 字号
  const LINE_RATIO = 2.05;                           // 列间距 / 字号
  let fs = Math.min(
    colH / (maxChars * CHAR_RATIO),
    n > 1 ? colSpan / (n * LINE_RATIO) : 999,
    104
  );
  fs = Math.max(40, fs);
  const charGap = fs * CHAR_RATIO;
  const lineGap = fs * LINE_RATIO;

  ctx.font = `400 ${fs}px ${serif}`;
  ctx.fillStyle = t.ink;
  ctx.textAlign = "center"; ctx.textBaseline = "middle";
  const midY = (topY + botY) / 2;
  const totalW = (n - 1) * lineGap;
  const startX = W/2 + totalW/2;                    // 第一列在右
  phrases.forEach((ph, ci) => {
    const x = startX - ci * lineGap;
    const chars = [...ph];
    const colHeight = (chars.length - 1) * charGap;
    let y = midY - colHeight/2;
    chars.forEach(ch => { ctx.fillText(ch, x, y); y += charGap; });
  });

  // 起句细注（左下）
  ctx.fillStyle = withAlpha(t.sub, 0.9);
  ctx.font = `300 28px ${serif}`;
  ctx.textAlign = "left"; ctx.textBaseline = "middle";
  ctx.save(); ctx.translate(96, H - 104);
  spacedLeft(ctx, `起句 · ${current.prompt || ""}`, 8); ctx.restore();

  // 署名（右下，钤印左侧，加字距呼吸感）
  ctx.fillStyle = withAlpha(t.sub, 0.85);
  ctx.font = `300 25px ${serif}`;
  ctx.textAlign = "right"; ctx.textBaseline = "middle";
  ctx.save(); ctx.translate(W - 230, H - 104);
  const signLabel = CURRENT_VERSION ? `诗成 · Pingshui-GPT ${CURRENT_VERSION}` : "诗成 · Pingshui-GPT";
  spacedRight(ctx, signLabel, 6); ctx.restore();

  // 钤印（圆形朱文印）
  drawSeal(ctx, W - 132, H - 138, 60, t);
}

/* 淡墨晕染：随机柔和墨团 + 一抹斜向干笔，营造渗墨/飞白质感 */
function drawInkWash(ctx, W, H, t) {
  ctx.save();
  const isDark = exportTheme !== "rice";
  const tint = isDark ? "255,255,255" : "40,34,26";
  const blobs = [
    [W*0.26, H*0.30, W*0.30, 0.05],
    [W*0.74, H*0.24, W*0.24, 0.04],
    [W*0.70, H*0.72, W*0.34, 0.045],
    [W*0.30, H*0.78, W*0.26, 0.035],
    [W*0.50, H*0.50, W*0.40, 0.03],
  ];
  blobs.forEach(([x, y, r, a]) => {
    const rg = ctx.createRadialGradient(x, y, r*0.1, x, y, r);
    rg.addColorStop(0, `rgba(${tint},${a})`);
    rg.addColorStop(1, `rgba(${tint},0)`);
    ctx.fillStyle = rg;
    ctx.fillRect(x - r, y - r, r*2, r*2);
  });
  ctx.restore();
}

/* 纸纹噪点：极弱随机点 */
function drawGrain(ctx, W, H) {
  ctx.save();
  const isDark = exportTheme !== "rice";
  ctx.globalAlpha = isDark ? 0.05 : 0.04;
  const c = isDark ? 255 : 0;
  for (let i = 0; i < 2600; i++) {
    const x = Math.random() * W, y = Math.random() * H;
    const s = Math.random() * 1.6;
    ctx.fillStyle = `rgb(${c},${c},${c})`;
    ctx.fillRect(x, y, s, s);
  }
  ctx.restore();
}

/* 左对齐字距 */
function spacedLeft(ctx, text, gap) {
  let x = 0;
  for (const ch of text) { ctx.fillText(ch, x, 0); x += ctx.measureText(ch).width + gap; }
}
/* 右对齐字距 */
function spacedRight(ctx, text, gap) {
  const chars = [...text];
  let total = 0;
  const ws = chars.map(c => { const w = ctx.measureText(c).width; total += w + gap; return w; });
  total -= gap;
  let x = -total;
  ctx.textAlign = "left";
  chars.forEach((c, i) => { ctx.fillText(c, x, 0); x += ws[i] + gap; });
}

function drawSeal(ctx, cx, cy, r, t) {
  const serif = '"Noto Serif SC","Songti SC","STSong",serif';
  ctx.save();
  // 实底圆 + 高光
  const sg = ctx.createRadialGradient(cx - r*0.3, cy - r*0.35, r*0.2, cx, cy, r);
  sg.addColorStop(0, "#c8503c");
  sg.addColorStop(1, t.seal);
  ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI*2);
  ctx.fillStyle = sg; ctx.fill();
  // 外圈
  ctx.lineWidth = 3; ctx.strokeStyle = withAlpha("#fff2e4", 0.55);
  ctx.beginPath(); ctx.arc(cx, cy, r - 5, 0, Math.PI*2); ctx.stroke();
  // 两字竖排（加大字间距，增加呼吸感）
  ctx.fillStyle = t.sealText;
  ctx.font = `600 ${Math.round(r*0.6)}px ${serif}`;
  ctx.textAlign = "center"; ctx.textBaseline = "middle";
  ctx.fillText("偶", cx, cy - r*0.42);
  ctx.fillText("成", cx, cy + r*0.42);
  ctx.restore();
}

function spaced(ctx, text, gap) {
  const chars = [...text];
  const widths = chars.map(c => ctx.measureText(c).width + gap);
  const total = widths.reduce((a, b) => a + b, 0) - gap;
  let x = -total/2;
  chars.forEach((c, i) => { ctx.fillText(c, x + widths[i]/2 - gap/2, 0); x += widths[i]; });
}
function withAlpha(hex, a) {
  const h = hex.replace("#", "");
  const r = parseInt(h.slice(0,2),16), g = parseInt(h.slice(2,4),16), b = parseInt(h.slice(4,6),16);
  return `rgba(${r},${g},${b},${a})`;
}

const exportScrim = $("export-scrim");
$("export-btn").addEventListener("click", () => {
  if (!current) return;
  exportScrim.hidden = false;
  drawPaper();
});
$("export-close").addEventListener("click", () => { exportScrim.hidden = true; });
exportScrim.addEventListener("click", e => { if (e.target === exportScrim) exportScrim.hidden = true; });
window.addEventListener("keydown", e => { if (e.key === "Escape" && !exportScrim.hidden) exportScrim.hidden = true; });
document.querySelectorAll(".ex-theme").forEach(b => {
  b.addEventListener("click", () => {
    document.querySelectorAll(".ex-theme").forEach(x => x.classList.remove("active"));
    b.classList.add("active");
    exportTheme = b.dataset.theme;
    drawPaper();
  });
});
$("export-save").addEventListener("click", () => {
  const cv = $("export-canvas");
  const link = document.createElement("a");
  const tag = (current && current.prompt) ? current.prompt : "poem";
  link.download = `诗成_${tag}_${Date.now()}.png`;
  link.href = cv.toDataURL("image/png");
  link.click();
});

/* ============================================================
   历卷抽屉
   ============================================================ */
const drawer = $("drawer");
const scrim = $("drawer-scrim");
let histState = { scope: "mine", fmt: "", fav: false, offset: 0, limit: 12, total: 0 };

function openDrawer() {
  scrim.hidden = false;
  requestAnimationFrame(() => drawer.classList.add("open"));
  drawer.setAttribute("aria-hidden", "false");
  loadHistory(true);
}
function closeDrawer() {
  drawer.classList.remove("open");
  drawer.setAttribute("aria-hidden", "true");
  setTimeout(() => { scrim.hidden = true; }, 500);
}
$("history-toggle").addEventListener("click", openDrawer);
$("drawer-close").addEventListener("click", closeDrawer);
scrim.addEventListener("click", closeDrawer);
window.addEventListener("keydown", e => { if (e.key === "Escape" && drawer.classList.contains("open")) closeDrawer(); });

$("scope-seg").addEventListener("click", e => {
  const b = e.target.closest(".seg-btn"); if (!b) return;
  $("scope-seg").querySelectorAll(".seg-btn").forEach(x => x.classList.remove("active"));
  b.classList.add("active"); histState.scope = b.dataset.scope; loadHistory(true);
});
$("filter-seg").addEventListener("click", e => {
  const b = e.target.closest(".seg-btn"); if (!b) return;
  $("filter-seg").querySelectorAll(".seg-btn").forEach(x => x.classList.remove("active"));
  b.classList.add("active");
  if (b.dataset.fav) { histState.fav = true; histState.fmt = ""; }
  else { histState.fav = false; histState.fmt = b.dataset.fmt || ""; }
  loadHistory(true);
});
$("load-more").addEventListener("click", () => { histState.offset += histState.limit; loadHistory(false); });

function timeAgo(iso) {
  const d = new Date(iso); const diff = (Date.now() - d.getTime()) / 1000;
  if (diff < 60) return "刚刚";
  if (diff < 3600) return `${Math.floor(diff / 60)} 分钟前`;
  if (diff < 86400) return `${Math.floor(diff / 3600)} 小时前`;
  if (diff < 604800) return `${Math.floor(diff / 86400)} 天前`;
  return d.toLocaleDateString("zh-CN");
}
function escapeHtml(s) { return (s || "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])); }

function histCardHTML(item) {
  const ok = item.format_ok === true ? '<span class="hist-ok">合律</span>'
    : (item.format_ok === false ? '<span class="hist-ok">破律</span>' : "");
  const faved = item.favorite ? "faved" : "";
  return `
  <div class="hist-card" data-id="${item.id}">
    <div class="hist-card-top">
      <div class="hist-tags">
        <span class="hist-fmt">${item.format_name}</span>
        <span class="hist-prompt">起 · ${escapeHtml(item.prompt)}</span>
        ${ok}
      </div>
      <div class="hist-actions">
        <button class="mini-btn fav ${faved}" title="收藏">${item.favorite ? "已藏" : "藏"}</button>
        <button class="mini-btn del" title="删除">删</button>
      </div>
    </div>
    <div class="hist-poem">${escapeHtml(item.pretty)}</div>
    <div class="hist-date">${timeAgo(item.created_at)} · ${item.version || ""}</div>
  </div>`;
}

async function loadHistory(reset) {
  if (reset) histState.offset = 0;
  const list = $("drawer-list");
  if (reset) list.innerHTML = '<div class="drawer-empty">展卷中…</div>';
  const qs = new URLSearchParams({ scope: histState.scope, limit: histState.limit, offset: histState.offset, client_id: CLIENT_ID });
  if (histState.fmt) qs.set("fmt", histState.fmt);
  if (histState.fav) qs.set("favorite", "true");
  try {
    const r = await fetch(`/api/history?${qs}`);
    const data = await r.json();
    histState.total = data.total;
    if (reset) list.innerHTML = "";
    if (data.items.length === 0 && reset) {
      list.innerHTML = '<div class="drawer-empty">尚无记录</div>';
    } else {
      data.items.forEach(item => list.insertAdjacentHTML("beforeend", histCardHTML(item)));
    }
    $("load-more").hidden = (histState.offset + data.items.length) >= data.total;
    bindHistCards();
  } catch (e) {
    if (reset) list.innerHTML = '<div class="drawer-empty">加载失败</div>';
  }
}

function bindHistCards() {
  $("drawer-list").querySelectorAll(".hist-card").forEach(card => {
    const id = parseInt(card.dataset.id);
    card.querySelector(".hist-poem").onclick = () => {
      const text = card.querySelector(".hist-poem").textContent;
      renderPoem(text);
      const promptTag = card.querySelector(".hist-prompt").textContent.replace(/^起\s*·\s*/, "").trim();
      current = { id, text, pretty: text, favorite: card.querySelector(".fav").classList.contains("faved"), prompt: promptTag };
      $("rubric-fmt").textContent = card.querySelector(".hist-fmt").textContent;
      $("rubric-ok").textContent = "";
      $("stage-rubric").hidden = false; requestAnimationFrame(() => $("stage-rubric").classList.add("show"));
      $("poem-acts").hidden = false; requestAnimationFrame(() => $("poem-acts").classList.add("show"));
      $("fav-btn").classList.toggle("active", current.favorite); $("fav-btn").textContent = current.favorite ? "已藏" : "藏";
      $("meta").textContent = "";
      closeDrawer();
    };
    card.querySelector(".fav").onclick = async (ev) => {
      ev.stopPropagation();
      const btn = ev.currentTarget;
      const next = !btn.classList.contains("faved");
      try {
        const r = await fetch(`/api/history/${id}/favorite`, {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ favorite: next, client_id: CLIENT_ID }),
        });
        if (!r.ok) throw 0;
        btn.classList.toggle("faved", next); btn.textContent = next ? "已藏" : "藏";
        if (current && current.id === id) {
          current.favorite = next;
          $("fav-btn").classList.toggle("active", next); $("fav-btn").textContent = next ? "已藏" : "藏";
        }
        refreshStats();
        if (histState.fav && !next) card.remove();
      } catch (e) {}
    };
    card.querySelector(".del").onclick = async (ev) => {
      ev.stopPropagation();
      if (!confirm("删除这条记录？")) return;
      try {
        const r = await fetch(`/api/history/${id}?client_id=${encodeURIComponent(CLIENT_ID)}`, { method: "DELETE" });
        if (!r.ok) { alert("仅能删除本设备创作的记录"); return; }
        card.style.opacity = "0"; card.style.transform = "translateX(20px)";
        setTimeout(() => { card.remove(); if (!$("drawer-list").children.length) loadHistory(true); }, 200);
        refreshStats();
      } catch (e) {}
    };
  });
}

/* ---------- 统计 ---------- */
async function refreshStats() {
  try {
    const r = await fetch("/api/history/stats");
    const s = await r.json();
    const cnt = $("hist-count");
    cnt.hidden = s.total === 0; cnt.textContent = s.total > 99 ? "99+" : s.total;
    $("drawer-stats").innerHTML = `
      <div class="ds"><b>${s.total}</b><span>总创作</span></div>
      <div class="ds"><b>${s.today}</b><span>今日</span></div>
      <div class="ds"><b>${s.favorites}</b><span>珍藏</span></div>`;
  } catch (e) {}
}

/* ---------- 初始化 ---------- */
loadInfo();
refreshStats();
