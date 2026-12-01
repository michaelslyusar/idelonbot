const DATA = window.IDLEON_DATA;
const VIAL_MAX = 13;
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const state = { q: "", hideLocked: false, sort: "game" };
try {
  const saved = JSON.parse(localStorage.getItem("idleon-view") || "{}");
  Object.assign(state, { hideLocked: !!saved.hideLocked, sort: saved.sort || "game" });
} catch (e) {}
$("hideLocked").checked = state.hideLocked;
$("sort").value = state.sort;

function remember() {
  try { localStorage.setItem("idleon-view", JSON.stringify({ hideLocked: state.hideLocked, sort: state.sort })); } catch (e) {}
}
function matches(...fields) {
  if (!state.q) return true;
  const hay = fields.join(" ").toLowerCase();
  return state.q.split(/\s+/).every((w) => hay.includes(w));
}
function sorted(list) {
  const out = list.slice();
  if (state.sort === "low") out.sort((a, b) => (a.lv === 0) - (b.lv === 0) || a.lv - b.lv);
  if (state.sort === "high") out.sort((a, b) => b.lv - a.lv);
  return out;
}

const img = (code) => code ? `<img class="ic" src="icons/${esc(code)}.png" alt="" loading="lazy">` : "";
const n = (x) => Number(x).toLocaleString();

function renderSummary() {
  const allStamps = DATA.stamps.flatMap((g) => g.items);
  const owned = allStamps.filter((s) => s.lv > 0);
  const bubbles = DATA.cauldrons.flatMap((c) => c.bubbles);
  const vials = DATA.vials.filter((v) => v.lv > 0);
  const stats = [
    [DATA.chars.length, "characters"],
    [`${owned.length}<span class="muted" style="font-size:15px"> / ${allStamps.length}</span>`, "stamps found"],
    [owned.reduce((s, x) => s + x.lv, 0).toLocaleString(), "total stamp levels"],
    [`${bubbles.filter((b) => b.lv > 0).length}<span class="muted" style="font-size:15px"> / ${bubbles.length}</span>`, "bubbles unlocked"],
    [`${vials.length}<span class="muted" style="font-size:15px"> / ${DATA.vials.length}</span>`, "vials unlocked"],
    [DATA.vials.filter((v) => v.ready).length, "vials ready to level up"],
    [DATA.cauldrons.flatMap((c) => c.bubbles).filter((b) => b.ready).length, "bubbles you can level up"],
  ];
  $("summary").innerHTML = stats.map(([v, l]) => `<div class="stat"><b class="num">${v}</b><span>${l}</span></div>`).join("");
  $("exported").textContent = `Save exported ${DATA.exported}`;
  $("vialNote").textContent = `${vials.length} unlocked, ${DATA.vials.filter((v) => v.ready).length} with enough material in your storage chest for the next level. ` +
    `Amounts come from the game's vial cost table; only the storage chest is counted.`;
}

function renderChars() {
  $("chars").innerHTML = DATA.chars.map((c) => `
    <article class="char">
      <div class="char-top"><span class="char-name">${esc(c.name)}</span><span class="char-lv num">Lv ${c.lv}</span></div>
      <div class="char-cls">${esc(c.cls)}</div>
      <div class="chips">${c.bubbles.length
        ? c.bubbles.map((b) => `<span class="chip" data-c="${esc(b.cauldron)}" title="${esc(b.cauldron)} cauldron">${esc(b.name)}</span>`).join("")
        : `<span class="muted" style="font-size:13px">No bubbles equipped</span>`}</div>
    </article>`).join("");
}

function renderStamps() {
  $("stampGroups").innerHTML = DATA.stamps.map((g) => {
    const top = Math.max(1, ...g.items.map((s) => s.lv));
    const items = sorted(g.items).filter((s) => !(state.hideLocked && s.lv === 0) && matches(s.name || "", s.bonus, g.cat, "stamp"));
    const owned = g.items.filter((s) => s.lv > 0).length;
    const rows = items.map((s) => `
      <div class="row ${s.lv ? "" : "locked"}">
        <span class="idx num">#${s.n}</span>
        <span class="label with-ic">${img(s.icon)}<span>${s.name ? esc(s.name) : `${esc(s.bonus)}${s.pct ? " (%)" : ""}`}
          <span class="sub">${s.name
            ? `${esc(s.bonus)}${s.pct ? " (%)" : ""}`
            : "Newer stamp, no name in Insight yet"}</span></span></span>
        <span class="lv num" title="${s.max > s.lv ? "Highest reached: " + s.max : ""}">${s.lv || "–"}</span>
        <span class="meter" aria-hidden="true"><i style="width:${(s.lv / top) * 100}%"></i></span>
      </div>`).join("");
    return `<div class="panel">
      <div class="panel-head"><h3>${esc(g.cat)}</h3><span class="muted num" style="font-size:13px">${owned} / ${g.items.length} found</span></div>
      <div class="rows">${rows || '<div class="empty-note">No stamps match the filter.</div>'}</div>
    </div>`;
  }).join("");
}

function renderLiquids() {
  $("liquids").innerHTML = (DATA.liquids || []).map((l, i) => `
    <div class="liquid ${l.unlocked ? "" : "locked"}" data-l="${i}">
      <span class="drop" aria-hidden="true"></span>
      <div><b>${esc(l.name)}</b>
        <span class="muted">${l.unlocked ? `Capacity Lv ${l.capLv} · Regen Lv ${l.regenLv}` : "Not unlocked"}</span></div>
      <span class="amount num">${l.unlocked ? n(Math.floor(l.amount)) : "–"}</span>
    </div>`).join("");
}

function bubbleCost(b) {
  if (!b.reqs || !b.reqs.length) return "";
  return `<div class="bcost">${b.reqs.map((r) => {
    const ok = r.have != null && r.have >= r.need;
    const pct = r.have == null ? 0 : Math.min(100, (r.have / r.need) * 100);
    return `<div class="req ${ok ? "ok" : ""}">
        <span class="with-ic">${r.liquid ? '<span class="drop small" aria-hidden="true" data-l="' + (Number(r.code.slice(-1)) - 1) + '"></span>' : img(r.icon)}<span>${esc(r.name)}</span></span>
        <span class="num">${r.have == null ? "" : n(Math.floor(r.have)) + " / "}${n(r.need)}</span>
        <span class="meter" aria-hidden="true"><i style="width:${pct}%"></i></span>
      </div>`;
  }).join("")}
    ${b.ready ? '<span class="pill" data-s="have"><b>Can level up</b></span>' : ""}</div>`;
}

function renderCauldrons() {
  $("cauldrons").innerHTML = DATA.cauldrons.map((c) => {
    let items = sorted(c.bubbles).filter((b) => !(state.hideLocked && b.lv === 0) && matches(b.name, b.text, c.name, b.by.join(" "), (b.reqs || []).map((r) => r.name).join(" ")));
    if (state.sort === "ready") items = items.slice().sort((a, b) => b.ready - a.ready);
    const unlocked = c.bubbles.filter((b) => b.lv > 0).length;
    const ready = c.bubbles.filter((b) => b.ready).length;
    const rows = items.map((b) => `
      <div class="bubble ${b.lv ? "" : "locked"} ${b.by.length ? "equipped" : ""} ${b.ready ? "ready" : ""}">
        <span class="name with-ic">${img(b.icon)}<span>${esc(b.name)}</span></span>
        <span class="lv num">${b.lv ? "Lv " + b.lv : "Locked"}</span>
        <span class="text">${esc(b.text)}</span>
        ${bubbleCost(b)}
        ${b.by.length ? `<span class="chips">${b.by.map((n) => `<span class="chip">${esc(n)}</span>`).join("")}</span>` : ""}
      </div>`).join("");
    return `<div class="panel cauldron" data-c="${esc(c.name)}">
      <div class="panel-head"><h3>${esc(c.name)}</h3><span class="muted num" style="font-size:13px">${unlocked} / ${c.bubbles.length} unlocked · ${ready} can level</span></div>
      ${c.costCut ? `<div class="cauldron-note">Cost upgrade Lv ${c.costLv}: −${c.costCut}% materials (included below)</div>` : ""}
      <div>${rows || '<div class="empty-note">No bubbles match the filter.</div>'}</div>
    </div>`;
  }).join("");
}

function renderVials() {
  let items = sorted(DATA.vials).filter((v) => !(state.hideLocked && v.lv === 0) && matches(v.name, v.text, v.mat || "", "vial"));
  if (state.sort === "ready") items = items.slice().sort((a, b) => b.ready - a.ready);
  $("vialGrid").innerHTML = items.map((v) => {
    let cost = "";
    if (v.need) {
      const pct = Math.min(100, (v.have / v.need) * 100);
      cost = `<div class="cost">
          <span>${n(v.have)} / ${n(v.need)} for Lv ${v.lv + 1}</span>
          ${v.ready ? '<span class="pill" data-s="have"><b>Ready</b></span>' : `<span class="muted num">${pct.toFixed(0)}%</span>`}
        </div>
        <span class="meter" aria-hidden="true"><i style="width:${pct}%"></i></span>`;
    } else if (v.lv) {
      cost = `<div class="cost"><span>${n(v.have)} in chest</span><span class="muted">Max level</span></div>`;
    }
    return `
    <article class="vial ${v.lv ? "" : "locked"} ${v.ready ? "ready" : ""}">
      <div class="vial-top"><span class="name">${esc(v.name)}</span><span class="num muted" style="font-size:13px">${v.lv ? "Lv " + v.lv : "Locked"}</span></div>
      ${v.lv ? `<div class="pips" aria-label="Level ${v.lv} of ${VIAL_MAX}">${Array.from({ length: VIAL_MAX }, (_, i) => `<i class="${i < v.lv ? "on" : ""}"></i>`).join("")}</div>` : ""}
      <div class="text">${esc(v.text)}</div>
      <div class="mat with-ic">${img(v.icon)}<span>${esc(v.mat || v.matCode || "")}</span></div>
      ${cost}
    </article>`;
  }).join("") || '<div class="empty-note">No vials match the filter.</div>';
}

function render() { renderStamps(); renderCauldrons(); renderVials(); }

$("q").addEventListener("input", (e) => { state.q = e.target.value.trim().toLowerCase(); render(); });
$("hideLocked").addEventListener("change", (e) => { state.hideLocked = e.target.checked; remember(); render(); });
$("sort").addEventListener("change", (e) => { state.sort = e.target.value; remember(); render(); });

renderSummary(); renderChars(); renderLiquids(); render();
$("foot").textContent = "Built from the local Steam save. Refresh with: python export_save.py && python build_progress_page.py";
