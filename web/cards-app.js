const C = window.IDLEON_CARDS;
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const n = (x) => Number(x).toLocaleString();
const img = (code) => code ? `<img class="ic card-ic" src="icons/${esc(code)}.png" alt="" loading="lazy">` : "";
const ALL = C.groups.flatMap((g) => g.cards.map((c) => ({ ...c, group: g.name })));
const progress = (c) => (c.found && c.next ? Math.min(1, c.amount / c.next) : c.max ? 1 : 0);

const state = { q: "", hideMissing: false, sort: "game" };
try {
  const saved = JSON.parse(localStorage.getItem("idleon-cards") || "{}");
  Object.assign(state, { hideMissing: !!saved.hideMissing, sort: saved.sort || "game" });
} catch (e) {}
$("hideMissing").checked = state.hideMissing;
$("sort").value = state.sort;
const remember = () => {
  try { localStorage.setItem("idleon-cards", JSON.stringify({ hideMissing: state.hideMissing, sort: state.sort })); } catch (e) {}
};

function starRow(c) {
  if (!c.found) return `<span class="stars muted">Not found</span>`;
  const full = "★".repeat(c.stars), empty = "☆".repeat(Math.max(0, C.maxStars - c.stars));
  return `<span class="stars" aria-label="${c.stars} of ${C.maxStars} stars">${full}<span class="empty">${empty}</span></span>`;
}

function renderSummary() {
  const found = ALL.filter((c) => c.found);
  const stats = [
    [`${found.length}<span class="muted" style="font-size:15px"> / ${ALL.length}</span>`, "cards found"],
    [found.reduce((s, c) => s + c.stars, 0), "total stars"],
    [found.filter((c) => c.max).length, `maxed at ${C.maxStars}★`],
    [C.chars.reduce((s, ch) => s + ch.cards.length, 0), "cards equipped"],
  ];
  $("summary").innerHTML = stats.map(([v, l]) => `<div class="stat"><b class="num">${v}</b><span>${l}</span></div>`).join("");
  $("exported").textContent = `Save exported ${C.exported}`;
  $("collectionNote").textContent = `Grouped by where the card drops. Max is ${C.maxStars}★ for your account` +
    (C.maxStars < 5 ? " (Rift 45 unlocks 5★)." : ".");
}

function renderLoadouts() {
  $("loadoutGrid").innerHTML = C.chars.map((ch) => `
    <article class="char">
      <div class="char-top"><span class="char-name">${esc(ch.name)}</span><span class="muted" style="font-size:13px">${esc(ch.cls)}</span></div>
      <div class="loadout">${ch.cards.length ? ch.cards.map((c) =>
        `<span class="mini" title="${esc(c.name)} · ${c.stars}★">${img(c.icon)}<span class="mini-stars">${c.stars ? c.stars + "★" : ""}</span></span>`).join("")
        : '<span class="muted" style="font-size:13px">No cards equipped</span>'}</div>
      ${ch.set.length ? `<div class="chips">${ch.set.map((s) => `<span class="chip">Set: ${esc(s)}</span>`).join("")}</div>` : ""}
    </article>`).join("");
}

function renderClosest() {
  const list = ALL.filter((c) => c.found && c.next).sort((a, b) => progress(b) - progress(a)).slice(0, 12);
  $("closestGrid").innerHTML = list.map((c) => `
    <article class="card-tile">
      <div class="with-ic">${img(c.icon)}<span><span class="cname">${esc(c.name)}</span>${starRow(c)}</span></div>
      <div class="cost"><span>${n(c.amount)} / ${n(c.next)}</span><span class="muted num">${Math.round(progress(c) * 100)}%</span></div>
      <span class="meter" aria-hidden="true"><i style="width:${progress(c) * 100}%"></i></span>
      <div class="ctext">${esc(c.text)}</div>
    </article>`).join("") || '<p class="empty-note">Every card you own is maxed.</p>';
}

function sortCards(list) {
  const out = list.slice();
  if (state.sort === "closest") out.sort((a, b) => (b.found && !b.max) - (a.found && !a.max) || progress(b) - progress(a));
  if (state.sort === "most") out.sort((a, b) => b.found - a.found || b.stars - a.stars);
  if (state.sort === "fewest") out.sort((a, b) => b.found - a.found || a.stars - b.stars);
  return out;
}

function renderGroups() {
  const words = state.q.split(/\s+/).filter(Boolean);
  const html = C.groups.map((g) => {
    const cards = sortCards(g.cards).filter((c) => {
      if (state.hideMissing && !c.found) return false;
      const hay = `${c.name} ${c.text} ${g.name} ${c.by.join(" ")}`.toLowerCase();
      return words.every((w) => hay.includes(w));
    });
    if (!cards.length) return "";
    const found = g.cards.filter((c) => c.found).length;
    return `<div class="panel">
      <div class="panel-head"><h3>${esc(g.name)}</h3><span class="muted num" style="font-size:13px">${found} / ${g.cards.length} found</span></div>
      <div class="card-rows">${cards.map((c) => `
        <div class="crow ${c.found ? "" : "missing"} ${c.by.length ? "equipped" : ""}">
          ${img(c.icon)}
          <div class="cmain">
            <div class="ctop"><span class="cname">${esc(c.name)}</span>${starRow(c)}</div>
            <div class="ctext">${esc(c.text)}</div>
            ${c.found ? (c.max
              ? `<div class="cost"><span>${n(c.amount)} cards</span><span class="pill" data-s="have"><b>Max</b></span></div>`
              : `<div class="cost"><span>${n(c.amount)} / ${n(c.next)} for ${c.stars + 1}★</span><span class="muted num">${Math.round(progress(c) * 100)}%</span></div>
                 <span class="meter" aria-hidden="true"><i style="width:${progress(c) * 100}%"></i></span>`) : ""}
            ${c.by.length ? `<div class="chips">${c.by.map((who) => `<span class="chip">${esc(who)}</span>`).join("")}</div>` : ""}
          </div>
        </div>`).join("")}</div>
    </div>`;
  }).join("");
  $("groups").innerHTML = html || '<p class="empty-note">No cards match the filter.</p>';
}

$("q").addEventListener("input", (e) => { state.q = e.target.value.trim().toLowerCase(); renderGroups(); });
$("hideMissing").addEventListener("change", (e) => { state.hideMissing = e.target.checked; remember(); renderGroups(); });
$("sort").addEventListener("change", (e) => { state.sort = e.target.value; remember(); renderGroups(); });

renderSummary(); renderLoadouts(); renderClosest(); renderGroups();
