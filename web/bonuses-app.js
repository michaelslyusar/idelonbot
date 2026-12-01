const B = window.IDLEON_BONUSES;
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

// Benefit presets: regexes over the bonus text. The first block is Idleon Insight's own dropdown;
// the rest are added here (mostly skilling).
const PRESETS = [
  ["drop-rate", "Drop Rate", "(^(?!.*(dungeon|card|base.*luk|stamp|key|gem| ore|reward)).*drop.*(rate|chance|rarity))|drop,"],
  ["card-drop", "Card Drop", "card drop (chance|rate)*"],
  ["money", "Money", "(money|coins|cash)"],
  ["crystal", "Crystal Spawn", "crystal.*(mob|monster|spawn)"],
  ["attack-speed", "Attack Speed", "((attack|atk).*(spd|speed|rate))"],
  ["crit-chance", "Crit Chance", "^(?!.*(critter|base agi)).*crit.*chance"],
  ["crit-damage", "Crit Damage", "^(?!.*(base str)).*crit.*damage"],
  ["move-speed", "Movement Speed", "^(?!.*(for every)).*(movement|move).*(speed|spd)"],
  ["weapon-power", "Weapon Power", "weapon.*power"],
  ["lab-exp", "Lab Exp", "lab.*xp"],
  ["lab-eff", "Lab Efficiency", "lab.*eff"],
  ["cooking-exp", "Cooking Exp", "^(?!.*(cranium)).*cookin.*xp"],
  ["cooking-eff", "Cooking Efficiency", "cooking.*eff"],
  ["cooking-speed", "Cooking Speed", "^(?!.*(new recipe cooking)).*cooking.*(sp.*d|faster)"],
  ["new-recipe", "New Recipe Speed", "new recipe"],
  ["breeding-exp", "Breeding Exp", "breeding.*xp"],
  ["new-pet", "New Pet Chance", "new pet"],
  ["incubation", "Egg Incubation Time", "incubat.*time"],
  ["sailing-speed", "Sailing Speed", "sailing.*(sp.*d|progress)"],
  ["sailing-exp", "Sailing EXP", "sailing.*xp"],
  ["bits", "Gaming Bits", "bits"],
  ["gaming-exp", "Gaming EXP", "gaming.*xp"],
  ["divinity-gain", "Divinity Gain", "(divinity (gain|for|points))|(gives.*divinity)"],
  ["divinity-exp", "Divinity EXP", "^(?!.*(pearl)).*divinity.*xp"],
  ["talent-max", "Talent Max Level", "^(?!.*((library.*(refresh|checkout).*speed)|(refunds)|(book.*of.*the.*wise)|(random))).*((max.*talent.*book)|(talent.*book)|(lv.*talents)|(maximum.*talent.*lv)|(book.*max.*lv))"],
  // added
  ["chop-eff", "Choppin Efficiency", "(chop|choppin).{0,25}eff"],
  ["mining-eff", "Mining Efficiency", "(mining|mine).{0,25}eff"],
  ["fishing-eff", "Fishing Efficiency", "fish(ing)?.{0,25}eff"],
  ["catching-eff", "Catching Efficiency", "catch(ing)?.{0,25}eff"],
  ["trapping-eff", "Trapping Efficiency", "trap(ping)?.{0,25}eff"],
  ["worship-eff", "Worship Efficiency", "worship.{0,25}eff"],
  ["all-skill-eff", "All Skill Efficiency", "all skill.{0,10}eff"],
  ["multi-log", "Multi-Log / Multi-Ore", "multi-?(log|ore)"],
  ["all-skill-exp", "All Skill EXP", "all skill.{0,10}(exp|xp)"],
  ["class-exp", "Class EXP", "class.{0,10}(exp|xp)"],
  ["alchemy-speed", "Alchemy / Brew Speed", "(alchemy|brew).{0,15}(speed|spd)"],
  ["total-damage", "Total Damage", "total.{0,3}damage"],
  ["afk-gains", "AFK Gains", "afk.{0,15}(gain|rate)"],
].map(([id, label, re]) => ({ id, label, re: new RegExp(re, "i") }));

const STATE_LABEL = { have: "Have", part: "Partial", none: "Missing" };
const ui = { preset: "chop-eff", custom: "", show: "all" };
try {
  const saved = JSON.parse(localStorage.getItem("idleon-bonus-finder") || "{}");
  if (saved.preset) ui.preset = saved.preset;
  if (saved.show) ui.show = saved.show;
} catch (e) {}
if (location.hash.length > 1) ui.preset = location.hash.slice(1);

function remember() {
  try { localStorage.setItem("idleon-bonus-finder", JSON.stringify({ preset: ui.preset, show: ui.show })); } catch (e) {}
}

function fillSelect() {
  const sorted = PRESETS.slice().sort((a, b) => a.label.localeCompare(b.label));
  $("benefit").innerHTML = `<option value="custom">Custom search only</option>` +
    sorted.map((p) => `<option value="${p.id}">${esc(p.label)}</option>`).join("");
  if (!PRESETS.some((p) => p.id === ui.preset) && ui.preset !== "custom") ui.preset = "chop-eff";
  $("benefit").value = ui.preset;
  $("show").value = ui.show;
}

function matchingRows() {
  const preset = PRESETS.find((p) => p.id === ui.preset);
  const words = ui.custom.toLowerCase().split(/\s+/).filter(Boolean);
  if (!preset && !words.length) return [];
  return B.rows.filter((r) => {
    const text = r.b.join(" & ");
    if (preset && !preset.re.test(text)) return false;
    if (words.length) {
      const hay = (text + " " + r.n + " " + r.c).toLowerCase();
      if (!words.every((w) => hay.includes(w))) return false;
    }
    return true;
  });
}

function render() {
  const rows = matchingRows();
  const counts = { have: 0, part: 0, none: 0, unknown: 0 };
  rows.forEach((r) => counts[r.st ? r.st.s : "unknown"]++);

  const shown = rows.filter((r) => ui.show === "all"
    || (ui.show === "have" && r.st && r.st.s === "have")
    || (ui.show === "todo" && r.st && r.st.s !== "have"));

  const label = ui.preset === "custom" ? "Custom search" : (PRESETS.find((p) => p.id === ui.preset) || {}).label;
  $("counts").innerHTML = rows.length ? [
    [rows.length, `sources of ${label}`],
    [counts.have, "you have"],
    [counts.part + counts.none, "missing or partial"],
    [counts.unknown, "not tracked in save"],
  ].map(([v, l]) => `<div class="stat"><b class="num">${v}</b><span>${esc(l)}</span></div>`).join("") : "";

  if (!rows.length) {
    $("results").innerHTML = `<p class="empty-note">${ui.preset === "custom"
      ? "Type something in the search box to find bonuses."
      : "No bonuses match. Try a different benefit or clear the search box."}</p>`;
    return;
  }
  if (!shown.length) {
    $("results").innerHTML = `<p class="empty-note">Nothing to show with this filter. Switch “Show” to All sources.</p>`;
    return;
  }

  const groups = new Map();
  shown.forEach((r) => { if (!groups.has(r.c)) groups.set(r.c, []); groups.get(r.c).push(r); });
  $("results").innerHTML = [...groups].map(([cat, list]) => `
    <div class="panel">
      <div class="panel-head"><h3>${esc(cat)}</h3><span class="muted num" style="font-size:13px">${list.length}</span></div>
      <div class="brows">${list.map((r) => `
        <div class="brow">
          <span class="bname with-ic">${r.icon ? `<img class="ic" src="icons/${esc(r.icon)}.png" alt="" loading="lazy">` : ""}<span>${esc(r.n)}</span></span>
          <span class="bstatus">${r.st
            ? `<span class="pill" data-s="${r.st.s}"><b>${STATE_LABEL[r.st.s]}</b> ${esc(r.st.t)}</span>`
            : `<span class="pill" data-s="unknown">Not tracked</span>`}</span>
          <span class="btext">${r.b.map(esc).join("<br>")}</span>
        </div>`).join("")}</div>
    </div>`).join("");
}

$("benefit").addEventListener("change", (e) => {
  ui.preset = e.target.value;
  history.replaceState(null, "", "#" + ui.preset);
  remember(); render();
});
$("custom").addEventListener("input", (e) => { ui.custom = e.target.value.trim(); render(); });
$("show").addEventListener("change", (e) => { ui.show = e.target.value; remember(); render(); });
window.addEventListener("hashchange", () => {
  const id = location.hash.slice(1);
  if (id && id !== ui.preset) { ui.preset = id; fillSelect(); render(); }
});

fillSelect();
render();
$("sourceNote").textContent = `Insight list ${B.insightDownloaded} · Your save ${B.exported}`;
$("foot").textContent = "Bonus list from Idleon Insight (download_insight.py). Statuses from your save (build_progress_page.py).";
