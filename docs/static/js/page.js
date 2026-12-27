// Interactive figures of the report page. No libraries needed.
const ORANGE = "#c8500a", BLUE = "#1b6ca8", GREEN = "#2b8a3e", GREY = "#c9ced5", INK = "#1e293b";

function randomNumbers(seed) {            // small repeatable random generator
  let s = seed >>> 0;
  return () => { s = (s + 0x6D2B79F5) >>> 0; let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
function setup(canvas, width, height) {   // sharp drawing on every screen
  const ratio = window.devicePixelRatio || 1;
  canvas.width = width * ratio; canvas.height = height * ratio;
  const c = canvas.getContext("2d"); c.setTransform(ratio, 0, 0, ratio, 0, 0); return c;
}

// ---------- Teaser: two networks over 100 tasks (illustration) ----------
(function () {
  const canvas = document.getElementById("teaser"); if (!canvas) return;
  const W = 860, H = 330, c = setup(canvas, W, H), layers = 4, units = 6;
  const deaths = [];                      // when and which hidden unit goes silent
  const rand = randomNumbers(7), order = [];
  for (let l = 1; l <= 2; l++) for (let u = 0; u < units; u++) order.push([l, u]);
  order.sort(() => rand() - 0.5);
  order.slice(0, 7).forEach((p, i) => deaths.push({ l: p[0], u: p[1], t: 10 + i * 12 }));
  const X = (left, l) => left + 45 + l * 100, Y = u => 75 + u * 38;
  function network(left, title, color, task, renew) {
    c.fillStyle = color; c.font = "600 17px Inter, sans-serif"; c.textAlign = "center";
    c.fillText(title, left + 195, 28);
    const state = (l, u) => { const d = deaths.find(d => d.l === l && d.u === u);
      if (!d || task < d.t) return "alive";
      if (renew && task > d.t + 4) return task < d.t + 14 ? "new" : "alive";
      return "dead"; };
    for (let l = 0; l < layers - 1; l++) for (let a = 0; a < units; a++) for (let b = 0; b < units; b++) {
      const s = [state(l, a), state(l + 1, b)];
      c.strokeStyle = s.includes("dead") ? "rgba(200,206,213,.25)" : s.includes("new") ? "rgba(43,138,62,.45)" : "rgba(100,116,139,.28)";
      c.lineWidth = s.includes("new") ? 1.4 : 1;
      c.beginPath(); c.moveTo(X(left, l), Y(a)); c.lineTo(X(left, l + 1), Y(b)); c.stroke();
    }
    for (let l = 0; l < layers; l++) for (let u = 0; u < units; u++) {
      const s = state(l, u);
      c.beginPath(); c.arc(X(left, l), Y(u), s === "new" ? 13 : 11, 0, 7);
      c.fillStyle = s === "dead" ? "#eef0f3" : s === "new" ? GREEN : color; c.fill();
      c.strokeStyle = s === "dead" ? GREY : "white"; c.lineWidth = 2; c.stroke();
    }
  }
  function frame(task) {
    c.clearRect(0, 0, W, H);
    network(10, "Normal backpropagation", ORANGE, task, false);
    network(460, "Continual backpropagation", BLUE, task, true);
    c.fillStyle = INK; c.font = "500 15px Inter, sans-serif"; c.textAlign = "center";
    c.fillText("Task " + Math.min(100, Math.max(1, Math.round(task))) + " of 100", W / 2, H - 8);
  }
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) { frame(88); return; }
  const start = performance.now();
  (function loop(now) { frame(Math.min(100, ((now - start) / 110) % 125)); requestAnimationFrame(loop); })(start);
})();

// ---------- Make your own task ----------
(function () {
  const canvas = document.getElementById("shuffle"); if (!canvas || typeof DIGIT === "undefined") return;
  const slider = document.getElementById("amount"), label = document.getElementById("amount-label");
  const c = setup(canvas, 280, 280); let seed = 1;
  function draw() {
    const rand = randomNumbers(seed), all = [...Array(784).keys()];
    for (let i = 783; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [all[i], all[j]] = [all[j], all[i]]; }
    const chosen = all.slice(0, Math.floor(784 * slider.value / 100)), target = chosen.slice();
    for (let i = target.length - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [target[i], target[j]] = [target[j], target[i]]; }
    const order = [...Array(784).keys()]; chosen.forEach((p, i) => { order[p] = target[i]; });
    order.forEach((from, to) => { const v = Math.round(DIGIT[from] * (DIGIT.some(p => p > 1) ? 1 : 255));
      c.fillStyle = `rgb(${v},${v},${v})`; c.fillRect((to % 28) * 10, Math.floor(to / 28) * 10, 10, 10); });
    label.textContent = slider.value + "% of the pixels shuffled";
  }
  slider.addEventListener("input", draw);
  document.getElementById("new-task").addEventListener("click", () => { seed++; draw(); });
  draw();
})();

// ---------- Score calculator ----------
(function () {
  const box = document.getElementById("score-tool"); if (!box) return;
  const start = { A: [2, 0.5, -1, 0.3], B: [0, 0.9, -0.7, 0.8], C: [0.4, 0.2, -0.1, 0.1] };
  const names = ["Output", "Weight 1", "Weight 2", "Weight 3"];
  for (const unit in start) {
    const card = document.createElement("div"); card.className = "unit-card"; card.dataset.unit = unit;
    card.innerHTML = `<strong>Unit ${unit}</strong>` + start[unit].map((v, i) =>
      `<label>${names[i]} <output>${v}</output><input type="range" min="${i ? -1 : 0}" max="${i ? 1 : 3}" step="0.1" value="${v}" aria-label="Unit ${unit} ${names[i]}"></label>`).join("") +
      `<p class="unit-score"></p>`;
    box.appendChild(card);
  }
  function update() {
    const scores = {};
    box.querySelectorAll(".unit-card").forEach(card => {
      const v = [...card.querySelectorAll("input")].map(i => +i.value);
      card.querySelectorAll("output").forEach((o, i) => { o.textContent = v[i].toFixed(1); });
      scores[card.dataset.unit] = Math.abs(v[0]) * (Math.abs(v[1]) + Math.abs(v[2]) + Math.abs(v[3]));
    });
    const lowest = Object.keys(scores).reduce((a, b) => scores[b] < scores[a] ? b : a);
    box.querySelectorAll(".unit-card").forEach(card => {
      const low = card.dataset.unit === lowest;
      card.classList.toggle("lowest", low);
      card.querySelector(".unit-score").textContent = "Score " + scores[card.dataset.unit].toFixed(2) + (low ? ": replace this one" : "");
    });
  }
  box.addEventListener("input", update); update();
})();

// ---------- Small helpers from the template ----------
function scrollToTop() { window.scrollTo({ top: 0, behavior: "smooth" }); }
window.addEventListener("scroll", () =>
  document.querySelector(".scroll-to-top").classList.toggle("visible", window.scrollY > 300));
