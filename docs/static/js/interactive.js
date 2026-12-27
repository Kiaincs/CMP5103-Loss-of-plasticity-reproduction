// Two more interactive figures: the continual backpropagation demo and the result chart.

// ---------- Continual backpropagation demo (a toy layer with invented numbers) ----------
(function () {
  const box = document.getElementById("cbp-demo");
  if (!box) return;
  const bars = document.getElementById("cbp-bars");
  const note = document.getElementById("cbp-note");
  const counterBar = document.getElementById("cbp-counter");
  const pictures = document.getElementById("cbp-pictures");
  const MATURITY = 40, RATE = 0.0025, DECAY = 0.99;
  let units, counter, step, timer = null;

  function reset() {
    const outputs = [1.4, 0.9, 0, 1.1, 0.25, 0.7, 1.6, 0.5];
    const weights = [1.8, 2.2, 2.4, 1.5, 0.8, 1.9, 1.2, 2.0];
    units = outputs.map((o, i) => ({ output: o, weight: weights[i], target: weights[i],
                                     score: o * weights[i], age: 200, flash: 0 }));
    counter = 0; step = 0;
    note.textContent = "Unit 3 is dead: it outputs 0, so its score is 0. Press Play.";
    draw();
  }

  function onePicture() {
    step++;
    units.forEach(u => {
      u.age++;
      u.weight += (u.target - u.weight) * 0.02;           // toy version of learning
      const now = Math.max(0, u.output * (0.6 + 0.8 * Math.random())) * u.weight;
      u.score = DECAY * u.score + (1 - DECAY) * now;
      if (u.flash > 0) u.flash--;
    });
    const oldEnough = units.filter(u => u.age > MATURITY);
    counter += oldEnough.length * RATE;
    if (counter >= 1) {
      counter -= 1;
      const worst = oldEnough.reduce((a, b) => (a.score <= b.score ? a : b));
      const index = units.indexOf(worst) + 1;
      Object.assign(worst, { output: 0.4 + 1.3 * Math.random(), weight: 0,
                             target: 0.6 + 1.9 * Math.random(), score: 0, age: 0, flash: 25 });
      note.textContent = "Picture " + step + ": unit " + index +
        " had the lowest score, so it was replaced. It is protected for " + MATURITY + " pictures.";
    }
  }

  function draw() {
    bars.innerHTML = units.map((u, i) => {
      const state = u.age <= MATURITY ? "new" : (u.score < 0.05 ? "dead" : "normal");
      return '<div class="cbp-unit ' + state + '"><div class="cbp-track"><div class="cbp-fill" style="height:' +
        Math.min(100, u.score / 3 * 100) + '%"></div></div><span class="cbp-value">' + u.score.toFixed(2) +
        '</span><span class="cbp-name">Unit ' + (i + 1) + "</span></div>";
    }).join("");
    counterBar.style.width = Math.min(100, counter * 100) + "%";
    pictures.textContent = step;
  }

  function stop() { clearInterval(timer); timer = null; play.textContent = "Play"; }
  const play = document.getElementById("cbp-play");
  play.addEventListener("click", () => {
    if (timer) { stop(); return; }
    play.textContent = "Pause";
    timer = setInterval(() => { onePicture(); draw(); }, 60);
  });
  document.getElementById("cbp-reset").addEventListener("click", () => { stop(); reset(); });
  reset();
})();

// ---------- Result chart ----------
(function () {
  const box = document.getElementById("result-chart");
  if (!box || typeof RESULTS === "undefined") return;
  const svg = box.querySelector("svg"), tip = box.querySelector(".chart-tip");
  const W = 760, H = 360, L = 52, R = 150, T = 16, B = 44;
  const lines = [["backprop", "Normal backprop", "#c8500a"], ["cbp", "Continual backprop", "#1b6ca8"]];
  let percent = "100", scaleY, count;
  const px = i => L + (W - L - R) * i / (count - 1);

  function draw() {
    const all = lines.map(l => RESULTS[l[0] + "_" + percent]);
    count = all[0].mean.length;
    const low = Math.floor(Math.min(...all.flatMap(d => d.mean.map((m, i) => m - d.sd[i]))) - 1);
    const high = Math.ceil(Math.max(...all.flatMap(d => d.mean.map((m, i) => m + d.sd[i]))) + 0.5);
    scaleY = v => T + (H - T - B) * (high - v) / (high - low);
    let out = "";
    const tick = high - low > 12 ? 5 : 2;
    for (let v = Math.ceil(low / tick) * tick; v <= high; v += tick)
      out += `<line x1="${L}" x2="${W - R}" y1="${scaleY(v)}" y2="${scaleY(v)}" stroke="#e2e8f0"/>
              <text x="${L - 8}" y="${scaleY(v) + 4}" text-anchor="end">${v}</text>`;
    for (let t = 0; t <= 100; t += 20) {
      const x = Math.max(L, Math.min(W - R, px((t - 2.5) / 5)));
      out += `<text x="${x}" y="${H - B + 20}" text-anchor="middle">${t}</text>`;
    }
    out += `<text x="${(L + W - R) / 2}" y="${H - 6}" text-anchor="middle">Task number</text>
            <text transform="translate(13 ${(T + H - B) / 2}) rotate(-90)" text-anchor="middle">Online accuracy (%)</text>`;
    const ends = all.map(d => scaleY(d.mean[count - 1]));
    if (Math.abs(ends[0] - ends[1]) < 18) {
      const middle = (ends[0] + ends[1]) / 2, sign = ends[0] < ends[1] ? -1 : 1;
      ends[0] = middle + sign * 9; ends[1] = middle - sign * 9;
    }
    lines.forEach(([key, name, color], n) => {
      const d = all[n];
      const up = d.mean.map((m, i) => px(i) + "," + scaleY(m + d.sd[i]));
      const down = d.mean.map((m, i) => px(i) + "," + scaleY(m - d.sd[i])).reverse();
      out += `<polygon points="${up.concat(down).join(" ")}" fill="${color}" opacity=".18"/>
              <polyline points="${d.mean.map((m, i) => px(i) + "," + scaleY(m)).join(" ")}" fill="none" stroke="${color}" stroke-width="2.5"/>
              <text x="${W - R + 8}" y="${ends[n] + 4}" fill="${color}" font-weight="600">${name}</text>`;
    });
    svg.innerHTML = out + '<line class="cursor" y1="' + T + '" y2="' + (H - B) + '" stroke="#64748b" stroke-dasharray="4 3" visibility="hidden"/>';
  }

  svg.addEventListener("pointermove", event => {
    const area = svg.getBoundingClientRect();
    const x = (event.clientX - area.left) * W / area.width;
    const i = Math.max(0, Math.min(count - 1, Math.round((x - L) / (W - L - R) * (count - 1))));
    const cursor = svg.querySelector(".cursor");
    cursor.setAttribute("x1", px(i)); cursor.setAttribute("x2", px(i)); cursor.setAttribute("visibility", "visible");
    tip.textContent = "Tasks " + i * 5 + " to " + (i * 5 + 4) + ": " + lines.map(([key, name]) => {
      const d = RESULTS[key + "_" + percent];
      return name + " " + d.mean[i].toFixed(1) + "% ± " + d.sd[i].toFixed(1);
    }).join(", ");
  });
  box.querySelectorAll("button").forEach(button => button.addEventListener("click", () => {
    percent = button.dataset.percent;
    box.querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed", b === button));
    tip.textContent = "Move over the chart to read the values.";
    draw();
  }));
  draw();
})();
