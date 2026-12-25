// Figures for articles/post-training-questions.md.
(() => {
  // ---- PPO's clipped objective ----
  function clipping(root) {
    root.innerHTML = `<div class="rl-bar">
        <button type="button" data-a="1">Good token (A = +1)</button>
        <button type="button" data-a="-1">Bad token (A = −1)</button>
        <label>Ratio <input type="range" min="0.4" max="1.6" step="0.05" value="1.4"> <output></output></label>
      </div>
      <svg class="rl-chart" viewBox="0 0 640 240" role="img" aria-label="PPO objective against the probability ratio"></svg>
      <div class="rl-caption" aria-live="polite" style="min-height:3em"></div>`;
    const input = root.querySelector("input");
    let A = 1;
    const objective = (r) => Math.min(r * A, Math.min(Math.max(r, 0.8), 1.2) * A);

    function draw() {
      const r = Number(input.value);
      const x = (v) => 50 + ((v - 0.4) / 1.2) * 550;
      const y = (v) => (A > 0 ? 190 - ((v - 0.4) / 1.2) * 160 : 30 + ((-v - 0.4) / 1.2) * 160);
      const line = (f) => [0.4, 0.8, 1.2, 1.6].map((v) => `${x(v)},${y(f(v))}`).join(" ");
      root.querySelectorAll("[data-a]").forEach((b) => b.setAttribute("aria-pressed", Number(b.dataset.a) === A));
      root.querySelector("output").textContent = r.toFixed(2);
      root.querySelector("svg").innerHTML =
        `<line class="axis" x1="50" x2="600" y1="205" y2="205"/>` +
        [0.8, 1, 1.2].map((v) => `<line class="${v === 1 ? "axis" : "guide"}" x1="${x(v)}" x2="${x(v)}" y1="20" y2="205"/><text x="${x(v)}" y="220" text-anchor="middle">${v}</text>`).join("") +
        `<text x="325" y="236" text-anchor="middle">ratio = new probability ÷ old probability</text>` +
        `<polyline class="guide" fill="none" points="${line((v) => v * A)}"/>` +
        `<polyline class="line rl-c1" points="${line(objective)}"/>` +
        `<circle class="dot rl-c2" cx="${x(r)}" cy="${y(objective(r))}" r="6"/>`;
      const flat = A > 0 ? r >= 1.2 : r <= 0.8;
      root.querySelector(".rl-caption").textContent =
        `Objective ${objective(r).toFixed(2).replace("-", "−")}. ` +
        (flat ? "Flat: this token has moved far enough, so it stops pushing."
          : A > 0 ? "Sloped: PPO keeps making this token more likely."
            : "Sloped: PPO keeps making this token less likely.");
    }
    root.addEventListener("click", (event) => {
      const button = event.target.closest("[data-a]");
      if (!button) return;
      A = Number(button.dataset.a);
      draw();
    });
    input.addEventListener("input", draw);
    draw();
  }

  // ---- How often a GRPO group carries a signal ----
  function groups(root) {
    root.innerHTML = `<div class="rl-bar">
        <label>Success rate <input type="range" name="p" min="1" max="99" value="10"> <output></output></label>
        <label>Group size <input type="range" name="g" min="2" max="32" value="8"> <output></output></label>
      </div>
      <svg class="rl-chart" viewBox="0 0 640 220" role="img" aria-label="Share of groups with mixed rewards against success rate"></svg>
      <div class="rl-caption" aria-live="polite" style="min-height:3em"></div>`;
    const [pInput, gInput] = root.querySelectorAll("input");
    const [pOut, gOut] = root.querySelectorAll("output");
    function draw() {
      const p = pInput.value / 100, g = Number(gInput.value);
      const mixed = (q) => 1 - q ** g - (1 - q) ** g;
      const x = (q) => 50 + q * 550, y = (v) => 180 - v * 160;
      const points = Array.from({ length: 101 }, (_, i) => `${x(i / 100)},${y(mixed(i / 100))}`).join(" ");
      pOut.textContent = `${pInput.value}%`;
      gOut.textContent = g;
      root.querySelector("svg").innerHTML =
        [0, 0.5, 1].map((v) => `<line class="axis" x1="50" x2="600" y1="${y(v)}" y2="${y(v)}"/><text x="44" y="${y(v) + 4}" text-anchor="end">${v * 100}%</text>`).join("") +
        [0, 0.5, 1].map((v) => `<text x="${x(v)}" y="196" text-anchor="middle">${v * 100}%</text>`).join("") +
        `<text x="325" y="213" text-anchor="middle">success rate on the prompt</text>` +
        `<polyline class="line rl-c1" points="${points}"/><circle class="dot rl-c2" cx="${x(p)}" cy="${y(mixed(p))}" r="6"/>`;
      root.querySelector(".rl-caption").textContent =
        `${(mixed(p) * 100).toFixed(1)}% of groups contain both right and wrong answers. The rest teach GRPO nothing.`;
    }
    pInput.addEventListener("input", draw);
    gInput.addEventListener("input", draw);
    draw();
  }

  clipping(document.getElementById("clipping"));
  groups(document.getElementById("groups"));
})();
