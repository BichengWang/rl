// Figures for articles/ppo-grpo-dpo.md. The maths mirrors src/rl_learning/policy_updates.py.
(() => {
  const sigmoid = (x) => 1 / (1 + Math.exp(-x));
  const signed = (x, digits = 2) => {
    const text = Math.abs(x).toFixed(digits);
    return Number(text) === 0 ? text : (x > 0 ? "+" : "−") + text;
  };
  const tone = (x) => (x > 1e-9 ? "rl-pos" : x < -1e-9 ? "rl-neg" : "");

  function gae(rewards, values, lam = 0.95) {
    const out = [];
    let acc = 0;
    for (let t = rewards.length - 1; t >= 0; t--) {
      acc = rewards[t] + values[t + 1] - values[t] + lam * acc;
      out[t] = acc;
    }
    return out;
  }

  function groupAdvantages(rewards) {
    const mean = rewards.reduce((a, b) => a + b) / rewards.length;
    const std = Math.sqrt(rewards.reduce((a, r) => a + (r - mean) ** 2, 0) / rewards.length);
    return rewards.map((r) => (r - mean) / (std + 1e-8));
  }

  function clippedGradient(z, oldZ, answers, advantages, clip = 0.2) {
    const p = sigmoid(z), oldP = sigmoid(oldZ);
    let total = 0;
    answers.forEach((answer, i) => {
      const two = answer === "2", A = advantages[i];
      const oldProb = two ? oldP : 1 - oldP;
      const ratio = (two ? p : 1 - p) / oldProb;
      const clamped = Math.min(Math.max(ratio, 1 - clip), 1 + clip);
      if (clamped * A < ratio * A) return;
      total -= (A * (two ? 1 : -1) * p * (1 - p)) / oldProb;
    });
    return total / answers.length;
  }

  // ---- Figure 1: nine steps ----

  function walkthrough(root) {
    const TOKENS = ["The", "answer", "is", "2"];
    const rewards = [0, 0, 0, 1], values = [0.3, 0.4, 0.5, 0.9, 0];
    const deltas = rewards.map((r, t) => r + values[t + 1] - values[t]);
    const ppoAdv = gae(rewards, values);
    const group = [1, 0, 1, 0], groupAdv = groupAdvantages(group);

    const row = (name, cells, isNew, colour) =>
      `<tr class="${isNew ? "rl-new" : ""}"><th scope="row">${name}</th>` +
      cells.map((c) => `<td class="${colour ? tone(c) : ""}">${colour ? signed(c, colour) : c}</td>`).join("") + "</tr>";

    function ppoLane(step) {
      const rows = [];
      if (step === 1) rows.push(row("prompt", ["1+1="], true));
      if (step >= 2) rows.push(row("token", TOKENS, step === 2));
      if (step >= 3) rows.push(row("reward", rewards, step === 3));
      if (step >= 4) rows.push(row("critic V", values.slice(0, 4), step === 4));
      if (step >= 5) rows.push(row("surprise δ", deltas, step === 5, 2));
      if (step >= 6) rows.push(row("advantage", ppoAdv, step === 6, 3));
      return rows.join("");
    }

    function grpoLane(step) {
      if (step < 2) return row("prompt", ["1+1="], true);
      const head = ["answer"];
      if (step >= 3) head.push("reward");
      if (step === 4 || step === 5) head.push("mean");
      if (step >= 5) head.push("diff");
      if (step >= 6) head.push("each token");
      const body = group.map((r, i) => {
        const cells = [step < 5 ? `The answer is ${r ? 2 : 3}` : `… ${r ? 2 : 3}`];
        if (step >= 3) cells.push(r);
        if (step === 4 || step === 5) cells.push("0.5");
        if (step >= 5) cells.push(`<span class="${tone(r - 0.5)}">${signed(r - 0.5, 1)}</span>`);
        if (step >= 6) cells.push(`<span class="${tone(groupAdv[i])}">${Array(4).fill(signed(groupAdv[i], 0)).join(" ")}</span>`);
        return "<tr>" + cells.map((c) => `<td>${c}</td>`).join("") + "</tr>";
      });
      return "<tr>" + head.map((h) => `<th scope="col">${h}</th>`).join("") + "</tr>" + body.join("");
    }

    function shared(step) {
      const p = { 7: 0.5, 8: 0.55, 9: 0.65 }[step];
      const ratio = p / 0.5, objective = Math.min(ratio, 1.2);
      const meter = (value, limit) =>
        `<div class="rl-meter"><span style="width:${value * 100}%"></span>${limit ? '<i style="left:60%"></i>' : ""}</div>`;
      return `<div class="rl-lane"><h4>PPO and GRPO: the token “2”, advantage +1</h4><table class="rl-grid">
        <tr><th scope="row">π_old</th><td>50%</td><td>${meter(0.5)}</td></tr>
        <tr class="rl-new"><th scope="row">π now</th><td>${Math.round(p * 100)}%</td><td>${meter(p, true)}</td></tr>
        <tr><th scope="row">ratio</th><td>${ratio.toFixed(1)}</td><td>π ÷ π_old</td></tr>
        <tr><th scope="row">objective</th><td>${objective.toFixed(1)}</td><td>min(ratio × 1, clipped ratio × 1)</td></tr>
        <tr><th scope="row">push</th><td class="${step === 9 ? "" : "rl-pos"}">${step === 9 ? "none" : "↑ up"}</td><td>${step === 9 ? "past the dashed line at 60%" : "still below the dashed line at 60%"}</td></tr>
      </table></div>`;
    }

    const steps = [
      ["Start from a prompt", "Both take the prompt “1+1=” and freeze a copy of the current model, π_old."],
      ["Sample answers", "π_old writes the answers. We follow one answer for PPO; GRPO always needs a group for the same prompt."],
      ["Score them", "A correct answer earns 1. For PPO the reward arrives on the last token only. GRPO scores each whole answer."],
      ["Find a baseline", "What was expected? PPO asks a second trained model, the critic, at every token. GRPO takes the average reward of the group."],
      ["Compare with the baseline", "PPO measures how much each token changed the critic's forecast. GRPO subtracts the group average."],
      ["Turn that into an advantage", "PPO passes credit backwards from later tokens (GAE), so every token gets its own number. GRPO divides by the group's spread and gives every token in an answer the same number."],
      ["Compare the new and old model", "From here on, both do the same thing. Before any update the two models agree, so the ratio is 1. The gradient is not zero, though, so learning can start."],
      ["Update the weights", "The advantage is positive, so backpropagation makes “2” more likely: say, 50% to 55%. π_old stays frozen."],
      ["Clip", "After more updates “2” reaches 65%. The ratio is past 1.2, so this token stops pushing. Clipping removes the push; it does not pull the probability back to 60%."],
    ];

    root.innerHTML = `<div class="rl-bar">
        <button type="button" data-go="play">Play</button>
        <button type="button" data-go="prev" aria-label="Previous step">←</button>
        ${steps.map((s, i) => `<button type="button" data-step="${i + 1}" aria-label="Step ${i + 1}: ${s[0]}">${i + 1}</button>`).join("")}
        <button type="button" data-go="next" aria-label="Next step">→</button>
      </div><div class="rl-caption" aria-live="polite"></div><div class="rl-lanes"></div>`;
    const play = root.querySelector('[data-go="play"]');
    let step = 1, timer = null;

    function show(next) {
      step = Math.min(Math.max(next, 1), steps.length);
      root.querySelectorAll("[data-step]").forEach((b) => {
        if (Number(b.dataset.step) === step) b.setAttribute("aria-current", "step");
        else b.removeAttribute("aria-current");
      });
      root.querySelector(".rl-caption").innerHTML = `<strong>${step}. ${steps[step - 1][0]}</strong>${steps[step - 1][1]}`;
      root.querySelector(".rl-lanes").innerHTML = step >= 7 ? shared(step) :
        `<div class="rl-lane"><h4>PPO</h4><table class="rl-grid">${ppoLane(step)}</table></div>
         <div class="rl-lane"><h4>GRPO</h4><table class="rl-grid">${grpoLane(step)}</table></div>`;
    }
    function stop() {
      clearInterval(timer);
      timer = null;
      play.textContent = "Play";
    }
    root.addEventListener("click", (event) => {
      const button = event.target.closest("button");
      if (!button) return;
      if (button.dataset.go === "play" && !timer) {
        if (step === steps.length) show(1);
        play.textContent = "Pause";
        timer = setInterval(() => {
          show(step + 1);
          if (step === steps.length) stop();
        }, 4500);
        return;
      }
      stop();
      if (button.dataset.step) show(Number(button.dataset.step));
      if (button.dataset.go === "prev") show(step - 1);
      if (button.dataset.go === "next") show(step + 1);
    });
    show(1);
  }

  // ---- Figure 2: live updates ----

  function simulator(root) {
    const answers = ["2", "3", "2", "3"], MAX = 24;
    const names = ["PPO", "GRPO", "DPO"];
    let rewards, critic, z, old, history, batches;

    root.innerHTML = `<div class="rl-bar">
        <button type="button" data-go="update">Update once</button>
        <button type="button" data-go="batch">New batch</button>
        <button type="button" data-go="reset">Reset</button>
        <label>Critic's guess <input type="range" min="0" max="1" step="0.1" value="0.5"> <output>0.5</output></label>
      </div>
      <div class="rl-bar" style="margin-top:.6rem"><span>Rewards (click to change):</span>
        ${answers.map((a, i) => `<button type="button" data-reward="${i}"></button>`).join("")}</div>
      <svg class="rl-chart" viewBox="0 0 640 250" role="img" aria-label="Probability of the correct answer after each update"></svg>
      <div class="rl-lane"><table class="rl-grid"></table></div>`;

    const advantages = () => [rewards.map((r) => r - critic), groupAdvantages(rewards)];
    const gradients = () => {
      const [ppo, grpo] = advantages();
      return [
        clippedGradient(z[0], old[0], answers, ppo),
        clippedGradient(z[1], old[1], answers, grpo),
        sigmoid(z[2]) - 1,
      ];
    };

    function reset() {
      z = [0, 0, 0];
      old = [0, 0];
      history = [z.map(sigmoid)];
      batches = [];
    }

    function draw() {
      const x = (i) => 48 + (i * 522) / MAX, y = (p) => 215 - p * 195;
      const ends = history.at(-1).map((p, i) => ({ i, y: y(p) })).sort((a, b) => a.y - b.y);
      for (let k = 1; k < 3; k++) ends[k].y = Math.max(ends[k].y, ends[k - 1].y + 17);
      const last = x(history.length - 1);
      root.querySelector("svg").innerHTML =
        [0, 0.5, 1].map((p) => `<line class="axis" x1="48" x2="570" y1="${y(p)}" y2="${y(p)}"/><text x="43" y="${y(p) + 4}" text-anchor="end">${p * 100}%</text>`).join("") +
        batches.map((b) => `<line class="guide" x1="${x(b)}" x2="${x(b)}" y1="20" y2="215"/>`).join("") +
        `<text x="305" y="240" text-anchor="middle">updates (dashed line: new batch) · P(“2”)</text>` +
        names.map((n, i) => `<polyline class="line rl-c${i + 1}" points="${history.map((h, k) => `${x(k)},${y(h[i])}`).join(" ")}"/>
          <circle class="dot rl-c${i + 1}" cx="${last}" cy="${y(history.at(-1)[i])}" r="4"/>`).join("") +
        ends.map((e) => `<text class="rl-t${e.i + 1}" x="${last + 9}" y="${e.y + 4}">${names[e.i]}</text>`).join("");

      const [ppo, grpo] = advantages();
      const g = gradients();
      const signal = (a) => a.map((v) => `<span class="${tone(v)}">${signed(v, 1)}</span>`).join(" ");
      root.querySelector("table").innerHTML =
        `<tr><th></th><th scope="col">signal per answer</th><th scope="col">P(“2”)</th><th scope="col">gradient</th></tr>` +
        names.map((n, i) => `<tr><th scope="row">${n}</th><td>${i === 2 ? "“2” preferred to “3”" : signal(i ? grpo : ppo)}</td>
          <td>${(sigmoid(z[i]) * 100).toFixed(2)}%</td><td>${signed(g[i], 3)}</td></tr>`).join("");
      root.querySelectorAll("[data-reward]").forEach((b, i) => { b.textContent = `“${answers[i]}” → ${rewards[i]}`; });
      root.querySelector('[data-go="update"]').disabled = history.length > MAX;
    }

    root.addEventListener("click", (event) => {
      const button = event.target.closest("button");
      if (!button) return;
      const { go, reward } = button.dataset;
      if (reward !== undefined) rewards[reward] = 1 - rewards[reward];
      if (go === "update") {
        z = z.map((v, i) => v - 0.5 * gradients()[i]);
        history.push(z.map(sigmoid));
      }
      if (go === "batch") {
        old = z.slice(0, 2);
        if (batches.at(-1) !== history.length - 1) batches.push(history.length - 1);
      }
      if (go === "reset") {
        rewards = [1, 0, 1, 0];
        critic = 0.5;
        root.querySelector("input").value = critic;
        root.querySelector("output").textContent = critic.toFixed(1);
        reset();
      }
      draw();
    });
    root.querySelector("input").addEventListener("input", (event) => {
      critic = Number(event.target.value);
      root.querySelector("output").textContent = critic.toFixed(1);
      draw();
    });
    root.querySelector('[data-go="reset"]').click();
  }

  walkthrough(document.getElementById("walkthrough"));
  simulator(document.getElementById("simulator"));
})();
