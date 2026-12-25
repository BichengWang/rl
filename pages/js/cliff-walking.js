// Q-learning and SARSA learning the cliff walk live. Mirrors src/rl_learning/cliff_walking.py.
(() => {
  const ROWS = 4, COLS = 12, START = 36, GOAL = 47;
  const MOVES = [[-1, 0], [1, 0], [0, -1], [0, 1]];

  function random(seed) {
    return () => {
      seed = (seed + 0x6d2b79f5) | 0;
      let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  // Returns [next state, reward, cell shown on the map].
  function step(state, action) {
    const row = Math.min(Math.max(Math.floor(state / COLS) + MOVES[action][0], 0), ROWS - 1);
    const col = Math.min(Math.max((state % COLS) + MOVES[action][1], 0), COLS - 1);
    const cell = row * COLS + col;
    return cell > START && cell < GOAL ? [START, -100, cell] : [cell, -1, cell];
  }

  class Learner {
    constructor(sarsa, epsilon, seed) {
      this.sarsa = sarsa;
      this.epsilon = epsilon;
      this.rng = random(seed);
      this.q = Array.from({ length: ROWS * COLS }, () => [0, 0, 0, 0]);
      this.falls = 0;
      this.episodes = 0;
    }
    best(state) {
      return this.q[state].indexOf(Math.max(...this.q[state]));
    }
    choose(state) {
      return this.rng() < this.epsilon ? Math.floor(this.rng() * 4) : this.best(state);
    }
    episode() {
      const path = [START];
      let state = START, action = this.choose(state);
      while (state !== GOAL) {
        const [next, reward, cell] = step(state, action);
        path.push(cell);
        if (cell !== next) { path.push(next); this.falls++; }
        let nextAction = this.sarsa ? this.choose(next) : 0;
        const value = this.sarsa ? this.q[next][nextAction] : Math.max(...this.q[next]);
        this.q[state][action] += 0.5 * (reward + value - this.q[state][action]);
        if (!this.sarsa) nextAction = this.choose(next);
        state = next;
        action = nextAction;
      }
      this.episodes++;
      return path;
    }
    skipTo(episode) {
      while (this.episodes < episode - 1) this.episode();
    }
  }

  const x = (cell) => (cell % COLS) * 100 + 50;
  const y = (cell) => Math.floor(cell / COLS) * 100 + 50;
  const SHOWN = [1, 5, 20, 100, 500];

  function map(root) {
    const cells = Array.from({ length: ROWS * COLS }, (_, c) => {
      const kind = c === GOAL ? "goal" : c > START && c < GOAL ? "cliff" : (Math.floor(c / COLS) + c) % 2 ? "land alt" : "land";
      return `<rect class="${kind}" x="${(c % COLS) * 100}" y="${Math.floor(c / COLS) * 100}" width="101" height="101"/>`;
    }).join("");
    root.innerHTML = `<svg viewBox="0 0 1200 400" role="img" aria-label="Two agents crossing a grid from the bottom-left to the bottom-right corner. The cells between are a cliff. Q-learning walks along the edge and SARSA keeps away from it.">
        ${cells}<text x="50" y="394">Start</text><text x="1150" y="394">Goal</text><text class="cliff-label" x="600" y="360">Cliff</text>
        <polyline class="trail q"/><polyline class="trail s"/><circle class="agent q" r="20"/><circle class="agent s" r="20"/></svg>
      <div class="under"><p class="who"></p><div class="bar">
        ${root.dataset.explore !== undefined ? '<label>Random moves <input type="range" min="0" max="0.2" step="0.01" value="0.1"> <output>10%</output></label>' : ""}
        <button type="button" data-go="play">Pause</button><button type="button" data-go="restart">Start again</button></div></div>`;
    const who = root.querySelector(".who"), play = root.querySelector('[data-go="play"]');
    const trails = root.querySelectorAll(".trail"), dots = root.querySelectorAll(".agent");
    const range = root.querySelector("input");
    let agents, paths, shown, elapsed, running = false, last = 0, seed = 7;

    function load() {
      const episode = shown < SHOWN.length ? SHOWN[shown] : agents[0].episodes + 1;
      paths = agents.map((a) => { a.skipTo(episode); return a.episode(); });
      elapsed = 0;
      who.innerHTML = `<span>Attempt ${episode}</span>` +
        [["coral", "Q-learning"], ["blue", "SARSA"]].map(([colour, name], i) =>
          `<span><span class="dot ${colour}"></span>${name}: ${agents[i].falls} ${agents[i].falls === 1 ? "fall" : "falls"} so far</span>`).join("");
    }
    function reset() {
      const epsilon = range ? Number(range.value) : 0.1;
      agents = [new Learner(false, epsilon, seed), new Learner(true, epsilon, seed)];
      shown = 0;
      load();
      draw();
    }
    // Long early attempts play faster, so every attempt takes at most six seconds.
    const longest = () => Math.max(...paths.map((p) => p.length));
    const rate = () => Math.max(8, longest() / 6);
    function draw() {
      paths.forEach((path, i) => {
        const at = Math.min(elapsed * rate(), path.length - 1), k = Math.floor(at), f = at - k;
        const a = path[k], b = path[Math.min(k + 1, path.length - 1)], shift = i ? -7 : 5;
        const px = x(a) + (x(b) - x(a)) * f, py = y(a) + (y(b) - y(a)) * f + shift;
        dots[i].setAttribute("cx", px);
        dots[i].setAttribute("cy", py);
        const tail = path.slice(Math.max(0, k - 22), k + 1);
        trails[i].setAttribute("points", tail.map((c) => `${x(c)},${y(c) + shift}`).join(" ") + ` ${px},${py}`);
      });
    }
    function frame(now) {
      if (!running) return;
      elapsed += Math.min(now - last, 100) / 1000;
      last = now;
      if (elapsed > longest() / rate() + 0.9) { shown++; load(); }
      draw();
      requestAnimationFrame(frame);
    }
    function setRunning(on) {
      if (on && !running) { last = performance.now(); requestAnimationFrame(frame); }
      running = on;
      play.textContent = on ? "Pause" : "Play";
    }
    play.addEventListener("click", () => setRunning(!running));
    root.querySelector('[data-go="restart"]').addEventListener("click", () => { seed++; reset(); setRunning(true); });
    range?.addEventListener("input", () => {
      root.querySelector("output").textContent = `${Math.round(range.value * 100)}%`;
      reset();
    });
    reset();
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) {
      shown = SHOWN.length - 1;
      load();
      elapsed = 1e3;
      draw();
      setRunning(false);
    } else setRunning(true);
  }

  document.querySelectorAll("[data-cliff-map]").forEach(map);
})();
