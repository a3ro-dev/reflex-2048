// Synthetic mid-run state for design exploration only. Every number here is made up.
(function () {
  const now = Date.now() / 1000, rows = [], ev = [];
  const N = 41200;
  for (let s = 100; s <= N; s += 100) {
    const p = s / N, w = Math.sin(s / 613) * 0.012 + Math.sin(s / 97) * 0.006;
    const r = { t: now - (N - s) * 0.235, step: s, ce: 0.36 + 0.69 * Math.exp(-4.2 * p) + w, vloss: 0.061 + 0.31 * Math.exp(-3 * p) + w / 3,
      entropy: 0.41 + 0.52 * Math.exp(-3.1 * p) + w, grad_norm: 0.38 + 0.41 * Math.exp(-5 * p) + Math.abs(w) * 4,
      lr: 1e-3 * Math.min(1, s / 1000) * (0.03 + 0.97 * 0.5 * (1 + Math.cos(Math.PI * p * 0.62))),
      samples_per_s: 117800 + 2400 * Math.sin(s / 1900), dataset: 241.6e6, dagger: s > 9000 ? Math.min(3.2e6, (s - 9000) * 99) : 0,
      train_acc: 0.871 - 0.27 * Math.exp(-4 * p) + w };
    if (s % 1000 === 0) Object.assign(r, { val_acc: 0.868 - 0.25 * Math.exp(-4 * p), val_ece: 0.011 + 0.03 * Math.exp(-5 * p), val_brier: 0.19 + 0.29 * Math.exp(-4 * p), val_nll: 0.37 + 0.6 * Math.exp(-4 * p),
      ...(s > 12000 ? { dval_acc: 0.79 - 0.2 * Math.exp(-3 * p), dval_ece: 0.019 + 0.02 * Math.exp(-4 * p) } : {}) });
    rows.push(r);
  }
  const means = [8104, 20977, 46318, 61205, 83390, 97114, 104871, 121630, 118402, 133957, 141206, 150388, 149077, 158843, 163511, 170264, 168930, 175502, 179148, 181877, 184312];
  means.forEach((m, i) => {
    const s = 2000 * (i + 1), p = i / 20;
    ev.push({ t: now - (N - s) * 0.235, step: s, games: 1024, mean_score: m, median_score: Math.round(m * 0.91), max_score: Math.round(m * 2.6 + 41000),
      rate_2048: Math.min(0.997, 0.42 + 0.58 * (1 - Math.exp(-5 * p))), rate_4096: 0.18 + 0.73 * (1 - Math.exp(-4 * p)), rate_8192: 0.04 + 0.71 * (1 - Math.exp(-3.4 * p)),
      rate_16384: 0.38 * (1 - Math.exp(-2.6 * p)), rate_32768: 0.031 * p, rate_65536: 0, moves_per_s: 287400, seconds: 94, mean_moves: m / 21 });
  });
  window.DEMO = { now, synthetic: true,
    budget: { rate_per_hr: 1.79, hours: 2.687, spent: 4.81, cap: 10, remaining_hr: 2.900, gpu: "NVIDIA+A100-SXM4-80GB", status: "running", wrap_at: 9.5 },
    gpu: { name: "NVIDIA A100-SXM4-80GB", util: 91, mem_used: 31950, mem_total: 81920, power: 362, temp: 63 },
    cpu: { used: 26.1, quota: 27.2, load: 31.4 }, mem: { used: 92.4e9, limit: 251e9 }, disk: { used: 41.2e9, total: 60e9 },
    teacher: { workers: 30, games: 16412, states: 241.6e6, mean_score: 411927, median_score: 398114, max_score: 1093648, rate_32768: 0.365, rate_65536: 0.003 },
    procs: { teacher: 30, trainer: 1, evaluator: 1, dagger: 1, labellers: 0 },
    train: [{ run: "reflex", rows }], eval: ev,
    live: { board: [[14, 13, 11, 8], [12, 10, 9, 6], [5, 7, 4, 3], [1, 2, 1, 0]], score: 281906, moves: 13204, alive: 212, games: 1024, step: 41000 } };
  window.fmt = (x, d = 0) => x == null || !isFinite(x) ? "–" : Number(x).toLocaleString("en-US", { maximumFractionDigits: d, minimumFractionDigits: d });
  window.short = x => x >= 1e9 ? fmt(x / 1e9, 1) + "B" : x >= 1e6 ? fmt(x / 1e6, x >= 1e8 ? 0 : 1) + "M" : x >= 1e4 ? fmt(x / 1e3, 0) + "k" : fmt(x, x < 10 ? 3 : 0);
  window.BAYER = [[0,32,8,40,2,34,10,42],[48,16,56,24,50,18,58,26],[12,44,4,36,14,46,6,38],[60,28,52,20,62,30,54,22],[3,35,11,43,1,33,9,41],[51,19,59,27,49,17,57,25],[15,47,7,39,13,45,5,37],[63,31,55,23,61,29,53,21]].map(r => r.map(v => (v + .5) / 64));
  window.fit = c => { const r = c.getBoundingClientRect(), d = Math.min(2, devicePixelRatio || 1); c.width = Math.max(1, Math.round(r.width * d)); c.height = Math.max(1, Math.round(r.height * d)); const g = c.getContext("2d"); g.setTransform(d, 0, 0, d, 0, 0); g.imageSmoothingEnabled = false; return [g, r.width, r.height]; };
})();
