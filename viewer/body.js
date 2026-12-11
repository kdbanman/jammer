// Fixed renderer for the E3 body: trajectory q[T,16] -> screen.
//
// Everything drawn at time t is a pure function of the trajectory up to t
// (trails are re-derived from trajectory history, never from old pixels), so
// any frame can be rendered in isolation.
//
// Coordinates 0-12 are shape DOFs, 13 breath/scale, 14 glow, 15 hue.
// aux "tension" in [0,1], if present, is smoothed and remapped perceptually
// (a forecast of 0.15 should already show, 0.4 be unmistakable), then gathers
// the body, shortens its trails and warms its colour. When it collapses, the
// fall itself triggers a release. Drop annotations are never used here.
(function () {
  'use strict';
  const PI = Math.PI, TAU = 2 * PI;
  const clamp = (x, a, b) => (x < a ? a : x > b ? b : x);
  const lerp = (a, b, u) => a + (b - a) * u;
  const smooth = (u) => { u = clamp(u, 0, 1); return u * u * (3 - 2 * u); };
  // Soft limit so out-of-range coordinates bend the pose instead of breaking it.
  const soft = (x, lim) => lim * Math.tanh(x / lim);
  // The same, onto an asymmetric range [lo, hi].
  const softRange = (x, lo, hi) => { const m = (lo + hi) / 2, h = (hi - lo) / 2; return m + h * Math.tanh((x - m) / h); };
  // Perceptual tension: quiet below ~0.05, ~0.4 at 0.15, ~0.87 at 0.4.
  const tensionCurve = (x) => 1 - Math.exp(-Math.pow(Math.max(0, x - 0.04) / 0.2, 1.2));

  // ------------------------------------------------------------------ data
  class Trajectory {
    constructor(header, buffer) {
      this.header = header;
      this.name = header.name;
      this.fps = header.fps || 50;
      this.T = header.frames;
      this.D = header.dim;
      this.q = new Float32Array(buffer, 0, this.T * this.D);
      this.aux = {};
      (header.aux || []).forEach((a, i) => {
        this.aux[a] = new Float32Array(buffer, 4 * (this.T * this.D + i * this.T), this.T);
      });
      this.duration = (this.T - 1) / this.fps;
      this.drops = header.drops || []; // scrub-bar marks only
      this.lag = header.audio_lag_s || 0;
      this._slow = {};
      this._prepare();
    }
    // Causal one-pole low-pass of a per-frame series.
    _lowpass(get, tau) {
      const y = new Float32Array(this.T), a = 1 - Math.exp(-1 / (tau * this.fps));
      let acc = get(0);
      for (let f = 0; f < this.T; f++) { acc += a * (get(f) - acc); y[f] = acc; }
      return y;
    }
    _prepare() {
      const T = this.T, D = this.D, q = this.q, fps = this.fps, raw = this.aux.tension;
      // tension: light smoothing, then the perceptual curve
      const sm = raw ? this._lowpass((f) => clamp(raw[f], 0, 1), 0.3) : new Float32Array(T);
      const ten = this.ten = new Float32Array(T);
      for (let f = 0; f < T; f++) ten[f] = tensionCurve(sm[f]);
      // release: how far tension has fallen from its recent high, and how
      // long ago it left that high. Purely a function of the tension track.
      const rel = this.rel = new Float32Array(T), age = this.relAge = new Float32Array(T);
      const W = Math.round(2.4 * fps);
      for (let f = 0; f < T; f++) {
        let peak = 0, top = 0;
        for (let k = 0; k <= W && k <= f; k++) {
          const v = ten[f - k];
          if (v > top) top = v;
          const w = v * (1 - smooth((k / fps - 1.4) / 1.0));
          if (w > peak) peak = w;
        }
        rel[f] = smooth((peak - ten[f] - 0.10) / 0.45);
        let k = 0;
        while (k < W && k < f && ten[f - k] < 0.7 * top) k++;
        age[f] = k / fps;
      }
      // expressive scalars, de-flickered
      const col = (i) => (f) => (i < D ? q[f * D + i] : 0);
      this.breath = this._lowpass(col(13), 0.25);
      this.glow = this._lowpass(col(14), 0.10);
      this.hue = this._lowpass(col(15), 1.2);
    }
    // Slowly varying copy of coordinate i (cached per time constant).
    slow(i, tau) {
      const key = i + ':' + tau;
      return this._slow[key] || (this._slow[key] = this._lowpass((f) => this.q[f * this.D + i], tau));
    }
    sample(arr, t) {
      const f = clamp(t * this.fps, 0, this.T - 1);
      const a = Math.floor(f), b = Math.min(a + 1, this.T - 1), u = f - a;
      return arr[a] * (1 - u) + arr[b] * u;
    }
    // Coordinate i at time t (seconds), linearly interpolated, clamped at the ends.
    at(i, t) {
      const f = clamp(t * this.fps, 0, this.T - 1);
      const a = Math.floor(f), b = Math.min(a + 1, this.T - 1), u = f - a;
      return this.q[a * this.D + i] * (1 - u) + this.q[b * this.D + i] * u;
    }
  }

  // ---------------------------------------------------------------- colour
  function hsl(h, s, l) {
    h = ((h % 360) + 360) % 360;
    const c = (1 - Math.abs(2 * l - 1)) * s, x = c * (1 - Math.abs(((h / 60) % 2) - 1)), m = l - c / 2;
    const [r, g, b] = h < 60 ? [c, x, 0] : h < 120 ? [x, c, 0] : h < 180 ? [0, c, x]
      : h < 240 ? [0, x, c] : h < 300 ? [x, 0, c] : [c, 0, x];
    return [r + m, g + m, b + m];
  }
  const mix = (a, b, u) => [lerp(a[0], b[0], u), lerp(a[1], b[1], u), lerp(a[2], b[2], u)];
  const css = (c, a) =>
    `rgba(${Math.round(clamp(c[0], 0, 1) * 255)},${Math.round(clamp(c[1], 0, 1) * 255)},${Math.round(clamp(c[2], 0, 1) * 255)},${a === undefined ? 1 : clamp(a, 0, 1).toFixed(4)})`;

  // State shared by all morphologies at time t.
  const EMBER = hsl(24, 0.95, 0.56), HOT = [1.0, 0.93, 0.82], AMBER = hsl(30, 0.95, 0.64), COAL = hsl(8, 0.85, 0.34);
  function common(traj, t) {
    const ten = traj.sample(traj.ten, t);
    const rel = traj.sample(traj.rel, t), relAge = traj.sample(traj.relAge, t);
    const breath = soft(traj.sample(traj.breath, t), 1.5);
    const glow = clamp(0.5 + 0.5 * soft(traj.sample(traj.glow, t), 1.3), 0, 1.15);
    const hue = 204 + 40 * soft(traj.sample(traj.hue, t), 1.2); // teal .. indigo
    const warm = ten;
    const C = {
      core: mix(mix(hsl(hue, 0.30, 0.90), HOT, warm), [1, 1, 1], 0.5 * rel),
      mid: mix(hsl(hue, 0.62, 0.66), AMBER, warm),
      trail: mix(hsl(hue + 14, 0.78, 0.56), EMBER, warm),
      deep: mix(hsl(hue + 26, 0.70, 0.34), COAL, warm),
    };
    return {
      t, ten, rel, relAge, breath, glow, hue, warm, C,
      scale: (1 + 0.04 * breath) * (1 - 0.22 * ten) * (1 + 0.05 * rel),
      trailGap: 0.034 * (1 - 0.72 * ten) * (1 + 0.5 * rel),
    };
  }

  // -------------------------------------------------------------- geometry
  // A chain of n segments from (x,y); angle is measured clockwise from up.
  function chain(x, y, len, n, angleAt) {
    const pts = new Array(n + 1), ds = len / n;
    pts[0] = [x, y];
    for (let i = 0; i < n; i++) {
      const a = angleAt((i + 0.5) / n);
      x += ds * Math.sin(a); y += ds * Math.cos(a);
      pts[i + 1] = [x, y];
    }
    return pts;
  }
  const shift = (pts, dx, dy) => { for (const p of pts) { p[0] += dx; p[1] += dy; } };

  function ribbonPath(g, pts, wf) {
    const n = pts.length, L = [], R = [];
    for (let i = 0; i < n; i++) {
      const a = pts[Math.max(i - 1, 0)], b = pts[Math.min(i + 1, n - 1)];
      let tx = b[0] - a[0], ty = b[1] - a[1];
      const m = Math.hypot(tx, ty) || 1; tx /= m; ty /= m;
      const w = wf(i / (n - 1));
      L.push([pts[i][0] - ty * w, pts[i][1] + tx * w]);
      R.push([pts[i][0] + ty * w, pts[i][1] - tx * w]);
    }
    g.beginPath();
    g.moveTo(L[0][0], L[0][1]);
    for (let i = 1; i < n; i++) g.lineTo(L[i][0], L[i][1]);
    for (let i = n - 1; i >= 0; i--) g.lineTo(R[i][0], R[i][1]);
    g.closePath();
  }
  function linePath(g, pts, closed, stride) {
    const n = pts.length, st = stride || 1;
    g.beginPath();
    g.moveTo(pts[0][0], pts[0][1]);
    for (let i = st; i < n - 1; i += st) g.lineTo(pts[i][0], pts[i][1]);
    if (!closed) g.lineTo(pts[n - 1][0], pts[n - 1][1]);
    if (closed) g.closePath();
  }

  // ------------------------------------------------------- shared drawing
  // A pose is {ribbons:[{pts, wf, tone}], fills:[{pts, tone, a}], blobs:[{x,y,rx,ry,rot}],
  // tips:[[x,y]...]}. Trails are the same pose evaluated at earlier times.
  const GHOSTS = 14; // default trail samples; a morphology may ask for fewer

  function drawGhosts(g, S, poses, px, gain) {
    g.lineCap = 'round'; g.lineJoin = 'round';
    for (let k = poses.length - 1; k >= 1; k--) {
      const u = 1 - k / poses.length;
      const a = 0.50 * gain * u * u * (0.55 + 0.45 * S.glow);
      g.strokeStyle = css(mix(S.C.deep, S.C.trail, u), a);
      g.lineWidth = px * 1.5;
      for (const r of poses[k].ribbons) { if (r.ghost === false) continue; linePath(g, r.pts, false, 2); g.stroke(); }
      for (const f of poses[k].fills || []) { if (f.ghost) { linePath(g, f.pts, true, 3); g.stroke(); } }
    }
    // Light-painted streaks through the extremities.
    const nt = poses[0].tips.length;
    for (let i = 0; i < nt; i++) {
      // quadratic through the samples: segment k runs midpoint to midpoint
      const P = (k) => poses[Math.min(k, poses.length - 1)].tips[i];
      const mid = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
      for (let k = poses.length - 1; k >= 0; k--) {
        const u = 1 - k / poses.length, p = P(k);
        const a = k === poses.length - 1 ? p : mid(P(k + 1), p), b = k === 0 ? p : mid(p, P(k - 1));
        g.strokeStyle = css(mix(S.C.trail, S.C.mid, u), 0.8 * u * u * (p[2] || 1));
        g.lineWidth = px * (0.7 + 1.6 * u * u);
        g.beginPath(); g.moveTo(a[0], a[1]); g.quadraticCurveTo(p[0], p[1], b[0], b[1]); g.stroke();
      }
    }
  }

  function drawPose(g, S, pose) {
    for (const f of pose.fills || []) {
      linePath(g, f.pts, true);
      g.fillStyle = css(S.C[f.tone || 'mid'], f.a);
      g.fill();
    }
    for (const r of pose.ribbons) {
      const a = r.pts[0], b = r.pts[r.pts.length - 1];
      const gr = g.createLinearGradient(a[0], a[1], b[0], b[1]);
      gr.addColorStop(0, css(S.C.core, r.a0 === undefined ? 1 : r.a0));
      gr.addColorStop(0.55, css(mix(S.C.core, S.C.mid, 0.6), r.a1 === undefined ? 0.95 : r.a1));
      gr.addColorStop(1, css(S.C.mid, r.a1 === undefined ? 0.85 : r.a1));
      g.fillStyle = gr;
      ribbonPath(g, r.pts, r.wf);
      g.fill();
    }
    for (const b of pose.blobs || []) {
      g.fillStyle = css(S.C.core, b.a === undefined ? 1 : b.a);
      g.beginPath(); g.ellipse(b.x, b.y, b.rx, b.ry, -(b.rot || 0), 0, TAU); g.fill();
    }
  }

  // -------------------------------------------------- morphology: figure
  // A bilateral dancer drawn as brush strokes. Symmetric modes are stronger
  // than antisymmetric ones; limbs lag toward their tips (follow-through).
  //
  // The feet are planted: they follow slow copies of their coordinates, so
  // they step deliberately while the pelvis sways and drops over them and
  // the legs are solved between hip and foot. Sized so that a fully raised
  // arm on straight legs still fits the frame.
  const FLOOR = 0.53, LEG = 0.37;
  const figure = {
    label: 'figure',
    centre: [0, 0.0],
    size: 0.87,
    pose(traj, t, S) {
      const Q = (i, d) => soft(traj.at(i, t - (d || 0)), 1.5);
      const slow = (i, tau) => soft(traj.sample(traj.slow(i, tau), t), 1.5);
      const LAG = 0.16, ten = S.ten;
      const ground = -FLOOR / S.scale;
      const tw = Math.cos(0.95 * Q(12)); // twist about the vertical axis
      const ribbons = [], tips = [], feet = [];

      // stance and pelvis
      const c = 0.11 * slow(8, 0.6);
      const w = 0.105 + 0.045 * slow(7, 0.6) + 0.03 * ten; // braces wider under tension
      const px = c + 0.13 * Q(0);
      const crouch = clamp(0.20 + 0.40 * Q(9) + 0.5 * ten, 0, 1.2);
      let py = ground + LEG * (0.985 - 0.15 * crouch);
      const step = Q(10) - slow(10, 2.0); // which foot comes off the floor
      const legs = [];
      for (const s of [-1, 1]) {
        const lift = 0.11 * Math.max(0, Math.tanh(2.2 * s * step - 0.35));
        const fx = c + s * w * (1 - 2.5 * lift), fy = ground + lift;
        const hx = px + s * 0.024 * (0.4 + 0.6 * Math.abs(tw));
        py = Math.min(py, fy + Math.sqrt(Math.max(0.0004, 0.97 * LEG * LEG - (fx - hx) * (fx - hx))));
        legs.push({ s, fx, fy, hx, lift });
      }
      for (const l of legs) {
        // two-bone reach, drawn as one bow with the knee as its control point
        const dx = l.fx - l.hx, dy = l.fy - py, d = Math.hypot(dx, dy) || 1e-6;
        const h = Math.sqrt(Math.max(0, LEG * LEG / 4 - d * d / 4));
        let nx = -dy / d, ny = dx / d;
        if (nx * l.s < 0) { nx = -nx; ny = -ny; }
        const kx = (l.hx + l.fx) / 2 + nx * h * 1.3, ky = (py + l.fy) / 2 + ny * h * 1.3;
        const pts = [];
        for (let i = 0; i <= 18; i++) {
          const u = i / 18, a = (1 - u) * (1 - u), b = 2 * u * (1 - u), e = u * u;
          pts.push([a * l.hx + b * kx + e * l.fx, a * (py + 0.014) + b * ky + e * l.fy]); // starts inside the torso
        }
        ribbons.push({ pts, wf: (u) => 0.0185 * Math.pow(1 - u, 0.7) * (0.6 + 0.4 * smooth(u * 4)) + 0.0016 });
        feet.push([l.fx, l.fy]);
      }

      // spine: leans against the hip's sway, curls toward the top
      const lean = (d) => soft(0.5 * Q(1, d), 0.5) - 1.2 * (px - c);
      const curl = (d) => soft(0.5 * Q(2, d), 0.5) + 0.25 * ten;
      const spine = chain(px, py - 0.01, 0.235, 12, (u) => 0.4 * lean(0) + 0.6 * lean(u * LAG) * u + curl(u * LAG) * u * u * 1.2);
      const top = spine[12], sh = spine[10];
      const sa = 0.4 * lean(0) + 0.6 * lean(LAG) + curl(LAG); // spine tip heading
      const ax = Math.cos(sa), ay = -Math.sin(sa); // across-shoulder direction
      // torso: a leaf, widest at the shoulders, turning edge-on with twist
      const girth = 0.45 + 0.55 * Math.abs(tw);
      ribbons.push({ pts: spine, wf: (u) => (0.004 + 0.012 * smooth(u * 5) + 0.019 * Math.pow(Math.sin(PI * clamp(0.10 + 0.72 * u, 0, 1)), 1.6) * smooth(u * 2.2 + 0.25)) * girth * (1 - 0.72 * smooth((u - 0.80) / 0.2)) + 0.002 });
      // head: continues the spine, tilting a beat late
      const ha = sa + 0.55 * Q(11, 0.06);
      const hx = top[0] + 0.030 * Math.sin(ha), hy = top[1] + 0.030 * Math.cos(ha);
      const blobs = [{ x: hx, y: hy, rx: 0.021, ry: 0.029, rot: -ha }];
      // arms: long, whip-like; raise and curl travel outward with a delay.
      // Raise runs from close to the body up to vertical and no further;
      // total curl stays under a full turn so an arm never knots.
      const gather = 1 - 0.4 * ten;
      for (const s of [-1, 1]) {
        const raise = (d) => softRange(Q(3, d) + s * 0.6 * Q(4, d), -0.55, 1.45) * gather;
        const bend = (d) => soft(Q(5, d) + s * 0.65 * Q(6, d), 1.1);
        const sx = sh[0] + s * 0.020 * tw * ax, sy = sh[1] + s * 0.020 * tw * ay;
        const arm = chain(sx, sy, 0.40, 20, (u) => {
          const d = u * LAG * 2.0;
          return sa + s * (2.0 - 1.35 * raise(d) - 2.3 * bend(d) * u * smooth(u * 1.5));
        });
        ribbons.push({ pts: arm, wf: (u) => 0.0150 * Math.pow(1 - u, 0.9) * (0.55 + 0.45 * smooth(u * 5)) + 0.0010 });
        tips.push(arm[20]);
      }
      tips.push([hx, hy, 0.6]);
      return { ribbons, blobs, tips, feet, ground };
    },
    backdrop(g, S, pose, px) {
      // the floor: a hairline and a pool of light under each planted foot
      const y = pose.ground - 0.004;
      g.strokeStyle = css(S.C.mid, 0.16); g.lineWidth = px;
      g.beginPath(); g.moveTo(-0.6, y); g.lineTo(0.6, y); g.stroke();
      g.fillStyle = css(S.C.trail, 0.10);
      for (const f of pose.feet) {
        const h = clamp(1 - (f[1] - pose.ground) / 0.04, 0, 1);
        for (const r of [0.10, 0.06, 0.03]) {
          g.beginPath(); g.ellipse(f[0], y, r * h + 1e-4, r * 0.10 * h + 1e-5, 0, 0, TAU); g.fill();
        }
      }
    },
  };

  // -------------------------------------------------- morphology: medusa
  // A bell with paired tentacles. Curvature travels down each tentacle with
  // a delay, so every push of a coordinate becomes a wave.
  const medusa = {
    label: 'medusa',
    centre: [0, -0.07],
    size: 1.0,
    ghosts: 8,
    pose(traj, t, S) {
      const Q = (i, d) => soft(traj.at(i, t - (d || 0)), 1.5);
      const ten = S.ten;
      const cx = 0.11 * Q(0, 0.05), cy = 0.19 + 0.035 * Q(13, 0.1) - 0.04 * Q(2, 0.12);
      const tilt = 0.30 * Q(1);
      const open = soft(Q(2), 0.9);
      const a = 0.17 * (1 + 0.30 * open) * (1 - 0.28 * ten);
      const b = 0.135 * (1 - 0.22 * open) * (1 + 0.22 * ten);
      const ct = Math.cos(tilt), st = Math.sin(tilt);
      const P = (x, y) => [cx + x * ct + y * st, cy - x * st + y * ct];
      const dome = [], N = 40;
      for (let i = 0; i <= N; i++) {
        const ph = lerp(-PI / 2, PI / 2, i / N);
        const lip = 1 + 0.10 * Math.pow(Math.abs(Math.sin(ph)), 6) * (1 + open);
        dome.push(P(a * Math.sin(ph) * lip, b * Math.pow(Math.cos(ph), 0.72)));
      }
      const under = [];
      for (let i = N; i >= 0; i--) {
        const ph = lerp(-PI / 2, PI / 2, i / N);
        under.push(P(a * Math.sin(ph) * 1.02, -b * 0.20 * Math.cos(ph) * (1 - 0.5 * open)));
      }
      const inner = [];
      for (let i = 0; i <= N; i++) {
        const ph = lerp(-PI / 2, PI / 2, i / N);
        inner.push(P(a * 0.80 * Math.sin(ph), b * (0.70 * Math.pow(Math.cos(ph), 0.8) - 0.06)));
      }
      const fills = [
        { pts: dome.concat(under), tone: 'mid', a: 0.13, ghost: true },
        { pts: inner, tone: 'mid', a: 0.12 },
      ];
      const ribbons = [], tips = [];
      // rim, underside and meridians (a hemisphere's, seen side-on)
      ribbons.push({ pts: dome, wf: (u) => 0.0022 + 0.0032 * Math.sin(PI * u), ghost: false });
      ribbons.push({ pts: under.slice().reverse(), wf: () => 0.0020, ghost: false, a0: 0.8 });
      for (const m of [-0.86, -0.6, -0.31, 0, 0.31, 0.6, 0.86]) {
        const rib = [];
        for (let i = 0; i <= 12; i++) {
          const v = (i / 12) * PI / 2;
          rib.push(P(a * m * Math.sin(v), b * Math.pow(Math.cos(v), 0.72) * (1 - 0.02 * i / 12)));
        }
        ribbons.push({ pts: rib, wf: () => 0.0009, ghost: false, a0: 0.3, a1: 0.3 });
      }
      // tentacles: five pairs on coordinates 3..12 (symmetric, antisymmetric)
      const LAG = 0.55;
      for (let j = 0; j < 5; j++) {
        const fr = (j + 0.5) / 5;
        for (const s of [-1, 1]) {
          const base = P(s * a * (0.22 + 0.80 * fr), -b * 0.10 * (1 - fr));
          const len = (0.36 + 0.10 * Math.sin(2.4 * j + 1)) * (1 + 0.10 * ten);
          const a0 = tilt + PI - s * (0.10 + 0.42 * fr) * (1 + 0.55 * open) * (1 - 0.75 * ten);
          let acc = 0;
          const n = 26, pts = chain(base[0], base[1], len, n, (u) => {
            const d = u * LAG;
            const k = Q(3 + 2 * j, d) + s * 0.55 * Q(4 + 2 * j, d);
            acc += -s * 4.6 * k * (0.35 + u) * (1 - 0.45 * ten) / n;
            return a0 + acc;
          });
          ribbons.push({ pts, wf: (u) => (0.0034 + 0.0012 * Math.cos(1.9 * j)) * Math.pow(1 - u, 0.7) * (0.5 + 0.5 * smooth(u * 6)) + 0.0009, a0: 0.9 });
          tips.push([pts[n][0], pts[n][1], 0.18]);
        }
      }
      // two oral arms: thicker, slower, driven by the bell itself
      for (const s of [-1, 1]) {
        let acc = 0;
        const n = 22, base = P(s * a * 0.07, -b * 0.12);
        const pts = chain(base[0], base[1], 0.27, n, (u) => {
          const d = 0.1 + u * 0.8;
          acc += (1.6 * Q(0, d) + s * 1.3 * Q(2, d) * (1 - ten)) * (0.3 + u) / n;
          return tilt + PI - s * 0.06 + acc + s * 0.22 * Math.sin(7 * u + 2.2 * Q(1, d));
        });
        ribbons.push({ pts, wf: (u) => 0.012 * Math.pow(Math.sin(PI * clamp(0.08 + 0.9 * u, 0, 1)), 0.7) * (1 - 0.5 * u) + 0.0012, a0: 0.75 });
      }
      return { ribbons, fills, tips, blobs: [] };
    },
  };

  // --------------------------------------------------- morphology: curve
  // A closed bilateral curve r(theta) = R exp(sum of harmonics). Its trail
  // is itself: earlier shapes recede toward the centre like growth rings.
  const curve = {
    label: 'curve',
    centre: [0, 0],
    RINGS: 34,
    shape(traj, tt, scale, twist) {
      const Q = (i) => soft(traj.at(i, tt), 1.5);
      const K = [2, 3, 4, 5, 6, 7], c = [0.62, 0.55, 0.42, 0.34, 0.26, 0.20];
      const q = []; for (let i = 0; i < 13; i++) q.push(Q(i));
      const rot = 0.25 * q[9] + twist, N = 300, pts = [];
      const ox = 0.06 * q[11] * scale;
      for (let n = 0; n < N; n++) {
        const th = (n / N) * TAU;
        let s = 0.30 * q[10] * Math.cos(th);
        for (let k = 0; k < 6; k++) s += c[k] * q[k] * Math.cos(K[k] * th);
        s += 0.16 * (q[6] * Math.sin(th) + q[7] * Math.sin(2 * th) + q[8] * Math.sin(3 * th));
        s += 0.07 * q[12] * Math.cos(11 * th);
        const r = 0.225 * scale * Math.exp(soft(s, 1.0));
        pts.push([ox + r * Math.sin(th + rot), r * Math.cos(th + rot)]);
      }
      return pts;
    },
    draw(g, traj, t, S, px) {
      const J = this.RINGS;
      const gap = S.trailGap * 0.45, step = 0.027 * (1 - 0.85 * S.ten);
      const tw = 0.025 * soft(traj.at(12, t), 1.5);
      g.lineJoin = 'round';
      // release: the shape itself leaves the body, once
      if (S.rel > 0.02) {
        const pts = this.shape(traj, t - S.relAge, 1 + 2.2 * Math.pow(S.relAge / 1.5, 0.6), 0);
        linePath(g, pts, true);
        g.strokeStyle = css(S.C.core, 0.6 * S.rel); g.lineWidth = px * (1 + 2 * S.rel); g.stroke();
      }
      for (let j = J; j >= 1; j--) {
        const u = 1 - j / (J + 1);
        const pts = this.shape(traj, t - j * gap, Math.max(0.04, 1 - step * j), tw * j);
        linePath(g, pts, true);
        g.strokeStyle = css(mix(S.C.deep, S.C.trail, u), (0.06 + 0.60 * Math.pow(u, 1.6)) * (0.6 + 0.4 * S.glow));
        g.lineWidth = px * (0.6 + 0.8 * u);
        g.stroke();
      }
      const front = this.shape(traj, t, 1, 0);
      linePath(g, front, true);
      g.strokeStyle = css(S.C.core, 1); g.lineWidth = px * 2.4; g.stroke();
    },
    ownRelease: true,
  };

  const MORPHS = { figure, medusa, curve };

  // ------------------------------------------------------------ renderer
  // Per frame, at full resolution: the body layer is drawn once and blitted
  // twice. Everything soft (ambient light, bloom, vignette) is composed on a
  // quarter-resolution canvas and upscaled, which is where the blur is cheap.
  const DIV = 4;
  class Renderer {
    constructor(canvas) {
      this.canvas = canvas;
      this.ctx = canvas.getContext('2d', { alpha: false });
      this.layer = document.createElement('canvas');
      this.lctx = this.layer.getContext('2d');
      this.small = document.createElement('canvas'); // body, downsampled
      this.sctx = this.small.getContext('2d');
      this.soft = document.createElement('canvas'); // background + bloom + vignette
      this.fctx = this.soft.getContext('2d', { alpha: false });
      this.insetBottom = 0; // canvas pixels at the bottom kept clear of the body (for controls)
    }
    render(traj, t, morphName) {
      const cv = this.canvas, W = cv.width, H = cv.height, g = this.ctx;
      const w = Math.ceil(W / DIV), h = Math.ceil(H / DIV);
      if (this.layer.width !== W || this.layer.height !== H) {
        this.layer.width = W; this.layer.height = H;
        this.small.width = this.soft.width = w; this.small.height = this.soft.height = h;
      }
      const morph = MORPHS[morphName] || figure;
      const S = common(traj, t);
      // B: the side of the square the body is laid out in (fits portrait too)
      const Hb = H - this.insetBottom;
      const B = Math.min(Hb, W / 1.15);
      const U = B * S.scale * (morph.size || 1), px = (B / 720) / U;
      const ox = W / 2 + morph.centre[0] * B, oy = Hb / 2 - morph.centre[1] * B;

      // 1. the body and its trails, on a transparent layer
      const L = this.lctx;
      L.setTransform(1, 0, 0, 1, 0, 0);
      L.globalCompositeOperation = 'source-over';
      L.clearRect(0, 0, W, H);
      L.setTransform(U, 0, 0, -U, ox, oy);
      L.globalCompositeOperation = 'lighter';
      let anchor = [0, 0];
      if (morph.draw) {
        morph.draw(L, traj, t, S, px);
      } else {
        const poses = [];
        // fewer samples cover the same span of time with wider gaps
        const n = morph.ghosts || GHOSTS, gap = S.trailGap * GHOSTS / n;
        for (let k = 0; k <= n; k++) poses.push(morph.pose(traj, t - k * gap, S));
        if (morph.backdrop) morph.backdrop(L, S, poses[0], px);
        drawGhosts(L, S, poses, px, Math.sqrt(GHOSTS / n));
        L.globalCompositeOperation = 'source-over';
        drawPose(L, S, poses[0]);
        const r0 = poses[0].ribbons[morph.anchorRibbon || 0].pts;
        anchor = r0[r0.length >> 1];
      }
      const bx = ox + anchor[0] * U, by = oy - anchor[1] * U;
      // release: one thin ring leaving the body as tension lets go
      if (S.rel > 0.02 && !morph.ownRelease) {
        const rr = B * (0.10 + 0.50 * Math.pow(clamp(S.relAge / 2.2, 0, 1), 0.6));
        L.setTransform(1, 0, 0, 1, 0, 0);
        L.globalCompositeOperation = 'lighter';
        L.strokeStyle = css(S.C.core, 0.38 * S.rel * Math.pow(clamp(1 - S.relAge / 2.0, 0, 1), 1.5));
        L.lineWidth = Math.max(1, (B / 720) * (1 + 1.5 * S.rel));
        L.beginPath(); L.arc(bx, by, rr, 0, TAU); L.stroke();
      }

      // 2. quarter resolution: ambient light, bloom, vignette
      const s = this.sctx, f = this.fctx, k = B / 720 / DIV;
      s.globalCompositeOperation = 'copy';
      s.imageSmoothingQuality = 'medium';
      s.drawImage(this.layer, 0, 0, w, h);
      f.globalCompositeOperation = 'source-over';
      f.globalAlpha = 1;
      f.filter = 'none';
      f.fillStyle = '#06070b';
      f.fillRect(0, 0, w, h);
      const sx = bx / DIV, sy = by / DIV;
      const rad = (B / DIV) * (0.62 - 0.22 * S.ten + 0.25 * S.rel);
      const bg = f.createRadialGradient(sx, sy, 0, sx, sy, rad);
      const amb = 0.10 + 0.10 * S.glow + 0.25 * S.rel + 0.10 * S.ten;
      bg.addColorStop(0, css(S.C.deep, amb));
      bg.addColorStop(0.5, css(S.C.deep, amb * 0.35));
      bg.addColorStop(1, css(S.C.deep, 0));
      f.fillStyle = bg;
      f.fillRect(0, 0, w, h);
      f.globalCompositeOperation = 'lighter';
      f.globalAlpha = Math.min(1, 0.55 * (0.45 + 0.75 * S.glow) + 0.5 * S.rel + 0.3 * S.ten);
      f.filter = `blur(${(26 * k * (1 - 0.45 * S.ten)).toFixed(2)}px)`;
      f.drawImage(this.small, 0, 0);
      f.filter = 'none';
      // tight glow: the quarter-res body, upscaled, is its own few-pixel blur
      f.globalAlpha = Math.min(1, 0.6 + 0.3 * S.ten);
      f.drawImage(this.small, 0, 0);
      f.globalAlpha = 1;
      f.globalCompositeOperation = 'source-over';
      const R = Math.hypot(w, h) / 2;
      const vg = f.createRadialGradient(w / 2, h / 2, R * (0.45 - 0.15 * S.ten), w / 2, h / 2, R * 1.05);
      vg.addColorStop(0, 'rgba(0,0,0,0)');
      vg.addColorStop(1, `rgba(0,0,0,${(0.6 + 0.3 * S.ten).toFixed(3)})`);
      f.fillStyle = vg;
      f.fillRect(0, 0, w, h);

      // 3. full resolution: the soft field upscaled, then the sharp body
      g.setTransform(1, 0, 0, 1, 0, 0);
      g.imageSmoothingQuality = 'medium';
      g.globalAlpha = 1;
      g.globalCompositeOperation = 'copy';
      g.drawImage(this.soft, 0, 0, W, H);
      g.globalCompositeOperation = 'source-over';
      g.drawImage(this.layer, 0, 0);
      return S;
    }
  }

  window.Body = { Trajectory, Renderer, MORPHS, morphNames: Object.keys(MORPHS) };
})();
