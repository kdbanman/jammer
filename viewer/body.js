// Fixed renderer for the E3 body: trajectory q[T,16] -> screen.
//
// Everything drawn at time t is a pure function of the trajectory up to t
// (trails are re-derived from trajectory history, never from old pixels), so
// any frame can be rendered in isolation.
//
// Coordinates 0-12 are shape DOFs, 13 breath/scale, 14 glow, 15 hue.
// aux "tension" in [0,1], if present, contracts the body, shortens its
// trails and warms its colour.
(function () {
  'use strict';
  const PI = Math.PI, TAU = 2 * PI;
  const clamp = (x, a, b) => (x < a ? a : x > b ? b : x);
  const lerp = (a, b, u) => a + (b - a) * u;
  const smooth = (u) => { u = clamp(u, 0, 1); return u * u * (3 - 2 * u); };
  // Soft limit so out-of-range coordinates bend the pose instead of breaking it.
  const soft = (x, lim) => lim * Math.tanh(x / lim);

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
      this.drops = header.drops || [];
    }
    // Coordinate i at time t (seconds), linearly interpolated, clamped at the ends.
    at(i, t) {
      const f = clamp(t * this.fps, 0, this.T - 1);
      const a = Math.floor(f), b = Math.min(a + 1, this.T - 1), u = f - a;
      return this.q[a * this.D + i] * (1 - u) + this.q[b * this.D + i] * u;
    }
    auxAt(name, t) {
      const x = this.aux[name];
      if (!x) return 0;
      const f = clamp(t * this.fps, 0, this.T - 1);
      const a = Math.floor(f), b = Math.min(a + 1, this.T - 1), u = f - a;
      return x[a] * (1 - u) + x[b] * u;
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
  function common(traj, t) {
    const ten = clamp(traj.auxAt('tension', t), 0, 1);
    // Release: how far tension has fallen in the last ~1.5 s, fading out.
    let rel = 0, relAge = 0;
    for (let k = 1; k <= 30; k++) {
      const d = k * 0.05;
      const r = (clamp(traj.auxAt('tension', t - d), 0, 1) - ten) * Math.exp(-d / 0.55);
      if (t - d >= 0 && r > rel) { rel = r; relAge = d; }
    }
    const breath = soft(traj.at(13, t), 1.5);
    const glow = clamp(0.5 + 0.5 * soft(traj.at(14, t), 1.3), 0, 1.15);
    const hueQ = soft(traj.at(15, t), 1.2);
    const hue = 204 + 40 * hueQ; // teal .. indigo
    const warm = Math.pow(ten, 1.4);
    const ember = hsl(24, 0.95, 0.56), hot = [1.0, 0.93, 0.82];
    const C = {
      core: mix(mix(hsl(hue, 0.30, 0.90), hot, warm), [1, 1, 1], 0.5 * rel),
      mid: mix(hsl(hue, 0.62, 0.66), hsl(30, 0.95, 0.64), warm),
      trail: mix(hsl(hue + 14, 0.78, 0.56), ember, warm),
      deep: mix(hsl(hue + 26, 0.70, 0.34), hsl(8, 0.85, 0.34), warm),
    };
    return {
      t, ten, rel, relAge, breath, glow, hue, warm, C,
      scale: (1 + 0.07 * breath) * (1 - 0.20 * ten) * (1 + 0.10 * rel),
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
  function linePath(g, pts, closed) {
    g.beginPath();
    g.moveTo(pts[0][0], pts[0][1]);
    for (let i = 1; i < pts.length; i++) g.lineTo(pts[i][0], pts[i][1]);
    if (closed) g.closePath();
  }

  // ------------------------------------------------------- shared drawing
  // A pose is {ribbons:[{pts, wf, tone}], fills:[{pts, tone, a}], blobs:[{x,y,rx,ry,rot}],
  // tips:[[x,y]...]}. Trails are the same pose evaluated at earlier times.
  const GHOSTS = 14;

  function drawGhosts(g, S, poses, px) {
    g.lineCap = 'round'; g.lineJoin = 'round';
    for (let k = poses.length - 1; k >= 1; k--) {
      const u = 1 - k / poses.length;
      const a = 0.50 * u * u * (0.55 + 0.45 * S.glow);
      g.strokeStyle = css(mix(S.C.deep, S.C.trail, u), a);
      g.lineWidth = px * 1.5;
      for (const r of poses[k].ribbons) { if (r.ghost === false) continue; linePath(g, r.pts); g.stroke(); }
      for (const f of poses[k].fills || []) { if (f.ghost) { linePath(g, f.pts, true); g.stroke(); } }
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
  const figure = {
    label: 'figure',
    centre: [0, 0.0],
    size: 1.0,
    pose(traj, t, S) {
      const Q = (i, d) => soft(traj.at(i, t - (d || 0)), 1.5);
      const LAG = 0.16;
      const tw = Math.cos(0.95 * Q(12)); // twist about the vertical axis
      const lean = 0.52 * Q(1), curl = 0.55 * Q(2);
      const spine = chain(0.13 * Q(0), 0, 0.235, 12, (u) =>
        0.35 * lean + 0.52 * Q(1, u * LAG) * u + 0.55 * Q(2, u * LAG) * u * u * 1.2);
      const top = spine[12], sh = spine[10];
      const sa = 0.35 * lean + 0.52 * Q(1, LAG) + curl; // spine tip heading
      const ax = Math.cos(sa), ay = -Math.sin(sa); // across-shoulder direction
      const ribbons = [], tips = [];
      // torso: a leaf, widest at the shoulders, turning edge-on with twist
      const girth = 0.45 + 0.55 * Math.abs(tw);
      ribbons.push({ pts: spine, wf: (u) => (0.004 + 0.012 * smooth(u * 5) + 0.019 * Math.pow(Math.sin(PI * clamp(0.10 + 0.72 * u, 0, 1)), 1.6) * smooth(u * 2.2 + 0.25)) * girth * (1 - 0.72 * smooth((u - 0.80) / 0.2)) + 0.002 });
      // head: continues the spine, tilting a beat late
      const ha = sa + 0.55 * Q(11, 0.06);
      const hx = top[0] + 0.030 * Math.sin(ha), hy = top[1] + 0.030 * Math.cos(ha);
      const blobs = [{ x: hx, y: hy, rx: 0.021, ry: 0.029, rot: -ha }];
      // arms: long, whip-like; raise and curl travel outward with a delay
      for (const s of [-1, 1]) {
        const raise = (d) => 1.0 * Q(3, d) + s * 0.6 * Q(4, d);
        const bend = (d) => 1.0 * Q(5, d) + s * 0.65 * Q(6, d);
        const sx = sh[0] + s * 0.020 * tw * ax, sy = sh[1] + s * 0.020 * tw * ay;
        const arm = chain(sx, sy, 0.40, 20, (u) => {
          const d = u * LAG * 2.0;
          return sa + s * (2.0 - 1.35 * raise(d) - 2.3 * bend(d) * u * smooth(u * 1.5));
        });
        ribbons.push({ pts: arm, wf: (u) => 0.0150 * Math.pow(1 - u, 0.9) * (0.55 + 0.45 * smooth(u * 5)) + 0.0010 });
        tips.push(arm[20]);
      }
      // legs: plie bows the knee out and the shin back in, so the body drops
      const feet = [];
      for (const s of [-1, 1]) {
        const splay = (d) => 0.14 + 0.26 * Q(7, d);
        const swing = (d) => 0.58 * Q(8, d);
        const bend = (d) => clamp(0.34 + 0.62 * Q(9, d) + s * 0.62 * Q(10, d), -0.25, 1.4);
        const px = spine[0][0] + s * 0.016 * tw, py = spine[0][1] + 0.01;
        const leg = chain(px, py, 0.37, 20, (u) => {
          const d = u * LAG;
          const th = PI - s * (splay(d) + 0.70 * bend(d)) + swing(d);
          return th + s * 1.45 * bend(d) * smooth((u - 0.22) / 0.5);
        });
        ribbons.push({ pts: leg, wf: (u) => 0.0185 * Math.pow(1 - u, 0.7) * (0.6 + 0.4 * smooth(u * 4)) + 0.0016 });
        feet.push(leg[20]);
      }
      // stand on the lower foot (soft minimum) so weight shifts read
      const k = 40, m = Math.min(feet[0][1], feet[1][1]);
      const lo = m - Math.log(Math.exp(-k * (feet[0][1] - m)) + Math.exp(-k * (feet[1][1] - m))) / k;
      const dy = -0.37 / S.scale - lo;
      for (const r of ribbons) shift(r.pts, 0, dy);
      blobs[0].y += dy;
      tips.push([hx, hy + dy, 0.6]);
      return { ribbons, blobs, tips, feet };
    },
    backdrop(g, S, pose, px) {
      // the floor: a hairline and a pool of light under the standing foot
      const y = -0.37 / S.scale - 0.004;
      const gr = g.createLinearGradient(-0.7, 0, 0.7, 0);
      gr.addColorStop(0, css(S.C.mid, 0)); gr.addColorStop(0.5, css(S.C.mid, 0.30)); gr.addColorStop(1, css(S.C.mid, 0));
      g.strokeStyle = gr; g.lineWidth = px;
      g.beginPath(); g.moveTo(-0.7, y); g.lineTo(0.7, y); g.stroke();
      for (const f of pose.feet) {
        const h = clamp(1 - (f[1] - y) / 0.03, 0, 1);
        const rg = g.createRadialGradient(f[0], y, 0, f[0], y, 0.12);
        rg.addColorStop(0, css(S.C.trail, 0.30 * h)); rg.addColorStop(1, css(S.C.trail, 0));
        g.fillStyle = rg;
        g.save(); g.translate(0, y); g.scale(1, 0.12); g.translate(0, -y);
        g.beginPath(); g.arc(f[0], y, 0.12, 0, TAU); g.fill(); g.restore();
      }
    },
  };

  // -------------------------------------------------- morphology: medusa
  // A bell with paired tentacles. Curvature travels down each tentacle with
  // a delay, so every push of a coordinate becomes a wave.
  const medusa = {
    label: 'medusa',
    centre: [0, -0.02],
    size: 1.1,
    pose(traj, t, S) {
      const Q = (i, d) => soft(traj.at(i, t - (d || 0)), 1.5);
      const ten = S.ten;
      const cx = 0.11 * Q(0, 0.05), cy = 0.19 + 0.035 * Q(13, 0.1) - 0.04 * Q(2, 0.12);
      const tilt = 0.30 * Q(1);
      const open = Q(2);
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
  class Renderer {
    constructor(canvas) {
      this.canvas = canvas;
      this.ctx = canvas.getContext('2d');
      this.layer = document.createElement('canvas');
      this.lctx = this.layer.getContext('2d');
      this.small = [];
    }
    // The body layer, downsampled by `div` and blurred by `radius` (full-res px).
    blurred(slot, div, radius) {
      const W = Math.ceil(this.layer.width / div), H = Math.ceil(this.layer.height / div);
      const c = this.small[slot] || (this.small[slot] = document.createElement('canvas'));
      if (c.width !== W || c.height !== H) { c.width = W; c.height = H; }
      const x = c.getContext('2d');
      x.filter = 'none';
      x.clearRect(0, 0, W, H);
      x.imageSmoothingQuality = 'high';
      x.filter = `blur(${(radius / div).toFixed(2)}px)`;
      x.drawImage(this.layer, 0, 0, W, H);
      return c;
    }
    render(traj, t, morphName) {
      const cv = this.canvas, W = cv.width, H = cv.height, g = this.ctx;
      if (this.layer.width !== W || this.layer.height !== H) { this.layer.width = W; this.layer.height = H; }
      const morph = MORPHS[morphName] || figure;
      const S = common(traj, t);
      const U = H * S.scale * (morph.size || 1), px = 1 / U * (H / 720);
      const ox = W / 2 + morph.centre[0] * H, oy = H / 2 - morph.centre[1] * H;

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
        for (let k = 0; k <= GHOSTS; k++) poses.push(morph.pose(traj, t - k * S.trailGap, S));
        if (morph.backdrop) morph.backdrop(L, S, poses[0], px);
        drawGhosts(L, S, poses, px);
        L.globalCompositeOperation = 'source-over';
        drawPose(L, S, poses[0]);
        const r0 = poses[0].ribbons[0].pts;
        anchor = r0[r0.length >> 1];
      }

      // 2. background: near-black, a breath of light behind the body
      g.setTransform(1, 0, 0, 1, 0, 0);
      g.globalCompositeOperation = 'source-over';
      g.filter = 'none';
      g.fillStyle = '#06070b';
      g.fillRect(0, 0, W, H);
      const bx = ox + anchor[0] * U, by = oy - anchor[1] * U;
      const rad = H * (0.62 - 0.22 * S.ten + 0.25 * S.rel);
      const bg = g.createRadialGradient(bx, by, 0, bx, by, rad);
      const amb = 0.10 + 0.10 * S.glow + 0.25 * S.rel;
      bg.addColorStop(0, css(S.C.deep, amb));
      bg.addColorStop(0.5, css(S.C.deep, amb * 0.35));
      bg.addColorStop(1, css(S.C.deep, 0));
      g.fillStyle = bg;
      g.fillRect(0, 0, W, H);

      // 3. release: one thin ring leaving the body
      if (S.rel > 0.02 && !morph.ownRelease) {
        const rr = H * (0.10 + 0.55 * Math.pow(S.relAge / 1.5, 0.6));
        g.strokeStyle = css(S.C.core, 0.5 * S.rel);
        g.lineWidth = Math.max(1, H / 720 * (1 + 3 * S.rel));
        g.beginPath(); g.arc(bx, by, rr, 0, TAU); g.stroke();
      }

      // 4. bloom + sharp body. Blurs run on downsampled copies: much cheaper,
      // and the upscale only softens them further.
      const k = H / 720;
      g.globalCompositeOperation = 'lighter';
      g.imageSmoothingQuality = 'high';
      g.globalAlpha = 0.55 * (0.45 + 0.75 * S.glow) + 0.5 * S.rel + 0.25 * S.ten;
      g.drawImage(this.blurred(0, 4, 26 * k * (1 - 0.45 * S.ten)), 0, 0, W, H);
      g.globalAlpha = 0.65 + 0.3 * S.ten;
      g.drawImage(this.blurred(1, 2, 5 * k), 0, 0, W, H);
      g.globalAlpha = 1;
      g.globalCompositeOperation = 'source-over';
      g.drawImage(this.layer, 0, 0);

      // 5. vignette, closing in with tension
      const vg = g.createRadialGradient(W / 2, H / 2, H * (0.42 - 0.12 * S.ten), W / 2, H / 2, H * 1.0);
      vg.addColorStop(0, 'rgba(0,0,0,0)');
      vg.addColorStop(1, `rgba(0,0,0,${(0.55 + 0.3 * S.ten).toFixed(3)})`);
      g.fillStyle = vg;
      g.fillRect(0, 0, W, H);
      return S;
    }
  }

  window.Body = { Trajectory, Renderer, MORPHS, morphNames: Object.keys(MORPHS) };
})();
