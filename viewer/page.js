// Shell for the standalone page (scripts/build_page.py). Everything it needs
// is embedded in the document: no fetches. Playback starts only on a click.
//
//   await window.viewerReady; window.setMorph('medusa'); window.renderAt(seconds)
(function () {
  'use strict';
  const $ = (id) => document.getElementById(id);
  const MORPHS = ['figure', 'medusa'];
  const MAX_PIXELS = 1280 * 720 * 1.25; // drawing-buffer budget; CSS scales it up

  function bytesOf(id) {
    const bin = atob($(id).textContent.trim());
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }

  const params = new URLSearchParams(location.search);
  const canvas = $('c');
  const renderer = new Body.Renderer(canvas);
  const header = JSON.parse($('traj-meta').textContent);
  const traj = new Body.Trajectory(header, bytesOf('traj-bin').buffer);
  $('traj-bin').textContent = '';
  const audio = new Audio();
  audio.preload = 'auto';
  let hasAudio = false;
  let morph = MORPHS[0];
  let shown = 0; // audio-clock time of the frame on screen

  // audio.currentTime advances in steps; extrapolate between them
  let anchorAudio = 0, anchorWall = 0;
  let clockRun = false; // used only if the audio cannot be decoded
  function now() {
    const wall = performance.now() / 1000;
    if (!hasAudio) return clockRun ? Math.min(anchorAudio + wall - anchorWall, traj.duration) : anchorAudio;
    const a = audio.currentTime;
    if (audio.paused) return a;
    if (a !== anchorAudio) { anchorAudio = a; anchorWall = wall; }
    return Math.min(a + Math.min(wall - anchorWall, 0.1), traj.duration);
  }
  const playing = () => (hasAudio ? !audio.paused && !audio.ended : clockRun);

  function fit() {
    const cw = Math.max(1, window.innerWidth), ch = Math.max(1, window.innerHeight);
    let k = Math.min(window.devicePixelRatio || 1, 2);
    k = Math.min(k, Math.sqrt(MAX_PIXELS / (cw * ch)));
    if (params.get('w')) k = +params.get('w') / cw; // fixed drawing-buffer width, for tests
    const w = Math.round(cw * k), h = Math.round(ch * k);
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    // keep the body clear of the controls (minus their fade-in padding)
    renderer.insetBottom = Math.max(0, $('ui').offsetHeight - 24) * k;
  }
  const fmt = (t) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, '0')}`;
  let lastLabel = '';
  function draw(t) {
    shown = t;
    // the picture runs audio_lag_s behind the audio clock so the two align
    renderer.render(traj, t - traj.lag, morph);
    const pct = `${(100 * t) / traj.duration}%`;
    $('fill').style.width = pct;
    $('knob').style.left = pct;
    const label = `${fmt(t)} / ${fmt(traj.duration)}`;
    if (label !== lastLabel) { $('time').textContent = lastLabel = label; }
  }
  function seek(t) {
    t = Math.max(0, Math.min(t, traj.duration));
    if (hasAudio) audio.currentTime = t;
    anchorAudio = t; anchorWall = performance.now() / 1000;
    draw(t);
  }
  function setPlaying(on) {
    if (hasAudio) { if (on) audio.play().catch(() => {}); else audio.pause(); }
    else { anchorAudio = now(); anchorWall = performance.now() / 1000; clockRun = on; }
    $('play').textContent = on ? 'pause' : 'play';
  }
  function loop() {
    if (playing()) draw(now());
    else if ($('play').textContent === 'pause' && (!hasAudio || audio.ended)) $('play').textContent = 'play';
    requestAnimationFrame(loop);
  }

  // ---- controls
  function setMorph(m) {
    if (!MORPHS.includes(m)) return;
    morph = m;
    for (const b of $('morphs').children) b.setAttribute('aria-pressed', String(b.dataset.m === m));
  }
  for (const m of MORPHS) {
    const b = document.createElement('button');
    b.className = 'ctl'; b.textContent = m; b.dataset.m = m;
    b.onclick = () => { setMorph(m); draw(shown); };
    $('morphs').appendChild(b);
  }
  setMorph(morph);
  $('start').onclick = () => { document.body.classList.add('started'); setPlaying(true); };
  $('play').onclick = () => { document.body.classList.add('started'); setPlaying(!playing()); };
  let dragging = false;
  const scrubTo = (e) => {
    const r = $('scrub').getBoundingClientRect();
    seek(((e.clientX - r.left) / r.width) * traj.duration);
  };
  $('scrub').onpointerdown = (e) => { dragging = true; $('scrub').setPointerCapture(e.pointerId); scrubTo(e); };
  $('scrub').onpointermove = (e) => { if (dragging) scrubTo(e); };
  $('scrub').onpointerup = $('scrub').onpointercancel = () => { dragging = false; };
  window.addEventListener('keydown', (e) => {
    if (e.code === 'Space') { e.preventDefault(); if (document.body.classList.contains('started')) setPlaying(!playing()); else $('start').click(); }
    else if (e.code === 'ArrowLeft') seek(now() - 5);
    else if (e.code === 'ArrowRight') seek(now() + 5);
  });
  window.addEventListener('resize', () => { fit(); draw(shown); });

  // ---- hooks for headless checks
  window.setMorph = setMorph;
  window.renderAt = (t) => { anchorAudio = t; anchorWall = performance.now() / 1000; draw(t); };
  window.currentTime = now;
  window.trajInfo = () => ({ name: traj.name, duration: traj.duration, drops: [] });

  window.viewerReady = (async () => {
    fit();
    const node = $('audio-bin');
    if (node.textContent.trim()) {
      const url = URL.createObjectURL(new Blob([bytesOf('audio-bin')], { type: node.dataset.mime || 'audio/mpeg' }));
      node.textContent = '';
      await new Promise((res) => {
        audio.oncanplay = () => { hasAudio = true; res(); };
        audio.onerror = () => res();
        audio.src = url;
        setTimeout(res, 5000);
      });
    }
    draw(+params.get('t') || 0);
    requestAnimationFrame(loop);
  })();
})();
