// Viewer shell: loads data/<name>.json + .bin (+ audio), keeps the picture
// locked to audio.currentTime, and exposes a deterministic frame hook:
//
//   await window.viewerReady
//   window.setMorph('figure' | 'medusa' | 'curve')
//   window.renderAt(seconds)
//
// URL parameters: traj, morph, t (start time), w, h (canvas size), bare=1.
(function () {
  'use strict';
  const $ = (id) => document.getElementById(id);
  const params = new URLSearchParams(location.search);
  const canvas = $('c');
  canvas.width = +params.get('w') || 1280;
  canvas.height = +params.get('h') || 720;
  if (params.get('bare')) document.body.classList.add('bare');

  const renderer = new Body.Renderer(canvas);
  const audio = new Audio();
  audio.preload = 'auto';
  let traj = null;
  let morph = Body.morphNames.includes(params.get('morph')) ? params.get('morph') : Body.morphNames[0];
  let hasAudio = false;
  // Fallback clock when there is no audio.
  let clockT = +params.get('t') || 0, clockAt = 0, clockRun = false;

  const now = () => {
    if (hasAudio) return audio.currentTime;
    return clockRun ? Math.min(clockT + (performance.now() - clockAt) / 1000, traj ? traj.duration : 0) : clockT;
  };
  const playing = () => (hasAudio ? !audio.paused : clockRun);
  function seek(t) {
    t = Math.max(0, Math.min(t, traj ? traj.duration : 0));
    if (hasAudio) audio.currentTime = t;
    clockT = t; clockAt = performance.now();
    draw(t);
  }
  function toggle() {
    if (!traj) return;
    if (hasAudio) { if (audio.paused) audio.play(); else audio.pause(); }
    else { clockT = now(); clockAt = performance.now(); clockRun = !clockRun; }
    $('play').textContent = playing() ? 'pause' : 'play';
  }
  const fmt = (t) => `${Math.floor(t / 60)}:${(t % 60).toFixed(1).padStart(4, '0')}`;

  function draw(t) {
    if (!traj) return;
    // the picture runs audio_lag_s behind the audio clock so the two align
    renderer.render(traj, t - traj.lag, morph);
    $('fill').style.width = `${(100 * t) / traj.duration}%`;
    $('time').textContent = `${fmt(t)} / ${fmt(traj.duration)}`;
  }
  function loop() {
    if (playing()) draw(now());
    requestAnimationFrame(loop);
  }

  async function load(name) {
    const base = `data/${name}`;
    const header = await (await fetch(`${base}.json`)).json();
    const buf = await (await fetch(`data/${header.bin || name + '.bin'}`)).arrayBuffer();
    traj = new Body.Trajectory(header, buf);
    hasAudio = false;
    audio.pause();
    if (header.audio && !params.get('noaudio')) {
      await new Promise((res) => {
        audio.oncanplay = () => { hasAudio = true; res(); };
        audio.onerror = () => res();
        audio.src = `data/${header.audio}`;
        setTimeout(res, 4000);
      });
    }
    document.querySelectorAll('.drop').forEach((e) => e.remove());
    for (const d of traj.drops) {
      const m = document.createElement('div');
      m.className = 'drop';
      m.style.left = `${(100 * d) / traj.duration}%`;
      $('scrubwrap').appendChild(m);
    }
    $('msg').textContent = '';
    $('play').textContent = 'play';
    seek(+params.get('t') || 0);
  }

  // ---- controls
  for (const m of Body.morphNames) $('morph').add(new Option(m, m));
  $('morph').value = morph;
  $('morph').onchange = () => { morph = $('morph').value; draw(now()); };
  $('play').onclick = toggle;
  $('traj').onchange = () => load($('traj').value);
  let dragging = false;
  const scrubTo = (e) => {
    const r = $('scrubwrap').getBoundingClientRect();
    seek(((e.clientX - r.left) / r.width) * traj.duration);
  };
  $('scrubwrap').onpointerdown = (e) => { dragging = true; $('scrubwrap').setPointerCapture(e.pointerId); scrubTo(e); };
  $('scrubwrap').onpointermove = (e) => { if (dragging) scrubTo(e); };
  $('scrubwrap').onpointerup = () => { dragging = false; };
  window.addEventListener('keydown', (e) => {
    if (e.target.tagName === 'SELECT') return;
    if (e.code === 'Space') { e.preventDefault(); toggle(); }
    else if (e.code === 'ArrowLeft') seek(now() - (e.shiftKey ? 30 : 5));
    else if (e.code === 'ArrowRight') seek(now() + (e.shiftKey ? 30 : 5));
    else if (e.key >= '1' && e.key <= String(Body.morphNames.length)) {
      morph = Body.morphNames[+e.key - 1]; $('morph').value = morph; draw(now());
    }
  });

  // ---- headless hooks
  window.setMorph = (m) => { if (Body.MORPHS[m]) { morph = m; $('morph').value = m; } };
  window.renderAt = (t) => { clockT = t; draw(t); };
  window.trajInfo = () => (traj ? { name: traj.name, duration: traj.duration, drops: traj.drops } : null);

  window.viewerReady = (async () => {
    let names = [];
    try { names = await (await fetch('data/index.json')).json(); } catch (e) { /* no index */ }
    const want = params.get('traj') || names[0];
    if (want && !names.includes(want)) names.unshift(want);
    for (const n of names) $('traj').add(new Option(n, n));
    if (!want) {
      $('msg').textContent = 'no trajectory.\npython -m jammer.traj <traj.npz> -o viewer/data/<name> --audio <file>';
      return;
    }
    $('traj').value = want;
    try { await load(want); } catch (e) { $('msg').textContent = `could not load data/${want}: ${e.message}`; throw e; }
    requestAnimationFrame(loop);
  })();
})();
