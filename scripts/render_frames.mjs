#!/usr/bin/env node
// Headless captures of the body viewer through window.renderAt(t).
//
//   node scripts/render_frames.mjs sheet --traj NAME --morph figure -o sheet.png
//        [--n 12] [--cols 4] [--from S --to S | --times a,b,c]
//   node scripts/render_frames.mjs strip --traj NAME --morph figure --at 54.6 -o drop.png
//        [--before 3] [--after 2] [--fps 10] [--cols 10] [--aspect 1.2]
//   node scripts/render_frames.mjs video --traj NAME --morph figure --from 44 --to 64 -o demo.mp4
//        [--fps 30] [--size 1280x720] [--no-audio]
//
// sheet: N frames spread over the track (or at --times), with timestamps.
// strip: consecutive frames at --fps around --at, one second per row by
//        default, so motion can be judged from stills. Cells are cropped to
//        --aspect around the centre.
// video: frames piped to ffmpeg, muxed with the trajectory's audio.
import { createRequire } from 'node:module';
import { createServer } from 'node:http';
import { readFile, mkdir, writeFile } from 'node:fs/promises';
import { spawn } from 'node:child_process';
import { dirname, extname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const { chromium } = require('playwright');
const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const VIEWER = join(ROOT, 'viewer');

function parseArgs(argv) {
  const out = { _: [] };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '-o') out.o = argv[++i];
    else if (a.startsWith('--no-')) out[a.slice(5)] = false;
    else if (a.startsWith('--')) out[a.slice(2)] = argv[i + 1] === undefined || argv[i + 1].startsWith('--') ? true : argv[++i];
    else out._.push(a);
  }
  return out;
}

const MIME = { '.html': 'text/html', '.js': 'text/javascript', '.json': 'application/json', '.mp3': 'audio/mpeg' };
function serve(dir) {
  return new Promise((res) => {
    const srv = createServer(async (req, rsp) => {
      try {
        const p = resolve(dir, '.' + decodeURIComponent(new URL(req.url, 'http://x').pathname));
        if (!p.startsWith(dir)) throw new Error('outside root');
        const body = await readFile(p.endsWith('/') || p === dir ? join(p, 'index.html') : p);
        rsp.writeHead(200, { 'content-type': MIME[extname(p)] || 'application/octet-stream' });
        rsp.end(body);
      } catch (e) {
        rsp.writeHead(404); rsp.end();
      }
    }).listen(0, '127.0.0.1', () => res(srv));
  });
}

async function openViewer(browser, port, { traj, morph, w, h }) {
  const page = await browser.newPage({ viewport: { width: w, height: h } });
  page.on('pageerror', (e) => { console.error('page error:', e.message); process.exitCode = 1; });
  const q = new URLSearchParams({ traj, morph, w, h, bare: 1, noaudio: 1 });
  await page.goto(`http://127.0.0.1:${port}/index.html?${q}`);
  await page.evaluate(() => window.viewerReady);
  const info = await page.evaluate(() => window.trajInfo());
  if (!info) throw new Error(`trajectory "${traj}" not found in viewer/data (run python -m jammer.traj)`);
  return { page, info };
}

const grab = (page, t, type = 'image/png') =>
  page.evaluate(([t, type]) => { window.renderAt(t); return document.getElementById('c').toDataURL(type, 0.92); }, [t, type]);

const clock = (t) => `${Math.floor(t / 60)}:${(t % 60).toFixed(1).padStart(4, '0')}`;

// Lay captured frames out in a grid on a second page and screenshot it.
async function compose(browser, cells, { cols, cellW, aspect, title, out, rowLabels }) {
  const cellH = Math.round(cellW / aspect);
  const html = `<!doctype html><meta charset="utf-8"><style>
    body{margin:0;background:#06070b;font:11px ui-monospace,Menlo,Consolas,monospace;color:#8791a8}
    #g{display:grid;grid-template-columns:repeat(${cols},${cellW}px);width:${cols * cellW}px}
    .c{position:relative;width:${cellW}px;height:${cellH}px;overflow:hidden;box-sizing:border-box;border:1px solid #0d0f16}
    .c img{position:absolute;height:100%;left:50%;top:0;transform:translateX(-50%)}
    .c span{position:absolute;left:5px;top:4px;text-shadow:0 0 3px #000}
    .c.mark{border-color:#c9773e}.c.mark span{color:#f0a468}
    h1{font:inherit;margin:0;padding:6px 8px;color:#6b7388}
  </style><div id="w" style="width:${cols * cellW}px"><h1>${title}</h1><div id="g">${cells
    .map((c) => `<div class="c${c.mark ? ' mark' : ''}"><img src="${c.url}"><span>${c.label}</span></div>`)
    .join('')}</div></div>`;
  const page = await browser.newPage({ viewport: { width: cols * cellW, height: 600 } });
  await page.setContent(html);
  await page.evaluate(() => Promise.all([...document.images].map((i) => i.decode())));
  await mkdir(dirname(resolve(out)), { recursive: true });
  await page.locator('#w').screenshot({ path: out });
  await page.close();
  console.log(`wrote ${out}`);
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const mode = args._[0];
  if (!['sheet', 'strip', 'video'].includes(mode) || !args.traj || !args.o) {
    console.error((await readFile(fileURLToPath(import.meta.url), 'utf8')).split('\n').slice(1, 16).map((l) => l.slice(3)).join('\n'));
    process.exit(2);
  }
  const morph = args.morph || 'figure';
  const [w, h] = (args.size || '1280x720').split('x').map(Number);
  const srv = await serve(VIEWER);
  const browser = await chromium.launch();
  try {
    const { page, info } = await openViewer(browser, srv.address().port, { traj: args.traj, morph, w, h });
    const nearDrop = (t, tol) => info.drops.some((d) => Math.abs(t - d) <= tol);

    if (mode === 'sheet') {
      let times;
      if (args.times) times = String(args.times).split(',').map(Number);
      else {
        const n = +args.n || 12, a = +args.from || 0, b = args.to ? +args.to : info.duration;
        times = Array.from({ length: n }, (_, i) => a + ((i + 0.5) / n) * (b - a));
      }
      const cells = [];
      for (const t of times) cells.push({ url: await grab(page, t), label: clock(t), mark: nearDrop(t, 0.5) });
      const cols = +args.cols || 4;
      await compose(browser, cells, {
        cols, cellW: Math.floor(1600 / cols), aspect: w / h, out: args.o,
        title: `${info.name} · ${morph} · ${times.length} frames`,
      });
    } else if (mode === 'strip') {
      const at = +args.at, before = args.before === undefined ? 3 : +args.before, after = args.after === undefined ? 2 : +args.after;
      const fps = +args.fps || 10, n = Math.round((before + after) * fps);
      const cells = [];
      for (let i = 0; i < n; i++) {
        const dt = -before + i / fps, t = at + dt;
        cells.push({ url: await grab(page, t), label: `${dt >= 0 ? '+' : '−'}${Math.abs(dt).toFixed(1)}`, mark: nearDrop(t, 0.5 / fps) });
      }
      const cols = +args.cols || fps;
      await compose(browser, cells, {
        cols, cellW: Math.floor(1600 / cols), aspect: +args.aspect || 1.2, out: args.o,
        title: `${info.name} · ${morph} · ${fps} fps around ${clock(at)} (seconds relative; one row = ${(cols / fps).toFixed(0)} s)`,
      });
    } else {
      const from = +args.from || 0, to = args.to ? +args.to : Math.min(from + 20, info.duration);
      const fps = +args.fps || 30, n = Math.round((to - from) * fps);
      const header = JSON.parse(await readFile(join(VIEWER, 'data', `${args.traj}.json`), 'utf8'));
      const ff = ['-y', '-loglevel', 'error', '-f', 'image2pipe', '-framerate', String(fps), '-c:v', 'mjpeg', '-i', '-'];
      const withAudio = args.audio !== false && header.audio;
      if (withAudio) ff.push('-ss', String(from), '-t', String(to - from), '-i', join(VIEWER, 'data', header.audio));
      ff.push('-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '17', '-preset', 'medium', '-r', String(fps));
      if (withAudio) ff.push('-c:a', 'aac', '-b:a', '192k', '-shortest');
      ff.push('-movflags', '+faststart', args.o);
      await mkdir(dirname(resolve(args.o)), { recursive: true });
      const proc = spawn('ffmpeg', ff, { stdio: ['pipe', 'inherit', 'inherit'] });
      const done = new Promise((res, rej) => proc.on('close', (c) => (c === 0 ? res() : rej(new Error(`ffmpeg exited ${c}`)))));
      for (let i = 0; i < n; i++) {
        const url = await grab(page, from + i / fps, 'image/jpeg');
        const buf = Buffer.from(url.slice(url.indexOf(',') + 1), 'base64');
        if (!proc.stdin.write(buf)) await new Promise((r) => proc.stdin.once('drain', r));
        if (i % 100 === 0) process.stderr.write(`\rframe ${i}/${n}`);
      }
      proc.stdin.end();
      await done;
      process.stderr.write('\n');
      console.log(`wrote ${args.o}`);
    }
  } finally {
    await browser.close();
    srv.close();
  }
}

main().catch((e) => { console.error(e.message || e); process.exit(1); });
