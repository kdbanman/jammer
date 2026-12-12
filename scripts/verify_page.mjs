#!/usr/bin/env node
// Checks a page built by scripts/build_page.py in headless chromium:
// no console errors, no network requests beyond the file itself, renderAt
// draws, nothing plays before a click, and a click makes time advance.
// Also reports the per-frame render cost.
//
//   node scripts/verify_page.mjs out/e3/page/NAME.html [--size 1280x720]
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const require = createRequire(import.meta.url);
const { chromium } = require('playwright');

const file = process.argv[2];
if (!file) { console.error('usage: verify_page.mjs page.html [--size WxH]'); process.exit(2); }
const si = process.argv.indexOf('--size');
const [w, h] = (si > 0 ? process.argv[si + 1] : '1280x720').split('x').map(Number);
const url = pathToFileURL(resolve(file)).href;

const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: w, height: h } });
const errors = [], requests = [];
page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
page.on('pageerror', (e) => errors.push(String(e)));
page.on('request', (r) => { if (r.url() !== url && !r.url().startsWith('blob:')) requests.push(r.url()); });

const checks = [];
const check = (name, ok, note = '') => { checks.push(ok); console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}${note ? ' — ' + note : ''}`); };
// mean brightness of the centre of the canvas
const lit = () => page.evaluate(() => {
  const c = document.getElementById('c'), g = c.getContext('2d');
  const d = g.getImageData(c.width / 4, c.height / 4, c.width / 2, c.height / 2).data;
  let s = 0; for (let i = 0; i < d.length; i += 16) s += d[i] + d[i + 1] + d[i + 2];
  return s / (d.length / 16) / 3;
});

await page.goto(url);
await page.evaluate(() => window.viewerReady);
const size = await page.evaluate(() => [document.getElementById('c').width, document.getElementById('c').height]);
check('page loads', true, `canvas ${size.join('x')}`);
const dur = await page.evaluate(() => window.trajInfo().duration);
await page.evaluate((t) => window.renderAt(t), Math.min(30, dur / 2));
const b1 = await lit();
check('renderAt draws', b1 > 1.5, `mean centre brightness ${b1.toFixed(1)}/255`);
for (const m of ['medusa', 'figure']) {
  const ms = await page.evaluate(([m, t0]) => {
    window.setMorph(m);
    const g = document.getElementById('c').getContext('2d');
    const t = performance.now();
    for (let i = 0; i < 120; i++) { window.renderAt(t0 + i / 60); g.getImageData(0, 0, 1, 1); }
    return (performance.now() - t) / 120;
  }, [m, Math.min(30, dur / 2)]);
  console.log(`     ${m}: ${ms.toFixed(1)} ms/frame at ${size.join('x')} (headless, software raster)`);
}
await page.evaluate(() => window.renderAt(0));
await page.waitForTimeout(700);
const idle = await page.evaluate(() => window.currentTime());
check('silent until clicked', idle === 0, `t=${idle.toFixed(2)} after 0.7 s`);
await page.click('#start');
await page.waitForTimeout(1500);
const t1 = await page.evaluate(() => window.currentTime());
check('play advances time', t1 > 0.8 && t1 < 2.5, `t=${t1.toFixed(2)} s after 1.5 s`);
await page.click('#play');
await page.waitForTimeout(300);
const t2 = await page.evaluate(() => window.currentTime());
await page.waitForTimeout(400);
const t3 = await page.evaluate(() => window.currentTime());
check('pause holds time', Math.abs(t3 - t2) < 0.02, `t=${t3.toFixed(2)}`);
await page.click('#morphs button:nth-child(2)');
check('morphology toggle', await page.evaluate(() => document.querySelector('#morphs button:nth-child(2)').getAttribute('aria-pressed') === 'true'));
await page.setViewportSize({ width: 360, height: 640 });
await page.waitForTimeout(200);
const fits = await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth
  && [...document.querySelectorAll('#ui *')].every((e) => e.getBoundingClientRect().right <= window.innerWidth + 0.5));
check('fits a 360 px wide screen', fits);
if (process.argv.includes('--shot')) await page.screenshot({ path: process.argv[process.argv.indexOf('--shot') + 1] });
check('no console errors', errors.length === 0, errors.slice(0, 3).join(' | '));
check('no network requests', requests.length === 0, requests.slice(0, 3).join(' | '));
await browser.close();
process.exit(checks.every(Boolean) ? 0 : 1);
