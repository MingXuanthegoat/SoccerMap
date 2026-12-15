// Record the demo: goal 3's clip in the web player, one exact frame at a time, with player
// cards opened by a drawn mouse pointer, mostly in the first 10 seconds. Needs Node 22+, Chrome and
// ffmpeg, and goal 3's clip.
//
//     node scripts/record_demo.mjs            -> outputs/128057/demo.mp4 (1080p), docs/demo.mp4 (720p, < 10 MB)
//     node scripts/record_demo.mjs 900 1362   -> only these frames, as pictures in outputs/128057/demo_frames
//
// A stopped run continues where it was. Delete demo_frames to start again.
import { spawn, spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, renameSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const CHROME = process.env.CHROME || 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const OUT = resolve('outputs/128057'), FRAMES = join(OUT, 'demo_frames'), WORKERS = 4, FPS = 25, GOAL = 3;
const MOVE = 1.4 * FPS;                                 // frames the pointer takes to reach a click
// Each click: when, where (a player on the footage or the pitch map, or a button) and the card it leaves open.
const CLICKS = [
  [1.6, 'video', 506459, 'heat'], [3.2, 'tab-passes', 506459, 'passes'],
  [5, 'video', 231441, 'passes'], [6.6, 'tab-heat', 231441, 'heat'],
  [8.2, 'pitch', 506465, 'heat'], [9.7, 'tab-passes', 506465, 'passes'],   // plays three passes in the move to the goal
  [54.5, 'card-close', null, 'passes'],
].map(([s, on, id, map]) => ({ at: Math.round(s * FPS), on, id, map }));
const file = f => join(FRAMES, String(f).padStart(5, '0') + '.jpg');
const wait = ms => new Promise(r => setTimeout(r, ms));

// Runs in the page: everything the recording adds on top of the player.
function prepare(CLICKS, MOVE) {
  video.onplay = video.onpause = null;   // or the button turns to "Play"
  video.pause();
  $('play').textContent = 'Pause';
  stage.insertAdjacentHTML('beforeend', `
    <div style="position:absolute;left:512px;top:30px;font:500 18px ${FONT};color:#fff;text-shadow:0 0 4px #000,0 0 4px #000">Footage and tracking: SoccerTrack v2 (CC BY 4.0)</div>
    <svg id="pointer" width="34" height="34" viewBox="0 0 24 24" style="position:absolute;z-index:9999;overflow:visible">
      <circle cx="3" cy="2" r="0" fill="none" stroke="#ffce28" stroke-width="2"/>
      <path d="M3 2v17l4.6-4.4 3 6.9 3-1.3-3-6.8H17z" fill="#fff" stroke="#000" stroke-width="1.2"/></svg>`);
  const middle = id => { const r = $(id).getBoundingClientRect(); return [(r.left + r.right) / 2, (r.top + r.bottom) / 2] };
  for (const c of CLICKS) {   // with the page as it is just before this click
    frame = c.at;
    drawAll();
    if (c.on === 'video' || c.on === 'pitch') {
      const row = D.players[frame].find(p => D.cards[p[10]].id === c.id);
      if (c.on === 'video') [c.x, c.y] = [row[4], row[5] - .9 * row[6]];
      else {
        const r = $('pitch').getBoundingClientRect(), [side, top, k] = pitchBox(r.width, r.height), p = onPitch(row);
        [c.x, c.y] = [r.left + side + (p.x + 52.5) * k, r.top + top + (p.y + 34) * k];
      }
      const hit = document.elementFromPoint(c.x, c.y)?.id;
      (c.on === 'video' ? clickFootage : clickPitch)({ clientX: c.x, clientY: c.y });
      if (hit !== c.on || chosen !== c.id) throw new Error(`click at frame ${c.at} hits ${hit}, player ${chosen}, not ${c.id}`);
    } else [c.x, c.y] = middle(c.on);
    map = c.map;
    choose(c.id);
  }
  frame = 0;
  choose(null);
  drawAll();
  window.act = f => {
    const last = CLICKS.findLast(c => f >= c.at), want = last?.id ?? null;
    map = last?.map ?? 'heat';
    if (chosen !== want) choose(want); else if (want) drawCard();
    let [x, y] = [960, 560];
    for (const { at, x: toX, y: toY } of CLICKS) {
      const t = clamp((f - (at - MOVE)) / (MOVE - 5), 0, 1), ease = t * t * (3 - 2 * t);
      x += (toX - x) * ease; y += (toY - y) * ease;
    }
    const since = Math.min(...CLICKS.map(({ at }) => f >= at ? f - at : Infinity)), p = $('pointer');
    p.style.left = x - 4 + 'px'; p.style.top = y - 3 + 'px';
    p.style.opacity = Math.max(...CLICKS.map(({ at }) => clamp(Math.min((f - at + MOVE + 15) / 15, (at + 30 - f) / 15), 0, 1)));
    p.firstElementChild.setAttribute('r', since < 10 ? 3 + since * 1.6 : 0);
  };
  return CLICKS.map(c => [c.at, c.on, Math.round(c.x), Math.round(c.y)].join(' '));
}

async function record(worker, from, to) {
  const port = 9340 + worker, profile = mkdtempSync(join(tmpdir(), 'soccermap-demo-'));
  const chrome = spawn(CHROME, ['--headless=new', `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`, 'about:blank']);
  try {
    let tab;
    for (let i = 0; i < 60 && !tab; i++) {
      await wait(250);
      try { tab = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find(t => t.type === 'page') } catch { /* not up yet */ }
    }
    if (!tab) throw new Error('Chrome did not start');
    const ws = new WebSocket(tab.webSocketDebuggerUrl), pending = {};
    let n = 0;
    await new Promise(r => { ws.onopen = r });
    ws.onmessage = m => { const d = JSON.parse(m.data); pending[d.id]?.(d.result); delete pending[d.id] };
    const send = (method, params = {}) => new Promise(r => { pending[++n] = r; ws.send(JSON.stringify({ id: n, method, params })) });
    const run = async expression => {
      const r = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
      if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description);
      return r.result.value;
    };
    await send('Emulation.setDeviceMetricsOverride', { width: 1920, height: 1080, deviceScaleFactor: 1, mobile: false });
    await send('Page.navigate', { url: pathToFileURL(resolve('web/index.html')).href });
    for (let i = 0; i < 60 && !await run(`typeof D !== 'undefined' && !!D && video.readyState >= 3`); i++) await wait(250);
    if (await run('wanted') !== GOAL) throw new Error(`the player did not open goal ${GOAL}`);
    await run('document.fonts.ready.then(() => 1)');
    const clicks = await run(`(${prepare})(${JSON.stringify(CLICKS)}, ${MOVE})`);
    if (worker === 0) console.log('clicks (frame, on, x, y):', clicks);
    for (let f = from; f < to; f++) {
      if (existsSync(file(f))) continue;
      for (let tries = 0; ; tries++) {
        await run(`Promise.race([new Promise(r => { video.requestVideoFrameCallback((_, m) => r(m.mediaTime)); video.currentTime = ${(f + .5 + tries / 100) / FPS} }), new Promise(r => setTimeout(r, 4000))])`);
        if (await run('frame') === f && await run('!video.seeking')) break;
        if (tries === 5) throw new Error(`cannot show frame ${f}`);
      }
      await run(`act(${f}); new Promise(r => requestAnimationFrame(() => requestAnimationFrame(() => r(1))))`);
      const { data } = await send('Page.captureScreenshot', { format: 'jpeg', quality: 95 });
      writeFileSync(file(f) + '.part', Buffer.from(data, 'base64'));
      renameSync(file(f) + '.part', file(f));
    }
    ws.close();
  } finally { chrome.kill() }
}

function encode(extra, path) {
  const r = spawnSync('ffmpeg', ['-y', '-loglevel', 'error', '-framerate', FPS, '-i', join(FRAMES, '%05d.jpg'),
    '-c:v', 'libx264', '-preset', 'slow', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', ...extra, path].map(String), { stdio: 'inherit' });
  if (r.status) throw new Error('ffmpeg failed');
}

mkdirSync(FRAMES, { recursive: true });
const [from, to] = process.argv[3] ? process.argv.slice(2, 4).map(Number) : [0, 75 * FPS + 1];
const share = Math.ceil((to - from) / WORKERS);
await Promise.all(Array.from({ length: WORKERS }, (_, w) => record(w, from + w * share, Math.min(to, from + (w + 1) * share))));
console.log(`frames ${from} to ${to - 1} ready`);
if (!process.argv[3]) {
  mkdirSync('docs', { recursive: true });
  encode(['-crf', '23'], join(OUT, 'demo.mp4'));
  const log = join(FRAMES, 'pass'), small = ['-vf', 'scale=1280:-2:flags=lanczos', '-b:v', '980k', '-passlogfile', log];
  encode([...small, '-pass', '1', '-f', 'null'], '-');
  encode([...small, '-pass', '2'], 'docs/demo.mp4');
  console.log('wrote outputs/128057/demo.mp4 and docs/demo.mp4');
}
