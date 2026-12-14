// SoccerMap web player. Reads MENU (web/data/goals.js) and, for the chosen goal, D (goal_N.js),
// both written by src/export_web.py. D has one entry per video frame, so everything on screen is
// looked up by the frame the video is showing.
'use strict';
const $ = id => document.getElementById(id);
const W = 1920, H = 1080, CONTROLS_H = 40;
const A = '#f4f6f8', B = '#3f86ff', B_TEXT = '#7db0ff', MUTED = '#9aa7ba', FONT = "'Barlow Condensed', sans-serif";
const video = $('video'), stage = $('stage');
let D, wanted, scale = 1, frame = 0, showRings = true;
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

// ---------- movable, resizable panels: [x, y, width, height] in stage pixels ----------
const DEFAULT = {
  'p-score': [24, 24, 470, 56], 'p-event': [24, 90, 220, 40],
  'p-possession': [24, 696, 348, 160], 'p-control': [388, 696, 348, 160], 'p-stats': [752, 696, 348, 160],
  'p-momentum': [24, 872, 1076, 152], 'p-pitch': [1116, 526, 780, 498],
  'p-player': [1556, 24, 340, 486],
};
const KEEP_SHAPE = new Set(['p-score', 'p-event', 'p-pitch', 'p-player']);
const STORE = 'soccermap-layout';
let layout = structuredClone(DEFAULT), topmost = 1;
try { layout = { ...layout, ...JSON.parse(localStorage.getItem(STORE) || '{}') } } catch { /* private mode */ }
const saveLayout = () => { try { localStorage.setItem(STORE, JSON.stringify(layout)) } catch { /* private mode */ } };

function place(id) {
  const [x, y, w, h] = layout[id], d = DEFAULT[id], st = $(id).style;
  st.left = x + 'px'; st.top = y + 'px'; st.width = w + 'px'; st.height = h + 'px';
  st.setProperty('--s', Math.min(w / d[2], h / d[3]));
}

function makeMovable(id) {
  const el = $(id), d = DEFAULT[id];
  el.append(Object.assign(document.createElement('div'), { className: 'grip', title: 'Drag to resize' }));
  place(id);
  el.onpointerdown = down => {
    if (down.target.closest('button')) return;
    const resizing = down.target.className === 'grip', [x, y, w, h] = layout[id];
    const maxW = W - x, maxH = H - CONTROLS_H - y;
    el.setPointerCapture(down.pointerId);
    el.classList.add('active');
    el.style.zIndex = ++topmost;
    let moved = false;
    el.onpointermove = e => {
      moved ||= Math.hypot(e.clientX - down.clientX, e.clientY - down.clientY) > 4;
      if (!moved) return;
      const dx = (e.clientX - down.clientX) / scale, dy = (e.clientY - down.clientY) / scale;
      if (!resizing) {
        layout[id] = [clamp(x + dx, 0, W - w), clamp(y + dy, 0, H - CONTROLS_H - h), w, h];
      } else if (KEEP_SHAPE.has(id)) {
        const k = clamp(Math.max((w + dx) / d[2], (h + dy) / d[3]), .6, Math.min(maxW / d[2], maxH / d[3]));
        layout[id] = [x, y, d[2] * k, d[3] * k];
      } else {
        layout[id] = [x, y, clamp(w + dx, d[2] * .6, maxW), clamp(h + dy, d[3] * .6, maxH)];
      }
      place(id);
      drawAll();
    };
    el.onpointerup = el.onpointercancel = e => {
      el.onpointermove = el.onpointerup = el.onpointercancel = null;
      el.classList.remove('active');
      saveLayout();
      if (id === 'p-pitch' && !moved && !resizing && e.type === 'pointerup') clickPitch(e);
    };
  };
}

function fit() {
  scale = Math.min(innerWidth / W, innerHeight / H);
  stage.style.transform = `scale(${scale}) translate(-50%, -50%)`;
  if (D) drawAll();
}

// ---------- drawing ----------
// Context sized to the real pixels on screen; returns [context, width, height, panel scale].
function canvas(id) {
  const c = $(id), w = c.clientWidth, h = c.clientHeight, k = Math.max(1, scale * devicePixelRatio);
  const pw = Math.round(w * k), ph = Math.round(h * k);
  if (c.width !== pw || c.height !== ph) { c.width = pw; c.height = ph }
  const g = c.getContext('2d');
  g.setTransform(k, 0, 0, k, 0, 0);
  g.clearRect(0, 0, w, h);
  return [g, w, h, +getComputedStyle(c).getPropertyValue('--s') || 1];
}
const line = (g, x1, y1, x2, y2) => { g.beginPath(); g.moveTo(x1, y1); g.lineTo(x2, y2); g.stroke() };
const disc = (g, x, y, r, fill) => { g.beginPath(); g.arc(x, y, r, 0, 7); g.fillStyle = fill; g.fill(); g.stroke() };

function drawRings() {
  const g = $('rings').getContext('2d');
  g.setTransform(1, 0, 0, 1, 0, 0);
  g.clearRect(0, 0, W, H);
  if (!showRings) return;
  for (const [isA, , , , u, v, ux, vx, uy, vy, who] of D.players[frame]) {
    if (u < -80 || u > W + 80) continue;
    const c = isChosen(who) ? '255,206,40' : isA ? '255,255,255' : '70,140,255';
    g.save(); g.transform(ux, vx, uy, vy, u, v); g.beginPath(); g.arc(0, 0, .8, 0, 7); g.restore();  // 0.8 m circle
    g.fillStyle = `rgba(${c},.16)`; g.fill();
    g.strokeStyle = `rgba(${c},.28)`; g.lineWidth = 7; g.stroke();
    g.strokeStyle = `rgba(${c},.95)`; g.lineWidth = 2.5; g.stroke();
  }
}

function hull(points) {
  const p = [...points].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const half = q => {
    const r = [];
    for (const c of q) {
      while (r.length > 1 && (r.at(-1)[0] - r.at(-2)[0]) * (c[1] - r.at(-2)[1]) <= (r.at(-1)[1] - r.at(-2)[1]) * (c[0] - r.at(-2)[0])) r.pop();
      r.push(c);
    }
    r.pop();
    return r;
  };
  return half(p).concat(half(p.reverse()));
}

// Who is nearest to each half metre of the pitch, as a small image stretched over it.
const CELLS_X = 210, CELLS_Y = 136;
const controlMap = Object.assign(document.createElement('canvas'), { width: CELLS_X, height: CELLS_Y });
const mapCtx = controlMap.getContext('2d'), mapPx = mapCtx.createImageData(CELLS_X, CELLS_Y);
function fillControlMap(players) {
  for (let j = 0, i = 0; j < CELLS_Y; j++) for (let q = 0; q < CELLS_X; q++, i += 4) {
    const x = (q + .5) / 2 - 52.5, y = (j + .5) / 2 - 34;
    let best = Infinity, isA = 0;
    for (const p of players) { const d = (p.x - x) ** 2 + (p.y - y) ** 2; if (d < best) { best = d; isA = p.isA } }
    const stripe = (q / 21 | 0) % 2 * 5;
    const c = isA ? [184 - stripe, 196 - stripe, 194 - stripe] : [24, 74 - stripe, 168 - stripe];
    mapPx.data.set([...c, 218], i);
  }
  mapCtx.putImageData(mapPx, 0, 0);
}

// Where the pitch sits in its canvas of w x h: [left edge, top edge, pixels per metre]
const pitchBox = (w, h) => { const k = 636 / 748 * w / 105; return [(w - 105 * k) / 2, (h - 68 * k) / 2, k] };
const onPitch = ([isA, keeper, x, y, , , , , , , who]) => ({ isA, keeper, who, x: clamp(x, -52.5, 52.5), y: clamp(y, -34, 34) });
function drawPitch() {
  const [g, w, h] = canvas('pitch'), s = w / 748;
  const [side, top, k] = pitchBox(w, h), length = 105 * k, width = 68 * k;
  const X = x => side + (x + 52.5) * k, Y = y => top + (y + 34) * k;
  const players = D.players[frame].map(onPitch);
  fillControlMap(players);
  g.drawImage(controlMap, X(-52.5), Y(-34), length, width);

  g.strokeStyle = 'rgba(12,20,30,.55)'; g.lineWidth = 1.4 * s;
  const rect = (x1, y1, x2, y2) => g.strokeRect(X(x1), Y(y1), (x2 - x1) * k, (y2 - y1) * k);
  rect(-52.5, -34, 52.5, 34);
  rect(-52.5, -20.16, -36, 20.16); rect(36, -20.16, 52.5, 20.16);
  rect(-52.5, -9.16, -47, 9.16); rect(47, -9.16, 52.5, 9.16);
  line(g, X(0), Y(-34), X(0), Y(34));
  g.beginPath(); g.arc(X(0), Y(0), 9.15 * k, 0, 7); g.stroke();

  g.textAlign = 'center'; g.textBaseline = 'middle';
  for (const team of 'AB') {
    const a = team === 'A', colour = a ? A : B, text = a ? A : B_TEXT;
    const outfield = players.filter(p => !!p.isA === a && !p.keeper).map(p => [p.x, p.y]);
    g.beginPath();
    for (const p of hull(outfield)) g.lineTo(X(p[0]), Y(p[1]));
    g.closePath();
    g.fillStyle = a ? 'rgba(255,255,255,.12)' : 'rgba(63,134,255,.12)'; g.fill();
    g.strokeStyle = a ? '#46525f' : B; g.lineWidth = 2.2 * s; g.lineJoin = 'round'; g.stroke();

    // line height, measured from the team's own goal
    const metres = D.line[team][frame], lx = X(D.leftTeam === team ? metres - 52.5 : 52.5 - metres);
    g.setLineDash([8 * s, 6 * s]);
    for (const [c, lw] of [['rgba(8,14,22,.75)', 5], [text, 2.6]]) { g.strokeStyle = c; g.lineWidth = lw * s; line(g, lx, Y(-34), lx, Y(34)) }
    g.setLineDash([]);
    g.font = `700 ${17 * s}px ${FONT}`;
    const label = `LINE ${metres.toFixed(0)} m`, tw = g.measureText(label).width + 16 * s;
    const ty = a ? top / 2 : h - top / 2, tx = clamp(lx, X(-52.5) + tw / 2, X(52.5) - tw / 2);
    g.fillStyle = colour; g.beginPath(); g.roundRect(tx - tw / 2, ty - 11 * s, tw, 22 * s, 5 * s); g.fill();
    g.fillStyle = a ? '#0b121c' : '#fff'; g.fillText(label, tx, ty + s);

    // width bracket: A on the left, B on the right
    const ys = outfield.map(p => p[1]), y1 = Y(Math.min(...ys)), y2 = Y(Math.max(...ys));
    const bx = a ? side - 9 * s : w - side + 9 * s, nx = a ? side - 32 * s : w - side + 32 * s;
    g.strokeStyle = text; g.lineWidth = 2 * s;
    line(g, bx, y1, bx, y2); line(g, bx - 4 * s, y1, bx + 4 * s, y1); line(g, bx - 4 * s, y2, bx + 4 * s, y2);
    g.fillStyle = text; g.font = `700 ${28 * s}px ${FONT}`; g.fillText(D.width[team][frame].toFixed(0), nx, (y1 + y2) / 2 - 9 * s);
    g.fillStyle = '#d6deea'; g.font = `500 ${14 * s}px ${FONT}`; g.fillText('m wide', nx, (y1 + y2) / 2 + 11 * s);
  }

  g.lineWidth = 3 * s;
  for (let i = 1; i <= D.trail; i++) {
    const p = D.ball[frame + i - 1], q = D.ball[frame + i];
    g.strokeStyle = `rgba(255,206,40,${i / (D.trail + 3)})`;
    line(g, X(p[0]), Y(p[1]), X(q[0]), Y(q[1]));
  }
  g.strokeStyle = '#08101a'; g.lineWidth = 2 * s;
  for (const p of players) disc(g, X(p.x), Y(p.y), 7.5 * s, p.isA ? A : B);
  const own = players.find(p => isChosen(p.who));
  if (own) { g.strokeStyle = '#ffce28'; g.lineWidth = 3 * s; g.beginPath(); g.arc(X(own.x), Y(own.y), 11 * s, 0, 7); g.stroke(); g.strokeStyle = '#08101a'; g.lineWidth = 2 * s }
  const ball = D.ball[frame + D.trail];
  disc(g, X(ball[0]), Y(ball[1]), 5.5 * s, '#ffce28');
}

// Team A's share over the last few seconds. The scale fits the window (its ends are printed at
// the right), but never zooms in further than MIN_SPAN points.
const MIN_SPAN = 14;
function drawControl() {
  const [g, full, h, s] = canvas('control'), w = full * .85, n = D.controlWindow;
  const v = D.control.slice(frame, frame + n + 1), lo = Math.min(...v), hi = Math.max(...v);
  const mid = (lo + hi) / 2, half = Math.max(MIN_SPAN, hi - lo) / 2, pad = 9 * s;
  const Y = p => pad + (h - 2 * pad) * (mid + half - p) / (2 * half);
  g.fillStyle = 'rgba(63,134,255,.45)'; g.fillRect(0, 0, w, h);
  g.beginPath(); g.moveTo(0, h); v.forEach((p, i) => g.lineTo(w * i / n, Y(p))); g.lineTo(w, h);
  g.fillStyle = 'rgba(244,246,248,.88)'; g.fill();
  if (Y(50) > 0 && Y(50) < h) {
    g.strokeStyle = 'rgba(125,145,170,.8)'; g.lineWidth = 1; g.setLineDash([4 * s, 4 * s]); line(g, 0, Y(50), w, Y(50)); g.setLineDash([]);
  }
  g.font = `500 ${13 * s}px ${FONT}`; g.fillStyle = MUTED; g.textAlign = 'right'; g.textBaseline = 'middle';
  for (const p of [mid + half, mid - half]) g.fillText(Math.round(p) + '%', full - 5 * s, Y(p));
  g.strokeStyle = '#07101c'; g.lineWidth = 2 * s; disc(g, w, Y(v.at(-1)), 5 * s, '#fff');
}

// Whole match up to now: above the line = A on top, below = B.
function drawMomentum() {
  const [g, w, h, s] = canvas('momentum'), L = 12 * s, R = w - 12 * s, axis = 17 * s, mid = (h - axis) / 2, amp = mid - 7 * s;
  const ht = D.halfTimeMin, total = ht + 47, X = m => L + (R - L) * m / total, Y = v => mid - v * amp;
  g.font = `500 ${14 * s}px ${FONT}`; g.textAlign = 'center'; g.textBaseline = 'middle';
  const ticks = [["0'", 0], ["15'", 15], ["30'", 30], ['HT', ht], ["60'", ht + 15], ["75'", ht + 30], ["90'", ht + 45]];
  for (const [label, m] of ticks) {
    g.strokeStyle = label === 'HT' ? 'rgba(255,255,255,.35)' : 'rgba(255,255,255,.09)'; g.lineWidth = 1;
    line(g, X(m), 0, X(m), h - axis);
    g.fillStyle = MUTED; g.fillText(label, X(m) + (m ? 0 : 4 * s), h - axis / 2);
  }
  const now = ht + (D.start + frame) / D.fps / 60, at = now * D.momentumPerMin, i = Math.floor(at);
  const M = D.momentum, last = M[i] + ((M[i + 1] ?? M[i]) - M[i]) * (at - i);
  const points = [...M.slice(0, i + 1).map((v, j) => [X(j / D.momentumPerMin), Y(v)]), [X(now), Y(last)]];
  for (const up of [true, false]) {
    g.save(); g.beginPath(); g.rect(0, up ? 0 : mid, w, mid); g.clip();
    g.beginPath(); g.moveTo(X(0), mid); points.forEach(p => g.lineTo(...p)); g.lineTo(X(now), mid);
    g.fillStyle = up ? 'rgba(244,246,248,.2)' : 'rgba(63,134,255,.3)'; g.fill();
    g.beginPath(); points.forEach(p => g.lineTo(...p));
    g.strokeStyle = up ? A : '#5a98ff'; g.lineWidth = 2.4 * s; g.lineJoin = 'round'; g.stroke();
    g.restore();
  }
  g.strokeStyle = 'rgba(255,255,255,.4)'; g.lineWidth = 1; g.setLineDash([4, 4]); line(g, L, mid, R, mid); g.setLineDash([]);
  g.strokeStyle = '#fff'; g.lineWidth = 1 * s; disc(g, X(now), Y(last), 2.5 * s, last > 0 ? A : B);
}

// ---------- player card ----------
let chosen = null, map = 'heat', heat = null;   // chosen: a player_id
const isChosen = who => D.cards[who].id === chosen;
// Same order as CARD in src/export_web.py: name, unit, decimals, factor
const FACTS = [['Distance', 'km', 2, .001], ['Top speed', 'km/h', 1, 3.6], ['Passes', '', 0, 1], ['Pass accuracy', '%', 0, 1], ['Shots', '', 0, 1], ['xT added', '', 2, 1], ['Tackles', '', 0, 1], ['Blocks', '', 0, 1], ['Presses', '', 0, 1]];
$('card-stats').innerHTML = FACTS.map(([name]) => `<div><b></b><span>${name}</span></div>`).join('');

function choose(id) {
  chosen = id;
  $('p-player').hidden = id === null;
  if (id !== null) $('p-player').style.zIndex = ++topmost;
  drawRings(); drawPitch(); drawCard();
}
// Choose the player nearest to a click, if closer than limit. distance takes a row of D.players.
function chooseNearest(distance, limit) {
  const best = D.players[frame].map(p => [distance(p), p[10]]).sort((a, b) => a[0] - b[0])[0];
  if (best && best[0] < limit) choose(D.cards[best[1]].id);
}
function clickPitch(e) {
  const r = $('pitch').getBoundingClientRect(), [side, top, k] = pitchBox(r.width, r.height);
  const x = (e.clientX - r.left - side) / k - 52.5, y = (e.clientY - r.top - top) / k - 34;
  chooseNearest(row => { const p = onPitch(row); return Math.hypot(p.x - x, p.y - y) }, 3);   // metres
}
function clickFootage(e) {
  const r = video.getBoundingClientRect(), x = (e.clientX - r.left) / scale, y = (e.clientY - r.top) / scale;
  // Distance in body widths to a line from the feet to 1.8 m above them; ux = pixels per metre there
  chooseNearest(([, , , , u, v, ux]) => Math.hypot(x - u, y - clamp(y, v - 1.8 * ux, v)) / ux, 1);
}

// Frames spent in each cell up to now. Kept between calls, and recounted after a jump back.
function heatNow(i) {
  if (!heat || heat.data !== D || heat.i !== i || heat.next > frame + 1) heat = { data: D, i, next: 0, cells: [...D.cards[i].heat] };
  const [nx, ny] = D.heatCells;
  for (; heat.next <= frame; heat.next++) {
    const p = D.players[heat.next].find(p => p[10] === i);
    if (!p) continue;
    const flip = (D.leftTeam === 'A') === !!p[0] ? 1 : -1;   // counted as if attacking to the right
    const cell = (m, size, n) => clamp(Math.trunc((m * flip / size + .5) * n), 0, n - 1);
    heat.cells[cell(p[3], 68, ny) * nx + cell(p[2], 105, nx)]++;
  }
  return heat.cells;
}
const heatMap = Object.assign(document.createElement('canvas'), { width: 1, height: 1 });
function drawHeat(g, i, w, h) {
  const [nx, ny] = D.heatCells, cells = heatNow(i), at = (x, y) => cells[clamp(y, 0, ny - 1) * nx + clamp(x, 0, nx - 1)];
  const soft = cells.map((_, c) => {   // each cell blended with its neighbours
    let sum = 0;
    for (const a of [-1, 0, 1]) for (const b of [-1, 0, 1]) sum += at(c % nx + a, (c / nx | 0) + b) * (2 - Math.abs(a)) * (2 - Math.abs(b));
    return sum;
  });
  const most = Math.max(...soft, 1);
  heatMap.width = nx; heatMap.height = ny;
  const m = heatMap.getContext('2d'), px = m.createImageData(nx, ny);
  soft.forEach((v, c) => { const t = v / most; px.data.set([255, 90 + 150 * t, 30 + 60 * t, 235 * Math.sqrt(t)], c * 4) });
  m.putImageData(px, 0, 0);
  g.imageSmoothingQuality = 'high';
  g.drawImage(heatMap, 0, 0, w, h);
}
function drawPasses(g, i, k, s) {
  for (const [from, x, y, x2, y2, done] of D.cards[i].passes) {
    if (from > frame) continue;
    const [a, b, c, d] = [(x + 52.5) * k, (y + 34) * k, (x2 + 52.5) * k, (y2 + 34) * k], angle = Math.atan2(d - b, c - a);
    g.strokeStyle = done ? '#ffce28' : 'rgba(255,255,255,.38)'; g.lineWidth = (done ? 1.6 : 1.2) * s;
    line(g, a, b, c, d);
    for (const turn of [2.6, -2.6]) line(g, c, d, c + 5 * s * Math.cos(angle + turn), d + 5 * s * Math.sin(angle + turn));
  }
}
function drawCard() {
  const i = D.cards.findIndex(c => c.id === chosen);
  if (i < 0) return;
  const card = D.cards[i], now = card.stats[Math.floor(frame / D.fps)];
  const isA = D.players.find(row => row.some(p => p[10] === i)).find(p => p[10] === i)[0];
  $('card-mark').style.background = isA ? A : B;
  $('card-name').textContent = `TEAM ${isA ? 'A' : 'B'} · PLAYER ${chosen}`;
  FACTS.forEach(([, unit, digits, factor], f) => {
    const v = now && now[f];
    $('card-stats').children[f].firstChild.innerHTML = v == null ? '–' : (v * factor).toFixed(digits) + `<small>${unit}</small>`;
  });
  for (const t of ['heat', 'passes']) $('tab-' + t).setAttribute('aria-pressed', map === t);
  const right = (D.leftTeam === 'A') === !!isA;   // which way the team attacks in this half
  $('card-way').textContent = right ? 'attacking →' : '← attacking';
  const [g, w, h, s] = canvas('card-map'), k = Math.min(w / 105, h / 68), W2 = 105 * k, H2 = 68 * k;
  g.translate((w - W2) / 2, (h - H2) / 2);
  if (!right) { g.translate(W2, H2); g.rotate(Math.PI) }   // the data attacks right: turn it to match the main pitch
  g.fillStyle = 'rgba(255,255,255,.05)'; g.fillRect(0, 0, W2, H2);
  if (map === 'heat') drawHeat(g, i, W2, H2);
  g.strokeStyle = 'rgba(255,255,255,.35)'; g.lineWidth = 1;
  for (const [x, y, a, b] of [[0, 0, 105, 68], [0, 13.84, 16.5, 40.32], [88.5, 13.84, 16.5, 40.32]]) g.strokeRect(x * k, y * k, a * k, b * k);
  line(g, W2 / 2, 0, W2 / 2, H2);
  g.beginPath(); g.arc(W2 / 2, H2 / 2, 9.15 * k, 0, 7); g.stroke();
  if (map === 'passes') drawPasses(g, i, k, s);
}

// ---------- numbers and words ----------
const EVENT_NAMES = { DRIVE: 'Carry', 'BALL PLAYER BLOCK': 'Block', 'PLAYER SUCCESSFUL TACKLE': 'Tackle' };
const STATS = [['Shots', 'shots', ''], ['Shots on target', 'on_target', ''], ['Passes', 'passes', ''], ['Pass accuracy', 'pass_accuracy', '%']];
for (const [name] of STATS) $('stats').insertAdjacentHTML('beforeend', `<div><b></b><span>${name}</span><b class="team-b"></b></div>`);

function percentages(id, shareA) {
  const a = Math.round(shareA);
  $(id + '-a').innerHTML = a + '<small>%</small>';
  $(id + '-b').innerHTML = 100 - a + '<small>%</small>';
}

function drawText() {
  percentages('poss', D.possession[frame]);
  $('poss-bar').style.width = D.possession[frame] + '%';
  percentages('ctrl', D.control[frame + D.controlWindow]);
  for (const t of 'AB') $('xt-' + t.toLowerCase()).textContent = D.xt[t][frame].toFixed(2);
  const held = D.held[frame];
  $('holder').textContent = held ? `Team ${held} has the ball` : 'Ball out of play';
  $('holder-dot').style.background = held === 'A' ? A : held ? B : '#7c8798';
  STATS.forEach(([, key, unit], i) => {
    const cells = $('stats').children[i].children;
    cells[0].textContent = D.stats.A[key][frame].toFixed(0) + unit;
    cells[2].textContent = D.stats.B[key][frame].toFixed(0) + unit;
  });
  $('score').textContent = `${D.stats.A.goals[frame]} – ${D.stats.B.goals[frame]}`;
  const t = Math.floor((D.start + frame - 1) / D.fps), two = n => String(n).padStart(2, '0');
  $('clock').textContent = `${D.half === 1 ? '1st' : '2nd'} half  ${two(Math.floor(t / 60))}:${two(t % 60)}`;

  const [label, team] = D.events[frame], known = label !== 'OUT';  // the dataset's team is unreliable for OUT
  $('event-name').textContent = EVENT_NAMES[label] || label[0] + label.slice(1).toLowerCase();
  $('event-team').textContent = known ? 'Team ' + team : '';
  $('event-team').style.color = team === 'A' ? A : B_TEXT;
  $('event-mark').style.background = !known ? '#7c8798' : team === 'A' ? A : B;
}

// ---------- playback ----------
const TEXT_EVERY = 5;   // frames between text updates while playing, so digits stay readable
let textAt = -TEXT_EVERY;
function drawAll() { drawRings(); drawPitch(); drawControl(); drawMomentum(); drawText(); drawTime(); drawCard() }
function drawTime() {
  $('time').textContent = `${(frame / D.fps).toFixed(1)} / ${(D.n / D.fps).toFixed(1)} s`;
  $('seek').value = frame;
}
function show(seconds) {
  const f = clamp(Math.round(seconds * D.fps), 0, D.n - 1);
  if (f === frame) return;
  frame = f;
  drawRings(); drawPitch(); drawControl();
  if (Math.abs(f - textAt) >= TEXT_EVERY || video.paused) { textAt = f; drawText(); drawTime(); drawMomentum(); drawCard() }
}
function togglePlay() { video.paused ? video.play() : video.pause() }

// ---------- goal menu ----------
const clockAt = f => { const t = Math.floor((f - 1) / MENU.fps); return [t / 60 | 0, t % 60].map(n => String(n).padStart(2, '0')).join(':') };
function chooseGoal(n) {
  wanted = n;
  $('goal').value = n;
  const script = Object.assign(document.createElement('script'), { src: `data/goal_${n}.js` });  // calls setData
  script.onload = () => script.remove();
  document.head.append(script);
}
// Data and footage change together. A slow script for a goal no longer wanted is ignored.
function setData(n, data) {
  if (n !== wanted) return;
  D = data;
  frame = 0;
  textAt = -TEXT_EVERY;
  $('sample').hidden = !D.momentumIsSample;
  $('seek').max = D.n - 1;
  video.src = `data/goal_${n}.mp4`;   // autoplay starts it
  if (!D.cards.some(c => c.id === chosen)) { chosen = null; $('p-player').hidden = true }
  drawAll();
}

function start() {
  Object.keys(DEFAULT).forEach(makeMovable);
  for (const g of MENU.goals) {
    const name = `Goal ${g.n} · Team ${g.team} · ${g.half === 1 ? '1st' : '2nd'} half ${clockAt(g.frame)} · ${g.score.join('–')}`;
    $('goal').add(new Option(name, g.n));
  }
  $('goal').onchange = e => { chooseGoal(+e.target.value); e.target.blur() };   // blur: Space plays/pauses again
  $('seek').oninput = e => { video.currentTime = (+e.target.value + .5) / D.fps };
  $('play').onclick = togglePlay;
  video.onclick = e => { if (D) clickFootage(e) };
  $('card-close').onclick = () => choose(null);
  for (const t of ['heat', 'passes']) $('tab-' + t).onclick = () => { map = t; drawCard() };
  video.onplay = video.onpause = () => { $('play').textContent = video.paused ? 'Play' : 'Pause' };
  $('play').textContent = video.paused ? 'Play' : 'Pause';
  onkeydown = e => {
    if (e.code === 'Escape' && chosen !== null) choose(null);
    if (e.code === 'Space' && !['BUTTON', 'SELECT'].includes(e.target.tagName)) { e.preventDefault(); togglePlay() }
  };
  $('toggle-rings').onclick = () => { showRings = !showRings; $('toggle-rings').textContent = showRings ? 'Hide rings' : 'Show rings'; if (D) drawRings() };
  $('reset').onclick = () => { layout = structuredClone(DEFAULT); Object.keys(DEFAULT).forEach(place); saveLayout(); if (D) drawAll() };
  // mediaTime is the timestamp of the frame actually on screen, so overlays cannot drift
  const onFrame = (_, meta) => { if (D) show(meta.mediaTime); video.requestVideoFrameCallback(onFrame) };
  video.requestVideoFrameCallback(onFrame);
  onresize = fit;
  fit();
  document.fonts.ready.then(() => { if (D) drawAll() });
  chooseGoal((MENU.goals.find(g => g.n === MENU.default) || MENU.goals[0]).n);
}
if (typeof MENU === 'undefined' || !MENU.goals.length) { stage.hidden = true; stage.style.display = 'none'; $('missing').hidden = false } else start();
