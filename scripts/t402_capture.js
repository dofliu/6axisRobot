// T402 文件網站的瀏覽器量測與畫面擷取（Playwright，Node 版；由 scripts/t402_media.py 呼叫）。
// 用法：node scripts/t402_capture.js <base_url> <frames_dir> <png_prefix> <out_json>
// 輸出：桌面/手機/深色主題截圖、捲動導覽影格（JPEG＋manifest）、載入量測 JSON。
const { chromium, devices } = require('playwright');
const fs = require('fs');
const path = require('path');

const [base, framesDir, pngPrefix, outJson] = process.argv.slice(2);
const sleep = ms => new Promise(r => setTimeout(r, ms));

async function weigh(page) {
  // 以 Resource Timing 統計已載入的資源（本機 http.server 提供，transferSize 即實際位元組）。
  return page.evaluate(() => {
    const nav = performance.getEntriesByType('navigation')[0];
    const res = performance.getEntriesByType('resource');
    const imgs = res.filter(r => r.initiatorType === 'img');
    return {
      html_bytes: nav.transferSize, dom_content_loaded_ms: nav.domContentLoadedEventEnd,
      load_ms: nav.loadEventEnd, requests: res.length + 1,
      bytes: nav.transferSize + res.reduce((a, r) => a + r.transferSize, 0),
      img_requests: imgs.length, img_bytes: imgs.reduce((a, r) => a + r.transferSize, 0),
    };
  });
}

(async () => {
  fs.mkdirSync(framesDir, { recursive: true });
  const out = { errors: [] };
  const b = await chromium.launch();
  const url = base + 'index.html';

  // 1. 桌面：初始載入量測（lazy 縮圖只載入視窗內者）→ 捲到底後量測
  const ctx = await b.newContext({ viewport: { width: 1280, height: 860 }, deviceScaleFactor: 2 });
  const p = await ctx.newPage();
  p.on('pageerror', e => out.errors.push(String(e)));
  p.on('console', m => { if (m.type() === 'error') out.errors.push(m.text()); });
  await p.goto(url, { waitUntil: 'load' });
  await sleep(500);
  out.desktop_initial = await weigh(p);
  await p.screenshot({ path: pngPrefix + '_desktop.png' });
  const H = await p.evaluate(() => document.documentElement.scrollHeight);
  for (let y = 0; y <= H; y += 600) { await p.evaluate(v => window.scrollTo(0, v), y); await sleep(60); }
  await sleep(800);
  out.desktop_full = await weigh(p);
  out.desktop_scroll = await p.evaluate(() => ({ width: document.documentElement.scrollWidth,
    height: document.documentElement.scrollHeight, inner: window.innerWidth }));
  out.cards = await p.evaluate(() => document.querySelectorAll('.card').length);
  out.imgs_alt = await p.evaluate(() => [...document.images].filter(i => i.alt).length + '/' + document.images.length);
  out.imgs_broken = await p.evaluate(() => [...document.images].filter(i => i.complete && i.naturalWidth === 0).map(i => i.src));
  // 搜尋過濾
  out.search = {};
  for (const q of ['SAC', '碰撞', 'T305', 'pybullet', 'zzzz']) {
    await p.fill('#q', q); await sleep(100);
    out.search[q] = await p.evaluate(() => [...document.querySelectorAll('.card')].filter(c => !c.hidden).map(c => c.id));
  }
  out.search_empty_msg = await p.evaluate(() => getComputedStyle(document.getElementById('empty')).display);
  await p.fill('#q', '');
  // 動畫播放對話框
  await p.evaluate(() => window.scrollTo(0, 0));
  await p.click('#T305b a.thumb');
  await sleep(1500);
  out.dialog = await p.evaluate(() => { const v = document.querySelector('dialog video');
    return { open: document.getElementById('player').open, src: v.currentSrc.split('/').slice(-2).join('/'),
      readyState: v.readyState, paused: v.paused, t: v.currentTime }; });
  await p.keyboard.press('Escape'); await sleep(300);
  out.dialog_closed = await p.evaluate(() => ({ open: document.getElementById('player').open,
    src: document.querySelector('dialog video').getAttribute('src') }));
  await ctx.close();

  // 2. 手機（iPhone 13 原生 DPR）：無水平捲動
  const pc = await b.newContext({ ...devices['iPhone 13'] });
  const ph = await pc.newPage();
  ph.on('pageerror', e => out.errors.push(String(e)));
  await ph.goto(url, { waitUntil: 'load' }); await sleep(500);
  out.phone = await ph.evaluate(() => ({ scrollWidth: document.documentElement.scrollWidth, inner: window.innerWidth,
    height: document.documentElement.scrollHeight }));
  out.phone_initial = await weigh(ph);
  await ph.evaluate(() => document.getElementById('T305b').scrollIntoView()); await sleep(800);
  await ph.screenshot({ path: pngPrefix + '_phone.png' });
  await pc.close();

  // 3. 深色主題
  const dc = await b.newContext({ viewport: { width: 1280, height: 860 }, deviceScaleFactor: 2, colorScheme: 'dark' });
  const dk = await dc.newPage();
  await dk.goto(url, { waitUntil: 'load' });
  await dk.evaluate(() => document.getElementById('phase4').scrollIntoView()); await sleep(1000);
  await dk.screenshot({ path: pngPrefix + '_dark.png' });
  await dc.close();

  // 4. 導覽影片影格（1280×720、DPR 1）：開頭停留 → 逐段捲動 → 搜尋 → 播放對話框
  const vc = await b.newContext({ viewport: { width: 1280, height: 720 }, deviceScaleFactor: 1 });
  const v = await vc.newPage();
  await v.goto(url, { waitUntil: 'load' }); await sleep(600);
  const manifest = []; let n = 0;
  async function shot(hold = 1) {
    const f = path.join(framesDir, `f${String(n++).padStart(4, '0')}.jpg`);
    await v.screenshot({ path: f, type: 'jpeg', quality: 85 });
    manifest.push([path.basename(f), hold]);
  }
  await shot(22);
  const VH = await v.evaluate(() => document.documentElement.scrollHeight - window.innerHeight);
  for (let y = 0; y <= VH; y += 45) {
    await v.evaluate(t => window.scrollTo(0, t), y); await sleep(70);
    const atPhase = await v.evaluate(() => [...document.querySelectorAll('section.phase h2')]
      .some(h => Math.abs(h.getBoundingClientRect().top - 70) < 23));
    await shot(atPhase ? 12 : 1);
  }
  await shot(10);
  await v.evaluate(() => window.scrollTo(0, 0)); await sleep(200);
  for (const s of ['S', 'SA', 'SAC']) { await v.fill('#q', s); await sleep(120); await shot(5); }
  await shot(20);
  await v.fill('#q', 'T305'); await sleep(150); await shot(14);
  await v.click('#T305b a.thumb'); await sleep(400);
  for (let i = 0; i < 40; i++) { await sleep(100); await shot(1); }
  await v.keyboard.press('Escape'); await sleep(200);
  await v.fill('#q', ''); await sleep(150); await shot(10);
  fs.writeFileSync(path.join(framesDir, 'manifest.json'), JSON.stringify(manifest));
  out.frames = manifest.length;
  out.frame_count_with_hold = manifest.reduce((a, m) => a + m[1], 0);
  await vc.close();
  await b.close();
  fs.writeFileSync(outJson, JSON.stringify(out, null, 1));
})().catch(e => { console.error(e); process.exit(1); });
