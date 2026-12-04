// usage: node render.js out.mp4 [fps]   |  node render.js --stills t1,t2,... dir
const { chromium } = require('playwright');
const { spawn } = require('child_process');
const path = require('path'), fs = require('fs');
(async () => {
  const args = process.argv.slice(2);
  const browser = await chromium.launch({ args: ['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader'] });
  const page = await browser.newPage({ viewport: { width: 1920, height: 1080 } });
  page.on('console', m => console.log('page:', m.text()));
  page.on('pageerror', e => console.log('ERR:', e.message));
  await page.goto('file://' + path.resolve(__dirname, 'index.html') + '?render');
  await page.evaluate(() => window.ready);
  const grab = t => page.evaluate(t => { renderFrame(t); return document.getElementById('c').toDataURL('image/jpeg', 0.96); }, t);
  if (args[0] === '--stills') {
    const dir = args[2];
    for (const t of args[1].split(',').map(Number)) {
      const d = await grab(t);
      fs.writeFileSync(path.join(dir, `f_${t.toFixed(2)}.jpg`), Buffer.from(d.split(',')[1], 'base64'));
    }
  } else {
    const out = args[0], fps = +(args[1] || 60), dur = 14, N = Math.round(dur * fps);
    const i0 = +(args[2] || 0), i1 = +(args[3] || N);
    const ff = spawn('ffmpeg', ['-y','-f','image2pipe','-c:v','mjpeg','-framerate',String(fps),'-i','-','-c:v','libx264','-preset','slow','-crf','15','-pix_fmt','yuv420p','-r',String(fps),out], { stdio: ['pipe','inherit','inherit'] });
    const t0 = Date.now();
    for (let i = i0; i < i1; i++) {
      const d = await grab(i / fps);
      if (!ff.stdin.write(Buffer.from(d.split(',')[1], 'base64'))) await new Promise(r => ff.stdin.once('drain', r));
      if (i % 60 === 0) console.log(`frame ${i}/${N} ${((Date.now()-t0)/1000).toFixed(0)}s`);
    }
    ff.stdin.end(); await new Promise(r => ff.on('close', r));
  }
  await browser.close();
})();
