import { chromium } from 'playwright';

const navegador = await chromium.launch();
const pagina = await navegador.newPage({ viewport: { width: 1416, height: 900 } });
const erros = [];
pagina.on('console', (m) => {
  if (m.type() === 'error' || m.type() === 'warning') erros.push(`${m.type()}: ${m.text().slice(0, 300)}`);
});
pagina.on('pageerror', (e) => erros.push(`pageerror: ${String(e && e.message ? e.message : e).slice(0, 300)}`));

await pagina.goto('http://localhost:5173/', { waitUntil: 'domcontentloaded', timeout: 30000 });
await pagina.waitForTimeout(3500);

const info = await pagina.evaluate(() => {
  const telas = [...document.querySelectorAll('canvas')];
  return telas.map((t) => {
    const ctx2d = t.getContext('2d');
    let acesos = 0;
    if (ctx2d) {
      const img = ctx2d.getImageData(0, 0, t.width, t.height).data;
      for (let i = 3; i < img.length; i += 4) if (img[i] > 0) acesos++;
    }
    return {
      w: t.width,
      h: t.height,
      cssW: t.style.width || '(css)',
      cssH: t.style.height || '(css)',
      acesos,
    };
  });
});

await pagina.screenshot({ path: '/tmp/lab.png' });

await pagina.click('text=treino duplo (gravado)');
await pagina.waitForTimeout(4500);
const treino = await pagina.evaluate(() => {
  const telas = [...document.querySelectorAll('canvas')];
  const cena = telas[0];
  const img = cena.getContext('2d').getImageData(0, 0, cena.width, cena.height).data;
  let acesos = 0;
  for (let i = 3; i < img.length; i += 4) if (img[i] > 0) acesos++;
  const hud = document.querySelector('.hud');
  return { acesosCena: acesos, hud: hud ? hud.textContent : null, botoesFase: document.querySelectorAll('.fases-botoes button').length };
});
await pagina.screenshot({ path: '/tmp/lab_treino.png' });
console.log(JSON.stringify({ erros: erros.slice(0, 12), canvases: info, treino }, null, 1));
await navegador.close();
