#!/usr/bin/env node
// Bootstrap local ÚNICO do pendulo-invertido: setup + gates + testes + instâncias.
//   node dev.mjs               setup, gates (rápido), testes por stack e SOBE as instâncias existentes
//   node dev.mjs --setup-only  setup + gates + testes, sem subir instâncias
//   node dev.mjs --stop        para as instâncias subidas por este script
//   node dev.mjs --help        ajuda
// Regra do projeto: FALHA ABERTA — tool/stack ausente = aviso com impacto e ação, nunca crash.
// Zero dependências; Node 22. Logs e PIDs ficam em .local/ (fora do git).
// Nova instância de longa duração no futuro? Adicione UM objeto em INSTANCIAS — nada mais muda.
import fs from 'node:fs';
import path from 'node:path';
import { spawn, spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const ROOT = path.dirname(fileURLToPath(import.meta.url));
const LOCAL = path.join(ROOT, '.local');
const LOGS = path.join(LOCAL, 'logs');
const RUN = path.join(LOCAL, 'run');

/** Instâncias de longa duração. `disponivel` garante falha aberta: sem stack, sem instância. */
const INSTANCIAS = [
  {
    id: 'sim-ao-vivo',
    nome: 'Simulação ao vivo 2 eixos (API :8765)',
    disponivel: () => fs.existsSync(path.join(ROOT, 'sim', 'pyproject.toml')),
    cmd: ['uv', 'run', '--directory', 'sim', 'python', '-m', 'servidor.ao_vivo'],
    url: 'http://localhost:8765/api/estado',
  },
  {
    id: 'web-vite',
    nome: 'Frontend de animação (Vite)',
    disponivel: () => fs.existsSync(path.join(ROOT, 'web', 'package.json')),
    cmd: ['pnpm', '--dir', 'web', 'dev'],
    url: 'http://localhost:5173',
  },
];

function toolOk(cmd) {
  const r = spawnSync(cmd, ['--version'], { stdio: 'ignore' });
  if (r.error) return false;
  return r.status === 0 || r.status === null;
}

function linha(tipo, texto) {
  const marca = tipo === 'ok' ? '✓' : tipo === 'aviso' ? '⚠' : tipo === 'falha' ? '✗' : '○';
  console.log(`${marca} ${texto}`);
}

function secao(titulo) {
  console.log(`\n== ${titulo} ==`);
}

/** Doctor leve: o que este script precisa hoje. Ausente = aviso; o consumo por stack decide. */
function doctor(out) {
  secao('Doctor');
  const major = Number(process.version.slice(1).split('.')[0]);
  if (major >= 22) out.push(['ok', `node ${process.version}`]);
  else out.push(['falha', `node ${process.version} — o harness exige Node 22+`]);
  if (toolOk('git')) out.push(['ok', 'git']);
  else out.push(['aviso', 'git ausente — gates de diff contra HEAD não funcionam']);
}

/** quality/tools (Biome do autofix): npm ci só quando faltar node_modules. */
function setupQualityTools(out) {
  const dir = path.join(ROOT, 'quality', 'tools');
  if (!fs.existsSync(path.join(dir, 'package.json'))) {
    out.push(['aviso', 'quality/tools sem package.json — autofix Biome inerte']);
    return;
  }
  if (fs.existsSync(path.join(dir, 'node_modules'))) {
    out.push(['ok', 'quality/tools: dependências já presentes']);
    return;
  }
  if (!toolOk('npm')) {
    out.push(['aviso', 'npm ausente — Biome inerte; ação: cd quality/tools && npm ci']);
    return;
  }
  const r = spawnSync('npm', ['ci'], { cwd: dir, stdio: 'inherit' });
  if (r.status === 0) out.push(['ok', 'quality/tools: Biome instalado (npm ci)']);
  else out.push(['aviso', 'npm ci falhou em quality/tools — autofix pode ficar inerte']);
}

/** Núcleo Python: uv sync só quando sim/ existir (hoje: inerte até o 1º ciclo de entrega). */
function setupSim(out) {
  const temStack = fs.existsSync(path.join(ROOT, 'sim', 'pyproject.toml'));
  if (!temStack) {
    out.push(['inerte', 'sim/ não existe ainda — uv sync passará a rodar após o scaffolding']);
    return;
  }
  if (!toolOk('uv')) {
    out.push(['aviso', 'uv ausente — núcleo Python indisponível; ação: instale uv (pipx/official)']);
    return;
  }
  const r = spawnSync('uv', ['sync'], { cwd: path.join(ROOT, 'sim'), stdio: 'inherit' });
  if (r.status === 0) out.push(['ok', 'sim/: ambiente Python sincronizado (uv sync)']);
  else out.push(['falha', 'uv sync falhou em sim/ — corrija o pyproject antes de experimentar']);
}

/** Frontend: pnpm install só quando web/ existir. */
function setupWeb(out) {
  const temStack = fs.existsSync(path.join(ROOT, 'web', 'package.json'));
  if (!temStack) {
    out.push(['inerte', 'web/ não existe ainda — pnpm install passará a rodar após o scaffolding']);
    return;
  }
  if (!toolOk('pnpm')) {
    out.push(['aviso', 'pnpm ausente — frontend indisponível; ação: npm i -g pnpm (ou corepack enable)']);
    return;
  }
  const r = spawnSync('pnpm', ['install'], { cwd: path.join(ROOT, 'web'), stdio: 'inherit' });
  if (r.status === 0) out.push(['ok', 'web/: dependências instaladas (pnpm install)']);
  else out.push(['falha', 'pnpm install falhou em web/ — corrija antes de animar']);
}

function setup(out) {
  secao('Setup');
  setupQualityTools(out);
  setupSim(out);
  setupWeb(out);
}

/** Gates são poka-yoke: reprovado = NÃO sobe instância e o script termina com erro. */
function gates() {
  secao('Gates (tier rápido)');
  const r = spawnSync(process.execPath, [path.join(ROOT, 'quality', 'run.mjs'), '--tier', 'rapido'], { stdio: 'inherit' });
  return r.status === 0;
}

function testSim(out) {
  if (!fs.existsSync(path.join(ROOT, 'sim', 'pyproject.toml'))) {
    out.push(['inerte', 'pytest (sim): sem stack']);
    return;
  }
  if (!toolOk('uv')) {
    out.push(['aviso', 'pytest (sim): uv ausente']);
    return;
  }
  const r = spawnSync('uv', ['run', '--directory', 'sim', 'pytest', '-q'], { cwd: ROOT, stdio: 'inherit' });
  if (r.status === 0) out.push(['ok', 'pytest (sim): verde']);
  else out.push(['falha', 'pytest (sim): reprovado — corrija antes de treinar/experimentar']);
}

function testWeb(out) {
  if (!fs.existsSync(path.join(ROOT, 'web', 'package.json'))) {
    out.push(['inerte', 'vitest (web): sem stack']);
    return;
  }
  if (!toolOk('pnpm')) {
    out.push(['aviso', 'vitest (web): pnpm ausente']);
    return;
  }
  const r = spawnSync('pnpm', ['--dir', 'web', 'exec', 'vitest', 'run'], { cwd: ROOT, stdio: 'inherit' });
  if (r.status === 0) out.push(['ok', 'vitest (web): verde']);
  else out.push(['falha', 'vitest (web): reprovado — a animação pode mostrar dado errado']);
}

function testes(out) {
  secao('Testes por stack');
  testSim(out);
  testWeb(out);
}

/** Sobe cada instância disponível, detached, com log em .local/logs e pid em .local/run. */
function subirInstancias(out) {
  const subidas = [];
  for (const inst of INSTANCIAS) {
    if (!inst.disponivel()) {
      out.push(['inerte', `${inst.nome}: stack ausente (sobe quando web/ existir)`]);
      continue;
    }
    fs.mkdirSync(LOGS, { recursive: true });
    fs.mkdirSync(RUN, { recursive: true });
    const logFd = fs.openSync(path.join(LOGS, `${inst.id}.log`), 'a');
    const filho = spawn(inst.cmd[0], inst.cmd.slice(1), {
      cwd: ROOT,
      detached: true,
      stdio: ['ignore', logFd, logFd],
    });
    fs.closeSync(logFd);
    if (filho.pid) {
      filho.unref();
      fs.writeFileSync(path.join(RUN, `${inst.id}.pid`), String(filho.pid));
      subidas.push(inst);
      out.push(['ok', `${inst.nome}: subiu (pid ${filho.pid}, log .local/logs/${inst.id}.log)`]);
    } else {
      out.push(['falha', `${inst.nome}: não subiu — veja .local/logs/${inst.id}.log`]);
    }
  }
  return subidas;
}

function pararInstancias(out) {
  if (!fs.existsSync(RUN)) {
    out.push(['inerte', 'nada para parar (nenhum pid em .local/run)']);
    return;
  }
  const pids = fs.readdirSync(RUN).filter((f) => f.endsWith('.pid'));
  if (pids.length === 0) {
    out.push(['inerte', 'nada para parar (nenhum pid em .local/run)']);
    return;
  }
  for (const arquivo of pids) {
    const pid = Number(fs.readFileSync(path.join(RUN, arquivo), 'utf8').trim());
    try {
      // A instância nasce com detached (líder de grupo): matar o GRUPO -pid derruba
      // a árvore inteira (pnpm -> sh -> vite). Matar só o pid orfanava o vite antigo,
      // que continuava segurando a porta sem o proxy /api (bug da página ao-vivo).
      process.kill(-pid, 'SIGTERM');
      out.push(['ok', `${arquivo.replace('.pid', '')}: pid ${pid} parado (grupo)`]);
    } catch (erro) {
      out.push(['aviso', `${arquivo.replace('.pid', '')}: pid ${pid} já não existe (${erro.code || erro.message})`]);
    }
    fs.rmSync(path.join(RUN, arquivo), { force: true });
  }
}

function resumo(out, subidas) {
  secao('Resumo');
  for (const [tipo, texto] of out) linha(tipo, texto);
  if (subidas && subidas.length > 0) {
    console.log('\nInstâncias no ar:');
    for (const inst of subidas) console.log(`  • ${inst.nome} → ${inst.url}  (para: node dev.mjs --stop)`);
  } else if (Array.isArray(subidas) && INSTANCIAS.length > 0) {
    console.log('\nNenhuma instância de longa duração no ar agora — normal antes do scaffolding de web/.');
  }
}

function ajuda() {
  console.log('Uso: node dev.mjs [--setup-only | --stop | --help]');
  console.log('  (default)     setup + gates rápidos + testes + sobe as instâncias existentes');
  console.log('  --setup-only  setup + gates + testes, sem subir instâncias');
  console.log('  --stop        para as instâncias subidas por este script');
}

function main() {
  const args = process.argv.slice(2);
  if (args.includes('--help') || args.includes('-h')) {
    ajuda();
    return 0;
  }
  const out = [];
  if (args.includes('--stop')) {
    secao('Parando instâncias');
    pararInstancias(out);
    resumo(out, null);
    return 0;
  }
  const setupOnly = args.includes('--setup-only');
  doctor(out);
  setup(out);
  const gatesOk = gates();
  testes(out);
  let subidas = [];
  if (!gatesOk) {
    out.push(['falha', 'gates reprovados — instâncias NÃO foram subidas (corrija e rode de novo)']);
  } else if (!setupOnly) {
    subidas = subirInstancias(out);
  } else {
    out.push(['inerte', '--setup-only: instâncias não foram subidas']);
  }
  resumo(out, subidas);
  return gatesOk ? 0 : 1;
}

process.exit(main());
