const http = require('node:http');
const path = require('node:path');
const fs = require('node:fs');
const crypto = require('node:crypto');
const { spawn } = require('node:child_process');
const { DatabaseSync } = require('node:sqlite');
const { ROOT, importHistory } = require('./history.cjs');

const port = Number(process.env.CELL_LEDGER_PORT || 8741);
const history = importHistory();
const db = new DatabaseSync(process.env.CELL_LEDGER_DB || path.join(__dirname, 'ledger.sqlite'));
db.exec(`PRAGMA journal_mode=WAL; PRAGMA busy_timeout=5000;
 CREATE TABLE IF NOT EXISTS events (seq INTEGER PRIMARY KEY, id TEXT UNIQUE NOT NULL,
 run TEXT NOT NULL, time TEXT NOT NULL, type TEXT NOT NULL, origin TEXT NOT NULL, data TEXT NOT NULL);
 CREATE TRIGGER IF NOT EXISTS no_update BEFORE UPDATE ON events BEGIN SELECT RAISE(ABORT, 'append only'); END;
 CREATE TRIGGER IF NOT EXISTS no_delete BEFORE DELETE ON events BEGIN SELECT RAISE(ABORT, 'append only'); END;`);
const insert = db.prepare(
  'INSERT INTO events(id,run,time,type,origin,data) VALUES(?,?,?,?,?,?) ON CONFLICT(id) DO NOTHING',
);
function record(ev, origin) {
  if (
    typeof ev.run !== 'string' ||
    !ev.run.trim() ||
    typeof ev.type !== 'string' ||
    !ev.data ||
    Array.isArray(ev.data) ||
    typeof ev.data !== 'object'
  )
    throw Error('Evento incompleto');
  const time = new Date(ev.time || Date.now()).toISOString();
  insert.run(ev.key || crypto.randomUUID(), ev.run, time, ev.type, origin, JSON.stringify(ev.data));
}
db.exec('BEGIN IMMEDIATE');
try {
  for (const ev of history.events) record(ev, 'importado');
  db.exec('COMMIT');
} catch (err) {
  db.exec('ROLLBACK');
  throw err;
}

if (process.argv[2] === 'append') {
  const event = JSON.parse(fs.readFileSync(0, 'utf8'));
  record(event, 'instrumentação');
  db.close();
  process.exit(0);
}

let watcher = { state: 'desativado', at: null };
if (!process.argv.includes('--offline')) {
  const child = spawn(process.env.CELL_PYTHON || 'python', ['-u', path.join(__dirname, 'watch.py')], {
    windowsHide: true,
    stdio: ['ignore', 'pipe', 'ignore'],
  });
  const reader = require('node:readline').createInterface({ input: child.stdout });
  reader.on('line', (line) => {
    try {
      const e = JSON.parse(line);
      if (e.monitor) watcher = { state: e.monitor, at: new Date().toISOString() };
      else record(e, 'Hugging Face');
    } catch {
      watcher = { state: 'erro ao registrar evento', at: new Date().toISOString() };
    }
  });
  child.on(
    'error',
    () => (watcher = { state: 'observador indisponível', at: new Date().toISOString() }),
  );
  child.on('exit', () => (watcher = { state: 'observador encerrado', at: new Date().toISOString() }));
  process.on('exit', () => child.kill());
}
const allEvents = db.prepare('SELECT * FROM events ORDER BY time,seq');
function data() {
  const events = allEvents.all().map((e) => ({ ...e, data: JSON.parse(e.data) }));
  return {
    benchmarks: require('./benchmarks.json'),
    studies: history.studies.map(({ results, ...rest }) => rest),
    base: history.base,
    checkpoints: history.checkpoints,
    labels: history.labels,
    events,
    watcher,
  };
}
const assets = {
  '/': ['index.html', 'text/html'],
  '/app.js': ['app.js', 'application/javascript'],
  '/style.css': ['style.css', 'text/css'],
};
const hostOK = new Set(['localhost:' + port, '127.0.0.1:' + port]);
const server = http.createServer(async (req, res) => {
  function send(code, body, type = 'application/json') {
    res.writeHead(code, {
      'Content-Type': type + '; charset=utf-8',
      'X-Content-Type-Options': 'nosniff',
      'Cache-Control': 'no-store',
      'Referrer-Policy': 'no-referrer',
      'Content-Security-Policy':
        "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'",
    });
    res.end(type === 'application/json' ? JSON.stringify(body) : body);
  }
  try {
    if (!hostOK.has(req.headers.host)) return send(403, { error: 'Host inválido' });
    const url = new URL(req.url, 'http://localhost');
    if (req.method === 'GET') {
      if (url.pathname === '/maintenance') return require('../maintenance/viewer.cjs')(url,send);
      if (url.pathname === '/api/state') return send(200, data());
      if (url.pathname === '/api/cases') {
        const s = history.studies.find((s) => s.id === url.searchParams.get('run'));
        return s ? send(200, s.results) : send(404, { error: 'Execução ausente' });
      }
      if (url.pathname === '/artifact') {
        const f = url.searchParams.get('path');
        if (!history.artifacts.has(f)) return send(404, { error: 'Artefato ausente' });
        const file = path.join(ROOT, f);
        if (!fs.existsSync(file)) return send(404, { error: 'Artefato ausente' });
        return send(200, fs.readFileSync(file, 'utf8'), 'text/plain');
      }
      if (Object.hasOwn(assets, url.pathname)) {
        const [f, type] = assets[url.pathname];
        return send(200, fs.readFileSync(path.join(__dirname, f), 'utf8'), type);
      }
    }
    if (req.method === 'POST' && url.pathname === '/api/notes') {
      if (
        req.headers.origin !== 'http://' + req.headers.host ||
        !req.headers['content-type']?.startsWith('application/json')
      )
        return send(403, { error: 'Origem inválida' });
      let size = 0;
      const chunks = [];
      for await (const chunk of req) {
        size += chunk.length;
        if (size > 20000) return send(413, { error: 'Nota longa demais' });
        chunks.push(chunk);
      }
      const { run, type, title, source } = JSON.parse(Buffer.concat(chunks).toString('utf8'));
      if (
        !['hypothesis', 'observation', 'decision', 'reference'].includes(type) ||
        typeof run !== 'string' ||
        !run.trim() ||
        run.length > 150 ||
        typeof title !== 'string' ||
        !title.trim() ||
        title.length > 5000
      )
        return send(400, { error: 'Preencha o registro e o experimento' });
      if (source && !(history.artifacts.has(source) || /^https?:\/\//i.test(source)))
        return send(400, { error: 'Use uma URL http(s) ou um artefato do ledger' });
      record({ run, type, data: { title: title.trim(), source: source || null } }, 'pesquisador');
      return send(201, { ok: true });
    }
    return send(404, { error: 'Rota ausente' });
  } catch (err) {
    return send(400, { error: err.message });
  }
});
server.listen(port, '127.0.0.1', () => console.log('Cell Ledger em http://127.0.0.1:' + port));
