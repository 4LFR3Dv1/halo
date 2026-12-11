const { test } = require('node:test');
const assert = require('node:assert/strict');
const { spawn, spawnSync } = require('node:child_process');
const { once } = require('node:events');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const net = require('node:net');
const { DatabaseSync } = require('node:sqlite');

test('Importação, consulta de pares, notas e retomada do ledger', { timeout: 60000 }, async (t) => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'cell-ledger-test-'));
  const dbFile = path.join(dir, 'ledger.sqlite');
  const probe = net.createServer().listen(0, '127.0.0.1');
  await once(probe, 'listening');
  const { port } = probe.address();
  await new Promise((resolve) => probe.close(resolve));
  const url = 'http://127.0.0.1:' + port;
  const server = path.join(__dirname, 'server.cjs');
  const env = { ...process.env, CELL_LEDGER_DB: dbFile, CELL_LEDGER_PORT: String(port) };
  let worker;
  async function start() {
    worker = spawn(process.execPath, [server, '--offline'], { env, windowsHide: true });
    await Promise.race([
      once(worker.stdout, 'data'),
      once(worker, 'exit').then(([code]) => {
        throw Error('Servidor encerrou: ' + code);
      }),
    ]);
  }
  async function stop() {
    if (worker && worker.exitCode === null && !worker.signalCode) {
      const ended = once(worker, 'exit');
      worker.kill();
      await ended;
    }
  }
  t.after(async () => {
    await stop();
    for (const name of fs.readdirSync(dir)) fs.unlinkSync(path.join(dir, name));
    fs.rmdirSync(dir);
  });
  const state = async () => (await fetch(url + '/api/state')).json();
  await start();
  const imported = await state();
  assert.equal(imported.checkpoints.length, 5);
  assert.equal(imported.studies.length, 3);
  const lowEvaluations = imported.events.filter((e) => e.run === 'cell-halo-low-extraction' && e.type === 'evaluation');
  assert.deepEqual(lowEvaluations.map((e) => [
    e.data.scores.pairs.length,
    e.data.scores.passed['Qwen4-Ancestral'],
    e.data.scores.passed['Cell-Genesis-35B-Hereditary'],
  ]), [[18, 14, 13], [18, 14, 15]]);
  for (const e of lowEvaluations) {
    assert.equal((await fetch(url + '/artifact?path=' + encodeURIComponent(e.data.source))).status, 200);
  }
  const confirmatory = imported.events.filter((e) => e.type === 'evaluation' && e.id.includes('/reserve/'));
  assert.deepEqual(confirmatory.map((e) => [
    e.data.scores.pairs.length,
    e.data.scores.passed['Qwen4-Ancestral'],
    e.data.scores.passed['Cell-Genesis-35B-Hereditary'],
  ]), [[33, 23, 19], [33, 26, 21]]);
  assert.equal(
    imported.events.filter((e) => e.type === 'training').flatMap((e) => e.data.points).length,
    130,
  );
  for (const s of imported.studies) {
    for (const { file } of s.files) {
      assert.equal((await fetch(url + '/artifact?path=' + encodeURIComponent(file))).status, 200, file);
    }
  }
  const pairs = await (await fetch(url + '/api/cases?run=xhigh')).json();
  assert.equal(pairs.off.length, 45);
  assert.equal(pairs.xhigh.reduce((n, r) => n + r.reasoning_tokens, 0), 35061);
  assert.equal(pairs.xhigh.reduce((n, r) => n + r.final_tokens, 0), 791);
  assert.equal(pairs.xhigh.reduce((n, r) => n + r.tokens, 0), 35942);
  assert(pairs.xhigh.every(r => r.closed && r.truncated === false && r.cap === 4096));
  assert(pairs.off.every(r => r.reasoning_tokens === null && Number.isInteger(r.tokens)));
  const byKey = new Map(pairs.off.map((row) => [row.k, row]));
  assert.equal(pairs.xhigh.filter((row) => row.correct && !byKey.get(row.k).correct).length, 20);
  assert.equal(pairs.xhigh.filter((row) => !row.correct && byKey.get(row.k).correct).length, 0);
  assert.equal((await fetch(url + '/artifact?path=ledger/ledger.sqlite')).status, 404);
  const note = { run: 'program', type: 'observation', title: 'Persistência após reinício' };
  const write = (origin) =>
    fetch(url + '/api/notes', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Origin: origin },
      body: JSON.stringify(note),
    });
  assert.equal((await write('http://example.org')).status, 403);
  assert.equal((await write(url)).status, 201);
  const event = {
    key: 'test/checkpoint',
    type: 'checkpoint',
    run: 'test',
    data: { id: 'child', parent: 'parent', title: 'Teste' },
  };
  for (let i = 0; i < 2; i++) {
    const added = spawnSync(process.execPath, [server, 'append'], {
      env,
      input: JSON.stringify(event),
      encoding: 'utf8',
    });
    assert.equal(added.status, 0, added.stderr);
  }
  await stop();
  await start();
  const after = await state();
  assert.equal(after.events.length, imported.events.length + 2);
  assert(after.events.some((e) => e.data.title === note.title));
  assert.equal(after.events.filter((e) => e.id === event.key).length, 1);
  const db = new DatabaseSync(dbFile);
  try {
    assert.throws(() => db.exec("UPDATE events SET type='x'"), /append only/);
    assert.throws(() => db.exec('DELETE FROM events'), /append only/);
  } finally {
    db.close();
  }
});
