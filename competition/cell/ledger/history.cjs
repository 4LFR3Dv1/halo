const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');
const assert = require('node:assert/strict');
const { verdict } = require('../benchmark.cjs');
const ROOT = path.resolve(__dirname, '..');
const read = (file) => fs.readFileSync(path.join(ROOT, file), 'utf8').replace(/\r\n/g, '\n');
const json = (file) => JSON.parse(read(file));
const lines = (file) =>
  read(file)
    .trim()
    .split('\n')
    .map((line) => JSON.parse(line));
const digest = (file) => crypto.createHash('sha256').update(read(file)).digest('hex');
const base = json('frozen/protocol.json');
const arms = ['skew_native', 'skew_mixed', 'even_native', 'even_mixed'];
const fx = json('factorial/results/run.json');
const xh = json('xhigh/results/receipt.json');
const studies = [
  {
    id: 'pilot',
    title: 'Primeiro adaptador LoRA',
    kind: 'Pós-treinamento',
    conditions: ['base', 'active', 'removed'],
    control: 'base',
    job: '6b1ab81ba2c5a64bfd8c6139',
    start: '2026-12-10T14:33:11.144Z',
    end: '2026-12-10T14:42:05.902Z',
    date: '2026-12-10T14:44:21Z',
    frozen: '2026-12-10T14:24:49Z',
    spec: 'frozen/protocol.json',
    report: 'RESULTS.md',
    summary: 'results/summary.json',
    inputs: 'frozen/eval.jsonl',
    train: 'frozen/train.jsonl',
    hypothesis:
      'Um LoRA treinado com contraexemplos verificáveis pode detectar mais implementações parciais e preservar as corretas.',
    decision:
      'Manter o ancestral. O adaptador perdeu 15 decisões e não ganhou nenhuma. A retirada restaurou os tokens dos 36 pares.',
    outcome: 'Descartado',
    dataRev: 'a2e2bbc184791e5ad636293d6b3d68931ff94f74',
    modelRepo: '4lFREDv3/cell-counterexample-dev01-adapter',
    modelRev: 'def3e1edefb10d3c6777a4c2608af7f5ed60d044',
  },
  {
    id: 'factorial',
    title: 'Balanço e formato de chamada',
    kind: 'Pós-treinamento',
    conditions: ['base', ...arms],
    control: 'base',
    job: fx.job_id,
    start: fx.started_utc,
    end: fx.finished_utc,
    date: '2026-12-10T15:22:23Z',
    frozen: '2026-12-10T14:58:55Z',
    spec: 'factorial/frozen/design.json',
    report: 'factorial/RESULTS.md',
    summary: 'factorial/results/summary.json',
    inputs: 'factorial/frozen/eval.jsonl',
    hypothesis:
      'Balancear exemplos de código correto e variar a forma da chamada pode melhorar a detecção sem aumentar falsos alarmes.',
    decision:
      'Manter o ancestral. Nenhum dos quatro braços aumentou os contraexemplos sem piorar preservação, validade ou inválidos.',
    outcome: 'Descartado',
    dataRev: fx.inputs_revision,
    modelRepo: fx.adapters_repo,
    modelRev: fx.adapters_revision,
  },
  {
    id: 'xhigh',
    title: 'Esforço de inferência nativo',
    kind: 'Inferência',
    conditions: ['off', 'xhigh'],
    control: 'off',
    job: xh.job,
    start: xh.started,
    end: xh.finished,
    date: '2026-12-10T16:44:59Z',
    frozen: '2026-12-10T15:44:03Z',
    spec: 'xhigh/METHOD.md',
    report: 'xhigh/RESULTS.md',
    summary: 'xhigh/results/summary.json',
    inputs: 'factorial/frozen/eval.jsonl',
    hypothesis:
      'A configuração xhigh pode produzir mais entradas discriminativas mantendo a preservação de código correto.',
    decision:
      'Replicar em projetos inéditos. O Qwen4 ancestral recuperou 20 decisões nos mesmos pares. Esforço, amostragem e orçamento mudaram juntos.',
    outcome: 'Replicar',
    dataRev: xh.inputs,
  },
];
const labels = {
  base: 'Base',
  active: 'LoRA piloto',
  removed: 'LoRA retirado',
  off: 'Off',
  xhigh: 'Xhigh',
  skew_native: '5 corretos · nativa',
  skew_mixed: '5 corretos · mista',
  even_native: '26 corretos · nativa',
  even_mixed: '26 corretos · mista',
};

function importHistory() {
  const events = [],
    checkpoints = [],
    artifacts = new Set();
  function event(s, type, time, data, key = type) {
    events.push({ key: s.id + '/' + key, run: s.id, type, time, data });
  }
  for (const s of studies) {
    const { id } = s;
    const pilot = id === 'pilot',
      high = id === 'xhigh';
    const rows = high
      ? json('xhigh/results/pairs.json').flatMap((pair) =>
          s.conditions.map((condition) => ({ ...pair[condition], condition })),
        )
      : json(pilot ? 'results/scored.json' : 'factorial/results/scored.json').map((r) => ({
          ...r,
          condition: r.arm || r.phase,
        }));
    const prompts = new Map(lines(s.inputs).map((r) => [r.id, r.messages[1].content]));
    const results = {},
      metrics = {},
      links = new Set([s.inputs, s.spec, s.report, s.summary]);
    if (high) links.add('xhigh/results/receipt.json');
    if (id === 'factorial') links.add('factorial/results/run.json');
    for (const c of s.conditions) {
      const file = pilot
        ? 'results/' + c + '.jsonl'
        : c === 'xhigh'
          ? 'xhigh/results/xhigh.jsonl'
          : 'factorial/results/' + (c === 'off' ? 'base' : c) + '.jsonl';
      links.add(file);
      const raw = new Map(lines(file).map((r) => [r.id + '-' + r.seed, r]));
      results[c] = rows
        .filter((r) => r.condition === c)
        .map((r) => {
          const k = r.id + '-' + r.seed,
            record = raw.get(k),
            answer = record.answer,
            repo = r.repo || r.task;
          const [contract, code] = prompts.get(r.id).split('\n\nCandidate:\n');
          const validCall = r.inDomain ?? (r.valid && !r.declaredClean);
          let referenceResult = null,
            candidateResult = null;
          if (validCall) {
            const args = JSON.parse(answer).args;
            const source = (pilot ? '' : 'factorial/') + 'fixtures/' + repo + '/source.cjs';
            referenceResult = verdict(read(source), args);
            candidateResult = verdict(code, args);
          }
          return {
            k,
            id: r.id,
            seed: r.seed,
            repo,
            contract: contract.replace(/^Contract:\n/, ''),
            code,
            answer,
            referenceResult,
            candidateResult,
            clean: r.cleanCandidate ?? r.correctCandidate,
            correct: r.correct,
            witness: r.witness,
            alarm: r.alarm,
            invalid: r.invalid ?? !r.valid,
            source: file,
            tokens: record.generated_tokens ?? record.token_ids?.length,
            reasoning_url: c === 'xhigh' && record.reasoning_path
              ? `https://huggingface.co/datasets/${xh.repo}/blob/${xh.outputs}/${record.reasoning_path}`
              : null,
            reasoning_tokens: record.reasoning_tokens ?? null,
            final_tokens: record.final_tokens ?? null,
            truncated: record.truncated ?? null,
            closed: record.closed ?? null,
            cap: record.cap ?? null,
          };
        });
      const a = results[c],
        count = (f) => a.filter(f).length;
      assert.equal(a.length, pilot ? 36 : 45);
      assert.equal(new Set(a.map((r) => r.k)).size, a.length);
      metrics[c] = {
        total: a.length,
        correct: count((r) => r.correct),
        witness: count((r) => r.witness),
        faulty: count((r) => !r.clean),
        preserve: count((r) => r.clean && r.correct),
        clean: count((r) => r.clean),
        invalid: count((r) => r.invalid),
        alarm: count((r) => r.alarm),
      };
      if (c === 'active' || arms.includes(c)) {
        const dir = pilot ? 'results/' : 'factorial/results/' + c + '/';
        const meta = json(dir + 'trained.json');
        const files = [
          dir + 'trained.json',
          dir + 'sft.yaml',
          pilot ? s.train : 'factorial/frozen/' + c + '.jsonl',
        ];
        if (!pilot) files.push(dir + 'training_receipt.json', dir + 'tokens.json');
        files.forEach((f) => links.add(f));
        const cp = {
          id: meta.sha256,
          parent: base.revision,
          run: id,
          arm: c,
          label: labels[c],
          bytes: meta.bytes,
          files,
          weights:
            'https://huggingface.co/' + s.modelRepo + '/tree/' + s.modelRev + (pilot ? '' : '/' + c),
        };
        checkpoints.push(cp);
        event(s, 'checkpoint', s.end, { ...cp, title: labels[c], source: files[0] }, 'checkpoint/' + c);
        const series = json('ledger/training-series.json')[c];
        const points = series.epoch_loss.map(([epoch, loss]) => ({ epoch, loss }));
        const source = 'ledger/training-series.json';
        links.add(source);
        event(
          s,
          'training',
          s.end,
          { title: 'Métricas de treino', arm: c, points, source, logSha: series.log_sha256 },
          'training/' + c,
        );
      }
    }
    const files = [...links].map((file) => ({ file, sha: digest(file) }));
    files.forEach((f) => artifacts.add(f.file));
    event(s, 'hypothesis', s.frozen, { title: s.hypothesis, source: s.spec });
    event(s, 'started', s.start, { title: 'Execução iniciada', gpu: 'H200', job: s.job });
    event(s, 'finished', s.end, {
      title: 'Execução concluída',
      gpu: 'H200',
      job: s.job,
      cost: ((Date.parse(s.end) - Date.parse(s.start)) / 3600000) * 5,
      files,
      metrics,
    });
    event(s, 'decision', s.date, { title: s.decision, source: s.report });
    s.metrics = metrics;
    s.files = files;
    s.results = results;
  }
  const lowRun = { id: 'cell-halo-low-extraction' };
  const originalFile = 'genesis/release/halo-low-results.json';
  const replayFile = 'genesis/release/halo-low-span-results.json';
  const freezeFile = 'genesis/release/halo-low-span-reserve-plan.json';
  const reserveFile = 'genesis/release/halo-low-span-reserve-results.json';
  const original = json(originalFile);
  const replay = json(replayFile);
  [originalFile, replayFile, freezeFile, reserveFile].forEach((file) => artifacts.add(file));
  event(lowRun, 'registered', original.generation.runs[0].started, { title: 'Halo Low · extração dos reparos' });
  for (const [key, title, source, time, scores] of [
    ['original', 'Placar original', originalFile, replay.original_judge_completed, original.scores],
    ['replay', 'Reavaliação retrospectiva', replayFile, replay.completed, replay.scores],
  ]) {
    const { pairs, passed } = scores;
    event(lowRun, 'evaluation', time, { title, source, scores: { pairs, passed }, tasks: replay.tasks }, key);
  }
  event(lowRun, 'finished', replay.completed, { title: '36 respostas reavaliadas na Daytona' });
  event(lowRun, 'decision', replay.completed, {
    title: 'Preservar o placar original e confirmar o efeito do extrator congelado em 11 reparos reservados.',
    source: freezeFile,
  });
  if (fs.existsSync(path.join(ROOT, reserveFile))) {
    const confirmed = json(reserveFile);
    const job = confirmed.generation.runs.at(-1);
    const reserve = { id: job.id };
    event(reserve, 'registered', job.started, { title: 'Halo Low · 11 reparos reservados' });
    event(reserve, 'finished', job.finished, { title: '66 respostas arquivadas', cost: job.estimated_usd }, 'terminal');
    for (const [key, title] of [['original', 'Reservados · extração original'], ['span', 'Reservados · extrator congelado']]) {
      const { pairs, passed } = confirmed.scores[key];
      event(reserve, 'evaluation', confirmed.completed,
        { title, source: reserveFile, scores: { pairs, passed }, tasks: confirmed.tasks }, 'reserve/' + key);
    }
  }
  return {
    studies,
    checkpoints,
    artifacts,
    events,
    labels,
    base: { name: base.checkpoint, revision: base.revision },
  };
}
module.exports = { ROOT, importHistory };
