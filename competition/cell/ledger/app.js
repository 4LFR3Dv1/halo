(function () {
  'use strict';
  const q = (s) => document.querySelector(s),
    content = q('#content'),
    dialog = q('#detail');
  const paths = {
    overview: 'Visão geral',
    lineage: 'Linhagem',
    runs: 'Execuções',
    compare: 'Comparações',
    notes: 'Caderno',
  };
  const glyph = {
    overview: 'M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z',
    lineage: 'M7 5v14 M7 9c0 4 10 1 10 6 M5 3h4v4H5z M5 17h4v4H5z M15 15h4v4h-4z',
    runs: 'M2 12h4l3-8 4 16 3-8h6',
    compare: 'M4 19h16 M7 15V9 M12 15V4 M17 15v-5',
    notes: 'M5 3h13a2 2 0 012 2v16H6a2 2 0 01-2-2V5a2 2 0 012-2 M8 3v18 M11 8h6 M11 12h4',
    box: 'M3 7l9-5 9 5-9 5z M3 7v10l9 5 9-5V7 M12 12v10',
    arrow: 'M5 12h14 M14 7l5 5-5 5',
    lock: 'M7 10V7a5 5 0 0110 0v3 M5 10h14v11H5z',
    clock: 'M12 4a8 8 0 100 16 8 8 0 000-16 M12 7v6l4 2',
    chev: 'M9 5l7 7-7 7',
    check: 'M4 12l5 5L20 6',
    flask: 'M9 3h6 M10 3v6L4 19q-1 2 2 2h12q3 0 2-2l-6-10V3 M7 16h10',
    target: 'M21 12a9 9 0 11-9-9 M17 12a5 5 0 11-5-5 M12 12l9-9 M17 3h4v4',
    plus: 'M12 4v16 M4 12h16',
    folder: 'M3 7h7l2 2h9v11H3z M3 7V4h7l2 3h7',
    file: 'M6 2h8l4 4v16H6z M14 2v5h5 M9 12h6 M9 16h6',
    book: 'M2 5c4-1 8 0 10 2 2-2 6-3 10-2v14c-5-1-8 0-10 2-2-2-5-3-10-2z M12 7v14',
  };
  const icon = (k) =>
    `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="${glyph[k] || glyph.file}"/></svg>`;
  const esc = (v) =>
    String(v ?? '').replace(
      /[&<>"']/g,
      (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c],
    );
  const href = (v) => (/^https?:\/\//i.test(v) ? v : '/artifact?path=' + encodeURIComponent(v));
  const link = (v, label) =>
    v ? `<a target="_blank" rel="noopener" href="${esc(href(v))}">${esc(label || v)} ↗</a>` : '';
  const fmt = (n, d = 0) =>
    Number(n).toLocaleString('pt-BR', { minimumFractionDigits: d, maximumFractionDigits: d });
  const money = (n) => 'US$ ' + fmt(n, 2);
  const date = (t) =>
    new Date(t).toLocaleString('pt-BR', {
      timeZone: 'America/Sao_Paulo',
      day: '2-digit',
      month: 'short',
      hour: '2-digit',
      minute: '2-digit',
    });
  const badge = (s, c = '') => `<span class="badge ${c}">${esc(s)}</span>`;
  const code = (s) => `<pre class="code">${esc(s)}</pre>`;
  const title = (s, sub, action = '') =>
    `<div class="title"><div><h1>${esc(s)}</h1><p class="sub">${esc(sub)}</p></div>${action}</div>`;
  const button = (act, k, label, cls = 'textbtn') =>
    `<button class="${cls}" data-action="${act}" data-key="${esc(k)}">${label}</button>`;
  const navlink = (target, label, cls = 'textbtn') => `<a class="${cls}" href="#${target}">${label}</a>`;
  let state,
    cache = {},
    view = 'overview',
    arg = '',
    comparison,
    filter = 'all',
    search = '',
    cRun = '',
    cArm = '',
    generation = 0;
  const labels = {
    hypothesis: 'Hipótese',
    observation: 'Observação',
    reference: 'Referência',
    decision: 'Decisão',
    registered: 'Registrado',
    started: 'Início',
    finished: 'Conclusão',
    checkpoint: 'Checkpoint',
    training: 'Treino',
    progress: 'Progresso',
    phase: 'Etapa',
    failure: 'Falha',
    artifact: 'Artefato',
    generation: 'Inferência',
    evaluation: 'Avaliação',
  };
  function study(id) {
    return state.studies.find((s) => s.id === id);
  }
  function extraRuns() {
    return [
      ...new Set(
        state.events
          .filter((e) => !['hypothesis', 'decision', 'reference', 'observation'].includes(e.type))
          .map((e) => e.run),
      ),
    ].filter((id) => !study(id));
  }
  function evs(id) {
    return state.events.filter((e) => e.run === id);
  }
  function liveTitle(id) {
    return evs(id).find((e) => e.type === 'registered')?.data.title || id;
  }
  function runName(id) {
    if (id === 'program') return 'Programa Cell';
    return study(id)?.title || liveTitle(id);
  }
  function latestJob(id) {
    return evs(id)
      .filter((e) => !['hypothesis', 'decision', 'reference', 'observation'].includes(e.type))
      .at(-1);
  }
  function jobStatus(id) {
    const es = evs(id);
    if (es.some((e) => e.type === 'failure')) return 'Falhou';
    if (es.some((e) => e.type === 'finished')) return 'Concluída';
    if (es.some((e) => e.type === 'started')) return 'Em execução';
    return 'Registrada';
  }
  function kpi(i, s, val, sub) {
    return `<div class="card kpi"><div class="klabel"><span class="icbox">${icon(i)}</span>${esc(s)}</div><div class="big">${esc(val)}</div><small>${esc(sub)}</small></div>`;
  }
  function table(head, rows) {
    return `<div class="scroll"><table><thead><tr>${head.map((s) => `<th>${s}</th>`).join('')}</tr></thead><tbody>${rows.join('')}</tbody></table></div>`;
  }
  function plots(s) {
    const a = s.metrics.off,
      b = s.metrics.xhigh;
    return [
      ['Acertos', a.correct, b.correct, a.total],
      ['Detecção', a.witness, b.witness, a.faulty],
      ['Preservação', a.preserve, b.preserve, a.clean],
    ]
      .map(
        ([l, x, y, n]) =>
          `<div class="plotgroup"><div class="plotlabel">${l}</div><div class="tracks">${[x, y].map((v, i) => `<div class="barrow ${i ? 'new' : ''}"><i style="--frac:${v / n}"></i><span>${v}/${n}</span></div>`).join('')}</div></div>`,
      )
      .join('');
  }
  function runList(ids) {
    return table(
      ['Experimento', 'Tipo', 'Estado', 'Decisão', ''],
      ids.map((id) => {
        const s = study(id),
          st = jobStatus(id);
        return `<tr><td>${button('run', id, esc(runName(id)), 'tbutton')}<div class="thin">${esc(s ? date(s.start) : latestJob(id) ? date(latestJob(id).time) : '')}</div></td><td>${esc(s?.kind || 'Job do laboratório')}</td><td>${badge(st, st === 'Concluída' ? 'green' : st === 'Falhou' ? 'red' : 'purple')}</td><td>${s ? badge(s.outcome, s.outcome === 'Replicar' ? 'purple' : '') : '—'}</td><td>${navlink('runs/' + encodeURIComponent(id), icon('chev'))}</td></tr>`;
      }),
    );
  }
  function overview() {
    const s = study('xhigh'),
      m = s.metrics.xhigh,
      registered = state.events.filter(
        (e) => ['finished', 'failure'].includes(e.type) && typeof e.data.cost === 'number',
      );
    const ids = [...extraRuns().reverse(), ...state.studies.toReversed().map((s) => s.id)];
    return (
      title(
        'Visão geral',
        'Experimentos, evidências e decisões da linhagem Cell.',
        navlink('compare/xhigh/xhigh/gain', 'Comparar decisões ' + icon('arrow'), 'primary'),
      ) +
      `<div class="cards">${kpi('flask', 'Experimentos', ids.length, 'registrados no ledger')}${kpi('lineage', 'Adaptadores', state.checkpoints.length, 'derivados do Qwen4')}${kpi('target', 'Acertos em xhigh', m.correct + '/' + m.total, 'checkpoint ancestral')}${kpi('clock', 'GPU estimada', money(registered.reduce((n, e) => n + e.data.cost, 0)), registered.length + ' jobs com custo registrado')}</div>
 <div class="overviewgrid"><section class="panel"><div class="cardhead"><div><div class="eyebrow">AVALIAÇÃO DO ANCESTRAL</div><h2>Qwen4 em revisão de código</h2></div><div class="legend"><span><i class="sw"></i>Off</span><span><i class="sw v"></i>Xhigh</span></div></div><div class="plot">${plots(s)}</div><div class="panelbottom">${navlink('compare/xhigh/xhigh/all', 'Explorar os 45 pares ' + icon('arrow'))}</div></section>
 <section class="panel insight"><div class="eyebrow">DECISÃO DE PESQUISA</div><h2>Replicar o xhigh</h2><div class="big">${fmt((m.correct / m.total) * 100, 1)}<small>%</small></div><p>O ancestral recuperou 20 decisões. A replicação em novos repositórios permanece aberta.</p><div class="panelbottom">${navlink('notes/xhigh', 'Abrir registro ' + icon('arrow'))}</div></section></div>
 <section class="panel"><div class="cardhead"><h2>Execuções recentes</h2>${navlink('runs', 'Ver todas ' + icon('arrow'))}</div>${runList(ids.slice(0, 5))}</section>`
    );
  }
  function lineage() {
    const b = state.base,
      live = state.events.filter((e) => e.origin !== 'importado' && e.type === 'checkpoint');
    return (
      title('Linhagem', 'Pesos ancestrais, ramificações experimentais e decisões de promoção.') +
      `<section class="panel"><div class="cardhead"><h2>Árvore de checkpoints</h2>${badge('5 adaptadores importados', 'purple')}</div><div class="rowitem"><span class="icbox">${icon('box')}</span><div class="grow"><h3>${esc(b.name)}</h3><span class="meta">${esc(b.revision)}</span></div>${badge('Ancestral', 'green')}</div><div class="branches">${state.checkpoints.map((cp) => `<button class="branch" data-action="cp" data-key="${cp.id}"><span class="markstep">${icon('lineage')}</span><div class="grow"><strong>${esc(cp.label)}</strong><div class="thin">${esc(runName(cp.run))} · ${esc(cp.id.slice(0, 12))}</div></div>${badge('Descartado')} ${icon('chev')}</button>`).join('')}</div></section>
 ${live.length ? `<section class="panel"><h2>Checkpoints registrados pelos jobs</h2>${live.map((e) => `<div class="note"><b>${esc(e.data.title)}</b><p class="meta">Ancestral ${esc(e.data.parent || 'não informado')} · ${esc(e.data.id || 'sem hash')}</p>${navlink('runs/' + encodeURIComponent(e.run), 'Abrir execução')} ${link(e.data.source, 'Artefato')}</div>`).join('')}</section>` : ''}
 <section class="panel"><h2>Critério para Cell 1.0</h2><p class="gap">Um checkpoint descendente deve superar o ancestral em tarefas inéditas de engenharia e preservar as competências anteriores. A comparação com o 1017 exige uma margem definida antes da avaliação.</p><p class="footnote">Off e xhigh usam os mesmos pesos. A avaliação de inferência sustenta a escolha da referência para o próximo treino.</p>${navlink('runs/xhigh', 'Abrir avaliação do ancestral ' + icon('arrow'))}</section>`
    );
  }
  function eventList(es) {
    return (
      es
        .toReversed()
        .map(
          (e) =>
            `<div class="note"><span class="meta">${esc(date(e.time))} · ${esc(e.origin)}</span> ${badge(labels[e.type] || e.type)}<p>${esc(e.data.title || e.type)}</p>${e.data.source ? link(e.type === 'training' && e.origin === 'importado' && e.data.source.endsWith('/train.log') ? 'ledger/training-series.json' : e.data.source, e.type === 'generation' && e.data.reasoning_sha256 ? 'Ler raciocínio emitido' : 'Fonte') : ''}${e.type === 'generation' ? `<div class="meta">${e.data.phase === 'calibration' ? 'Calibração · ' : ''}${esc(e.data.arm)} · ${esc(e.data.id)} · semente ${esc(e.data.seed ?? '—')}</div><p>${usageText(e.data)}</p>` : ''}${e.data.loss != null ? `<span class="meta"> loss ${esc(e.data.loss)} · época ${esc(e.data.epoch)}</span>` : ''}${e.data.progress != null ? `<div>${esc(e.data.progress)}${e.data.total ? ' / ' + esc(e.data.total) : ''}</div>` : ''}${
              Array.isArray(e.data.points)
                ? `<details><summary>${e.data.points.length} atualizações · ${esc(state.labels[e.data.arm] || e.data.arm || 'treino')}</summary>${table(
                    ['Época', 'Loss'],
                    e.data.points.map((r) => `<tr><td>${esc(r.epoch)}</td><td>${esc(r.loss)}</td></tr>`),
                  )}</details>`
                : ''
            }</div>`,
        )
        .join('') || '<div class="empty">Sem eventos nesta seleção.</div>'
    );
  }
  function repairEvaluations(events) {
    const evaluations = events.filter((e) => e.type === 'evaluation');
    if (!evaluations.length) return '';
    return `<section class="panel"><h2>Resultados dos reparos</h2>${table(
      ['Avaliação', 'Qwen4 ancestral', 'Cell 35B halo-sft'],
      evaluations.map(({ data }) => {
        const { pairs, passed } = data.scores;
        return `<tr><td>${link(data.source, data.title)}</td><td>${esc(passed['Qwen4-Ancestral'])}/${pairs.length}</td><td>${esc(passed['Cell-Genesis-35B-Hereditary'])}/${pairs.length}</td></tr>`;
      }),
    )}${evaluations.map(({ data }) => `<details><summary>${esc(data.title)} por reparo e semente</summary>${table(
      ['Reparo', 'Semente', 'Qwen4 ancestral', 'Cell 35B halo-sft'],
      data.scores.pairs.map(({ task, seed, base, cell }) =>
        `<tr><td><code>${esc(data.tasks[task] || task)}</code></td><td>${esc(seed)}</td><td>${base ? 'Passou' : 'Falhou'}</td><td>${cell ? 'Passou' : 'Falhou'}</td></tr>`,
      ),
    )}</details>`).join('')}</section>`;
  }
  function runs() {
    const ids = [...extraRuns().reverse(), ...state.studies.toReversed().map((s) => s.id)];
    if (!arg || !ids.includes(arg))
      return (
        title('Execuções', 'Acompanhe jobs, fases, métricas e artefatos.') +
        `<div class="panel"><div class="cardhead"><h2>Jobs do laboratório</h2>${badge('HF · ' + state.watcher.state, state.watcher.state === 'conectado' ? 'green' : '')}</div>${runList(ids)}</div>`
      );
    const s = study(arg),
      es = evs(arg),
      last = latestJob(arg),
      done = es.find((e) => ['finished', 'failure'].includes(e.type)),
      start = es.find((e) => e.type === 'started'),
      status = jobStatus(arg);
    const checkpointLink = s
      ? navlink('compare/' + arg, 'Comparar resultados ' + icon('arrow'), 'primary')
      : '';
    const activeCost =
      start?.data.gpu === 'h200' && status === 'Em execução'
        ? ((Date.now() - Date.parse(start.time)) / 3600000) * 5
        : null;
    return (
      title(runName(arg), s?.kind || 'Telemetria de job', checkpointLink) +
      `<div class="panel"><div class="cardhead"><h2>Execução</h2>${badge(status, status === 'Concluída' ? 'green' : status === 'Falhou' ? 'red' : 'purple')}</div>
 <div class="actions">${badge(start?.data.gpu || 'GPU não informada')}${done?.data.cost != null ? badge(money(done.data.cost) + ' estimados') : activeCost != null ? badge(money(activeCost) + ' estimados agora') : ''}${s ? link('https://huggingface.co/jobs/4lFREDv3/' + s.job, 'Job no Hugging Face') : ''}</div><p class="footnote">Último evento de execução · ${esc(last ? date(last.time) + ' · ' + (last.data.title || last.type) : 'aguardando')}</p>
 ${s ? `<p class="footnote">Revisão de entrada · <code>${esc(s.dataRev)}</code></p>` : ''}</div>
 ${s ? `<div class="panel"><h2>Artefatos</h2><details><summary>${s.files.length} arquivos com SHA-256</summary>${s.files.map((f) => `<div class="gap">${link(f.file)}<div class="meta dataword">${f.sha}</div></div>`).join('')}</details></div>` : ''}
${arg==='cell-maint-dev01' ? '<div class="panel"><h2>Patch e trajetória por tentativa</h2><a href="/maintenance">Inspecionar as 48 tentativas →</a> · <a href="/maintenance?compare=page-prefetch">Comparar modelos na mesma tarefa →</a></div>' : ''}
 ${repairEvaluations(es)}
 <div class="panel"><div class="cardhead"><h2>Eventos do job</h2>${badge(es.length + ' registros')}</div>${eventList(es)}</div>`
    );
  }
  function opts(values, current, label) {
    return values
      .map(
        (v) => `<option value="${esc(v)}" ${v === current ? 'selected' : ''}>${esc(label(v))}</option>`,
      )
      .join('');
  }
  function benchmarks() {
    const b = state.benchmarks;
    return (
      '<section class="panel"><h2>Referências externas</h2><p class="footnote">Recorte de ' +
      esc(b.date) +
      ' · posição geral no ' +
      link(b.rankSource, 'BenchLM') +
      ' · resultados por benchmark do Artificial Analysis (%)</p>' +
      table(
        ['Modelo e configuração', 'Posição geral', ...b.columns.map(esc)],
        b.rows.map(
          ([name, rank, terminal, frontier, url]) =>
            '<tr><td>' +
            link(url, name) +
            '</td><td>' +
            esc(rank) +
            '</td><td>' +
            fmt(terminal, 2) +
            '</td><td>' +
            fmt(frontier, 2) +
            '</td></tr>',
        ),
      ) +
      '</section>'
    );
  }
  function notes() {
    const kinds = ['hypothesis', 'observation', 'reference', 'decision'],
      ids = ['program', ...state.studies.map((s) => s.id), ...extraRuns()];
    const es = state.events.filter((e) => kinds.includes(e.type) && (!arg || arg === e.run));
    return (
      title(
        'Caderno de pesquisa',
        'Hipóteses, referências e decisões vinculadas aos experimentos.',
        button('note', '', icon('plus') + ' Novo registro', 'primary'),
      ) +
      `<section class="panel"><div class="formbar"><label>Experimento<select id="noteFilter"><option value="">Todos os experimentos</option>${opts(ids, arg, runName)}</select></label></div>${
        es
          .toReversed()
          .map(
            (e) =>
              `<article class="note"><div class="actions">${badge(labels[e.type], e.type === 'decision' ? 'purple' : '')}<strong>${esc(runName(e.run))}</strong></div><p>${esc(e.data.title)}</p><span class="meta">${esc(date(e.time))} · ${esc(e.origin)}</span> ${e.data.source ? link(e.data.source, 'Consultar fonte') : ''}</article>`,
          )
          .join('') || '<div class="empty">Nenhum registro.</div>'
      }</section>` +
      (!arg || arg === 'program' ? benchmarks() : '')
    );
  }
  async function compare(version) {
    const parts = arg.split('/'),
      s = study(parts[0]) || study('xhigh');
    cRun = s.id;
    cArm = s.conditions.slice(1).includes(parts[1]) ? parts[1] : s.conditions[1];
    filter = parts[2] || 'all';
    if (!cache[cRun]) {
      const r = await fetch('/api/cases?run=' + cRun);
      if (!r.ok) throw Error('Falha ao carregar os pares');
      cache[s.id] = await r.json();
    }
    if (version !== generation) return;
    const v = cache[cRun],
      control = new Map(v[s.control].map((r) => [r.k, r]));
    comparison = v[cArm].map((r) => {
      const before = control.get(r.k);
      return {
        r,
        before,
        status: r.correct ? (before.correct ? 'kept' : 'gain') : before.correct ? 'loss' : 'miss',
      };
    });
    const group = {
      all: 'Todos',
      gain: 'Recuperados',
      loss: 'Perdidos',
      kept: 'Acertos mantidos',
      miss: 'Erros mantidos',
    };
    content.innerHTML =
      title('Comparações', 'Inspecione o mesmo candidato e a mesma semente nas duas condições.') +
      `<section class="panel"><div class="formbar"><label>Experimento<select id="compareStudy">${opts(
        state.studies.map((s) => s.id),
        cRun,
        runName,
      )}</select></label><label>Controle<input readonly value="${esc(state.labels[s.control])}" size="9"></label><label>Comparar com<select id="arm">${opts(s.conditions.slice(1), cArm, (v) => state.labels[v])}</select></label><label>Projeto ou candidato<input id="search" placeholder="Filtrar pares…" value="${esc(search)}"></label></div><div class="filters">${Object.entries(
        group,
      )
        .map(
          ([k, l]) =>
            `<button data-action="filter" data-key="${k}" class="${filter === k ? 'on' : ''}">${l} · ${k === 'all' ? comparison.length : comparison.filter((p) => p.status === k).length}</button>`,
        )
        .join('')}</div><div id="pairRows"></div></section>`;
    drawRows();
  }
  const switchName = {
    gain: 'Recuperado',
    loss: 'Perdido',
    kept: 'Acerto mantido',
    miss: 'Erro mantido',
  };
  function drawRows() {
    const filtered = comparison.filter(
      (p) =>
        (filter === 'all' || p.status === filter) &&
        (p.r.repo + ' ' + p.r.id).toLowerCase().includes(search.toLowerCase()),
    );
    const measured = filtered.map(({r}) => r.reasoning_tokens).filter(Number.isInteger).sort((a,b) => a-b);
    let usage = '';
    if (measured.length) {
      const mid = Math.floor(measured.length / 2);
      const median = measured.length % 2 ? measured[mid] : (measured[mid-1] + measured[mid]) / 2;
      const sum = measured.reduce((a,b) => a+b, 0);
      usage = `<p class="footnote">Tokens de raciocínio · ${esc(state.labels[cArm])} · ${fmt(sum)} no total · mediana de ${fmt(median, Number.isInteger(median) ? 0 : 1)} por tentativa · ${measured.length}/${filtered.length} com contagem</p>`;
    }
    q('#pairRows').innerHTML = filtered.length
      ? usage + table(
          ['Projeto / candidato', 'Semente', 'Implementação', 'Decisão', ...(measured.length ? ['Tokens de raciocínio'] : []), ''],
          filtered.map(
            ({ r, status }) =>
              `<tr><td>${button('pair', r.k, esc(r.repo), 'tbutton')}<div class="meta">${esc(r.id)}</div></td><td>${r.seed}</td><td>${r.clean ? 'Correta' : 'Defeituosa'}</td><td>${badge(switchName[status], status === 'gain' ? 'green' : status === 'loss' ? 'red' : '')}</td>${measured.length ? '<td>' + (r.reasoning_tokens == null ? '—' : fmt(r.reasoning_tokens)) + '</td>' : ''}<td>${button('pair', r.k, 'Inspecionar ' + icon('chev'))}</td></tr>`,
          ),
        )
      : '<p class="empty">Nenhum par corresponde ao filtro.</p>';
  }
  function pop(name, body) {
    q('#dialogBody').innerHTML =
      `<div class="dialogtop rowtop"><h2>${esc(name)}</h2><button class="close" data-action="close" aria-label="Fechar">×</button></div>` +
      body;
    dialog.showModal();
  }
  function usageText(r) {
    const parts = [];
    const total = r.tokens ?? r.generated_tokens;
    if (total != null) parts.push(fmt(total) + ' tokens gerados');
    parts.push(r.reasoning_tokens == null ? 'Contagem de raciocínio indisponível' : fmt(r.reasoning_tokens) + ' de raciocínio');
    if (r.final_tokens != null) parts.push(fmt(r.final_tokens) + ' na resposta final');
    if (r.cap != null) parts.push('limite de ' + fmt(r.cap));
    if (r.truncated != null) parts.push(r.truncated ? 'truncada' : 'sem truncamento');
    if (r.closed === false) parts.push('bloco de raciocínio sem fechamento');
    return esc(parts.join(' · '));
  }
  function caseColumn(r, n) {
    return `<div><h3>${esc(n)} ${badge(r.correct ? 'Acerto' : 'Erro', r.correct ? 'green' : 'red')}</h3><p class="footnote">Resposta final</p>${code(r.answer)}${r.referenceResult !== null ? `<p class="thin">Saída da referência</p>${code(JSON.stringify(r.referenceResult))}<p class="thin">Saída do candidato</p>${code(JSON.stringify(r.candidateResult))}` : `<p class="thin">${r.invalid ? 'Resposta inválida ou fora do domínio.' : 'Declaração de preservação.'}</p>`}<p class="footnote">${usageText(r)} · ${link(r.source, 'Resposta de origem')}</p>${r.reasoning_url ? link(r.reasoning_url, 'Ler raciocínio emitido') : r.reasoning_tokens != null ? '<small>Texto de raciocínio não arquivado nesta tentativa.</small>' : ''}</div>`;
  }
  function openPair(k) {
    const p = comparison.find((v) => v.r.k === k),
      s = study(cRun);
    pop(
      p.r.repo + ' · semente ' + p.r.seed,
      `${badge(switchName[p.status], 'purple')} <span class="meta">${esc(p.r.id)}</span><p class="gap">${esc(p.r.contract)}</p><details><summary>Código candidato</summary>${code(p.r.code)}</details><hr><div class="split">${caseColumn(p.before, state.labels[s.control])}${caseColumn(p.r, state.labels[cArm])}</div>`,
    );
  }
  function openCp(k) {
    const cp = state.checkpoints.find((c) => c.id === k),
      s = study(cp.run);
    pop(
      cp.label,
      `<div class="actions">${badge('LoRA', 'purple')}${badge('Descartado')}</div><p class="gap">${esc(s.decision)}</p><p class="thin">SHA-256 dos pesos</p>${code(cp.id)}<p class="thin">Revisão ancestral</p>${code(cp.parent)}<p>${fmt(cp.bytes / 1e6, 1)} MB · ${link(cp.weights, 'Pesos privados')}</p>${cp.files.map((f) => `<p class="gap">${link(f)}</p>`).join('')}${navlink('compare/' + cp.run + '/' + cp.arm, 'Abrir comparação ' + icon('arrow'))}`,
    );
  }
  function newNote() {
    pop(
      'Novo registro',
      `<form id="noteForm"><label>Experimento<select name="run">${opts(['program', ...state.studies.map((s) => s.id), ...extraRuns()], arg || 'program', runName)}</select></label><label>Tipo<select name="type">${opts(['observation', 'hypothesis', 'reference', 'decision'], 'observation', (k) => labels[k])}</select></label><label>Registro<textarea name="title" required maxlength="5000"></textarea></label><label>Fonte ou artefato (opcional)<input name="source" placeholder="https://…"></label><p id="formError"></p><button class="primary">Salvar no ledger</button></form>`,
    );
  }
  function route() {
    const raw = location.hash.slice(1) || 'overview',
      segments = raw.split('/');
    view = Object.hasOwn(paths, segments[0]) ? segments[0] : 'overview';
    arg = segments.slice(1).map(decodeURIComponent).join('/');
    if (dialog.open) dialog.close();
    render();
  }
  function render() {
    const v = ++generation;
    q('#nav').innerHTML = Object.entries(paths)
      .map(
        ([k, n]) =>
          `<a href="#${k}" class="${k === view ? 'active' : ''}" ${k === view ? 'aria-current="page"' : ''}>${icon(k)} ${n}</a>`,
      )
      .join('');
    q('#crumb').innerHTML =
      `${icon('folder')} Laboratório <span> / </span><strong>${paths[view]}</strong>`;
    q('#lock').innerHTML = icon('lock');
    if (view === 'compare') {
      compare(v).catch((e) => {
        if (v === generation) content.textContent = e.message;
      });
      return;
    }
    content.innerHTML = { overview, lineage, runs, notes }[view]();
  }
  async function refresh(force = false) {
    const r = await fetch('/api/state');
    if (!r.ok) throw Error('Ledger indisponível');
    const next = await r.json();
    const changed =
      !state || state.events.length !== next.events.length || state.watcher.state !== next.watcher.state;
    state = next;
    if (force || changed) {
      if (!dialog.open && (view !== 'compare' || !q('#search')?.matches(':focus'))) route();
    }
  }
  document.addEventListener('click', (e) => {
    const a = e.target.closest('[data-action]');
    if (!a) return;
    const k = a.dataset.key;
    const fn = {
      run: () => (location.hash = 'runs/' + encodeURIComponent(k)),
      pair: () => openPair(k),
      cp: () => openCp(k),
      note: newNote,
      close: () => dialog.close(),
      filter: () => (location.hash = `compare/${cRun}/${cArm}/${k}`),
    };
    fn[a.dataset.action]?.();
  });
  document.addEventListener('change', (e) => {
    if (e.target.id === 'compareStudy') {
      search = '';
      location.hash = 'compare/' + e.target.value;
    }
    if (e.target.id === 'arm') location.hash = `compare/${cRun}/${e.target.value}/all`;
    if (e.target.id === 'noteFilter') location.hash = 'notes/' + e.target.value;
  });
  document.addEventListener('input', (e) => {
    if (e.target.id === 'search') {
      search = e.target.value;
      drawRows();
    }
  });
  document.addEventListener('submit', async (e) => {
    if (e.target.id !== 'noteForm') return;
    e.preventDefault();
    const submit = e.target.querySelector('button');
    submit.disabled = true;
    try {
      const r = await fetch('/api/notes', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(Object.fromEntries(new FormData(e.target))),
      });
      if (!r.ok) throw Error((await r.json()).error);
      dialog.close();
      await refresh(true);
    } catch (err) {
      q('#formError').textContent = err.message;
      submit.disabled = false;
    }
  });
  window.addEventListener('hashchange', () => {
    if (state) route();
  });
  refresh(true).catch((e) => (content.textContent = e.message));
  setInterval(
    () =>
      refresh().catch(() => {
        q('.local').textContent = 'Conexão interrompida';
      }),
    5000,
  );
})();
