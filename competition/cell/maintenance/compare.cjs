const path = require('node:path');
const tasks = require('./tasks.json');
const protocol = require('./protocol.json');

const names = {qwen: 'Qwen4', deepseek: 'DeepSeek 1017'};
const arms = ['qwen', 'deepseek'];

function requestedNumber(params, key, fallback, max) {
  if (!params.has(key)) return fallback;
  const value = params.get(key);
  if (!/^\d+$/.test(value)) return null;
  const n = Number(value);
  return n >= 1 && n <= max ? n : null;
}

function emittedText(message) {
  return [message.reasoning, message.reasoning_content].find(v => typeof v === 'string' && v.trim())
    || (Array.isArray(message.reasoning_details) ? message.reasoning_details
      .map(v => v?.text).filter(v => typeof v === 'string' && v.trim()).join('\n\n') : '');
}

function actionLabel(choice) {
  const message = choice.message;
  if (message.tool_calls?.length) return 'chamada nativa';
  const text = (message.content || '').split('</think>').at(-1).trim().replace(/^```(?:json)?\s*|\s*```$/g,'');
  try {
    const action = JSON.parse(text);
    if (typeof action.finish === 'string') return 'conclusão';
    const ops = [...new Set((action.actions || []).map(x => x?.op).filter(x => typeof x === 'string'))];
    if (ops.length) return ops.join(' + ');
  } catch { /* Free text and incomplete JSON are retained in the response panel. */ }
  return choice.finish_reason === 'length' ? 'resposta truncada' : 'resposta';
}

module.exports = function comparison(url, root, reviews, helpers) {
  const {esc, page, json, read, details} = helpers;
  const params = url.searchParams;
  const task = tasks.find(t => t.id === params.get('compare'));
  if (!task) return [404, page('Tarefa ausente','<a href="/maintenance">Voltar às trajetórias</a>')];

  const repeat = {};
  const sides = [];
  for (const arm of arms) {
    repeat[arm] = requestedNumber(params, arm, 1, protocol.attempts_per_model_task);
    const turn = requestedNumber(params, arm+'Turn', 1, protocol.max_turns);
    if (!repeat[arm] || !turn) return [400,page('Seleção inválida','<a href="?compare='+encodeURIComponent(task.id)+'">Voltar à tarefa</a>')];
    const id = task.id+'-'+arm+'-'+repeat[arm];
    const dir = path.join(root,id);
    const turns = [];
    for (let n=1; n<=protocol.max_turns; n++) {
      const suffix = String(n).padStart(2,'0')+'.json';
      const resp = json(dir,'turn-'+suffix);
      if (resp) turns.push({n, suffix, choice:resp.choices[0], usage:resp.usage});
    }
    const selected = turns.find(t => t.n === turn);
    if (turns.length && !selected) return [400,page('Turno ausente','<a href="?compare='+encodeURIComponent(task.id)+'">Voltar à tarefa</a>')];
    sides.push({arm,id,dir,turns,selected,r:json(dir,'result.json'),audit:reviews.get(id)});
  }
  const option = (v, label, selected) => '<option value="'+esc(v)+'"'+(v===selected?' selected':'')+'>'+esc(label)+'</option>';
  const hidden = (k,v) => '<input type="hidden" name="'+esc(k)+'" value="'+esc(v)+'">';
  const label = (name,select) => '<label>'+esc(name)+select+'</label>';
  const select = (key,options) => '<select name="'+esc(key)+'">'+options.join('')+'</select>';
  const outcome = pass => pass?'Aprovado':'Reprovado';
  const filters = '<form class="formbar compare-form" method="get" action="/maintenance">'+
    label('Tarefa',select('compare',tasks.map(t => option(t.id,t.repo,task.id))))+
    arms.map(arm => label('Tentativa · '+names[arm],select(arm,Array.from({length:protocol.attempts_per_model_task},(_,i)=>option(i+1,String(i+1),repeat[arm]))))).join('')+
    '<button class="primary">Comparar</button></form>';
  const pair = (heading, render) => '<section class="panel"><h2>'+esc(heading)+'</h2><div class="trajectory-pair">'+sides.map(s=>'<div class="trajectory-side"><h3>'+esc(names[s.arm])+'</h3>'+render(s)+'</div>').join('')+'</div></section>';
  const summary = pair('Resultado por tentativa',s=>{
    const m=protocol.models[s.arm];
    const pass=s.audit?.audited_pass ?? s.r?.pass;
    const status=pass==null?'Sem pontuação':outcome(pass);
    return '<div class="actions"><span class="badge '+(pass==null?'':pass?'green':'red')+'">'+status+'</span><span>'+esc(m.effort)+' · '+esc(m.provider)+' · tentativa '+repeat[s.arm]+'</span></div>'+
      (s.audit?'<p>Placar congelado: '+outcome(s.audit.original_pass)+' · Auditado: '+outcome(s.audit.audited_pass)+'</p>':'')+
      '<p>'+s.turns.length+' turnos'+(s.r?' · '+(s.r.bytes ? esc(s.r.bytes)+' bytes de patch' : 'patch vazio'):'')+'</p>'+
      '<a href="?id='+encodeURIComponent(s.id)+'">Trajetória completa</a>';
  });
  const selectors = '<form class="panel" action="/maintenance" method="get">'+hidden('compare',task.id)+
    arms.map(a=>hidden(a,repeat[a])).join('')+'<h2>Turnos em comparação</h2><div class="trajectory-pair">'+
    sides.map(s=>label(names[s.arm],s.turns.length?select(s.arm+'Turn',s.turns.map(t=>option(t.n,t.n+' · '+actionLabel(t.choice),s.selected.n))):'Sem turnos registrados')).join('')+
    '</div><button class="textbtn">Mostrar turnos</button></form>';
  const interactions = pair('Raciocínio e ação',s=>{
    const t=s.selected;
    if (!t) return '<p>Sem resposta registrada.</p>';
    const m=t.choice.message;
    const text=emittedText(m);
    return '<p>Turno '+t.n+' · '+esc(actionLabel(t.choice))+'</p>'+
      (text?'<details open><summary>Raciocínio emitido</summary><pre class="code">'+esc(text)+'</pre></details>':'<p class="footnote">O provedor não retornou texto de raciocínio neste turno.</p>')+
      details('Resposta e ação solicitada',m.content || null)+details('Chamadas nativas',m.tool_calls)+
      details('Retorno das ferramentas',json(s.dir,'observation-'+t.suffix))+details('Uso reportado',t.usage);
  });
  const artifacts = pair('Patch e verificação',s=>{
    const patch=read(s.dir,'submission.patch');
    return (patch?details('Patch entregue',patch):'<p>'+ (patch===null?'Patch indisponível.':'Patch vazio.')+'</p>')+
      details('Resultados dos testes',json(s.dir,'grade.json'))+details('Auditoria com pipe real',s.audit);
  });
  return [200,page('Comparar trajetórias','<p><a href="/maintenance">Todas as tentativas</a></p>'+filters+
    '<section class="panel"><h2>'+esc(task.repo)+'</h2><p>'+esc(task.issue)+'</p><a href="https://github.com/'+esc(task.repo)+'/tree/'+esc(task.sha)+'">Commit '+esc(task.sha.slice(0,12))+'</a></section>'+
    summary+selectors+interactions+artifacts)];
};
