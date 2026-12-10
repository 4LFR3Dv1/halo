// Local-only view over the fixed maintenance schedule. The controller owns this directory.
const fs = require('node:fs');
const path = require('node:path');
const tasks = require('./tasks.json');
const protocol = require('./protocol.json');

const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const attempts = new Map();
for (const t of tasks) for (const [arm, model] of Object.entries(protocol.models)) {
  for (let i=1; i<=protocol.attempts_per_model_task; i++) {
    attempts.set(t.id+'-'+arm+'-'+i, {task:t, arm, model, rep:i});
  }
}

function page(title, body) {
  return '<!doctype html><html lang="pt-BR"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+esc(title)+' · Cell</title><link rel="stylesheet" href="/style.css"><main id="content"><a href="/#runs/cell-maint-dev01">← Execução no ledger</a><h1>'+esc(title)+'</h1>'+body+'</main></html>';
}

function read(dir, file) {
  try { return fs.readFileSync(path.join(dir,file),'utf8'); }
  catch (error) { if (error.code === 'ENOENT') return null; throw error; }
}
function json(dir,file) {
  const raw=read(dir,file);
  return raw === null ? null : JSON.parse(raw);
}
function details(label,value) {
  if (value == null) return '';
  const text=typeof value==='string' ? value : JSON.stringify(value,null,2);
  return '<details><summary>'+esc(label)+'</summary><pre class="code">'+esc(text)+'</pre></details>';
}
const resultLabel=r=>r ? (r.pass?'Patch aprovado':'Patch reprovado') : '';

module.exports=function render(url,send){
  const root=process.env.CELL_MAINT_EVIDENCE;
  if (!root || !fs.existsSync(root)) return send(503,page('Trajetórias','<p>Configure CELL_MAINT_EVIDENCE com o diretório privado da rodada.</p>'),'text/html');
  const audit=json(path.join(__dirname,'audit'),'results.json');
  const reviews=new Map((audit?.pipe_cases || []).map(r=>[r.id,r]));
  if(url.searchParams.has('compare')) {
    const [status,html]=require('./compare.cjs')(url,root,reviews,{esc,page,json,read,details});
    return send(status,html,'text/html');
  }
  const id=url.searchParams.get('id');
  if (!id) {
    let done=0;
    const list=[];
    for (const [key,a] of attempts) {
      const folder=path.join(root,key),r=json(folder,'result.json'),err=json(folder,'infra.json');
      const status=resultLabel(r) || (err ? 'Falha de infraestrutura' : fs.existsSync(path.join(folder,'session.json')) ? 'Em andamento' : 'Aguardando');
      if(r)done++;
      const review=reviews.get(key);
      const auditStatus=review ? (review.audited_pass?'Aprovado':'Reprovado') : '—';
      list.push('<tr><td>'+esc(a.task.repo)+'</td><td>'+esc(a.arm)+' · '+esc(a.model.effort)+'</td><td>'+a.rep+'</td><td>'+status+'</td><td>'+auditStatus+'</td><td><a href="?id='+encodeURIComponent(key)+'">Inspecionar</a> · <a href="?compare='+encodeURIComponent(a.task.id)+'&amp;qwen='+a.rep+'&amp;deepseek='+a.rep+'">Comparar</a></td></tr>');
    }
    return send(200,page('Trajetórias de manutenção','<p>'+done+' de '+attempts.size+' tentativas pontuadas.</p><p><a class="primary" href="?compare=page-prefetch">Comparar Qwen4 e DeepSeek lado a lado</a></p><section class="panel scroll"><table><thead><tr><th>Repositório</th><th>Modelo</th><th>Repetição</th><th>Placar congelado</th><th>Auditoria de streaming</th><th></th></tr></thead><tbody>'+list.join('')+'</tbody></table></section>'),'text/html');
  }
  const a=attempts.get(id);
  if(!a)return send(404,{error:'Tentativa ausente'});
  const dir=path.join(root,id),result=json(dir,'result.json'),grade=json(dir,'grade.json');
  const steps=[];
  for(let n=1;n<=protocol.max_turns;n++){
    const suffix=String(n).padStart(2,'0')+'.json';
    const resp=json(dir,'turn-'+suffix);
    if(!resp)continue;
    const msg=resp.choices[0].message;
    const reasoning=msg.reasoning || msg.reasoning_content || msg.reasoning_details;
    steps.push('<section class="panel"><h2>Interação '+n+'</h2>'+
      details('Texto de raciocínio emitido',reasoning)+details('Resposta e ação',msg.content || msg.tool_calls)+
      details('Resultado das ferramentas',json(dir,'observation-'+suffix))+details('Uso reportado',resp.usage)+'</section>');
  }
  const body='<p><a href="/maintenance">Todas as tentativas</a> · <a href="?compare='+encodeURIComponent(a.task.id)+'&amp;qwen='+a.rep+'&amp;deepseek='+a.rep+'">Comparar modelos</a></p><section class="panel"><h2>'+esc(a.task.repo)+'</h2><p>'+esc(a.task.issue)+'</p><p>'+esc(a.model.id)+' · '+esc(a.model.provider)+' · '+esc(a.model.effort)+' · repetição '+a.rep+'</p>'+details('Commit inicial',a.task.sha)+details('Resultado congelado',result)+details('Auditoria de streaming',reviews.get(id))+details('Infraestrutura',json(dir,'infra.json'))+details('Patch entregue',read(dir,'submission.patch'))+details('Execução dos testes',grade)+'</section>'+steps.join('');
  return send(200,page(a.task.id+' · '+a.arm,body),'text/html');
};
