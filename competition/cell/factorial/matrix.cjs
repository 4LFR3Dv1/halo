const fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto');
const {isDeepStrictEqual:eq}=require('node:util');
const {cases,run,verdict,system}=require('../benchmark.cjs');
const dev=require('../tasks.cjs'),held=require('./holdout.cjs');
const root=__dirname,join=(...a)=>path.join(root,...a);
const hash=s=>crypto.createHash('sha256').update(s).digest('hex');
const read=(...a)=>fs.readFileSync(join(...a),'utf8').replace(/\r\n/g,'\n');
const arms=['skew_native','skew_mixed','even_native','even_mixed'];
function envelope(src){
  return src+'\nconst positional = module.exports;\nmodule.exports = function caller(...args) {\n  if (args.length === 1 && Array.isArray(args[0])) return positional(...args[0]);\n  return positional(...args);\n};';
}
function messages(contract,src){
  return [{role:'system',content:system},{role:'user',content:'Contract:\n'+contract+'\n\nCandidate:\n'+src}];
}
function frozen(name,rows){
  const text=rows.map(row=>JSON.stringify(row)).join('\n')+'\n';
  const file=join('frozen',name+'.jsonl');
  if(fs.existsSync(file)&&read('frozen',name+'.jsonl')!==text)throw Error('Frozen rows changed: '+name);
  fs.writeFileSync(file,text);
}
function training(){
  const original=cases(), rows=original.rows.filter(x=>x.split==='train');
  const rowFor=new Map(rows.map(r=>[r.messages[1].content,r]));
  const grouped=new Map();
  for(const x of original.training){
    const r=rowFor.get(x.messages[1].content);
    if(!grouped.has(r.task))grouped.set(r.task,[]);
    grouped.get(r.task).push({r, answer:JSON.parse(x.messages[2].content)});
  }
  for(const arm of arms){
    const balanced=arm.startsWith('even'), diverse=arm.endsWith('mixed');
    const slots=[];
    for(const [task,all] of grouped){
      const clean=all.find(x=>x.r.clean);
      const bug=all.filter(x=>!x.r.clean);
      // Round-robin first witnesses before second/third; all 16 faulty programs occur in each arm.
      const ranking=new Map();
      const sorted=bug.map(x=>{
        const seen=ranking.get(x.r.id)||0;ranking.set(x.r.id,seen+1);
        return {...x,seen};
      }).sort((a,b)=>a.seen-b.seen||a.r.id.localeCompare(b.r.id));
      const n=balanced?all.length/2:1;
      const selected=[...Array(n).fill(clean),...sorted.slice(0,all.length-n)];
      let witnessIndex=0;
      for(const [i,x] of selected.entries()){
        let answer=x.answer;
        const code=envelope(x.r.code),base=envelope(x.r.base);
        if(!x.r.clean){
          const packed=diverse && witnessIndex++%2===0;
          answer={...answer,args:packed?[answer.args]:answer.args};
          if(!eq(run(base,answer.args),answer.expected)||eq(verdict(code,answer.args),{value:answer.expected}))throw Error('Unverified '+arm+task);
        }else if(code!==base)throw Error('Wrong clean target');
        const contract=dev[task].spec+' Calling convention: positional arguments may alternatively be supplied packed into one array argument. A single array argument always denotes the complete positional argument list.';
        slots.push({sort:hash(task+' '+i),id:x.r.id,record:{messages:[...messages(contract,code),{role:'assistant',content:JSON.stringify(answer)}]}});
      }
    }
    if(slots.length!==52||new Set(slots.map(v=>v.id)).size!==21)throw Error('Exposure mismatch');
    frozen(arm,slots.sort((a,b)=>a.sort.localeCompare(b.sort)).map(v=>v.record));
  }
}
function evaluateSet(){
  const rows=[];
  for(const [name,t] of Object.entries(held)){
    const base=read('fixtures',name,'source.cjs');
    for(const [a,e] of t.anchors)if(!t.domain(a)||!eq(run(base,a),e))throw Error('Bad anchor '+name);
    const candidates=[base,...t.mutations.map(([a,b])=>{
      if(base.split(a).length!==2)throw Error('Mutation ambiguity '+name+a);
      return base.replace(a,b);
    })];
    for(const [i,src] of candidates.entries()){
      if(i&&!t.anchors.some(([a,e])=>!eq(verdict(src,a),{value:e})))throw Error('Mutation survived anchors '+name+i);
      rows.push({id:hash(name+' '+src).slice(0,20),name,base,src,clean:i===0,messages:messages(t.contract,src)});
    }
  }
  return rows.sort((a,b)=>a.id.localeCompare(b.id));
}
function score(dir) {
  const subjects=new Map(evaluateSet().map(x=>[x.id,x]));
  const result=[];
  for(const arm of ['base',...arms]){
    const seen=new Set();
    const records=fs.readFileSync(path.join(dir,arm+'.jsonl'),'utf8').trim().split('\n').map(line=>JSON.parse(line));
    for(const {id,seed,answer,phase} of records){
      const r=subjects.get(id), key=id+'_'+seed;
      if(!r||seen.has(key)||![11,29,47].includes(seed)||phase!==(arm==='base'?'base':'active'))throw Error('Bad key');
      seen.add(key);
      let clean=false,call=false,inDomain=false,expectedRight=false,witness=false;
      try{
        const x=JSON.parse(answer);
        clean=eq(x,{clean:true});
        call=eq(Object.keys(x).sort(),['args','expected']) && Array.isArray(x.args);
        inDomain=call&&held[r.name].domain(x.args);
        if(inDomain){
          const reference=verdict(r.base,x.args);
          expectedRight=eq(reference,{value:x.expected});
          witness=expectedRight&&!eq(verdict(r.src,x.args),reference);
        }
      }catch{}
      result.push({arm,id,seed,repo:r.name,cleanCandidate:r.clean,declaredClean:clean,call,inDomain,expectedRight,witness,
                   correct:r.clean?clean:witness,invalid:!(clean||inDomain),alarm:r.clean&&inDomain});
    }
    if(seen.size!==subjects.size*3)throw Error('Missing pairs '+arm);
  }
  fs.writeFileSync(path.join(dir,'scored.json'),JSON.stringify(result,null,2)+'\n');
}
if(process.argv[2]==='build'){
  fs.mkdirSync(join('frozen'),{recursive:true});training();
  frozen('eval',evaluateSet().map(({id,messages})=>({id,messages})));
}else if(process.argv[2]==='score')score(process.argv[3]);
