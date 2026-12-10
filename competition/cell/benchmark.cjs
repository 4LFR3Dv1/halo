const fs=require('node:fs'), path=require('node:path'), vm=require('node:vm');
const crypto=require('node:crypto'), {isDeepStrictEqual:eq}=require('node:util');
const tasks=require('./tasks.cjs');
const root=__dirname, p=(...xs)=>path.join(root,...xs);
const read=(...xs)=>fs.readFileSync(p(...xs),'utf8').replace(/\r\n/g,'\n');
const js=x=>JSON.stringify(x);
const hash=s=>crypto.createHash('sha256').update(s).digest('hex');
const system='Review the JavaScript implementation against the stated contract. If correct, return exactly {"clean":true}. Otherwise return exactly one JSON object with args (an array of valid arguments) and expected (the correct JSON return value) showing a behavioral difference. Predict the expected result from the specification. No explanation.';
function run(code,args) {
  const ctx=vm.createContext(Object.create(null),{codeGeneration:{strings:false,wasm:false}});
  const result=vm.runInContext('const module={exports:{}};\n'+code+'\nJSON.stringify(module.exports(...'+js(args)+'))',ctx,{timeout:150});
  return JSON.parse(result);
}
function verdict(code,args) {try{return {value:run(code,args)}}catch{return {error:true}}}
function cases() {
  const sources=JSON.parse(read('sources.json')), rows=[],training=[];
  if(new Set(sources.map(s=>s.repo)).size!==sources.length)throw Error('Source overlap');
  for(const s of sources) {
    const task=tasks[s.name], base=read('fixtures',s.name,'source.cjs');
    if(task.anchor&&!eq(run(base,task.anchor[0]),task.anchor[1]))throw Error('Bad manual anchor '+s.name);
    const samples=[...task.samples,...(task.extra||[])];
    const expected=samples.map(a=>run(base,a));
    const candidates=[base,...task.mutations.map(([a,b])=>{
      if(!base.includes(a))throw Error('Absent source expression in '+s.name+': '+a);
      return base.replace(a,b);
    })];
    for(const [v,code] of candidates.entries()) {
      const id=hash(s.repo+'\n'+code).slice(0,16), clean=v===0;
      const messages=[{role:'system',content:system},{role:'user',content:'Contract:\n'+task.spec+'\n\nCandidate:\n'+code}];
      const witnesses=samples.map((args,i)=>({args,expected:expected[i]})).filter(t=>!eq(verdict(code,t.args),{value:t.expected}));
      if(clean===Boolean(witnesses.length))throw Error('Wrong fault label '+s.name+' '+v);
      rows.push({id,task:s.name,split:s.split,clean,code,base,messages});
      if(s.split==='train'){
        const distinct=[...new Map(witnesses.map(w=>[js(w),w])).values()];
        distinct.sort((a,b)=>hash(js(a)+id).localeCompare(hash(js(b)+id)));
        for(const answer of clean?[{clean:true}]:distinct.slice(0,3))
          training.push({messages:[...messages,{role:'assistant',content:js(answer)}]});
      }
    }
  }
  return {rows,training};
}
function build(){
  const {rows,training}=cases();
  const out=p('frozen');fs.mkdirSync(out,{recursive:true});
  const ev=rows.filter(r=>r.split==='eval').sort((a,b)=>a.id.localeCompare(b.id)).map(({id,messages})=>({id,messages}));
  const files={'eval.jsonl':ev,'train.jsonl':training.sort((a,b)=>hash(js(a)).localeCompare(hash(js(b))))};
  for(const [n,records] of Object.entries(files)){
    const value=records.map(js).join('\n')+'\n', dst=p('frozen',n);
    if(fs.existsSync(dst)&&read('frozen',n)!==value)throw Error('Frozen data mismatch '+n);
    if(!fs.existsSync(dst))fs.writeFileSync(dst,value);
  }
  console.log('Verified',ev.length,'blinded candidates,',training.length,'execution-checked SFT rows');
}
function score(file,out,phaseOnly) {
  const {rows}=cases(), evals=rows.filter(r=>r.split==='eval');
  const responses=fs.readFileSync(file,'utf8').trim().split('\n').map(JSON.parse);
  const results=[],seen=new Set();
  for(const response of responses){
    const {id,seed,phase,answer}=response, r=evals.find(r=>r.id===id);
    const key=js([id,seed,phase]);
    if(!r||![11,29,47].includes(seed)||!['base','active','removed'].includes(phase)||seen.has(key))throw Error('Invalid result key '+key);
    seen.add(key);
    let clean=false,witness=false,badExpectation=false,valid=false;
    try{
      const x=JSON.parse(answer.trim());
      clean=eq(x,{clean:true});valid=clean;
      if(!clean&&eq(Object.keys(x).sort(),['args','expected'])&&Array.isArray(x.args)&&tasks[r.task].valid(x.args)){
        valid=true;
        const ref=verdict(r.base,x.args);
        badExpectation=!eq(ref,{value:x.expected});
        witness=!badExpectation&&!eq(verdict(r.code,x.args),ref);
      }
    }catch{}
    results.push({id,seed,phase,task:r.task,correctCandidate:r.clean,valid,declaredClean:clean,witness,badExpectation,correct:r.clean?clean:witness,alarm:r.clean&&valid&&!clean});
  }
  if(phaseOnly && (!['base','active','removed'].includes(phaseOnly)||results.some(r=>r.phase!==phaseOnly)))throw Error('Wrong phase');
  if(results.length!==evals.length*(phaseOnly?3:9))throw Error('Incomplete paired results: '+results.length);
  fs.writeFileSync(out,JSON.stringify(results,null,2));
}
module.exports={cases,run,verdict,system};
if(require.main===module){
  if(process.argv[2]==='build')build();else if(process.argv[2]==='score')score(process.argv[3],process.argv[4],process.argv[5]);
}
