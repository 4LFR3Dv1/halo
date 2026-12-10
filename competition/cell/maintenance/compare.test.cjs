const {test} = require('node:test');
const assert = require('node:assert/strict');
const {mkdtempSync, mkdirSync, writeFileSync, rmSync} = require('node:fs');
const {tmpdir} = require('node:os');
const path = require('node:path');
const viewer = require('./viewer.cjs');

test('comparison keeps task, repetition and turn on their respective arms', t => {
  const dir = mkdtempSync(path.join(tmpdir(),'cell-comparison-'));
  const previous = process.env.CELL_MAINT_EVIDENCE;
  process.env.CELL_MAINT_EVIDENCE=dir;
  t.after(() => {
    if(previous===undefined) delete process.env.CELL_MAINT_EVIDENCE;
    else process.env.CELL_MAINT_EVIDENCE=previous;
    rmSync(dir,{recursive:true,force:true});
  });
  function response(id, n, message){
    const folder=path.join(dir,id);
    mkdirSync(folder,{recursive:true});
    writeFileSync(path.join(folder,'turn-'+String(n).padStart(2,'0')+'.json'),
      JSON.stringify({choices:[{message,finish_reason:'stop'}],usage:{}}));
  }
  function view(query){
    let output;
    viewer(new URL('http://localhost/maintenance?'+query),(status,html)=>output={status,html});
    return output;
  }
  response('page-prefetch-qwen-2',1,{content:'wrong turn'});
  response('page-prefetch-qwen-2',2,{content:'selected action'});
  response('page-prefetch-deepseek-1',1,{reasoning_details:[{text:'<sample>'}],tool_calls:[{id:'native-call'}]});
  const pair=view('compare=page-prefetch&qwen=2&deepseek=1&qwenTurn=2&deepseekTurn=1');
  assert.equal(pair.status,200);
  assert.match(pair.html,/selected action/);
  assert.doesNotMatch(pair.html,/wrong turn|<sample>/);
  assert.match(pair.html,/&lt;sample&gt;/);
  assert.match(pair.html,/native-call/);
  assert.match(pair.html,/não retornou texto/);
  assert.equal(view('compare=page-prefetch&qwen=2&qwenTurn=3').status,400);
  assert.equal(view('compare=page-prefetch&qwen=0').status,400);
  assert.equal(view('compare=..%2F').status,404);
});
