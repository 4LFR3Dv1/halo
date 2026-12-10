const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {isDeepStrictEqual: eq} = require('node:util');
const {verdict} = require('../benchmark.cjs');
const contracts = require('../factorial/holdout.cjs');

const root = path.join(__dirname, '../factorial');
const read = file => fs.readFileSync(file, 'utf8').replace(/\r\n/g, '\n');
const jsonl = file => read(file).trim().split('\n').map(line => JSON.parse(line));
const key = r => r.id + '_' + r.seed;
const prior = JSON.parse(read(path.join(root,'results/scored.json'))).filter(r => r.arm === 'base');
const programs = new Map(jsonl(path.join(root,'frozen/eval.jsonl')).map(r =>
  [r.id, r.messages[1].content.split('\n\nCandidate:\n')[1]]));
const reference = Object.fromEntries(Object.keys(contracts).map(name =>
  [name, read(path.join(root, 'fixtures', name, 'source.cjs'))]));
const priorByKey = new Map(prior.map(r => [key(r),r]));
function classify(row) {
  const old = priorByKey.get(key(row));
  assert(old);
  let reply;
  try { reply = JSON.parse(row.answer); } catch {}
  const clean = eq(reply, {clean:true});
  const call = !!reply && eq(Object.keys(reply).sort(), ['args','expected']) && Array.isArray(reply.args);
  const inDomain = call && contracts[old.repo].domain(reply.args);
  let distinguishes = false, expectedRight = false;
  if (inDomain) {
    const ref = verdict(reference[old.repo],reply.args);
    expectedRight = eq(ref,{value:reply.expected});
    distinguishes = !eq(ref,verdict(programs.get(row.id),reply.args));
  }
  const witness = distinguishes && expectedRight;
  return {id:row.id, seed:row.seed, repo:old.repo, cleanCandidate:old.cleanCandidate,
          clean, call, inDomain, distinguishes, expectedRight, witness,
          correct:old.cleanCandidate ? clean : witness, invalid:!(clean || inDomain),
          alarm:old.cleanCandidate && inDomain};
}

function index(rows) {
  const indexed = new Map(rows.map(r => [key(r),classify(r)]));
  assert.equal(rows.length,45);
  assert.deepEqual(new Set(indexed.keys()),new Set(priorByKey.keys()));
  return indexed;
}

const off = index(jsonl(path.join(root,'results/base.jsonl')));
for (const [k,r] of off) {
  const old = priorByKey.get(k);
  for (const field of ['call','inDomain','expectedRight','witness','correct','invalid','alarm']) {
    assert.equal(r[field], old[field]);
  }
  assert.equal(r.clean,old.declaredClean);
}

if (process.argv[2] === '--off') {
  console.log('Historical grading reproduced for all 45 pairs.');
} else {
  const xhigh = index(jsonl(path.join(__dirname,'results/xhigh.jsonl')));
  const pairs = [...off].map(([k,before]) => ({off:before,xhigh:xhigh.get(k)}));
  fs.writeFileSync(path.join(__dirname,'results/pairs.json'),JSON.stringify(pairs,null,2)+'\n');
}
