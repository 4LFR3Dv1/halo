/* Report outcomes for one test file in this Node process. */
const {run}=require("node:test");
const {resolve}=require("node:path");

const files=process.argv.slice(2).map(file=>resolve(file));
const stream=run({files,isolation:"none"});
const score={tests:0,passed:0,failed:0,assertions:0,outcomes:[]};
stream.on("data",({type,data})=>{
  if ((type==="test:pass" || type==="test:fail") && data.details?.type!=="suite") {
    const passed=type==="test:pass";
    score.tests++;
    score.passed+=Number(passed);
    score.failed+=Number(!passed);
    score.outcomes.push([data.name,passed]);
    if (!passed && data.details?.error?.cause?.code==="ERR_ASSERTION") score.assertions++;
  }
});
stream.on("end",()=>process.stdout.write("CELL_LOCAL_SCORE "+JSON.stringify(score)+"\n"));
