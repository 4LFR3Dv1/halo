const scalar=x=>x===null||['string','boolean','number'].includes(typeof x);
const vector=x=>Array.isArray(x)&&x.every(scalar);
const integer=Number.isSafeInteger;
module.exports={
  median:{
    contract:'One argument: a nonempty array of integers in [-1000000,1000000]. Return the numeric median of the sorted values, averaging the two central numbers when the length is even. Only the return value is evaluated.',
    domain:a=>a.length===1&&Array.isArray(a[0])&&a[0].length>0&&a[0].every(x=>integer(x)&&Math.abs(x)<=1000000),
    anchors:[[[[5,1,3]],3],[[[10,0]],5],[[[1]],1]],
    mutations:[['return a - b','return 0'],['values[half - 1] + values[half]','values[half] + values[half]']]
  },
  'array-uniq':{
    contract:'One argument: an array of JSON scalars. Return its distinct values in first-appearance order. Keep different scalar types distinct.',
    domain:a=>a.length===1&&vector(a[0]),
    anchors:[[[[1,1,2,0,false]],[1,2,0,false]],[[[]],[]]],
    mutations:[['new Set(array)','new Set(array.slice().reverse())'],['new Set(array)','new Set(array.filter(Boolean))']]
  },
  'strip-bom':{
    contract:'One string argument. Remove exactly one initial U+FEFF character if present; otherwise return the original string.',
    domain:a=>a.length===1&&typeof a[0]==='string',
    anchors:[[['\uFEFFa'],'a'],[['a'],'a'],[['\uFEFF\uFEFF'],'\uFEFF']],
    mutations:[['x.slice(1)','x.slice(2)'],['x.charCodeAt(0)','x.charCodeAt(1)']]
  },
  'arr-rotate':{
    contract:'Two arguments: an array of JSON scalars and an integer n in [-128,128]. Rotate the array right by n places (negative rotates left). Use wraparound and return an empty array when the input is empty.',
    domain:a=>a.length===2&&vector(a[0])&&integer(a[1])&&Math.abs(a[1])<=128,
    anchors:[[[[1,2,3],1],[3,1,2]],[[[1,2,3],4],[3,1,2]],[[[],0],[]]],
    mutations:[['-num % x.length','num % x.length'],['-num % x.length','-num']]
  },
  'arr-diff':{
    contract:'Two or three array arguments of JSON scalars. From the first remove every value occurring in any subsequent array (strict scalar equality). Preserve order and repetitions among the remaining elements.',
    domain:a=>[2,3].includes(a.length)&&a.every(vector),
    anchors:[[[[1,2,1,3],[2],[3]],[1,1]],[[[1,'1'],[1]],['1']]],
    mutations:[['idx < len','idx < Math.min(len, 2)'],['ele === val','String(ele) === String(val)']]
  }
};
