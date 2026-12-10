// Development domains and maintenance faults. Each row changes one expression in the upstream version.
const texts = ['', 'A', 'xy', 'alpha\n\nbeta', 'a\n  \nb', '\na\n', 'FooBAR2Zzz', 'aBaC', 'HTTPServer', 'v2API', 'Q'];
const arrays = [[1], [1,2], ['a','b','c'], [0,false,'',null,1], [1,2,1,3]];
module.exports = {
  'array-move': {
    spec:'Move the item at from to index to in a copy of the array; both indexes refer to the original length and negatives count from the end. Inputs: nonempty array of JSON scalars, two integer indexes both in [-length,length-1].',
    samples:arrays.flatMap(a=>a.flatMap((_,i)=>a.flatMap((_,j)=>[[a,i,j],[a,i-a.length,j-a.length]]))),
    mutations:[['array.length + to','array.length + to + 1'],['array.splice(startIndex, 0','array.splice(Math.max(0, startIndex - 1), 0'],['array.splice(from, 1)','array.splice(Math.abs(from), 1)']]
  },
  'indent-string': {
    spec:'Prefix each nonblank line with count copies of indent, unless includeEmptyLines is true, in which case prefix every line. Defaults: count=1, indent=one space, includeEmptyLines=false. Count is an integer 0..8, text and indent are strings of ASCII letters/spaces/newlines or punctuation excluding dollar signs. Options, if provided, have only these two keys.',
    samples:texts.flatMap(s=>[0,1,2,3].flatMap(n=>[[s,n],[s,n,{indent:'~',includeEmptyLines:true}],[s,n,{indent:'xy',includeEmptyLines:false}]])),
    mutations:[['options.indent.repeat(count)','options.indent'],['options.includeEmptyLines ?','false ?'],['count = 1','count = 2'],['return string;','return options.indent + string;']],
    extra:[['abc'],['y\n\nz']]
  },
  'repeat-string':{
    spec:'Return the input string concatenated n times. Inputs: string and nonnegative integer n up to 16.',
    samples:texts.flatMap(s=>Array.from({length:17},(_,n)=>[s,n])),
    mutations:[['num === 2) return str + str','num === 2) return str'],['num === 1) return str','num === 1) return str + str'],['str.length * num','str.length * (num + 1)']]
  },
  'decamelize':{
    spec:"Convert ASCII identifiers to lower case; insert the separator between lowercase letter or digit and uppercase, and before the last capital of an uppercase run when followed by lowercase letters or digits. Default separator is underscore. Inputs: ASCII alphanumeric string, optional punctuation separator (no dollar signs).",
    samples:['aBcD','ABCDelta','foo2B','XYfoo','HTTPServer','ab','2B','ZZa','unit9ID'].flatMap(s=>[[s],[s,'-'],[s,'']]),
    mutations:[["? '_' : sep","? '-' : sep"],['[a-z\\\\d]','[a-z]'],['.toLowerCase()','.toString()']].map(([a,b])=>[a.replace('\\\\d','\\d'),b])
  },
  'array-union':{
    spec:'Given one or more arrays of JSON scalars, concatenate the arrays and return unique values in first appearance order, using strict scalar equality.',
    samples:arrays.flatMap(a=>arrays.flatMap(b=>[[a,b],[a,a,b],[b,a,a]])),
    mutations:[['new Set([].concat(...arguments_))','new Set([].concat(...arguments_).reverse())'],['[].concat(...arguments_)','[].concat(...arguments_.slice(0, 1))'],['new Set([].concat(...arguments_))','[].concat(...arguments_)']]
  },
  'arr-flatten':{
    spec:'Given one possibly empty, arbitrarily nested dense JSON array containing only arrays and JSON scalars, return its scalar leaves in depth-first, left-to-right order, preserving duplicates and all falsy leaves. One argument.',
    valid:a=>a.length===1&&Array.isArray(a[0])&&leaves(a[0]),
    samples:[[],[1],[[1,2],3],[null,0,false,''],[[[[0]]],1],[[1,1],1],[[],[1],[2,3]]].map(a=>[a]),
    anchor:[[[[0],[false,null],2]],[0,false,null,2]],
    mutations:[['flat(cur, res) : res.push(cur)','res.push(...cur) : res.push(cur)'],[': res.push(cur)',': cur && res.push(cur)'],['var len = arr.length;','var len = Math.max(0, arr.length - 1);']]
  },
  'strip-final-newline':{
    spec:'Given one string, remove one trailing LF if present, then remove one trailing CR if present from the result. Preserve every other character. Domain: one JSON string.',
    valid:a=>a.length===1&&typeof a[0]==='string',
    samples:['','x','x\r','x\n','x\r\n','x\r\r','\n\n','\r\n\r\n','cat\n\r','  a \n'].map(s=>[s]),
    anchor:[['x\r\n\r\n'],'x\r\n'],
    mutations:[['if (input[input.length - 1] === LF)','while (input[input.length - 1] === LF)'],['if (input[input.length - 1] === CR)','if (false && input[input.length - 1] === CR)'],['input.slice(0, input.length - 1);','input.slice(1);']]
  },
  'longest':{
    spec:'Given one nonempty dense array of strings and safe integers, compare JavaScript UTF-16 lengths after converting integers to decimal strings. Return the earliest longest value as a string. No other input types.',
    valid:a=>a.length===1&&Array.isArray(a[0])&&a[0].length>0&&a[0].every(x=>typeof x==='string'||Number.isSafeInteger(x)),
    samples:[['ab','cd'],[2,'a'],['a',-245],[-39,'xy'],['a','aa'],['cat','longer','finish'],['',''],['😀','ab']].map(a=>[a]),
    anchor:[[['😀','ab',22]],'😀'],
    mutations:[['if (elen > longest)','if (elen >= longest)'],['ele = String(ele);','ele = "";'],['var longest = val.length;','var longest = 0;']]
  }
};
function leaves(value) {
  return Array.isArray(value) ? value.every(leaves) : value===null||['string','number','boolean'].includes(typeof value);
}
