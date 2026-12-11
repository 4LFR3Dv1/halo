"""Freeze author-written maintenance microtasks, input strata and independent expected outputs."""
import copy
import hashlib
import json
import random
from pathlib import Path

HERE=Path(__file__).resolve().parent
OFFSET="An edit [at, removed, inserted] replaces that many UTF-16 code units at at. For a position p strictly before at, keep p. Strictly after at+removed, shift it by inserted-removed. Every position in the closed interval [at,at+removed], including both boundaries, maps to at for side -1 and at+inserted for side 1. A history lists edits in application order, each in the coordinates at that step."
SPAN="Input intervals [lo,hi) have integer endpoints with lo<=hi. Ignore empty intervals. Sort by start, and merge overlapping intervals. If touch is true also merge adjacent intervals. Do not modify any input."
MAP="const m=(p,[a,d,n],s)=>p<a?p:p>a+d?p+n-d:a+(s===1?n:0);"
MERGE="""const merge=(xs,t)=>{const r=[];for(const [a,b] of xs.filter(([a,b])=>a<b).slice().sort((x,y)=>x[0]-y[0])){const q=r[r.length-1];if(q&&(a<q[1]||(t&&a===q[1])))q[1]=Math.max(q[1],b);else r.push([a,b]);}return r};"""

# id, split, signature, public contract, separately executed reference body
OFFSET_TASKS=[
 ("anchor","train","p,e,s","Return the transported position p for single edit e and side s.","return m(p,e,s)"),
 ("markers","train","ps,e,s","Return the transported positions of all ps for one edit e using the same side s, in input order.","return ps.map(p=>m(p,e,s))"),
 ("through","train","p,edits,s","Return the final position after applying all edits to p using side s each time.","return edits.reduce((v,e)=>m(v,e,s),p)"),
 ("undo","train","p,e,s","Return a backward-mapped position by applying the same rule to the inverse of edit e. An inverse exchanges its removed and inserted lengths.","return m(p,[e[0],e[2],e[1]],s)"),
 ("range","train","range,e","Return [mappedStart,mappedEnd] for range=[start,end], with side -1 for start and +1 for end.","return [m(range[0],e,-1),m(range[1],e,1)]"),
 ("delta","train","p,e,s","Return the signed movement of this anchor for one edit e, rather than the new absolute position.","return m(p,e,s)-p"),
 ("path","train","p,edits,s","Return the anchor history [initial, afterFirst, ...] for successive edits, using side s throughout.","const out=[p];for(const e of edits)out.push(p=m(p,e,s));return out"),
 ("affinities","train","marks,e","Each mark is [position,side]. Return only the new positions after one edit e, in the same order.","return marks.map(([p,s])=>m(p,e,s))"),
 ("bookmarks","eval","marks,edits","Return each [position,side] bookmark's final position after the complete history. Preserve input order and use its own side at every step.","return marks.map(([p,s])=>edits.reduce((v,e)=>m(v,e,s),p))"),
 ("unwind","eval","p,edits,s","Return the original-coordinate anchor by mapping backward through the history. Start with the last edit; the inverse exchanges removed and inserted lengths. Use s throughout.","return edits.reduceRight((v,[a,d,n])=>m(v,[a,n,d],s),p)"),
 ("text-edits","eval","p,changes,s","Each change is [at,removed,replacementString]. Return the final position after the history; count the inserted length in UTF-16 code units.","return changes.reduce((v,[a,d,t])=>m(v,[a,d,t.length],s),p)"),
 ("selection","eval","range,edits","Return the two final endpoints after the whole history. Transport start with side +1 and end with side -1, then return [min,max] of those two final positions.","const q=range.map((p,i)=>edits.reduce((v,e)=>m(v,e,i?-1:1),p));return [Math.min(...q),Math.max(...q)]"),
 ("stationary","eval","ps,edits,s","Return the original array indices whose final position after all edits equals their initial position. Preserve the original index order.","return ps.flatMap((p,i)=>edits.reduce((v,e)=>m(v,e,s),p)===p?[i]:[])"),
 ("changed-steps","eval","p,edits,s","Return the zero-based indices of edits that changed the current anchor. Compare each step to the immediately preceding position.","const out=[];edits.forEach((e,i)=>{const q=m(p,e,s);if(q!==p)out.push(i);p=q});return out"),
 ("transaction","train","p,batch,s","Here batch is in ORIGINAL coordinates, unlike a history. Entries are ordered and non-overlapping. Apply left-to-right, shifting each edit start by the cumulative length change of preceding entries. Return the final anchor.","let d=0;for(const [a,k,n] of batch){p=m(p,[a+d,k,n],s);d+=n-k}return p"),
 ("transactions","eval","p,batches,s","Each batch contains ordered non-overlapping edits in coordinates at the START OF THAT BATCH. Within it, correct each edit start by the net change from previous entries. Apply batches in order, resetting that correction at each batch. Return the final anchor.","for(const batch of batches){let d=0;for(const [a,k,n] of batch){p=m(p,[a+d,k,n],s);d+=n-k}}return p"),
 ("undo-transaction","eval","p,batch,s","Undo a transaction specified by ordered non-overlapping edits in ORIGINAL coordinates. First determine each edit start at the moment it was applied, taking account of earlier edits. From final position p, apply inverses in reverse order, swapping removed and inserted lengths; return the resulting position.","let d=0;const rev=[];for(const [a,k,n] of batch){rev.push([a+d,n,k]);d+=n-k}return rev.reduceRight((v,e)=>m(v,e,s),p)")
]
SPAN_TASKS=[
 ("coverage","probe_train","xs,touch","Return the normalized interval union, sorted.","return merge(xs,touch)"),
 ("count","probe_train","xs,touch","Return the number of output intervals in the normalized union.","return merge(xs,touch).length"),
 ("lengths","probe_train","xs,touch","Return the lengths of the normalized intervals in order.","return merge(xs,touch).map(([a,b])=>b-a)"),
 ("gaps","probe_train","xs,touch","Return all positive-length gaps between successive normalized intervals. Omit the two exterior gaps.","const r=merge(xs,touch);return r.slice(1).flatMap(([a],i)=>r[i][1]<a?[[r[i][1],a]]:[])"),
 ("longest","probe_eval","xs,touch","Return the longest normalized interval. Break a tie by smallest start; return null if none.","return merge(xs,touch).reduce((p,q)=>!p||q[1]-q[0]>p[1]-p[0]?q:p,null)"),
 ("bounds","probe_eval","xs,touch","Return an array of start positions of the normalized intervals, in order.","return merge(xs,touch).map(q=>q[0])"),
 ("inside","probe_eval","xs,touch,p","Return the index of the normalized interval that contains p under half-open membership, or -1.","return merge(xs,touch).findIndex(([a,b])=>a<=p&&p<b)"),
 ("covered","probe_eval","xs,touch","Return the total number of integer positions in the union, counted once.","return merge(xs,touch).reduce((n,[a,b])=>n+b-a,0)")
]


def transport(p,e,s):
    a,d,n=e
    if p<a:return p
    if p>a+d:return p-d+n
    return a+(n if s==1 else 0)


def path(p,es,s):
    ret=[p]
    for e in es:
        ret.append(transport(ret[-1],e,s))
    return ret


def normal(xs,t):
    # Construct connected components one interval at a time.
    out=[]
    for a,b in sorted((a,b) for a,b in xs if b>a):
        if out and (out[-1][1]>a or t and out[-1][1]==a):
            out[-1][1]=max(out[-1][1],b)
        else:
            out.append([a,b])
    return out


def fixture(kind,j,r):
    a=r.randrange(1,8); d=(j%4); n=(j*3+1)%5
    p=[a-1,a,a+d,a+d+1,a+(d//2)][j%5]
    e=[a,d,n]; s=[-1,1][(j//5+j)%2]
    es=[e,[max(0,a-1),j%3,2],[a+1,2,0]]
    if j%7==0:es=[]
    if j%7==1:es=es[:1]
    ps=[p,a+d,a+1,a-1,p] if j%6 else []
    marks=[[v,s if i%2 else -s] for i,v in enumerate(ps)]
    rg=sorted([p,a+d])
    q=transport(p,e,s)
    if kind=="anchor":return [p,e,s],q
    if kind=="markers":return [ps,e,s],[transport(v,e,s) for v in ps]
    if kind=="through":return [p,es,s],path(p,es,s)[-1]
    if kind=="undo":return [p,e,s],transport(p,[a,n,d],s)
    if kind=="range":return [rg,e],[transport(rg[0],e,-1),transport(rg[1],e,1)]
    if kind=="delta":return [p,e,s],q-p
    if kind=="path":return [p,es,s],path(p,es,s)
    if kind=="affinities":return [marks,e],[transport(v,e,k) for v,k in marks]
    if kind=="bookmarks":return [marks,es],[path(v,es,k)[-1] for v,k in marks]
    if kind=="unwind":return [p,es,s],path(p,[[x,z,y] for x,y,z in reversed(es)],s)[-1]
    if kind=="text-edits":
        texts=["","🌱","ab","🧪x","z"]
        changes=[[x,y,texts[(i+j)%5]] for i,(x,y,_) in enumerate(es)]
        units=[[x,y,len(t.encode("utf-16le"))//2] for x,y,t in changes]
        return [p,changes,s],path(p,units,s)[-1]
    if kind=="selection":return [rg,es],sorted([path(rg[0],es,1)[-1],path(rg[1],es,-1)[-1]])
    if kind=="stationary":return [ps,es,s],[i for i,v in enumerate(ps) if path(v,es,s)[-1]==v]
    if kind=="changed-steps":
        v=path(p,es,s)
        return [p,es,s],[i for i,(l,h) in enumerate(zip(v,v[1:])) if l!=h]
    if kind in ("transaction","transactions","undo-transaction"):
        batch=[[0,0,2],[a,d,n],[a+d+2,1,j%3]] if j%6 else []
        batches=[batch,[[0,1,0],[2,0,1]]] if j%4 else [[],batch,[]]
        def materialize(b):
            return [[x+sum(v-u for _,u,v in b[:i]),k,n] for i,(x,k,n) in enumerate(b)]
        if kind=="transactions":return [p,batches,s],path(p,[e for b in batches for e in materialize(b)],s)[-1]
        events=materialize(batch)
        if kind=="undo-transaction":events=[[x,n,k] for x,k,n in reversed(events)]
        return [p,batch,s],path(p,events,s)[-1]
    xs=[[a,a],[a+1,a+3],[a-2,a+1],[a+5,a+7],[a+5,a+7]]
    if j%3==0:xs.append([a+2,a+6])
    if j%4==0:xs=[[-3,-1],[1,4],[4,6],[0,0]]
    if j%7==0:xs=[]
    if j%7==1:xs=[[a,a]]
    r.shuffle(xs);t=bool(j%2);z=normal(xs,t)
    vals={"coverage":z,"count":len(z),"lengths":[b-a for a,b in z],
          "gaps":[[b,c] for (_,b),(c,_) in zip(z,z[1:]) if b<c],
          "longest":max(z,key=lambda x:x[1]-x[0],default=None),"bounds":[a for a,b in z],
          "inside":next((i for i,(a,b) in enumerate(z) if a<=p<b),-1),"covered":sum(b-a for a,b in z)}
    return ([xs,t,p] if kind=="inside" else [xs,t]),vals[kind]


def make():
    from reward import grade
    tasks=[]
    for k,(name,split,args,instruction,ref) in enumerate(OFFSET_TASKS+SPAN_TASKS):
        domain=OFFSET if k<len(OFFSET_TASKS) else SPAN
        prefix=MAP if domain==OFFSET else MERGE
        rng=random.Random(19413+k)
        cases=[fixture(name,j,rng) for j in range(30)]
        row={"id":name,"split":split,"args":args,"issue":domain+" "+instruction,"cases":cases}
        gold=grade(row,prefix+ref,True)
        assert gold["passed"]==len(cases),(name,gold)
        assert grade(row,"return null",True)["passed"]<len(cases)
        tasks.append(row)
    return tasks


if __name__=="__main__":
    rows=make()
    (HERE/"tasks.json").write_text(json.dumps(rows,ensure_ascii=True,indent=None)+"\n")
    print(len(rows),"validated contracts")
