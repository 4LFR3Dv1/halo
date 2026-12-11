"""Run each proposed JavaScript body in an isolated QuickJS context with no host callbacks."""
import json
import re
import quickjs


def grade(row,text,stopped):
    body=text.strip()
    fence=re.fullmatch(r"```(?:javascript|js)?[ \t]*\n(.*?)\n```",body,re.S|re.I)
    if fence:
        body=fence[1]
    total=len(row["cases"])
    passed=0
    if body and stopped:
        for args,expected in row["cases"]:
            ctx=quickjs.Context()
            ctx.set_time_limit(.08)
            ctx.set_memory_limit(12*1024*1024)
            try:
                # Serialize inputs and result independently of the generated function's lexical scope.
                ctx.eval('"use strict"; globalThis.candidate = function('+row["args"]+') {\n'+body+'\n};')
                jsargs=json.dumps(args,ensure_ascii=True)
                raw=ctx.eval("(()=>{const a="+jsargs+";const v=candidate(...a);return JSON.stringify([typeof v,v,a]);})()")
                ty,val,after=json.loads(raw)
                if ty!="undefined" and json.dumps(val,sort_keys=True)==json.dumps(expected,sort_keys=True) and after==args:
                    passed+=1
            except (quickjs.JSException,ValueError,TypeError):
                pass
    return {"passed":passed,"total":total,"reward":passed/total}
