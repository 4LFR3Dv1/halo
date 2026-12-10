"""Read paired outcomes and observed tool events, cross-checking each restart and final patch."""
from pathlib import Path
from collections import Counter
import argparse
import hashlib
import json

HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding="utf8"))
def sha(b):return hashlib.sha256(b).hexdigest()
def md_id(s):return "`"+s+"`"

def trial(path,start,spec,arm,rep):
    sub=read(path/"submitted.json");g=read(path/"grade.json")
    assert sub["id"]==spec["id"] and sub["arm"]==arm and sub["rep"]==rep
    assert sub["prefix"]==start["history"] and sub["starting_patch"]==start["patch"] and sub["remaining"]==start["remaining"]
    assert sub["final"]==g["sha256"]==sha((path/"submission.patch").read_bytes())
    tools=[]; usages=[]
    for n in range(1,sub["turns"]+1):
        raw=read(path/f"turn-{n:02}.json")
        assert str(raw["model"]).lower()=="qwen/qwen4-35b-a3b" and str(raw["provider"]).lower()=="primeintellect"
        usages.append(raw["usage"])
        step=read(path/f"step-{n:02}.json")["messages"]
        for tc,obs in zip(step[0].get("tool_calls") or [],step[1:]):
            name=tc["function"]["name"]
            try: args=json.loads(tc["function"]["arguments"])
            except ValueError:args={}
            try: value=json.loads(obs["content"])
            except ValueError:value=None
            item={"turn":n+spec["after"],"name":name}
            if name=="pytest" and isinstance(args,dict):
                item["paths"]=args.get("paths",[])
                item["exit"]=value.get("exit") if isinstance(value,dict) else None
            if name in ("write","replace") and isinstance(args,dict):
                item.update(path=args.get("path",""),accepted=value=="written")
            tools.append(item)
    return dict(rep=rep,arm=arm,passed=g["pass"],size=g["bytes"],public=g["public"]["exit"],hidden=g["hidden"]["exit"],
                turns=sub["turns"],stop=sub["stop"],sha256=sub["final"],calls=len(usages),
                reported_usd=sum(u["cost"] for u in usages),first_action=tools[0]["name"] if tools else None,
                tests=[t for t in tools if t["name"]=="pytest"],edits=[t for t in tools if t["name"] in ("write","replace")],
                tokens_in=sum(u["prompt_tokens"] for u in usages),tokens_out=sum(u["completion_tokens"] for u in usages))

def first_check(t):
    tests=t["tests"]
    if not tests:return "sem pytest"
    v=tests[0]
    return "pytest T"+str(v["turn"])+" ("+("sem código" if v.get("exit") is None else "exit "+str(v["exit"]))+")"

def fmt(t):
    symbol="passou" if t["passed"] else "falhou"
    edit=next((e for e in t["edits"] if e["accepted"]),None)
    edit_label="edição T"+str(edit["turn"]) if edit else "sem edição aceita"
    return f"{symbol} · começa com {t['first_action'] or 'texto'} · {edit_label} · {first_check(t)}"

def run(source,runs):
    specs=read(HERE/"pivots.json")
    seal=read(HERE/"seal.json")
    for name,value in seal["files"].items():
        assert sha((HERE/name).read_bytes().replace(b"\r\n",b"\n"))==value
    rows=[]
    for s in specs:
        base=read(source/s["id"]/"grade.json");ref=read(source/s["match"]/"grade.json")
        assert not base["pass"] and ref["pass"]
        start=seal["starts"][s["id"]]
        trials=[trial(runs/s["id"]/str(r)/a,start,s,a,r) for r in (1,2) for a in ("control","cue")]
        wins={a:sum(t["passed"] for t in trials if t["arm"]==a) for a in ("control","cue")}
        rows.append({"id":s["id"],"after":s["after"],"reference":s["match"],"prefix_sha256":start["history"],
                     "starting_patch":start["patch"],"remaining":start["remaining"],"prior_grade":{"public":base["public"]["exit"],"hidden":base["hidden"]["exit"],"bytes":base["bytes"]},
                     "reference_grade":ref["pass"],"control":wins["control"],"cue":wins["cue"],"delta":wins["cue"]-wins["control"],"trials":trials})
    assert len(rows)==12 and sum(len(r["trials"]) for r in rows)==48
    pos=sum(r["delta"]>0 for r in rows);neg=sum(r["delta"]<0 for r in rows)
    totals={a:sum(r[a] for r in rows) for a in ("control","cue")}
    receipts=[t for r in rows for t in r["trials"]]
    report={"rows":rows,"approved":totals,"pairs_with_positive_delta":pos,"pairs_with_negative_delta":neg,"equal":len(rows)-pos-neg,
            "usd":sum(t["reported_usd"] for t in receipts),"responses":sum(t["calls"] for t in receipts)}
    (HERE/"results.json").write_text(json.dumps(report,indent=2,ensure_ascii=True)+"\n",encoding="utf8")
    out=["# Intervenções nos pontos de decisão","",
         f"O Qwen4 passou em {totals['cue']} de 24 continuações com pista e em {totals['control']} de 24 controles. Nos 12 estados, a diferença favoreceu a pista em {pos}, favoreceu o controle em {neg} e foi zero em {len(rows)-pos-neg}. Todos os pares partiram do mesmo histórico e patch, com o mesmo saldo de orçamento e avaliação independente.","",
         f"As {report['responses']} respostas custaram US$ {report['usd']:.4f} de inferência segundo o provedor. A conta da Daytona é separada. A amostra foi escolhida por falha anterior. Há duas continuações por condição e estado, quatro repositórios e várias origens compartilhadas. Os resultados são exploratórios.","",
         "| Trajetória histórica | Intervir antes de | Acerto na mesma tarefa | Controle | Com pista | Diferença em aprovações |","|---|---:|---|---:|---:|---:|"]
    for r in rows:
        out.append(f"| {md_id(r['id'])} | T{r['after']+1} | {md_id(r['reference'])} | {r['control']}/2 | {r['cue']}/2 | {r['delta']:+d} |")
    out+=["","## O que vale replicar","",
          "Em attrs-1/initial, as duas continuações de controle passaram nos testes ocultos da nova funcionalidade e falharam na suíte pública. As duas com pista passaram nas duas suítes. O contraste específico é preservação de comportamento legado, com o contrato público já visível no turno 3. Na revisão livre do patch histórico da mesma tentativa, a pista aplicada na entrada teve 0/2 e o controle 1/2. A pista e o estado de partida diferem entre essas comparações.","",
          "Em python-semver-3/initial, as duas continuações com pista editaram o parser no turno 13 e passaram. O primeiro controle só o editou no turno 21; o segundo entregou um patch vazio. Ambos falharam no contrato oculto. Nenhuma das duas continuações aprovadas com pista chamou pytest. Há evidência para a intervenção composta e para a mudança observada no momento da edição. O papel causal de executar o teste sugerido permanece sem demonstração.","",
          "Em tablib-1/initial, as quatro continuações falharam no contrato oculto. Em prettytable-3/initial e tablib-1/intervention, as quatro passaram. O primeiro resultado pede outra hipótese para aquele estado; nos empates com sucesso, atribuir a recuperação à pista confundiria seu efeito com o de amostrar uma nova continuação.","",
          "Para o descendente, priorizar duas hipóteses em repositórios novos: preservar o comportamento legado ao ampliar os tipos aceitos e iniciar a implementação assim que o ponto de entrada e a validação forem localizados. Manter ação, observação e veredito vinculados no registro. Só promover um comportamento ao conjunto de treino depois de verificar transferência e regressões em tarefas distintas. Os casos deste piloto continuam reservados à avaliação."]
    out+=["","## Evidência por trajetória","","T indica o turno dentro da implementação ou da revisão de origem. O primeiro pytest é uma observação da continuação; o veredito usa as duas suítes do avaliador independente. Os nomes dos arquivos testados e todas as edições aceitas ou rejeitadas constam em results.json. A pista é transcrita exatamente como foi utilizada.",""]
    for s,r in zip(specs,rows):
        out += [f"### {s['id']}","","**Primeira oportunidade observável.** "+s["trigger"]+" "+s["better"],"",
                "**Trajetória aprovada de referência.** "+md_id(s['match'])+". "+s['comparison'],"","> "+s["cue"],"",
                "| Repetição | Controle | Com pista |","|---:|---|---|"]
        for i in [0,2]:
            out.append(f"| {i//2+1} | {fmt(r['trials'][i])} | {fmt(r['trials'][i+1])} |")
        out.append("")
    (HERE/"RESULTS.md").write_text("\n".join(out)+"\n",encoding="utf8")
    print(json.dumps({k:v for k,v in report.items() if k!="rows"}))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("source",type=Path);p.add_argument("runs",type=Path)
    a=p.parse_args();run(a.source,a.runs)
