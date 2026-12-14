"""Trabalho final v3 -- gera textos de LLM com geradores NÃO-Claude (GPT, Gemini, modelo aberto).

Objetivo: testar se o detector treinado só com Claude (Haiku/Sonnet) transfere para outros geradores.
Mesmos prompts (tf_gera_llm.PROMPTS + tf_gera_llm_v2.PROMPTS), mesmo FORMATO JSON, lotes de 8, e os MESMOS
resumos-fonte do v2, mantendo o pareamento por doc_id:
  * polir / reescrever: os 150 documentos por idioma do conjunto Opus (mesmo modo que o Opus recebeu)
    -> documentos fora do treino do detector Claude (teste limpo);
  * formal / traduzir: 75 + 75 documentos por idioma sorteados entre os do treino Haiku/Sonnet (mesmo modo).
Total: 300 textos por gerador por idioma. O piloto (--piloto) gera só o 1º lote de cada (idioma, modo).

Backends:
  gpt    : OpenAI Chat Completions (OPENAI_API_KEY lida do .env do projeto; nunca impressa)
  gemini : CLI do Google Antigravity (`agy -p`), logado na conta do usuário
  aberto : exporta os prompts (--exporta) para rodar no desktop (tf_v3_gera_local.py) e importa a saída (--importa)

Saída: data/raw/llm_reescritos/pares_v3.jsonl (retomável; colunas da v2 + `modelo`) e
       data/raw/llm_reescritos/uso_v3.jsonl (tokens por chamada, para custo).
Uso:
  python scripts/tf_v3_gera.py gpt --modelo gpt-4o-mini [--piloto]
  python scripts/tf_v3_gera.py gemini --modelo gemini-4-neon-low [--piloto]
  python scripts/tf_v3_gera.py aberto --modelo Qwen/Qwen2.5-7B-Instruct --exporta lotes.jsonl [--piloto]
  python scripts/tf_v3_gera.py aberto --modelo Qwen/Qwen2.5-7B-Instruct --importa respostas.jsonl
"""

import argparse
import json
import os
import random
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tf_gera_llm as G  # noqa: E402
import tf_gera_llm_v2 as G2  # noqa: E402

ROOT = G.ROOT
RAW = G.OUT
SAIDA = RAW / "pares_v3.jsonl"
USO = RAW / "uso_v3.jsonl"
CWD = RAW / "_cwd_v3"          # diretório neutro (vazio) para o agy
CWD.mkdir(exist_ok=True)
SEED = 2027
LOTE = 8
N_POR_MODO = 75                 # formal/traduzir; polir/reescrever = docs do Opus (75 + 75)
PROMPTS = G2.PROMPTS
FORMATO = G.FORMATO


def amostra() -> pd.DataFrame:
    v2 = pd.read_json(RAW / "pares_v2.jsonl", lines=True)
    rng = random.Random(SEED)
    partes = []
    for lang in ("pt", "en"):
        op = v2[(v2.idioma == lang) & (v2.gerador == "opus")]
        partes.append(op.assign(fonte_par="opus"))
        for modo in ("formal", "traduzir"):
            d = v2[(v2.idioma == lang) & (v2.modo == modo)]
            partes.append(d.sample(N_POR_MODO, random_state=rng.randrange(10**6)).assign(fonte_par="treino"))
    df = pd.concat(partes, ignore_index=True)
    df = df.rename(columns={"humano": "resumo", "gerador": "gerador_claude"})
    # ordem estável dentro de cada (idioma, modo) para que o lote k seja sempre o mesmo
    df = df.sort_values(["idioma", "modo", "doc_id"]).reset_index(drop=True)
    df = df.sample(frac=1, random_state=SEED).sort_values(["idioma", "modo"], kind="stable")
    return df.reset_index(drop=True)[["doc_id", "fonte", "ano", "idioma", "origem_idioma", "modo", "resumo",
                                      "gerador_claude", "fonte_par"]]


def lotes(df: pd.DataFrame, ger: str, piloto: bool) -> list[tuple[str, pd.DataFrame]]:
    out = []
    for (lang, modo), g in df.groupby(["idioma", "modo"]):
        for k in range(0, len(g), LOTE):
            if piloto and k > 0:
                break
            out.append((f"{ger}-{lang}-{modo}-{k}", g.iloc[k:k + LOTE]))
    return out


def prompt_de(lote: pd.DataFrame) -> str:
    lang, modo = lote.idioma.iloc[0], lote.modo.iloc[0]
    itens = "\n".join(f"[{i + 1}] {t}" for i, t in enumerate(lote.resumo))
    return PROMPTS[(lang, modo)].format(n=len(lote)) + FORMATO + itens


def parse_json(txt: str) -> list:
    txt = txt.strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```[a-zA-Z]*\s*", "", txt)
        txt = re.sub(r"\s*```\s*$", "", txt)
    a, b = txt.find("["), txt.rfind("]")
    txt = txt[a:b + 1] if a >= 0 and b > a else txt
    try:
        return json.loads(txt)
    except json.JSONDecodeError:   # barras invertidas soltas (ex.: LaTeX) -> escapa
        txt_esc = re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", txt)
        try:
            return json.loads(txt_esc, strict=False)
        except json.JSONDecodeError:   # aspas internas sem escape ou vírgula final (ex.: Qwen em traduzir)
            pat = re.compile(r'\{\s*"id"\s*:\s*(\d+)\s*,\s*"texto"\s*:\s*"(.*?)"\s*\}(?=\s*,?\s*(?:\{\s*"id"|\s*\]))', re.S)
            itens = []
            for i, t in pat.findall(txt_esc):
                t = t.replace('\\"', '"').replace('\\n', '\n').replace('\\\\', '\\')
                itens.append({"id": int(i), "texto": t})
            if itens:
                return itens
            raise


# ───────────────────────── backends ─────────────────────────
def le_env(nome: str) -> str | None:
    env = ROOT / ".env"
    if env.exists():
        for l in env.read_text().splitlines():
            if l.strip().startswith(nome + "="):
                return l.split("=", 1)[1].strip().strip('"').strip("'") or None
    return None


def chama_gpt(prompt: str, modelo: str) -> tuple[str, dict]:
    import requests
    key = le_env("OPENAI_API_KEY")
    if not key:
        raise SystemExit("OPENAI_API_KEY ausente no .env")
    corpo = {"model": modelo, "messages": [{"role": "user", "content": prompt}]}
    if modelo.startswith("gpt-5"):          # sem raciocínio: como o modo "Instant" do ChatGPT e mais barato
        corpo["reasoning_effort"] = os.environ.get("GPT_REASONING", "none")
    r = requests.post("https://api.openai.com/v1/chat/completions", json=corpo, timeout=300,
                      headers={"Authorization": f"Bearer {key}"})
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
    d = r.json()
    return d["choices"][0]["message"]["content"], d.get("usage", {})


def chama_gemini(prompt: str, modelo: str) -> tuple[str, dict]:
    r = subprocess.run(["agy", "-p", prompt, "--model", modelo, "--output-format", "json", "--print-timeout", "600s"],
                       cwd=CWD, capture_output=True, text=True, timeout=700)
    d = json.loads(r.stdout)
    if d.get("status") != "SUCCESS":
        raise RuntimeError(str(d)[:200])
    return d["response"], d.get("usage", {})


BACKEND = {"gpt": chama_gpt, "gemini": chama_gemini}


def monta_linhas(chave, lote, resp_txt, ger, modelo) -> list[dict]:
    resp = {int(o["id"]): str(o["texto"]).strip() for o in parse_json(resp_txt)}
    return [dict(doc_id=r.doc_id, fonte=r.fonte, ano=int(r.ano), idioma=r.idioma, origem_idioma=r.origem_idioma,
                 modo=r.modo, gerador=ger, modelo=modelo, humano=r.resumo, llm=resp[i + 1], lote=chave)
            for i, r in enumerate(lote.itertuples()) if (i + 1) in resp and len(resp[i + 1].split()) >= 20]


def processa(chave, lote, ger, modelo, backend, tentativas=4):
    for t in range(tentativas):
        try:
            txt, uso = BACKEND[backend](prompt_de(lote), modelo)
            return monta_linhas(chave, lote, txt, ger, modelo), dict(lote=chave, gerador=ger, modelo=modelo, **uso)
        except Exception as e:  # noqa: BLE001
            print(f"  {chave}: tentativa {t + 1} falhou ({type(e).__name__}: {str(e)[:100]})", flush=True)
            time.sleep(5 * (t + 1))
    raise RuntimeError("lote falhou")


def feitos() -> set:
    return {json.loads(l)["lote"] for l in SAIDA.open()} if SAIDA.exists() else set()


def grava(linhas, uso=None):
    bloco = "".join(json.dumps(l, ensure_ascii=False) + "\n" for l in linhas).encode("utf-8")
    fd = os.open(SAIDA, os.O_WRONLY | os.O_APPEND | os.O_CREAT)   # uma escrita só: sem intercalar processos
    try:
        os.write(fd, bloco)
    finally:
        os.close(fd)
    if uso is not None:
        with USO.open("a", encoding="utf-8") as f:
            f.write(json.dumps(uso, ensure_ascii=False, default=str) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("gerador", choices=["gpt", "gemini", "aberto"])
    ap.add_argument("--modelo", required=True)
    ap.add_argument("--rotulo", help="nome do gerador na coluna `gerador` (padrão: o próprio backend)")
    ap.add_argument("--piloto", action="store_true")
    ap.add_argument("--modos", help="restringe aos modos listados (ex.: polir,reescrever)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--exporta"); ap.add_argument("--importa")
    a = ap.parse_args()
    ger = a.rotulo or a.gerador
    df = amostra()
    fe = feitos()
    if a.modos:
        df = df[df.modo.isin(a.modos.split(","))]
    todos = [(c, l) for c, l in lotes(df, ger, a.piloto) if c not in fe]
    print(f"{ger} ({a.modelo}): {len(todos)} lotes a gerar (já feitos: {sum(c.startswith(ger + '-') for c in fe)})", flush=True)

    if a.gerador == "aberto":
        if a.exporta:
            with open(a.exporta, "w", encoding="utf-8") as f:
                for c, l in todos:
                    f.write(json.dumps({"lote": c, "prompt": prompt_de(l)}, ensure_ascii=False) + "\n")
            print("exportado:", a.exporta)
        if a.importa:
            mapa = dict(todos)
            ok = falha = 0
            for l in open(a.importa, encoding="utf-8"):
                o = json.loads(l)
                if o["lote"] not in mapa:
                    continue
                try:
                    linhas = monta_linhas(o["lote"], mapa[o["lote"]], o["resposta"], ger, a.modelo)
                    grava(linhas, dict(lote=o["lote"], gerador=ger, modelo=a.modelo, **o.get("uso", {})))
                    ok += len(linhas)
                except Exception as e:  # noqa: BLE001
                    falha += 1
                    print("  falha ao ler", o["lote"], type(e).__name__, flush=True)
            print(f"importados {ok} textos; {falha} lotes com JSON inválido")
        return

    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(processa, c, l, ger, a.modelo, a.gerador): c for c, l in todos}
        for n, fut in enumerate(as_completed(futs), 1):
            try:
                linhas, uso = fut.result()
                grava(linhas, uso)
            except Exception as e:  # noqa: BLE001
                print("  lote perdido:", futs[fut], e, flush=True)
            if n % 5 == 0 or n == len(futs):
                print(f"  {n}/{len(futs)} lotes", flush=True)


if __name__ == "__main__":
    main()
