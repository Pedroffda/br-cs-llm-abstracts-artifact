"""Trabalho final -- Coleta no OpenAlex dos artigos de Computação com autores do Brasil.

Filtro: instituição de algum autor no Brasil + área principal "Computer Science"
(field 17) + possui resumo, de 2015 a 2026. Cada ano é coletado em paralelo
(paginação por cursor). Saída: data/raw/openalex_br_cs/ano_AAAA.jsonl.gz
(1 linha por artigo, com o resumo já reconstruído a partir do índice invertido).

Uso:
    python scripts/tf_coleta_openalex.py              # todos os anos
    python scripts/tf_coleta_openalex.py --anos 2023 2024 --workers 2
"""

import argparse
import gzip
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "openalex_br_cs"
API = "https://api.openalex.org/works"
FILTRO = "authorships.institutions.country_code:BR,primary_topic.field.id:17,has_abstract:true"
CAMPOS = ("id,doi,title,publication_year,publication_date,language,type,cited_by_count,"
          "abstract_inverted_index,primary_location,primary_topic,authorships")
UA = "Mozilla/5.0 (compatible; academic-research-harvester; ANONYMOUS_RESEARCH)"


def carrega_api_key() -> str:
    """Chave gratuita do OpenAlex (obrigatória para paginar com cursor).
    Lida de OPENALEX_API_KEY no ambiente ou no .env da raiz do projeto."""
    import os
    key = os.environ.get("OPENALEX_API_KEY", "")
    env = ROOT / ".env"
    if not key and env.exists():
        for linha in env.read_text().splitlines():
            if linha.strip().startswith("OPENALEX_API_KEY="):
                key = linha.split("=", 1)[1].strip().strip('"').strip("'")
    if not key:
        raise SystemExit("Defina OPENALEX_API_KEY no .env (chave grátis em https://openalex.org/settings/api)")
    return key


API_KEY = ""


def get_json(url: str, tries: int = 8) -> dict:
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise SystemExit(f"OpenAlex recusou a chave ({e.code}): {e.read()[:200]!r}")
            wait = 30 if e.code == 429 else 5 * (i + 1)
        except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError):
            wait = 5 * (i + 1)
        time.sleep(wait)
    raise RuntimeError(f"falhou: {url}")


def resumo(inv: dict | None) -> str:
    if not inv:
        return ""
    pos = [(p, w) for w, ps in inv.items() for p in ps]
    return " ".join(w for _, w in sorted(pos))


def enxuto(w: dict) -> dict:
    loc = w.get("primary_location") or {}
    src = loc.get("source") or {}
    topic = w.get("primary_topic") or {}
    insts = [i for a in w.get("authorships") or [] for i in a.get("institutions") or []]
    return {
        "openalex_id": w.get("id"),
        "doi": (w.get("doi") or "").replace("https://doi.org/", ""),
        "titulo": w.get("title"),
        "ano": w.get("publication_year"),
        "data": w.get("publication_date"),
        "idioma_openalex": w.get("language"),
        "tipo": w.get("type"),
        "citacoes": w.get("cited_by_count"),
        "veiculo": src.get("display_name"),
        "veiculo_tipo": src.get("type"),
        "subarea": (topic.get("subfield") or {}).get("display_name"),
        "topico": topic.get("display_name"),
        "n_autores": len(w.get("authorships") or []),
        "paises": sorted({i.get("country_code") for i in insts if i.get("country_code")}),
        "instituicoes_br": sorted({i.get("display_name") for i in insts if i.get("country_code") == "BR"}),
        "resumo": resumo(w.get("abstract_inverted_index")),
    }


def coleta_ano(ano: int) -> str:
    dest = OUT / f"ano_{ano}.jsonl.gz"
    if dest.exists():
        return f"{ano}: já coletado"
    tmp = dest.with_suffix(".tmp")
    cursor, n = "*", 0
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        while cursor:
            q = urllib.parse.urlencode({"filter": f"{FILTRO},publication_year:{ano}",
                                        "select": CAMPOS, "per_page": 200, "cursor": cursor,
                                        "api_key": API_KEY})
            d = get_json(f"{API}?{q}")
            for w in d.get("results", []):
                f.write(json.dumps(enxuto(w), ensure_ascii=False) + "\n")
                n += 1
            cursor = d.get("meta", {}).get("next_cursor") if d.get("results") else None
            time.sleep(0.2)
    tmp.rename(dest)
    return f"{ano}: {n} artigos"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--anos", type=int, nargs="*", default=list(range(2015, 2027)))
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    global API_KEY
    API_KEY = carrega_api_key()
    OUT.mkdir(parents=True, exist_ok=True)
    for t in OUT.glob("*.tmp"):  # restos de execuções interrompidas
        t.unlink()
    with ThreadPoolExecutor(args.workers) as ex:
        for fut in as_completed(ex.submit(coleta_ano, a) for a in args.anos):
            print(fut.result(), flush=True)


if __name__ == "__main__":
    main()
