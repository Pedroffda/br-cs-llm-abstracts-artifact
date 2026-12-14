"""Trabalho final -- Coleta dos metadados da SBC OpenLib (SOL) via OAI-PMH.

Baixa todas as páginas de ListRecords (oai_dc) do endpoint geral do SOL e salva o
XML bruto em data/raw/sol_oai/page_XXXXX.xml. Pode ser interrompido e retomado:
o estado (último resumptionToken) fica em data/raw/sol_oai/_state.json.

Uso:
    python scripts/tf_coleta_sol_oai.py            # coleta / retoma
    python scripts/tf_coleta_sol_oai.py --delay 2  # mais devagar
"""

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

BASE = "https://sol.sbc.org.br/index.php/index/oai"
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "sol_oai"
STATE = OUT / "_state.json"
UA = "Mozilla/5.0 (compatible; academic-research-harvester; ANONYMOUS_RESEARCH)"

TOKEN_RE = re.compile(r"<resumptionToken([^>]*)>([^<]*)</resumptionToken>", re.S)
SIZE_RE = re.compile(r'completeListSize="(\d+)"')


def fetch(url: str, tries: int = 6) -> str:
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read().decode("utf-8", errors="replace")
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            wait = 10 * (i + 1)
            print(f"  erro ({e}); nova tentativa em {wait}s", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"falhou após {tries} tentativas: {url}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--delay", type=float, default=1.5)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    state = json.loads(STATE.read_text()) if STATE.exists() else {"page": 0, "token": None, "done": False}
    if state.get("done"):
        print("Coleta já concluída.")
        return

    while True:
        if state["token"] is None and state["page"] == 0:
            url = f"{BASE}?verb=ListRecords&metadataPrefix=oai_dc"
        else:
            url = f"{BASE}?verb=ListRecords&resumptionToken={urllib.parse.quote(state['token'])}"

        xml = fetch(url)
        if "<error" in xml and "badResumptionToken" in xml:
            sys.exit("Token expirado. Apague data/raw/sol_oai/_state.json e recomece.")

        page = state["page"]
        (OUT / f"page_{page:05d}.xml").write_text(xml, encoding="utf-8")

        m = TOKEN_RE.search(xml)
        token = m.group(2).strip() if m else ""
        sz = SIZE_RE.search(m.group(1)) if m else None
        total = sz.group(1) if sz else state.get("total")
        state.update(page=page + 1, token=token or None, total=total)
        n = xml.count("<record>")
        print(f"página {page:05d}: {n} registros (total previsto: {total})", flush=True)

        if not token:
            state["done"] = True
            STATE.write_text(json.dumps(state))
            print("Coleta concluída.")
            return
        STATE.write_text(json.dumps(state))
        time.sleep(args.delay)


if __name__ == "__main__":
    main()
