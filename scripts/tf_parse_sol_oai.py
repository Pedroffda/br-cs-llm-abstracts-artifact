"""Trabalho final -- Converte o XML bruto do OAI-PMH do SOL em uma tabela.

Entrada : data/raw/sol_oai/page_*.xml   (gerado por tf_coleta_sol_oai.py)
Saída   : data/processed/sol_artigos.csv  (1 linha por artigo)
          data/processed/sol_resumo_coleta.json  (contagens básicas)

Colunas principais: evento (sigla do SOL), ano, titulo_pt/en, resumo_pt/en,
autores, palavras-chave pt/en, idioma, doi, url.
"""

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "sol_oai"
OUT = ROOT / "data" / "processed"

NS = {
    "oai": "http://www.openarchives.org/OAI/2.0/",
    "oai_dc": "http://www.openarchives.org/OAI/2.0/oai_dc/",
    "dc": "http://purl.org/dc/elements/1.1/",
}
XML_LANG = "{http://www.w3.org/XML/1998/namespace}lang"
YEAR_RE = re.compile(r";\s*((?:19|20)\d{2})\b")


PT_SW = set("de da do das dos que não uma um para com os as em no na nos nas é são pelo pela este esta "
            "foram como mais sobre entre seu sua também".split())
EN_SW = set("the of and to in is are for with this that on by an be which from as these were our "
            "we it its".split())


def detect_lang(text: str) -> str:
    """Detecta pt/en pela proporção de palavras funcionais. As tags xml:lang do SOL
    não são confiáveis: o mesmo texto costuma vir repetido como pt-BR e en-US."""
    toks = re.findall(r"[a-zà-ú]+", text.lower())
    if len(toks) < 15:
        return "?"
    pt = sum(t in PT_SW for t in toks)
    en = sum(t in EN_SW for t in toks)
    if pt > 1.5 * en and pt >= 3:
        return "pt"
    if en > 1.5 * pt and en >= 3:
        return "en"
    return "?"


def clean(t: str | None) -> str:
    return re.sub(r"\s+", " ", t or "").strip()


def by_lang(md, tag: str) -> dict:
    """Agrupa os valores de um campo dc:<tag> pelo prefixo de idioma (pt/en/es...)."""
    out: dict[str, list[str]] = {}
    for el in md.findall(f"dc:{tag}", NS):
        lang = (el.get(XML_LANG) or "").split("-")[0].lower() or "xx"
        txt = clean(el.text)
        if txt:
            out.setdefault(lang, []).append(txt)
    return out


def parse_record(rec) -> dict | None:
    header = rec.find("oai:header", NS)
    if header is None or header.get("status") == "deleted":
        return None
    md = rec.find("oai:metadata/oai_dc:dc", NS)
    if md is None:
        return None

    set_spec = clean(header.findtext("oai:setSpec", default="", namespaces=NS))
    titles, descs, subjects = by_lang(md, "title"), by_lang(md, "description"), by_lang(md, "subject")
    sources = [clean(s.text) for s in md.findall("dc:source", NS)]
    source_pt = next((clean(s.text) for s in md.findall("dc:source", NS)
                      if (s.get(XML_LANG) or "").startswith("pt")), sources[0] if sources else "")
    idents = [clean(i.text) for i in md.findall("dc:identifier", NS)]
    date = clean(md.findtext("dc:date", default="", namespaces=NS))

    # Ano do evento/edição vem no dc:source ("...; 2019: Anais do ..."); dc:date é a data
    # de publicação no SOL (pode ser a data de digitalização de anais antigos).
    # Resumos: usa o idioma detectado no texto, não a tag. Textos repetidos contam uma vez.
    textos = list(dict.fromkeys(t for vals in descs.values() for t in vals))
    res = {"pt": [], "en": []}
    for t in textos:
        lang = detect_lang(t)
        if lang in res:
            res[lang].append(t)

    m = YEAR_RE.search(source_pt)
    ano = int(m.group(1)) if m else (int(date[:4]) if date[:4].isdigit() else None)

    return {
        "oai_id": clean(header.findtext("oai:identifier", default="", namespaces=NS)),
        "evento": set_spec.split(":")[0],
        "secao": set_spec.split(":")[1] if ":" in set_spec else "",
        "ano": ano,
        "data_publicacao_sol": date,
        "fonte": source_pt,
        "titulo_pt": " | ".join(titles.get("pt", [])),
        "titulo_en": " | ".join(titles.get("en", [])),
        "resumo_pt": " ".join(res["pt"]),
        "resumo_en": " ".join(res["en"]),
        "n_resumos_distintos": len(textos),
        "tags_idioma_resumo": ",".join(sorted(descs)),
        "palavras_chave_pt": "; ".join(subjects.get("pt", [])),
        "palavras_chave_en": "; ".join(subjects.get("en", [])),
        "autores": "; ".join(clean(c.text) for c in md.findall("dc:creator", NS)),
        "n_autores": len(md.findall("dc:creator", NS)),
        "idioma": clean(md.findtext("dc:language", default="", namespaces=NS)),
        "doi": next((i for i in idents if i.startswith("10.")), ""),
        "url": next((i for i in idents if i.startswith("http")), ""),
    }


def main() -> None:
    rows = []
    pages = sorted(RAW.glob("page_*.xml"))
    for p in pages:
        root = ET.parse(p).getroot()
        for rec in root.iterfind(".//oai:record", NS):
            r = parse_record(rec)
            if r:
                rows.append(r)

    df = pd.DataFrame(rows).drop_duplicates("oai_id")
    for c in ("resumo_pt", "resumo_en"):
        df[f"len_{c}"] = df[c].str.split().str.len().fillna(0).astype(int)
    df["bilingue"] = (df.len_resumo_pt >= 30) & (df.len_resumo_en >= 30)

    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "sol_artigos.csv", index=False)

    resumo = {
        "paginas_lidas": len(pages),
        "artigos": int(len(df)),
        "eventos_distintos": int(df.evento.nunique()),
        "com_resumo_pt": int((df.len_resumo_pt >= 30).sum()),
        "com_resumo_en": int((df.len_resumo_en >= 30).sum()),
        "bilingues_pt_en": int(df.bilingue.sum()),
        "por_ano": df.groupby("ano").size().sort_index().astype(int).to_dict(),
        "bilingues_por_ano": df[df.bilingue].groupby("ano").size().sort_index().astype(int).to_dict(),
        "top_eventos_bilingues": df[df.bilingue].evento.value_counts().head(30).astype(int).to_dict(),
    }
    (OUT / "sol_resumo_coleta.json").write_text(json.dumps(resumo, indent=2, ensure_ascii=False, default=str))
    print(json.dumps({k: v for k, v in resumo.items() if not isinstance(v, dict)}, indent=2))


if __name__ == "__main__":
    main()
