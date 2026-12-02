"""Amostra cega para avaliação manual da RQ4 (domínio).

Lê 3.results/funnel/funnel_variants.csv, pega as variantes avaliadas na RQ4
(s4_in_domain não vazio) e sorteia, com seed 42, 30 variantes:

    LLM          True  False
    codex           5      3   (o Codex só tem 3 variantes False)
    gpt-4o-mini     5      6
    gemma2_9b       5      6
    total          15     15

Saídas (3.results/funnel/):
    rq4_manual_sheet.xlsx  planilha para os avaliadores, em ordem aleatória, sem LLM e sem
                           o resultado do critério: id, source_model, source_features,
                           added_features, rater_1, rater_2, note
    rq4_manual_key.csv     gabarito: id, llm, input, iteration, s4_in_domain

Uso (na raiz do repositório):
    .venv/bin/python scripts/sample_rq4_manual.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from replication import funnel  # noqa: E402
from replication.config import PATHS  # noqa: E402

SEED = 42
# (llm, s4_in_domain) -> quantidade sorteada
QUOTAS = {
    ("codex", True): 5, ("codex", False): 3,
    ("gpt-4o-mini", True): 5, ("gpt-4o-mini", False): 6,
    ("gemma2_9b", True): 5, ("gemma2_9b", False): 6,
}
OUT_DIR = PATHS["results"] / "funnel"
SHEET = OUT_DIR / "rq4_manual_sheet.xlsx"
KEY = OUT_DIR / "rq4_manual_key.csv"


def main() -> None:
    df = pd.read_csv(OUT_DIR / "funnel_variants.csv")
    rq4 = df.dropna(subset=["s4_in_domain"]).copy()
    rq4["s4_in_domain"] = rq4["s4_in_domain"].astype(bool)

    parts = []
    for (llm, flag), k in QUOTAS.items():
        pool = rq4[(rq4["llm"] == llm) & (rq4["s4_in_domain"] == flag)]
        if len(pool) < k:
            raise SystemExit(f"{llm} s4_in_domain={flag}: só {len(pool)} variantes, cota {k}")
        parts.append(pool.sample(n=k, random_state=SEED))
    sample = pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)
    sample.insert(0, "id", range(1, len(sample) + 1))
    assert len(sample) == 30 and sample["s4_in_domain"].sum() == 15

    orig = funnel.originals()
    sheet = pd.DataFrame({
        "id": sample["id"],
        "source_model": sample["input"].str.removesuffix(".uvl"),
        "source_features": [", ".join(orig[i]["features"]) for i in sample["input"]],
        "added_features": sample["added_features"].str.split(";").str.join(", "),
        "rater_1": "", "rater_2": "", "note": "",
    })
    key = sample[["id", "llm", "input", "iteration", "s4_in_domain"]]

    with pd.ExcelWriter(SHEET, engine="openpyxl") as xw:
        sheet.to_excel(xw, sheet_name="rq4_manual", index=False)
        ws = xw.sheets["rq4_manual"]
        widths = {"A": 5, "B": 28, "C": 80, "D": 50, "E": 10, "F": 10, "G": 40}
        for col, w in widths.items():
            ws.column_dimensions[col].width = w
        for row in ws.iter_rows(min_row=2, min_col=3, max_col=4):
            for cell in row:
                cell.alignment = cell.alignment.copy(wrap_text=True, vertical="top")
        ws.freeze_panes = "B2"
    key.to_csv(KEY, index=False)
    print(f"{SHEET.relative_to(ROOT)}: {len(sheet)} linhas")
    print(f"{KEY.relative_to(ROOT)}: gabarito gravado (não exibido)")


if __name__ == "__main__":
    main()
