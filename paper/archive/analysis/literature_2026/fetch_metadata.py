"""Collect primary-source metadata for the dated literature review; no model training."""
from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent
IDS = """2302.00275 2309.16020 2303.04249 2404.18873 2406.18572
2403.19584 2405.14702 2406.07227 2408.09474 2412.08907 2412.06781
2505.13731 2505.18700 2506.14674 2507.10473 2511.01082 2509.01910
2506.01277 2509.01341 2502.14638 2511.15705 2503.18142 2503.16423
2601.00388 2601.05432 2601.19155 2601.23064 2602.09463 2602.12617
2603.13628 2603.24376 2604.25390 2604.25533 2604.16248 2604.04017
2605.00912 2606.04133 2608.21761 2307.05845 2510.01448 2601.21278
2606.08918 2509.21573 2407.13862 2104.14995 2105.07645
1602.05314 1808.02130 2204.13861 2111.11952""".split()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    dest = ROOT / "metadata"
    dest.mkdir(exist_ok=True)
    for index, aid in enumerate(IDS, 1):
        target = dest / f"{aid}.json"
        if target.exists():
            continue
        url = f"https://arxiv.org/abs/{aid}"
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "AcademicLiteratureReview/1.0"})
            html = urllib.request.urlopen(request, timeout=25).read()
            soup = BeautifulSoup(html, "html.parser")
            meta = {}
            for item in soup.find_all("meta"):
                name = item.get("name", "")
                if name.startswith("citation_"):
                    meta.setdefault(name, []).append(item.get("content", ""))
            abstract = soup.select_one("blockquote.abstract")
            history = soup.select_one("div.submission-history")
            comments = soup.select_one("td.comments")
            journal = soup.select_one("td.jref")
            links = sorted({a["href"] for a in soup.select("a[href]") if any(s in a["href"] for s in ("github.com", "huggingface.co", "mlr.press", "openaccess.thecvf.com", "papers.nips.cc"))})
            record = {
                "arxiv_id": aid, "url": url, "checked_on": "2026-10-20",
                "title": meta.get("citation_title", [""])[0],
                "authors": meta.get("citation_author", []),
                "first_submission": meta.get("citation_date", [""])[0],
                "abstract": abstract.get_text(" ", strip=True) if abstract else "",
                "history": history.get_text(" ", strip=True) if history else "",
                "comments": comments.get_text(" ", strip=True) if comments else "",
                "journal_reference": journal.get_text(" ", strip=True) if journal else "",
                "project_links": links,
            }
            target.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"{index}/{len(IDS)} {aid}: {record['title']}", flush=True)
        except Exception as exc:
            print(f"{index}/{len(IDS)} {aid}: ERROR {type(exc).__name__}: {exc}", flush=True)
        time.sleep(3.1)


if __name__ == "__main__":
    main()
