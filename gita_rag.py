"""Easiest terminal RAG chatbot for life questions using The Bhagavad Gita PDF."""

import json, math, re, sys
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from pypdf import PdfReader

PDF = Path(__file__).parent / "The Bhagavad Gita.pdf"
STOP = {"a","an","the","is","are","was","were","be","in","on","at","to","for","of","with","by","as","and","or","but","if","so","that","this","i","me","my","we","you","your","it","what","when","why","how","do","does","can","should","would","not","no","about"}


def words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z]+", text.lower()) if len(w) > 2 and w not in STOP]


def load_chunks() -> list[dict]:
    """Extract one clean chunk per Shlok (verse + commentary) from the PDF."""
    text, pages = "", []
    for pno, page in enumerate(PdfReader(str(PDF)).pages[30:], start=31):
        lines = []
        for s in (l.strip() for l in (page.extract_text() or "").splitlines()):
            if not s or re.match(r"^(Chapter\s+\d+\s+\d+|\d+\s+The Bhagavad Gita)$", s):
                continue
            if "&&" in s or any(c in "Ÿ©ñ¶{}~" for c in s):
                lines.append("[SHLOK]")
            else:
                lines.append(s)
        pages.append((len(text), pno))
        text += "\n".join(lines) + "\n"

    # Match real (Chapter.Verse) markers that follow a Sanskrit [SHLOK] block
    seen = {}
    for m in re.finditer(r"\((\d{1,2}\.\d{1,2})\)", text):
        ch, vs = map(int, m.group(1).split("."))
        if 1 <= ch <= 18 and 1 <= vs <= 78:
            after_shlok = "[SHLOK]" in text[max(0, m.start() - 900) : m.start()]
            if m.group(1) not in seen or (after_shlok and not seen[m.group(1)][2]):
                seen[m.group(1)] = (m.start(), m.end(), after_shlok)

    ordered = sorted(seen.items(), key=lambda x: x[1][0])
    chunks = []
    for i, (cv, (start, end, _)) in enumerate(ordered):
        prev_end = ordered[i - 1][1][1] if i > 0 else 0
        next_start = ordered[i + 1][1][0] if i + 1 < len(ordered) else len(text)
        trans = " ".join(text[max(prev_end, start - 1000) : start].rsplit("[SHLOK]", 1)[-1].split())
        after = text[end : min(next_start, end + 1500)].split("[SHLOK]", 1)[0].strip()
        comm = " ".join(after[9:].split()) if after.startswith("Comments:") else ""
        page = next((p for pos, p in reversed(pages) if pos <= start), 0)
        full = f"Shlok {cv}: {trans}" + (f"\nCommentary: {comm}" if comm else "")
        chunks.append({"shlok": cv, "page": page, "translation": trans, "commentary": comm, "text": full, "words": words(full)})
    return chunks


def retrieve(query: str, chunks: list[dict], k: int = 3) -> tuple[int, list[tuple[dict, float]]]:
    """Simple TF-IDF retrieval returning (total_hits, top_k_chunks)."""
    q = words(query)
    if not q:
        return 0, []
    n = len(chunks)
    df = Counter(w for c in chunks for w in set(c["words"]))
    scored = []
    for c in chunks:
        tf = Counter(c["words"])
        score = sum(tf[w] * math.log(1 + n / (1 + df[w])) for w in q if tf[w]) / math.sqrt(len(c["words"]) or 1)
        if score > 0:
            scored.append((c, score))
    scored.sort(key=lambda x: x[1], reverse=True)
    return len(scored), scored[:k]


def run_rag(query: str, chunks: list[dict]) -> dict:
    """Answer a life question with a specific Shlok plus Hits, Correctness, Groundedness, and Chunks."""
    hits, top = retrieve(query, chunks)
    if not top:
        return {"answer": "No matching Shlok found.", "hits": 0, "correctness": 0.0, "groundedness": 0.0, "chunks": []}

    best = top[0][0]
    q_set = set(words(query))
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", best["commentary"]) if len(s.strip()) > 20]
    guide = " ".join(sorted(sents, key=lambda s: len(q_set & set(words(s))), reverse=True)[:2])
    body = f"{best['translation']} {guide}".strip()
    answer = f"Specific Shlok: Bhagavad Gita {best['shlok']} (Page {best['page']})\nVerse: {best['translation']}" + (f"\nGuidance: {guide}" if guide else "")

    chunk_words = {w for c, _ in top for w in c["words"]}
    ans_words = words(body)
    groundedness = round(sum(w in chunk_words for w in ans_words) / len(ans_words), 2) if ans_words else 0.0
    correctness = round(len(q_set & (set(best["words"]) | set(ans_words))) / len(q_set), 2) if q_set else 0.0
    return {
        "answer": answer, "hits": hits, "correctness": correctness, "groundedness": groundedness,
        "chunks": [{"shlok": c["shlok"], "page": c["page"], "score": round(s, 2), "text": c["text"]} for c, s in top],
    }


def show(res: dict) -> None:
    print(f"\n{'='*60}\n{res['answer']}\n{'-'*60}")
    print(f"Hits: {res['hits']} | Correctness: {res['correctness']:.0%} | Groundedness: {res['groundedness']:.0%}\n{'-'*60}\nChunks:")
    for i, c in enumerate(res["chunks"], 1):
        print(f"  [{i}] Shlok {c['shlok']} (Page {c['page']}, score={c['score']}): {c['text'][:200]}...")
    print("=" * 60 + "\n")


def serve(chunks: list[dict], port: int = 8000) -> None:
    html = """<!doctype html><html><body style="font-family:sans-serif;max-width:720px;margin:2rem auto">
    <h2>Bhagavad Gita RAG</h2><form onsubmit="f(event)"><input id="q" style="width:75%" placeholder="Ask about life..."><button>Ask</button></form>
    <pre id="o" style="white-space:pre-wrap;background:#f4f4f4;padding:1rem"></pre><script>
    async function f(e){e.preventDefault();const d=await(await fetch('/ask?q='+encodeURIComponent(q.value))).json();
    o.textContent=d.answer+'\\n\\nHits: '+d.hits+' | Correctness: '+Math.round(d.correctness*100)+'% | Groundedness: '+Math.round(d.groundedness*100)+
    '%\\n\\nChunks:\\n'+d.chunks.map((c,i)=>`[${i+1}] Shlok ${c.shlok} (Page ${c.page}): ${c.text.slice(0,200)}...`).join('\\n');}</script></body></html>"""

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            p = urlparse(self.path)
            is_api = p.path == "/ask"
            body = json.dumps(run_rag(parse_qs(p.query).get("q", [""])[0], chunks)) if is_api else html
            self.send_response(200)
            self.send_header("Content-Type", "application/json" if is_api else "text/html")
            self.end_headers()
            self.wfile.write(body.encode())
        def log_message(self, *args): pass

    print(f"Serving at http://localhost:{port}")
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()


if __name__ == "__main__":
    print("Loading The Bhagavad Gita.pdf...")
    chunks = load_chunks()
    print(f"Ready! Indexed {len(chunks)} Shlok chunks.\n")
    if len(sys.argv) > 1 and sys.argv[1] == "--serve":
        serve(chunks, int(sys.argv[2]) if len(sys.argv) > 2 else 8000)
    elif len(sys.argv) > 1:
        show(run_rag(" ".join(sys.argv[1:]), chunks))
    else:
        while (q := input("Ask a question about life (or 'quit'): ").strip()).lower() not in {"quit", "exit", "q"}:
            if q: show(run_rag(q, chunks))
