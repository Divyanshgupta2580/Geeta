"""Simple terminal RAG chatbot for life questions using The Bhagavad Gita PDF."""

import json
import math
import re
import sys
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from pypdf import PdfReader

PDF_PATH = Path(__file__).parent / "The Bhagavad Gita.pdf"
KRUTI_CHARS = set("Ÿ©ñ¶{}~")
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "as",
    "and", "or", "but", "if", "so", "than", "that", "this", "these", "those",
    "i", "me", "my", "we", "our", "you", "your", "he", "she", "it", "they",
    "what", "when", "where", "who", "why", "how", "do", "does", "did",
    "can", "could", "should", "would", "will", "shall", "may", "might",
    "have", "has", "had", "not", "no", "about", "into", "up", "out",
}


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens without stopwords, with light suffix trimming."""
    tokens = []
    for w in re.findall(r"[a-z]+", text.lower()):
        if w in STOPWORDS or len(w) <= 2:
            continue
        for suffix in ("ing", "ed", "es", "ly", "s"):
            if len(w) > len(suffix) + 3 and w.endswith(suffix):
                w = w[: -len(suffix)]
                break
        tokens.append(w)
    return tokens


def load_chunks(pdf_path: Path = PDF_PATH) -> list[dict]:
    """Extract one clean chunk per Shlok (verse + commentary) from the Gita PDF."""
    reader = PdfReader(str(pdf_path))
    full_text = ""
    page_spans = []

    # Skip frontmatter (first 30 pages) and strip headers / garbled Sanskrit lines
    for idx, page in enumerate(reader.pages[30:], start=31):
        lines = []
        saw_shlok_marker = False
        for raw in (page.extract_text() or "").splitlines():
            s = raw.strip()
            if not s:
                continue
            if re.match(r"^Chapter\s+\d+\s+\d+$", s) or re.match(r"^\d+\s+The Bhagavad Gita$", s):
                continue
            if "&&" in s or any(c in KRUTI_CHARS for c in s):
                if not saw_shlok_marker:
                    lines.append("[SHLOK]")
                    saw_shlok_marker = True
                continue
            saw_shlok_marker = False
            lines.append(s)

        start = len(full_text)
        full_text += "\n".join(lines) + "\n"
        page_spans.append((start, len(full_text), idx))

    def page_at(pos: int) -> int:
        for start, end, pno in page_spans:
            if start <= pos < end:
                return pno
        return 0

    # Locate each real (C.V) verse marker (preferring occurrences after [SHLOK])
    markers = {}
    for m in re.finditer(r"\((\d{1,2}\.\d{1,2})\)", full_text):
        cv = m.group(1)
        ch, vs = map(int, cv.split("."))
        if not (1 <= ch <= 18 and 1 <= vs <= 78):
            continue
        window = full_text[max(0, m.start() - 900) : m.start()]
        after_shlok = "[SHLOK]" in window
        if cv not in markers or (after_shlok and not markers[cv][2]):
            markers[cv] = (m.start(), m.end(), after_shlok)

    ordered = sorted(markers.items(), key=lambda item: item[1][0])
    chunks = []
    for i, (cv, (m_start, m_end, _)) in enumerate(ordered):
        prev_end = ordered[i - 1][1][1] if i > 0 else 0
        next_start = ordered[i + 1][1][0] if i + 1 < len(ordered) else len(full_text)

        # Translation sits between the last [SHLOK] (or previous verse) and (C.V)
        before = full_text[max(prev_end, m_start - 1000) : m_start]
        if "[SHLOK]" in before:
            before = before.rsplit("[SHLOK]", 1)[-1]
        translation = " ".join(before.split())

        # Commentary sits after (C.V) only when "Comments:" follows before the next verse
        after = full_text[m_end : min(next_start, m_end + 1500)]
        if "[SHLOK]" in after:
            after = after.split("[SHLOK]", 1)[0]
        after = after.strip()
        commentary = " ".join(after[len("Comments:"):].split()) if after.startswith("Comments:") else ""

        text = f"Shlok {cv}: {translation}"
        if commentary:
            text += f"\nCommentary: {commentary}"

        chunks.append({
            "shlok": cv,
            "page": page_at(m_start),
            "translation": translation,
            "commentary": commentary,
            "text": text,
            "tokens": tokenize(text),
        })
    return chunks


def retrieve(query: str, chunks: list[dict], top_k: int = 3) -> tuple[int, list[tuple[dict, float]]]:
    """Rank chunks using BM25 and return (total_hits, top_k_results)."""
    q_tokens = tokenize(query)
    if not q_tokens or not chunks:
        return 0, []

    n_docs = len(chunks)
    avg_len = sum(len(c["tokens"]) for c in chunks) / n_docs
    df = Counter()
    for c in chunks:
        df.update(set(c["tokens"]))

    k1, b = 1.5, 0.75
    scored = []
    for c in chunks:
        tf = Counter(c["tokens"])
        doc_len = len(c["tokens"])
        score = 0.0
        for t in q_tokens:
            if tf[t] == 0:
                continue
            idf = math.log((n_docs - df[t] + 0.5) / (df[t] + 0.5) + 1.0)
            denom = tf[t] + k1 * (1 - b + b * doc_len / avg_len)
            score += idf * (tf[t] * (k1 + 1)) / denom
        if score > 0:
            scored.append((c, score))

    scored.sort(key=lambda x: x[1], reverse=True)
    return len(scored), scored[:top_k]


def build_answer(query: str, results: list[tuple[dict, float]]) -> tuple[str, str]:
    """Compose a grounded answer (formatted_text, body_text) from the top Shlok."""
    if not results:
        msg = "No matching Shlok was found in The Bhagavad Gita for your question."
        return msg, msg

    best, _ = results[0]
    q_tokens = set(tokenize(query))

    # Pick up to 2 commentary sentences most relevant to the question
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", best["commentary"]) if len(s.strip()) > 20]
    ranked = sorted(sentences, key=lambda s: len(q_tokens & set(tokenize(s))), reverse=True)
    guidance = " ".join(ranked[:2]) if ranked else ""

    body = f"{best['translation']} {guidance}".strip()
    formatted = [
        f"Specific Shlok: Bhagavad Gita {best['shlok']} (Page {best['page']})",
        f"Verse: {best['translation']}",
    ]
    if guidance:
        formatted.append(f"Guidance: {guidance}")
    return "\n".join(formatted), body


def compute_metrics(query: str, answer_body: str, hits: int, results: list[tuple[dict, float]]) -> dict:
    """Compute Groundedness and Correctness scores from retrieved chunks."""
    if not results:
        return {"hits": 0, "groundedness": 0.0, "correctness": 0.0}

    chunk_tokens = set()
    for c, _ in results:
        chunk_tokens.update(c["tokens"])

    ans_tokens = tokenize(answer_body)
    # Groundedness: share of answer content tokens supported by retrieved chunks
    groundedness = (
        sum(1 for t in ans_tokens if t in chunk_tokens) / len(ans_tokens)
        if ans_tokens else 0.0
    )

    # Correctness: query coverage in top chunk/answer + retrieval confidence
    q_tokens = set(tokenize(query))
    top_chunk, top_score = results[0]
    top_tokens = set(top_chunk["tokens"]) | set(ans_tokens)
    query_coverage = len(q_tokens & top_tokens) / len(q_tokens) if q_tokens else 0.0
    confidence = min(1.0, top_score / 8.0)
    correctness = 0.7 * query_coverage + 0.3 * confidence

    return {
        "hits": hits,
        "groundedness": round(groundedness, 2),
        "correctness": round(correctness, 2),
    }


def run_rag(query: str, chunks: list[dict], top_k: int = 3) -> dict:
    """Run RAG pipeline and return structured answer, metrics, and chunks."""
    hits, results = retrieve(query, chunks, top_k=top_k)
    answer, answer_body = build_answer(query, results)
    metrics = compute_metrics(query, answer_body, hits, results)
    return {
        "query": query,
        "answer": answer,
        "hits": metrics["hits"],
        "correctness": metrics["correctness"],
        "groundedness": metrics["groundedness"],
        "chunks": [
            {
                "shlok": c["shlok"],
                "page": c["page"],
                "score": round(score, 2),
                "text": c["text"],
            }
            for c, score in results
        ],
    }


def ask(query: str, chunks: list[dict], top_k: int = 3) -> None:
    """Run RAG pipeline for one question and print answer, metrics, and chunks."""
    res = run_rag(query, chunks, top_k=top_k)

    print("\n" + "=" * 60)
    print(res["answer"])
    print("-" * 60)
    print(
        f"Hits: {res['hits']} | "
        f"Correctness: {res['correctness']:.0%} | "
        f"Groundedness: {res['groundedness']:.0%}"
    )
    print("-" * 60)
    print("Chunks:")
    for idx, c in enumerate(res["chunks"], start=1):
        preview = c["text"].replace("\n", " ")
        if len(preview) > 220:
            preview = preview[:220] + "..."
        print(f"  [{idx}] Shlok {c['shlok']} (Page {c['page']}, score={c['score']:.2f}): {preview}")
    print("=" * 60 + "\n")


HTML_PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>Bhagavad Gita RAG</title>
<style>body{font-family:system-ui,sans-serif;max-width:760px;margin:2rem auto;padding:0 1rem;line-height:1.5}
input{width:78%;padding:.6rem;font-size:1rem}button{padding:.6rem 1rem;font-size:1rem}
pre{background:#f5f5f5;padding:1rem;white-space:pre-wrap;border-radius:6px}</style></head>
<body><h2>Bhagavad Gita RAG Chatbot</h2>
<form id="f"><input id="q" placeholder="Ask a question about life..." autofocus>
<button>Ask</button></form><pre id="out">Ask any life question above.</pre>
<script>
f.onsubmit=async e=>{e.preventDefault();const r=await fetch('/ask?q='+encodeURIComponent(q.value));
const d=await r.json();out.textContent=d.answer+'\\n\\nHits: '+d.hits+' | Correctness: '+
Math.round(d.correctness*100)+'% | Groundedness: '+Math.round(d.groundedness*100)+
'%\\n\\nChunks:\\n'+d.chunks.map((c,i)=>`[${i+1}] Shlok ${c.shlok} (Page ${c.page}, score=${c.score}): ${c.text.slice(0,220)}...`).join('\\n');};
</script></body></html>"""


def serve(chunks: list[dict], port: int = 8000) -> None:
    """Start a simple HTTP server for browser and curl queries."""
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path == "/ask":
                q = parse_qs(parsed.query).get("q", [""])[0].strip()
                payload = json.dumps(run_rag(q, chunks)).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(payload)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode())

        def log_message(self, format, *args):
            pass

    print(f"Serving Gita RAG at http://localhost:{port}")
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


def main() -> None:
    print("Loading The Bhagavad Gita.pdf...")
    chunks = load_chunks()
    print(f"Ready! Indexed {len(chunks)} Shlok chunks.\n")

    if len(sys.argv) > 1:
        if sys.argv[1] == "--serve":
            port = int(sys.argv[2]) if len(sys.argv) > 2 else 8000
            serve(chunks, port=port)
            return
        ask(" ".join(sys.argv[1:]), chunks)
        return

    while True:
        try:
            query = input("Ask a question about life (or 'quit'): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if not query:
            continue
        if query.lower() in {"quit", "exit", "q"}:
            print("Goodbye!")
            break
        ask(query, chunks)


if __name__ == "__main__":
    main()
