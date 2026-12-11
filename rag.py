"""Task 1 (Part A) - search Kurinji Tiffin Service's policy documents.

This is the "R" (retrieval) in RAG. It works in three steps:
    1. load_chunks()  cuts every .md file in docs/ into paragraphs ("chunks")
    2. tokenize()     turns text into a list of useful lowercase words
    3. PolicySearch   scores every chunk against a question with BM25

Command line:  python rag.py "refund for late delivery"
"""
import math
import re
import sys
from pathlib import Path

# AI-assisted (Claude)
# Very common words that say nothing about the topic of a question.
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "to", "of", "and", "or", "in", "on",
    "for", "my", "i", "me", "you", "your", "we", "our", "it", "this", "that",
    "do", "does", "what", "how", "can", "with", "be", "if", "at", "by", "from",
}

# BM25 settings given in the task.
K1 = 1.5   # how quickly repeating the same word stops adding more score
B = 0.75   # how strongly long chunks are penalised (0 = not at all, 1 = fully)


def tokenize(text):
    """Return the lowercase words and numbers of text, without stop words."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [word for word in words if word not in STOPWORDS]


# AI-assisted (Claude)
def load_chunks(docs_dir="docs"):
    """Read every .md file in docs_dir and cut it into paragraphs.

    Returns a list of dicts: {"id": "refund_policy.md#2", "source": "refund_policy.md", "text": "..."}.
    Headings and empty blocks are skipped and do not use up a chunk number.
    """
    chunks = []
    for path in sorted(Path(docs_dir).glob("*.md"), key=lambda p: p.name):
        text = path.read_text(encoding="utf-8")
        number = 0  # chunk numbers start again from 1 in every file
        for block in re.split(r"\n\s*\n", text):
            block = block.strip()
            if not block or block.startswith("#"):
                continue
            number += 1
            chunks.append({"id": f"{path.name}#{number}", "source": path.name, "text": block})
    return chunks


# AI-assisted (Claude)
class PolicySearch:
    """BM25 search over the chunks of the policy documents."""

    def __init__(self, docs_dir="docs"):
        self.chunks = load_chunks(docs_dir)
        # The documents do not change while we run, so count the words only once.
        self._chunk_words = [tokenize(chunk["text"]) for chunk in self.chunks]
        total_words = sum(len(words) for words in self._chunk_words)
        # "or 1" avoids dividing by zero when there are no documents.
        self._avgdl = total_words / (len(self.chunks) or 1) or 1

    def _idf(self, word):
        """Inverse document frequency: a rare word scores high, a common word scores low."""
        n = len(self.chunks)
        df = sum(1 for words in self._chunk_words if word in words)
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def search(self, query, k=3):
        """Return up to k chunks (id, source, text, score), best score first.

        Equal scores are ordered by id A-Z. A chunk that shares no word with the query is left out.
        """
        # set(): a word repeated in the question counts once. sorted(): always add in the same order.
        idf = {word: self._idf(word) for word in sorted(set(tokenize(query)))}
        results = []
        for chunk, words in zip(self.chunks, self._chunk_words):
            # Long chunks contain more words by chance, so BM25 makes their matches worth less.
            length_penalty = K1 * (1 - B + B * len(words) / self._avgdl)
            score = 0.0
            for word, word_idf in idf.items():
                tf = words.count(word)
                if tf > 0:
                    score += word_idf * tf * (K1 + 1) / (tf + length_penalty)
            score = round(score, 3)
            if score > 0:
                results.append({**chunk, "score": score})
        results.sort(key=lambda result: (-result["score"], result["id"]))
        return results[:k]


# AI-assisted (Claude)
def main(argv=None):
    """Command line entry point. Returns the exit code: 0 = ok, 1 = no question given."""
    argv = sys.argv[1:] if argv is None else argv
    question = " ".join(argv).strip()
    if not question:
        print('usage: python rag.py "<question>"', file=sys.stderr)
        return 1
    for result in PolicySearch().search(question):
        print(f"{result['score']:.3f} {result['id']} {result['text'][:70]}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # so symbols such as the rupee sign print on Windows
    sys.exit(main())
