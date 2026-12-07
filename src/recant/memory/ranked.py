"""Ranked any-term search (1.0.0a2): `Store.search(..., mode="any")`.

The lifted 0.4.2 search (`recant.store.search.search_memory`) wants every term on one entry, the way the grep arm
does. A question in a person's own words rarely says it that way. This mode matches an entry that carries any
salient term of the query and ranks the matches by a BM25-style score, over the same haystack the lifted search
reads, with the same status rules (contested pushed down, superseded only for a historical question or as a last
resort, always marked). Ranking is deterministic: score (rounded), then the lifted status rank, then the later day,
then the id.

Tokens: words of letters and digits, lower-cased (`plain`), stopwords dropped, one-character words dropped (digits
kept), and a small suffix fold on both sides so "deploys" meets "deploy" and "deploying"."""
from __future__ import annotations

import math
import re
from typing import Iterable, Sequence

from ..eval.search import plain
from ..store.search import TaskEntry, historical

K1, B = 1.2, 0.75

STOPWORDS = frozenset("""
a about above after again against all also am an and any are aren't as at be because been before being below between
both but by can can't cannot could couldn't did didn't do does doesn't doing don't down during each else ever few for
from further get gets got had hadn't has hasn't have haven't having he he'd he'll he's her here here's hers herself him
himself his how how's i i'd i'll i'm i've if in into is isn't it it's its itself just let's like me might more most
much must mustn't my myself no nor not now of off on once only or other ought our ours ourselves out over own really
same shall shan't she she'd she'll she's should shouldn't so some such than that that's the their theirs them
themselves then there there's these they they'd they'll they're they've this those through to too under until up upon
us very was wasn't we we'd we'll we're we've were weren't what what's when when's where where's which while who who's
whom why why's will with won't would wouldn't yes yet you you'd you'll you're you've your yours yourself yourselves
""".split())

_TOKEN = re.compile(r"[^\W_]+(?:'[^\W_]+)*", re.UNICODE)


def fold(word: str) -> str:
    """A small, fixed suffix fold (not a stemmer): plural and verb endings, only when three letters stay."""
    if word.endswith("'s"):
        word = word[:-2]
    word = word.replace("'", "")
    if not word.isalpha():
        return word

    def cut(w: str, suffix: str, repl: str = "") -> str:
        stem = w[: len(w) - len(suffix)] + repl
        return stem if w.endswith(suffix) and len(stem) >= 3 else w

    w = word
    if w.endswith("ies"):                                    # plurals
        w = cut(w, "ies", "y")
    elif w.endswith("sses") or re.search(r"(ch|sh|x|z)es$", w):
        w = cut(w, "es")
    elif w.endswith("s") and not w.endswith("ss"):
        w = cut(w, "s")
    if w.endswith("ing") or w.endswith("ed"):               # verb endings
        before = w
        w = cut(w, "ing") if w.endswith("ing") else cut(w, "ed")
        if w != before and len(w) >= 4 and w[-1] == w[-2] and w[-1] not in "lsz":
            w = w[:-1]                                       # planned, running
    if w.endswith("e") and len(w) >= 4:                       # schedule, scheduled, scheduling
        w = w[:-1]
    return w


def words(text: str) -> list[str]:
    """The text's word tokens, lower-cased, before stopwords are dropped or suffixes folded."""
    return _TOKEN.findall(plain(text))


def is_stopword(word: str) -> bool:
    return word in STOPWORDS or (len(word) < 2 and not word.isdigit())


def tokens(text: str) -> list[str]:
    """Salient tokens: stopwords and one-letter words out, suffixes folded. Order and repeats kept."""
    return [fold(w) for w in words(text) if not is_stopword(w)]


def query_tokens(terms: Iterable[str]) -> list[str]:
    out: list[str] = []
    for t in terms:
        if isinstance(t, str):
            for tok in tokens(t):
                if tok and tok not in out:
                    out.append(tok)
    return out


def _status_rank(e) -> tuple[bool, int]:
    """(superseded?, rank) with the lifted search's rules: open tasks first, contested pushed down."""
    if isinstance(e, TaskEntry):
        return False, e.trust_rank + (0 if e.record.status == "open" else 5)
    state = e.record.status.state
    if state == "superseded":
        return True, e.trust_rank + 20
    return False, e.trust_rank + (10 if state == "contested" else 0)


def search_ranked(entries: Sequence, terms: Sequence[str], *, max_entries: int, max_chars: int) -> tuple[str, list[str]]:
    """(text for the reader, ids returned). Any salient term matches; ranked by score, then status, then recency."""
    query = query_tokens(terms)
    if not query:
        return "No terms given.", []
    docs = [(e, tokens(e.haystack())) for e in entries]
    n = len(docs)
    avg = (sum(len(d) for _, d in docs) / n) if n else 0.0
    df = {q: sum(1 for _, d in docs if q in d) for q in query}
    idf = {q: math.log(1 + (n - df[q] + 0.5) / (df[q] + 0.5)) for q in query}
    scored, past = [], []
    for e, d in docs:
        tf = {q: d.count(q) for q in query}
        if not any(tf.values()):
            continue
        norm = K1 * (1 - B + B * (len(d) / avg if avg else 1))
        score = round(sum(idf[q] * tf[q] * (K1 + 1) / (tf[q] + norm) for q in query if tf[q]), 6)
        superseded, rank = _status_rank(e)
        (past if superseded else scored).append((score, rank, e))
    if past and (historical(list(terms)) or not scored):
        scored.extend(past)
    scored.sort(key=lambda s: s[2].id)                      # last tie-break: the id
    scored.sort(key=lambda s: s[2].day, reverse=True)       # then a later day first among equals (stable sorts)
    scored.sort(key=lambda s: (-s[0], s[1]))                # score, then status rank
    total = len(scored)

    def head(shown: int) -> str:
        return (f"{total} entr{'y' if total == 1 else 'ies'} match some term; showing {shown}." if total
                else "No entry carries any of the terms.")
    # code review r1: unlike the lifted search, the whole text (head and separators too) stays within max_chars
    out, ids, used = [], [], len(head(total))
    for _, _, e in scored:
        block = e.render()
        if len(ids) >= max_entries or used + 2 + len(block) > max_chars:
            break
        out.append(block)
        ids.append(e.id)
        used += 2 + len(block)
    return head(len(ids)) + ("\n\n" + "\n\n".join(out) if out else ""), ids


__all__ = ["STOPWORDS", "fold", "is_stopword", "query_tokens", "search_ranked", "tokens", "words"]
