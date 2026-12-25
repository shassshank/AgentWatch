"""
Deterministic evaluation metrics: no LLM, no network, same input -> same output.

Everything here is a *lexical proxy*. It compares words, not meaning, so a correct
paraphrase can score low and a wrong sentence built from the right words can score
high. Use it for CI smoke tests and trend lines next to the LLM judge, not instead of it.
"""
from __future__ import annotations

import re
from collections import Counter

from src.eval.judge import JudgeResult

_ARTICLES = {"a", "an", "the"}
_STOPWORDS = _ARTICLES | set(
    "and or but if of to in on at by for from with as is are was were be been being it its this that these those "
    "must shall should may can could will would do does did has have had not no they them their there we you your i "
    "what which who whom when where why how long many much any each every all than then so such about into".split()
)
_NUM = r"\d+(?:\.\d+)*"
_CITATION = re.compile(
    rf"(?:\b(?:articles?|art\.?|sections?|sec\.?|clauses?)|§+)\s*({_NUM}(?:\s*(?:,|&|and|or)+\s*\d+(?:\.\d+)+)*)",
    re.IGNORECASE,
)
_REFUSAL = re.compile(
    r"\b(?:do(?:es)? not|don't|doesn't|did not|didn't) (?:know|say|contain|specify|mention|state|provide|include|address)\b"
    r"|\b(?:cannot|can't|can not|unable to|not able to) (?:answer|determine|find|say|tell)\b"
    r"|\b(?:not enough|insufficient|no (?:relevant )?) ?information\b"
    r"|\bnot (?:specified|mentioned|stated|covered|provided|addressed)\b",
    re.IGNORECASE,
)


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+(?:\.\d+)*", text.lower())


def _content_words(text: str) -> list[str]:
    """Tokens minus stopwords, with a trailing plural "s" dropped."""
    return [
        t[:-1] if len(t) > 3 and t.endswith("s") and not t.endswith("ss") else t
        for t in _tokens(text) if t not in _STOPWORDS
    ]


def _coverage(words_of: str, inside: str) -> float | None:
    words = _content_words(words_of)
    if not words:
        return None
    pool = set(_content_words(inside))
    return sum(w in pool for w in words) / len(words)


def token_f1(answer: str, expected: str) -> float | None:
    """Bag-of-words F1 of answer vs expected (0-1); None without an expected answer.

    Limits: ignores word order, negation and synonyms; long correct answers lose precision.
    """
    want = Counter(t for t in _tokens(expected) if t not in _ARTICLES)
    if not want:
        return None
    got = Counter(t for t in _tokens(answer) if t not in _ARTICLES)
    common = sum((want & got).values())
    return 2 * common / (sum(want.values()) + sum(got.values()))


def exact_match(answer: str, expected: str) -> float | None:
    """1.0 if equal after dropping case, punctuation and articles, else 0.0; None without expected.

    Limits: only meaningful for short canonical answers; free-form text almost never matches.
    """
    want = [t for t in _tokens(expected) if t not in _ARTICLES]
    if not want:
        return None
    return float([t for t in _tokens(answer) if t not in _ARTICLES] == want)


def context_grounding(answer: str, context: str) -> float | None:
    """Share of the answer's content words that occur in the context (0-1).

    None when the context is empty, or the answer has no content words or is a refusal.
    Limits: paraphrases look ungrounded, and false claims reusing context words look grounded.
    """
    if not context.strip() or is_refusal(answer):
        return None
    return _coverage(answer, context)


def extract_citations(text: str) -> list[str]:
    """Article/section/clause numbers cited in text, unique, in order."""
    found = [n for m in _CITATION.finditer(text) for n in re.findall(_NUM, m.group(1))]
    return list(dict.fromkeys(found))


def citation_validity(answer: str, context: str) -> float | None:
    """Share of cited article/section numbers that also exist in the context; None if none cited.

    Limits: checks that the number exists, not that it supports the claim, and does
    not distinguish "Article 4" from "Section 4". A parent ("4") matches a child ("4.2").
    """
    cited = extract_citations(answer)
    if not cited:
        return None
    known = extract_citations(context)
    return sum(any(k == c or k.startswith(c + ".") for k in known) for c in cited) / len(cited)


def is_refusal(answer: str) -> bool:
    """True if the answer contains an "I don't know / the documents don't say" phrase.

    Limits: English phrase list; partial answers that contain such a phrase also match.
    """
    return bool(_REFUSAL.search(answer.replace("\u2019", "'")))


def compute_metrics(answer: str, context: str = "", expected: str = "") -> dict[str, float | None]:
    """All metrics for one sample (0-1 scale; None = not applicable). Lexical proxies, see each function."""
    values = {
        "token_f1": token_f1(answer, expected),
        "exact_match": exact_match(answer, expected),
        "context_grounding": context_grounding(answer, context),
        "citation_validity": citation_validity(answer, context),
        "refusal": float(is_refusal(answer)) if answer.strip() else None,
    }
    return {k: None if v is None else round(v, 4) for k, v in values.items()}


def average_metrics(rows: list[dict[str, float | None]]) -> dict[str, float | None]:
    """Mean of each metric over the rows where it applies; None if it applies nowhere."""
    out: dict[str, float | None] = {}
    for key in dict.fromkeys(k for row in rows for k in row):
        vals = [row[key] for row in rows if row.get(key) is not None]
        out[key] = round(sum(vals) / len(vals), 4) if vals else None
    return out


def heuristic_scorer(question: str, context: str, answer: str) -> JudgeResult:
    """Offline stand-in for the LLM judge (same 0-10 fields), built only from word overlap.

    Limits: cannot detect wrong facts phrased with context words, nor credit paraphrases.
    Scores are not comparable with LLM judge scores.
    """
    note = "Lexical heuristic (word overlap), not an LLM judge."
    recall = _coverage(question, context) or 0.0
    if not answer.strip():
        return JudgeResult(context_recall=round(recall * 10, 2), reasoning=f"{note} Empty answer.")
    if is_refusal(answer):
        faithful, halluc, relevance = 1.0, 0.0, 1.0 - recall
        detail = "Refusal: relevance is higher the less the context covers the question."
        claims: list[str] = []
    else:
        faithful = context_grounding(answer, context) or 0.0
        validity = citation_validity(answer, context)
        halluc = max(1.0 - faithful, 0.0 if validity is None else 1.0 - validity)
        relevance = _coverage(question, answer) or 0.0
        claims = [
            s for s in re.split(r"(?<=[.!?])\s+", answer.strip())
            if (_coverage(s, context) or 0.0) < 0.5 and _content_words(s)
        ]
        detail = f"{faithful:.0%} of answer words in context, {relevance:.0%} of question words in answer."
    return JudgeResult(
        faithfulness=round(faithful * 10, 2),
        answer_relevance=round(relevance * 10, 2),
        context_recall=round(recall * 10, 2),
        hallucination_score=round(halluc * 10, 2),
        overall=round((faithful + relevance + (1.0 - halluc)) / 3 * 10, 2),
        reasoning=f"{note} {detail}",
        hallucinated_claims=claims,
    )
