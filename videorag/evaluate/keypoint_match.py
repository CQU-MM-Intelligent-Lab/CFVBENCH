"""CPU-only windowed keypoint matching for CFVBench."""
from collections.abc import Mapping, Sequence
from decimal import Decimal
from functools import lru_cache
from itertools import chain
import os
from pathlib import Path
import re
import unicodedata

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MODALITIES = ("video", "text")
_TOKEN = re.compile(r"\d+(?:\.\d+)?%?|[^\W\d_]+", re.UNICODE)
_BOUNDARY = re.compile(r"\n+|(?<=[!?;])\s+|(?<=\.)\s+(?=[*#\"'A-Z])")
_STOP = frozenset(
    "a an the this that these those of in on to for by from as at with and or "
    "is are was were be been being his her its their it they them he she which "
    "who while when where about during into shown shows showing video".split()
)
_NUMBERS = dict(zip(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split(),
    map(str, range(21)),
))
_MONTHS = dict(zip("jan feb mar apr jun jul aug sep sept oct nov dec".split(),
                   "january february march april june july august september september october november december".split()))
_NEGATION = re.compile(r"\b(?:no|not|never|without)\s+(?:(?:a|an|the|wearing|using|any|really)\s+)?(\w+)", re.I)
_CONJUNCTION = re.compile(r",\s+and\s+(?=he\b|she\b|they\b|it\b)", re.I)
# Require lexical support even for semantically similar text.
BLEND_THRESHOLD = 0.62
SEMANTIC_THRESHOLD = 0.77
MIN_RECALL = 0.24


def _tokens(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    text = re.sub(r"\b(\d+)(st|nd|rd|th)\b", r"\1", text)
    text = re.sub(r"\b(\d+(?:\.\d+)?)\s+percent\b", r"\1%", text)
    scales = {"k": 1000, "m": 10**6, "b": 10**9, "thousand": 1000,
              "million": 10**6, "billion": 10**9}
    text = re.sub(r"\b(\d+(?:\.\d+)?)\s*(thousand|million|billion|[kmb])\b",
                  lambda m: format((Decimal(m[1]) * scales[m[2]]).normalize(), "f"), text)
    text = re.sub(r"\bmore than\s+(?:triple|three times|3 times)\b", " lowerboundthreefold ", text)
    text = re.sub(r"\b(?:u\.s\.|u\.s\b)", " us ", text)
    text = re.sub(r"\b(\w+)'s\b", r"\1", text)
    text = re.sub(r"\b(filmed|on camera)\b", " camera ", text)
    text = re.sub(r"\bindoors\b", "indoor", text)

    tokens = set()
    for token in _TOKEN.findall(text):
        if token in _STOP:
            continue
        if len(token) > 4 and token.endswith("s") and not token.endswith(("ss", "as", "us")):
            token = token[:-1]
        # Small prose counts are less reliable as required numeric literals.
        if _NUMBERS.get(token, "0") not in {"0", "1", "2"}:
            token = _NUMBERS[token]
        tokens.add(_MONTHS.get(token, token))
    return frozenset(tokens)


def _windows(answer):
    answer = re.sub(r"(?m)^\s*\d+\.\s+", "", answer)
    sentences = [part.strip() for part in _BOUNDARY.split(answer) if part.strip()]
    for start, sentence in enumerate(sentences):
        words = sentence.split()
        if len(words) > 96:
            for offset in range(0, len(words) - 32, 32):
                yield " ".join(words[offset:offset + 96])
        for end in range(start + 1, min(start + 6, len(sentences)) + 1):
            window = " ".join(sentences[start:end])
            if len(window.split()) <= 144:
                yield window
        yield from (part.strip() for part in re.split(r",\s+|\s+[—–]\s+", sentence)
                    if part.strip() and part.strip() != sentence)


def _reference_numbers(tokens):
    return {token for token in tokens if token[0].isdigit() or token == "lowerboundthreefold"}


class KeypointMatcher:
    """Use one local SentenceTransformer across a batch of answers."""

    def __init__(self, model_path: str | Path):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(str(model_path), device="cpu", local_files_only=True)

    def match(self, keypoints: Mapping[str, Sequence[str]], answer: str) -> list[dict]:
        """Return one ordered decision per reference, with its best candidate window."""
        refs = [(modality, index, point) for modality in MODALITIES
                for index, point in enumerate(keypoints.get(modality, ()))]
        windows = list(dict.fromkeys(_windows(answer))) if answer.strip() else []
        if not refs or not windows:
            return [{"modality": modality, "index": index, "keypoint": point,
                     "covered": False, "reason": "empty_answer", "candidate": None}
                    for modality, index, point in refs]

        vectors = self.model.encode(list(chain((point for _, _, point in refs), windows)),
                                    batch_size=32, normalize_embeddings=True,
                                    show_progress_bar=False)
        similarities = vectors[:len(refs)] @ vectors[len(refs):].T
        window_tokens = [_tokens(window) for window in windows]
        decisions = []
        for (modality, index, point), cosines in zip(refs, similarities):
            tokens = _tokens(point)
            numbers = _reference_numbers(tokens)
            components = [_tokens(part) for part in _CONJUNCTION.split(point)]
            negated_terms = set().union(*(_tokens(term) for term in _NEGATION.findall(point)))
            best = None
            for window, found, cosine in zip(windows, window_tokens, cosines):
                cosine = float(cosine)
                recall = len(tokens & found) / len(tokens) if tokens else 0.0
                blend = 0.48 * recall + 0.52 * cosine
                reason = "insufficient_similarity"
                if numbers - found:
                    reason = "missing_reference_number"
                elif any((_tokens(term) & tokens) - negated_terms for term in _NEGATION.findall(window)):
                    reason = "possible_negation"
                elif len(components) > 1 and any(
                    not part or len(part & found) / len(part) < 0.32 for part in components
                ):
                    reason = "missing_compound_component"
                elif (recall == 1 and (cosine >= 0.35 or len(tokens) <= 2)
                      or blend >= BLEND_THRESHOLD and recall >= 0.4
                      or cosine >= SEMANTIC_THRESHOLD and recall >= MIN_RECALL
                      or numbers and cosine >= 0.73 and recall >= 0.35
                      or 5 <= len(tokens) <= 8 and recall >= 0.57 and cosine >= 0.52
                      or len(components) > 1 and cosine >= 0.75 and recall >= 0.44):
                    reason = "matched"
                rank = (reason == "matched", blend)
                if best is None or rank > best[0]:
                    best = (rank, {"candidate": window, "token_recall": round(recall, 4),
                                   "cosine": round(cosine, 4), "blend": round(blend, 4),
                                   "covered": reason == "matched", "reason": reason})
            decisions.append({"modality": modality, "index": index, "keypoint": point, **best[1]})
        return decisions


@lru_cache(maxsize=1)
def load_matcher(model_path):
    return KeypointMatcher(model_path)


def heuristic_match_keypoints(keypoints, answer, *, matcher=None):
    """Return (video_covered, text_covered, missed) for legacy scorer callers."""
    if matcher is None:
        matcher = load_matcher(os.environ.get("CFVBENCH_EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL)
    decisions = matcher.match(keypoints, answer)
    video, text = (sum(d["covered"] for d in decisions if d["modality"] == modality)
                   for modality in MODALITIES)
    missed = [{"kp": d["keypoint"], **d} for d in decisions if not d["covered"]]
    return video, text, missed
