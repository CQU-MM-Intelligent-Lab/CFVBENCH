"""Validated per-reference CFVBench judgments via OpenAI-compatible chat APIs."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from difflib import SequenceMatcher
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

SUBSCORES = ("factual_coverage", "visual_detail_usage", "linguistic_precision")
PROMPT_PATH = Path(__file__).resolve().parents[2] / "prompts" / "Evaluation.md"
_NEGATIONS = {"no", "not", "never", "without", "neither", "nor"}
_WORD = re.compile(r"\d+(?:[.,]\d+)*%?|[^\W\d_]+", re.UNICODE)


def reference_items(keypoints):
    """Create stable IDs from the normalized CFVBench video/text mapping."""
    return [{"id": f"{modality}:{index}", "modality": modality, "keypoint": point}
            for modality in ("video", "text")
            for index, point in enumerate(keypoints.get(modality, ()), 1)]


def _evidence_span(answer, quote):
    """Recover the original answer span from a lightly reformatted or edited quote."""
    if not isinstance(quote, str) or not quote.strip():
        return None
    quote = quote.strip()
    if quote in answer:
        return quote
    spans = list(_WORD.finditer(answer))
    words = [match[0].casefold() for match in spans]
    target = [word.casefold() for word in _WORD.findall(quote)]
    if not target:
        return None
    size = len(target)
    for start in range(len(words) - size + 1):
        if words[start:start + size] == target:
            return answer[spans[start].start():spans[start + size - 1].end()]
    if size < 4:
        return None

    # Minor paraphrases still need a close span with the same numbers and polarity.
    numbers = [word for word in target if word[0].isdigit()]
    negations = _NEGATIONS.intersection(target)
    allowance = max(1, size // 5)
    best = (0.79, None)
    for length in range(size - allowance, size + allowance + 1):
        for start in range(len(words) - length + 1):
            candidate = words[start:start + length]
            if (_NEGATIONS.intersection(candidate) != negations
                    or [word for word in candidate if word[0].isdigit()] != numbers):
                continue
            similarity = SequenceMatcher(None, target, candidate, autojunk=False).ratio()
            if similarity > best[0]:
                end = start + length - 1
                best = (similarity, answer[spans[start].start():spans[end].end()])
    return best[1]


def validate_judgment(result, references, answer):
    """Normalize formatting quirks while requiring a decision for every reference."""
    expected = {item["id"] for item in references}
    if not isinstance(result, dict) or result.keys() != {
        "keypoints", "total_claimed_keypoints", "likert_score", "likert_subscores"
    }:
        raise ValueError("Invalid judgment fields")
    decisions = result["keypoints"]
    if not isinstance(decisions, list):
        raise ValueError("keypoints must be an array")
    by_id = {}
    for decision in decisions:
        if not isinstance(decision, dict) or decision.keys() != {"id", "covered", "evidence"}:
            raise ValueError("Invalid keypoint decision fields")
        point_id, covered, quote = (decision[k] for k in ("id", "covered", "evidence"))
        if not isinstance(point_id, str) or point_id not in expected:
            raise ValueError("Unexpected keypoint ID")
        if point_id in by_id:
            continue
        if type(covered) is not bool:
            raise ValueError("covered must be a JSON boolean")
        evidence = _evidence_span(answer, quote) if covered else None
        if covered and evidence is None:
            raise ValueError(f"Evidence for {point_id} must match an answer span")
        by_id[point_id] = {"id": point_id, "covered": covered, "evidence": evidence}
    if by_id.keys() != expected:
        raise ValueError("Missing keypoint decisions")
    claims = result["total_claimed_keypoints"]
    if type(claims) is not int:
        raise ValueError("Claim count must be an integer")
    claims = max(claims, sum(item["covered"] for item in by_id.values()))

    def rating(value):
        return type(value) is int and 1 <= value <= 5

    subscores = result["likert_subscores"]
    if not rating(result["likert_score"]) or not isinstance(subscores, dict) or subscores.keys() != set(SUBSCORES):
        raise ValueError("Invalid Likert rating or subscore fields")
    subscores = dict(subscores)
    visual = any(item["modality"] == "video" for item in references)
    for key, value in subscores.items():
        if key == "visual_detail_usage" and not visual:
            if value is not None and type(value) is not int:
                raise ValueError("Visual detail rating must be null without visual references")
            subscores[key] = None
        elif not rating(value):
            raise ValueError(f"Invalid Likert subscore {key}")

    return {**result, "keypoints": [by_id[item["id"]] for item in references],
            "total_claimed_keypoints": claims, "likert_subscores": subscores}


def write_json(path, payload):
    """Publish complete JSON atomically, including with concurrent cache writers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
        try:
            json.dump(payload, tmp, indent=2, ensure_ascii=False, allow_nan=False)
            tmp.write("\n")
            tmp.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _response_json(content):
    if not isinstance(content, str):
        raise ValueError("Judge response must contain text")
    content = content.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", content, re.DOTALL | re.IGNORECASE)
    return json.loads(fenced[1] if fenced else content)


@dataclass
class LLMJudge:
    base_url: str
    model: str
    cache_dir: Path
    api_key: str | None = None
    timeout: float = 120
    prompt_path: Path = PROMPT_PATH

    def __post_init__(self):
        url = self.base_url.rstrip("/")
        self.endpoint = url if url.endswith("/chat/completions") else url + "/chat/completions"
        self.prompt = self.prompt_path.read_text(encoding="utf-8")

    def judge(self, question, keypoints, answer):
        references = reference_items(keypoints)
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.prompt},
                {"role": "user", "content": json.dumps(
                    {"question": question, "reference_keypoints": references, "answer": answer},
                    ensure_ascii=False)},
            ],
            "temperature": 0,
        }
        body = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        key = sha256(self.endpoint.encode("utf-8") + b"\0" + body).hexdigest()
        path = self.cache_dir / f"{key}.json"
        if path.is_file():
            return validate_judgment(json.loads(path.read_text(encoding="utf-8")), references, answer)
        headers = {"Content-Type": "application/json"}
        api_key = os.environ.get("OPENAI_API_KEY") if self.api_key is None else self.api_key
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        request = Request(self.endpoint, data=body, headers=headers)
        for attempt in range(3):
            try:
                with urlopen(request, timeout=self.timeout) as response:
                    content = json.load(response)["choices"][0]["message"]["content"]
                result = validate_judgment(_response_json(content), references, answer)
                break
            except HTTPError as exc:
                if exc.code not in (408, 429) and exc.code < 500:
                    raise
                error = exc
            except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
                error = exc
            if attempt == 2:
                raise RuntimeError(f"Judge failed after 3 attempts ({type(error).__name__}): {error}") from error
            time.sleep(2 ** attempt)
        write_json(path, result)
        return result

    def judge_many(self, inputs, concurrency=4):
        """Judge (question, keypoints, answer) tuples and yield results in input order."""
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            yield from pool.map(lambda item: self.judge(*item), inputs)
