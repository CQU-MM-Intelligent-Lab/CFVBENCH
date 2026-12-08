"""Score CFVBench predictions against inline references or the Bench annotations."""
import argparse
from collections import defaultdict
from functools import lru_cache
import json
import os
from pathlib import Path
import re

if __package__:
    from .keypoint_match import DEFAULT_EMBEDDING_MODEL, MODALITIES, load_matcher
    from .llm_judge import LLMJudge, PROMPT_PATH, write_json
else:  # Also support python videorag/evaluate/evaluate.py.
    from keypoint_match import DEFAULT_EMBEDDING_MODEL, MODALITIES, load_matcher
    from llm_judge import LLMJudge, PROMPT_PATH, write_json

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENDPOINT = "https://api.openai.com/v1"
DEFAULT_CACHE = Path(".cfvbench-judge-cache")


def normalize_keypoints(raw_keypoints, gt_path):
    """Normalize labeled references and the flat lists used by single- and multi-hop QA."""
    keypoints = {modality: [] for modality in MODALITIES}
    if isinstance(raw_keypoints, dict):
        for modality in MODALITIES:
            points = raw_keypoints.get(modality, [])
            if isinstance(points, list):
                keypoints[modality] = points
    elif isinstance(raw_keypoints, list):
        modality = "video" if Path(gt_path).name.lower() == "vsingleqa.json" else "text"
        keypoints[modality] = raw_keypoints
    return keypoints


def _coverage_metrics(counts, covered, claims):
    total = sum(counts.values())
    matched = sum(covered.values())
    return {
        **{f"gt_{m}_n": counts[m] for m in MODALITIES},
        **{f"covered_{m}_keypoints": covered[m] for m in MODALITIES},
        **{f"{m}_recall": covered[m] / counts[m] if counts[m] else None for m in MODALITIES},
        "recall": matched / total if total else None,
        "total_claimed_keypoints": claims,
        "precision": (matched / claims if claims else 0.0) if claims is not None else None,
        "f1": (2 * matched / (total + claims) if total + claims else 0.0)
        if claims is not None else None,
    }


def _heuristic_coverage(matcher, keypoints, answer, counts):
    decisions = matcher.match(keypoints, answer)
    covered = {m: sum(d["covered"] for d in decisions if d["modality"] == m) for m in MODALITIES}
    return {**_coverage_metrics(counts, covered, None), "keypoint_decisions": decisions}


@lru_cache(maxsize=1)
def _inline_judge(base_url, model, cache_dir):
    return LLMJudge(base_url, model, cache_dir)


def _rouge_l(reference, candidate):
    try:
        from rouge_score.rouge_scorer import RougeScorer
    except ImportError:
        return None
    return RougeScorer(["rougeL"], use_stemmer=True).score(reference, candidate)["rougeL"].fmeasure


def evaluate_one(question, keypoints, model_answer, gt_answer="", *, judge=None, matcher=None):
    """Score one answer with the configured judge, matcher, or both."""
    if judge is None and matcher is None:
        model = os.environ.get("CFVBENCH_JUDGE_MODEL")
        if model:
            judge = _inline_judge(os.environ.get("CFVBENCH_BASE_URL", DEFAULT_ENDPOINT), model,
                                 Path(os.environ.get("CFVBENCH_CACHE_DIR", DEFAULT_CACHE)))
        else:
            matcher = load_matcher(os.environ.get("CFVBENCH_EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL)

    counts = {m: len(keypoints.get(m, [])) for m in MODALITIES}
    heuristic = _heuristic_coverage(matcher, keypoints, model_answer, counts) if matcher is not None else None
    if judge is not None:
        judgment = judge.judge(question, keypoints, model_answer)
        decisions = judgment["keypoints"]
        covered = {m: sum(d["covered"] for d in decisions if d["id"].startswith(f"{m}:"))
                   for m in MODALITIES}
        score = {
            **_coverage_metrics(counts, covered, judgment["total_claimed_keypoints"]),
            "keypoint_decisions": decisions,
            "likert_score": judgment["likert_score"],
            "likert_subscores": judgment["likert_subscores"],
        }
        if heuristic is not None:
            score["heuristic"] = heuristic
    else:
        score = {**heuristic, "likert_score": None, "likert_subscores": None}

    similarity = None
    if matcher is not None and gt_answer and model_answer:
        embeddings = matcher.model.encode([gt_answer, model_answer], normalize_embeddings=True,
                                          show_progress_bar=False)
        cosine = float(embeddings[0] @ embeddings[1])
        similarity = (1 + min(1.0, max(-1.0, cosine))) / 2
    score.update({
        "evaluation_method": "llm" if judge is not None else "heuristic",
        "rouge_l_f": _rouge_l(gt_answer, model_answer) if gt_answer else None,
        "st_cosine_score": similarity,
    })
    return score


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _question_key(question):
    return re.sub(r"[^\w]+", " ", question.casefold()).strip()


def _bench_index(data_root):
    if not data_root.is_dir():
        raise ValueError(f"Bench directory does not exist: {data_root}")
    index = defaultdict(list)
    for path in sorted(data_root.rglob("*.json")):
        data = _read_json(path)
        for row in data if isinstance(data, list) else [data]:
            if isinstance(row, dict) and isinstance(row.get("question"), str):
                index[_question_key(row["question"])].append((path, row))
    return index


def _references(row, bench_index):
    raw = row.get("keypoints", row.get("keypoint"))
    source = row.get("source_file") or ""
    if raw is not None:
        return normalize_keypoints(raw, source), row.get("reference_answer") or ""

    matches = bench_index[_question_key(row["question"])]
    video = row.get("video_name") or row.get("video_id")
    if video:
        matches = [(path, item) for path, item in matches if path.parent.name == Path(video).stem]
    if source:
        matches = [(path, item) for path, item in matches if path.name == Path(source).name]
    exact = [(path, item) for path, item in matches if item["question"].strip() == row["question"].strip()]
    matches = exact or matches
    if len(matches) != 1:
        problem = "Ambiguous Bench question" if matches else "Question missing from Bench"
        raise ValueError(f"{problem}: {row['question']!r}. Supply inline keypoints or video/source metadata.")
    path, reference = matches[0]
    return (
        normalize_keypoints(reference.get("keypoints", reference.get("keypoint")), path),
        reference.get("answer", reference.get("ans")) or "",
    )


def _score_file(path, get_bench_index, judge, matcher):
    data = _read_json(path)
    rows = data if isinstance(data, list) else [data]
    scored = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or not isinstance(row.get("question"), str):
            raise ValueError(f"{path}, record {index + 1}: expected a question string")
        answer = row.get("answer")
        if not isinstance(answer, str):
            raise ValueError(f"{path}, record {index + 1}: expected an answer string")
        bench_index = get_bench_index() if row.get("keypoints", row.get("keypoint")) is None else None
        keypoints, reference_answer = _references(row, bench_index)
        scores = evaluate_one(row["question"], keypoints, answer, reference_answer, judge=judge, matcher=matcher)
        # A re-score replaces V1-only fields and any diagnostics from a previous run.
        updated = dict(row)
        for name in ("eval_reasoning", "llm_covered_video_keypoints", "llm_covered_text_keypoints",
                     "keypoint_unmatched_debug", "heuristic"):
            updated.pop(name, None)
        scored.append({**updated, **scores})
    return scored if isinstance(data, list) else scored[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path,
                        default=Path(os.environ.get("VIDEORAG_RESULT_PATH", ROOT / "videorag-workdir/results")),
                        help="JSON predictions file or directory of JSON predictions")
    parser.add_argument("--bench", type=Path, default=Path(os.environ.get("VIDEORAG_BENCH_DIR", ROOT / "Bench")),
                        help="Bench directory for predictions without inline keypoints")
    parser.add_argument("--output", type=Path, help="Scored JSON file or mirrored output directory")
    parser.add_argument("--base-url", default=os.environ.get("CFVBENCH_BASE_URL"),
                        help="OpenAI-compatible API base URL or full /chat/completions URL")
    parser.add_argument("--model", default=os.environ.get("CFVBENCH_JUDGE_MODEL"), help="Served judge model ID")
    parser.add_argument("--api-key", help="Defaults to OPENAI_API_KEY. Pass an empty value for no authorization.")
    parser.add_argument("--cache-dir", type=Path, default=Path(os.environ.get("CFVBENCH_CACHE_DIR", DEFAULT_CACHE)))
    parser.add_argument("--prompt", type=Path, default=PROMPT_PATH, help="Structured judge prompt file")
    parser.add_argument("--timeout", type=float, default=120, help="Judge request timeout in seconds")
    parser.add_argument("--embedding-model", default=os.environ.get("CFVBENCH_EMBEDDING_MODEL"),
                        help="Local SentenceTransformer path or cached model ID. Adds heuristic scores with a judge.")
    args = parser.parse_args()
    if args.base_url and not args.model:
        parser.error("--base-url requires --model")
    if not args.predictions.exists():
        parser.error(f"Predictions path does not exist: {args.predictions}")
    directory_input = args.predictions.is_dir()
    output = args.output
    if directory_input:
        output = output or ROOT / "videorag-workdir/evaluated"
        if output.resolve().is_relative_to(args.predictions.resolve()):
            parser.error("Output directory must be outside the predictions directory")
    files = sorted(args.predictions.rglob("*.json")) if directory_input else [args.predictions]
    if not files:
        parser.error(f"No JSON predictions found under {args.predictions}")

    @lru_cache(maxsize=1)
    def get_bench_index():
        return _bench_index(args.bench)

    try:
        judge = LLMJudge(args.base_url or DEFAULT_ENDPOINT, args.model, args.cache_dir,
                         api_key=args.api_key, timeout=args.timeout, prompt_path=args.prompt) if args.model else None
        matcher = None
        if args.embedding_model or judge is None:
            matcher = load_matcher(args.embedding_model or DEFAULT_EMBEDDING_MODEL)
        for path in files:
            scored = _score_file(path, get_bench_index, judge, matcher)
            if output:
                destination = output / path.relative_to(args.predictions) if directory_input else output
                write_json(destination, scored)
            else:
                print(json.dumps(scored, indent=2, ensure_ascii=False, allow_nan=False))
    except (OSError, ImportError, ValueError, RuntimeError) as error:
        parser.exit(1, f"CFVBench evaluation failed: {error}\n")


if __name__ == "__main__":
    main()
