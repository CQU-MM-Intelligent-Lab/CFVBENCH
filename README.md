# CFVBench: A Comprehensive Video Benchmark for Fine-grained Multimodal Retrieval-Augmented Generation

<p align="center">
  <a href="#citation"><img src="https://img.shields.io/badge/Conference-WWW%202026-8A2BE2" alt="Conference: WWW 2026"></a>
  <a href="https://dl.acm.org/doi/10.1145/3774904.3792726"><img src="https://img.shields.io/badge/Paper-ACM%20DL-blue" alt="Paper: ACM Digital Library"></a>
  <a href="https://drive.google.com/file/d/1UVc0MQaCT1YS89VlPMcL9fY7av-9Di8D/view?usp=sharing"><img src="https://img.shields.io/badge/Dataset-Google%20Drive-green" alt="CFVBench video dataset on Google Drive"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/Code%20License-Apache%202.0-orange" alt="Code License: Apache 2.0"></a>
  <a href="#license--terms-of-use"><img src="https://img.shields.io/badge/Data%20License-CC%20BY%204.0-lightgrey" alt="Data License: CC BY 4.0"></a>
</p>

## Overview

CFVBench is a large-scale, manually verified benchmark constructed from 599 publicly available videos, yielding 5,363 open-ended QA pairs. CFVBench spans high-density domains such as chart-heavy reports, news broadcasts, and software tutorials, requiring models to retrieve and reason over long temporal video spans while maintaining fine-grained multimodal information.

Adaptive Visual Refinement (AVR) is a plug-and-play framework that adaptively increases frame sampling density and selectively invokes external tools when necessary.

> [!TIP]
> **Recommended Successor Framework:** For new projects and stronger fine-grained video understanding, we recommend using our next-generation tool-augmented video agent framework **[ReTool-Video](https://github.com/bluuueheart/ReTool-Video)** in place of AVR.

## Repository Structure

```
CFVBENCH/
├── avr/                          # Automatic Video RAG pipeline
│   ├── test.py                   # Main inference script
│   ├── api_config.py             # API configuration for LLM providers
│   ├── question_processing.py    # Question generation pipeline
│   └── ...
├── videorag/                     # Video RAG core modules
│   ├── videorag.py               # Main VideoRAG implementation
│   ├── evaluate/                 # Evaluation toolkit
│   │   ├── evaluate.py           # Scoring CLI and Python API
│   │   ├── keypoint_match.py     # CPU windowed keypoint matcher
│   │   └── llm_judge.py          # Structured judge client
│   └── _videoutil/               # Video processing utilities
│       ├── asr.py                # Automatic Speech Recognition
│       ├── caption.py            # Frame captioning
│       └── split.py              # Video segmentation
├── Bench/                        # Dataset directory
└── prompts/                      # Prompt templates
    ├── Caption Generation.md                                           # Frame caption synthesis
    ├── DET word.md                                                     # Word detection
    ├── Evaluation.md                                                   # Evaluation prompts
    ├── Final Generation.md                                             # Final answer generation
    ├── News Video keypoint extraction Protocol.md                      # News video keypoint extraction
    ├── News-type and Structured-Data-type Multi-Hop Question-Answer Generation Protocol.md
    ├── QA Pair Filter.md                                               # QA pair filtering
    ├── Refine planner.md                                               # Refinement planning
    ├── Single-Hop Question-Answer Generation Protocol.md               # Single-hop QA generation
    ├── Structured-Data Video KeyPoint Extraction Protocol.md           # Structured data extraction
    ├── Text KeyPoint Extraction Protocol.md                            # Text keypoint extraction
    ├── Tutorial-type Multi-Hop Question-Answer Generation Protocol.md  # Tutorial multi-hop QA
    ├── Tutorial-type Video Keypoints Extraction Protocol.md            # Tutorial keypoint extraction
    └── Video Timestamp Extraction Protocol.md                          # Timestamp extraction
```

## License & Terms of Use

- **Code**: Licensed under [Apache-2.0](LICENSE).
- **Annotations**: All author-created QA pairs, keypoints, and metadata are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Raw Videos**: Collected from public YouTube sources; the authors do **not** own video copyrights. Provided strictly for **non-commercial academic research** under Fair Use. By downloading or using the dataset, you agree to: (1) academic/educational use only, (2) no commercial use, (3) no public re-hosting or redistribution of raw videos, and (4) full user responsibility (no author/institution liability).

> **Disclaimer:** The content, views, and opinions expressed within the raw videos belong solely to the original creators and do not reflect the views, positions, or ideologies of the CFVBench authors.

### :warning: Notice and Takedown Policy

We are committed to respecting intellectual property rights. **If you are a copyright holder** and believe your content has been included in a way that violates your rights, please contact us directly via email or by raising a GitHub Issue. Upon receipt of a valid request, we will **immediately remove** the specific content from the dataset.

-----

## Dataset

You can find our dataset in the `Bench/` directory.

## Quick Start

To set up the environment, you can use the provided `environment.yml` file.

1.  Create the conda environment:

    ```bash
    conda env create -f environment.yml
    conda activate cfv
    pip install httpx[socks]
    conda install -c conda-forge libiconv ffmpeg cudnn=8 -y
    export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"
    ```

2.  **Download Dataset**:

    > **Note:** By downloading the file below, you agree to the Terms of Use and License outlined above.

    Download the dataset zip file from the following link:
    [CFVBench Video Dataset](https://drive.google.com/file/d/1UVc0MQaCT1YS89VlPMcL9fY7av-9Di8D/view?usp=sharing)

    After downloading, unzip the contents into the `Bench/` directory. The structure should look like this:

    ```
    Bench/
    ├── video_id_1.mp4
    ├── video_id_2.mp4
    ├── ...
    ├── video_id_1/
    │   └── multiQA.json
    ├── video_id_2/
    │   └── multiQA.json
    └── ...
    ```

3. Model Setup
   Open `videorag/_config.py` to review the required model paths and download targets, then update the configuration to match your local environment.

4. Run Tests
- Run the full benchmark, preprocess all videos, and generate retrieval-based answers for all questions:
  `python avr/avr.py`
- Run a custom question on a single video and preprocess only that video:
  `python avr/avr.py --question "YOUR QUESTION" --video_path "Bench/VIDEO_ID.mp4"`
  example: 
  `python avr/avr.py --question "What is the main topic of the video?" --video_path "Bench/_Dsu07-VKRw.mp4"`
- Run the benchmark for a single video and preprocess only that video:
  `python avr/avr.py --video_path "Bench/VIDEO_ID.mp4"`
  example: 
  `python avr/avr.py --video_path "Bench/_Dsu07-VKRw.mp4"`
  This will evaluate all questions under `Bench/_Dsu07-VKRw`.

## Evaluation

Evaluate predicted answers using either the **Structured LLM Judge** (recommended) or the **CPU Heuristic Matcher** (`videorag/evaluate/evaluate.py`). The judge returns per-keypoint decisions with supporting evidence, and the matcher scores evidence in sentence windows to avoid false negatives on detailed answers.

### Input Format

Pass a JSON file (single object or list) or a directory of JSON files via `--predictions`. Each entry requires `question` and `answer` (with optional inline `keypoints` and `reference_answer`):

```json
[
  {
    "question": "What color is the warning light?",
    "answer": "The warning light is red.",
    "keypoints": {"video": ["The warning light is red."], "text": []}
  }
]
```

If `keypoints` is omitted, the evaluator looks up references in `Bench/` (configurable via `--bench`; include `video_name`/`video_id` and `source_file` to disambiguate repeated questions). List-form references in `vsingleQA.json` are treated as video keypoints; other list-form references are treated as text.

### Structured LLM judge

The judge runs with Python 3.10+ and the standard library. Set `OPENAI_API_KEY` in the environment or supply `--api-key`. Use `--api-key ""` for an unauthenticated endpoint.

```bash
python -m videorag.evaluate.evaluate --predictions predictions.json \
  --base-url https://api.openai.com/v1 --model gpt-4o \
  --cache-dir .cfvbench-judge-cache --output judged.json
```

For other OpenAI-compatible servers, supply the server URL and served model ID. Judgments are cached by endpoint, model, prompt, and input. Use `--prompt` for a custom prompt and a fresh `--cache-dir` when changing the model behind a stable served ID. The judge sends the question, answer, and reference keypoints to the configured endpoint.

### Heuristic matcher

Install `sentence-transformers` with CPU PyTorch and make the all-MiniLM-L6-v2 weights available locally. Pass a local weights directory or a model ID already in the Hugging Face cache. The default model ID is `sentence-transformers/all-MiniLM-L6-v2`.

```bash
python -m videorag.evaluate.evaluate --predictions predictions.json \
  --embedding-model /path/to/all-MiniLM-L6-v2 --output matched.json
```

Add `--embedding-model` to the judge command to include matcher diagnostics alongside the structured judgment. Both modes report per-reference decisions and recall. The structured judge also reports claim count, precision, F1, and Likert ratings. Heuristic-only scores use JSON `null` for judge-derived metrics. Install `rouge-score` to also compute ROUGE-L when reference answers are available.

Use `--predictions` with a directory to score JSON files recursively. The CLI defaults to `videorag-workdir/results` for predictions and mirrors directory results under `videorag-workdir/evaluated` unless you specify `--output`. For a single file, omit `--output` to print the scored JSON. The inline AVR evaluation uses the same scorer. Configure it with `CFVBENCH_JUDGE_MODEL`, `CFVBENCH_BASE_URL`, `CFVBENCH_CACHE_DIR`, and `OPENAI_API_KEY` for the judge, or `CFVBENCH_EMBEDDING_MODEL` for the local matcher.

## Citation

If you find CFVBench useful, please cite our paper:

```bibtex
@inproceedings{wei2026cfvbench,
  title={Cfvbench: A comprehensive video benchmark for fine-grained multimodal retrieval-augmented generation},
  author={Wei, Kaiwen and Liu, Xiao and Zhang, Jie and Wang, Zijian and Liu, Ruida and Yang, Yuming and Xiao, Xin and Sun, Xiao and Zeng, Haoyang and Pan, Changzai and others},
  booktitle={Proceedings of the ACM Web Conference 2026},
  pages={2501--2512},
  year={2026}
}
```
