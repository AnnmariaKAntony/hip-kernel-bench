#!/usr/bin/env python3
"""
hip agentic kernel generation loop

runs inside a docker container on the amd gpu node.
generates hip kernels from pytorch reference implementations using an llm,
evaluates them for correctness + performance, and saves the results
as synthetic training data for offline rl.

usage:
  python run_agentic.py --max-problems 3               # quick test
  python run_agentic.py --problem-ids 1 5 10 22        # specific problems
  python run_agentic.py --max-attempts 10               # full run
  python run_agentic.py --model deepseek/deepseek-coder # different model
  python run_agentic.py --retry-from /path/to/prev/run  # retry failures w/ archive
"""

import argparse
import json
import os
import re
import sys
import time
import traceback
from dataclasses import dataclass, field, asdict
from typing import Optional

import litellm
import torch

# need kernelbench's src/ on the path so we can import the eval/dataset stuff
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from src.kernelbench.eval import (
    KernelExecResult,
    eval_kernel_against_ref,
    get_torch_dtype_from_string,
)
from src.kernelbench.dataset import construct_kernelbench_dataset
from src.kernelbench.utils import set_gpu_arch


# -----------------------------------------------------------------------
# config 
# -----------------------------------------------------------------------

@dataclass
class AgenticConfig:
    level: int = 1
    problem_ids: Optional[list[int]] = None
    model_name: str = "vertex_ai/gemini-2.5-flash"
    temperature: float = 0.7
    max_tokens: int = 8192
    api_base: Optional[str] = None
    api_key: Optional[str] = None
    max_attempts: int = 5
    max_problems: Optional[int] = None
    gpu_arch: str = "gfx950"  # mi350x = gfx950, mi300x = gfx942
    precision: str = "fp32"
    num_correct_trials: int = 5
    num_perf_trials: int = 100
    device: int = 0
    output_dir: str = os.path.join(SCRIPT_DIR, "runs")
    synthetic_data_path: str = os.path.join(SCRIPT_DIR, "synthetic_data")
    prompt_style: str = "one_shot"
    use_rag: bool = False
    rag_db_path: str = os.path.join(SCRIPT_DIR, "hip_rag_db")
    rag_top_k: int = 10

    def __post_init__(self):
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.synthetic_data_path, exist_ok=True)


# -----------------------------------------------------------------------
# prompts 
# -----------------------------------------------------------------------

# one-shot example: simple elementwise add so the model sees the hip pattern
EXAMPLE_INPUT = '''\
import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, a, b):
        return a + b

def get_inputs():
    a = torch.randn(1, 128).cuda()
    b = torch.randn(1, 128).cuda()
    return [a, b]

def get_init_inputs():
    return []
'''

# the expected hip version — shows the load_inline pattern with cpp_sources
EXAMPLE_OUTPUT = '''\
import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch uses HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

elementwise_add_cpp_source = """
#include <hip/hip_runtime.h>

__global__ void elementwise_add_kernel(const float* a, const float* b, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = a[idx] + b[idx];
    }
}

torch::Tensor elementwise_add_hip(torch::Tensor a, torch::Tensor b) {
    auto size = a.numel();
    auto out = torch::zeros_like(a);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    elementwise_add_kernel<<<num_blocks, block_size>>>(a.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), size);

    return out;
}
"""

elementwise_add = load_inline(
    name="elementwise_add",
    cpp_sources=elementwise_add_cpp_source,
    functions=["elementwise_add_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.elementwise_add = elementwise_add

    def forward(self, a, b):
        return self.elementwise_add.elementwise_add_hip(a, b)
'''

SYSTEM_PROMPT = (
    "You are an expert GPU kernel programmer specialising in AMD HIP. "
    "You translate PyTorch operators into high-performance HIP kernels "
    "that compile with hipcc and run on AMD GPUs via ROCm. "
    "You always produce complete, compilable Python code using "
    "torch.utils.cpp_extension.load_inline to build your HIP kernels inline."
)

INITIAL_PROMPT_ZERO_SHOT = """\
You write custom AMD HIP kernels to replace the PyTorch operators in the given \
architecture to get speedups on AMD GPUs.

You have complete freedom to choose which operators to replace. You may \
replace some operators with custom HIP kernels and leave others unchanged. \
Consider operator fusion opportunities (combining multiple operators into a \
single kernel, e.g. matmul+relu), tiling, shared memory (LDS) usage, and other \
AMD-specific optimisations.

CRITICAL RULES for HIP kernels on AMD GPUs:
1. You MUST include `os.environ["CXX"] = "hipcc"` before any load_inline call.
2. Use `#include <hip/hip_runtime.h>` in your kernel code.
3. Use the `<<<blocks, threads>>>` launch syntax (same as CUDA).
4. Pass your HIP source as the `cpp_sources` argument to load_inline \
(NOT cuda_sources).
5. Name your optimised model class `ModelNew`.
6. Output ONLY the Python code in a single code block — no explanations, \
no test code.

You are given the following architecture:

```python
{ref_arch_src}
```

Optimise the architecture named Model with custom HIP kernels! \
Name your optimised output architecture ModelNew. \
Output the new code in a single code block. Generate real, compilable code. \
Just output the new model code, no other text, and NO testing code!
"""

INITIAL_PROMPT_ONE_SHOT = """\
You write custom AMD HIP kernels to replace the PyTorch operators in the given \
architecture to get speedups on AMD GPUs.

You have complete freedom to choose which operators to replace. You may \
replace some operators with custom HIP kernels and leave others unchanged. \
Consider operator fusion opportunities (combining multiple operators into a \
single kernel, e.g. matmul+relu), tiling, shared memory (LDS) usage, and other \
AMD-specific optimisations.

CRITICAL RULES for HIP kernels on AMD GPUs:
1. You MUST include `os.environ["CXX"] = "hipcc"` before any load_inline call.
2. Use `#include <hip/hip_runtime.h>` in your kernel code.
3. Use the `<<<blocks, threads>>>` launch syntax (same as CUDA).
4. Pass your HIP source as the `cpp_sources` argument to load_inline \
(NOT cuda_sources).
5. Name your optimised model class `ModelNew`.
6. Output ONLY the Python code in a single code block — no explanations, \
no test code.

Here's an example showing the syntax for inline HIP kernels in PyTorch on ROCm:

Input architecture:

```python
{example_input}
```

Optimised with AMD HIP kernels:

```python
{example_output}
```

Now, you are given the following architecture:

```python
{ref_arch_src}
```

Optimise the architecture named Model with custom HIP kernels! \
Name your optimised output architecture ModelNew. \
Output the new code in a single code block. Generate real, compilable code. \
Just output the new model code, no other text, and NO testing code!
"""

# when a previous attempt failed, we send this with the error so the model can fix it
FEEDBACK_PROMPT = """\
Your previous HIP kernel attempt for this problem failed. Here is the \
context so you can fix it.

Original PyTorch architecture:

```python
{ref_arch_src}
```

Your previous attempt (attempt {attempt_num}):

```python
{previous_kernel}
```

Error encountered ({error_type}):
```
{error_message}
```

Please fix the issues and generate an improved HIP kernel. Remember:
1. You MUST include `os.environ["CXX"] = "hipcc"` before any load_inline call.
2. Use `#include <hip/hip_runtime.h>` in your kernel code.
3. Use the `<<<blocks, threads>>>` launch syntax.
4. Pass your HIP source as the `cpp_sources` argument to load_inline \
(NOT cuda_sources).
5. Name your optimised model class `ModelNew`.
6. Output ONLY the fixed Python code in a single code block.
"""


# this gets prepended when we have rag context from the hip docs chromadb
RAG_PREFIX_TEMPLATE = """\
The following excerpts from HIP/ROCm documentation and example code may help \
you write correct and performant HIP kernels. Use these as reference for API \
signatures, memory management patterns, kernel launch syntax, and \
hardware-specific optimisations.

--- HIP Reference Context ---
{rag_context}
--- End HIP Reference Context ---

"""

# this gets prepended when we have previously solved kernels from the archive
ARCHIVE_PREFIX_TEMPLATE = """\
Below are previously solved HIP kernel problems that are similar to the \
current task. Study their patterns — how they set up `hipcc`, structure the \
C++ kernel, handle device tensors, and call `load_inline` — then apply \
similar strategies to the new problem.

--- Relevant Solved Kernels (Innovation Archive) ---
{archive_examples}
--- End Innovation Archive ---

"""


# -----------------------------------------------------------------------
# innovation archive — stores solved kernels and retrieves similar ones
# for new problems. this is the sakana ai approach where we build up
# a library of working examples and use them as few-shot context.
# -----------------------------------------------------------------------

class InnovationArchive:
    def __init__(self, max_examples: int = 3):
        self.entries: list[dict] = []
        self._embedder = None
        self._embeddings = []
        self.max_examples = max_examples

    def _get_embedder(self):
        if self._embedder is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._embedder = SentenceTransformer("BAAI/bge-large-en-v1.5")
            except ImportError:
                return None
        return self._embedder

    def add(self, problem_name: str, ref_code: str, kernel_code: str,
            speedup: float, num_attempts: int):
        embedder = self._get_embedder()
        entry = {
            "problem_name": problem_name,
            "ref_code": ref_code,
            "kernel_code": kernel_code,
            "speedup": speedup,
            "num_attempts": num_attempts,
        }
        self.entries.append(entry)
        if embedder is not None:
            emb = embedder.encode([ref_code], normalize_embeddings=True)
            self._embeddings.append(emb[0])
        print(f"  archive: added '{problem_name}' "
              f"(speedup={speedup:.2f}x, total={len(self.entries)})")

    def retrieve(self, ref_code: str) -> str:
        """find the most similar solved problems by embedding cosine sim."""
        if not self.entries:
            return ""

        embedder = self._get_embedder()
        if embedder is None or not self._embeddings:
            return self._retrieve_fallback()

        import numpy as np
        q_emb = embedder.encode([ref_code], normalize_embeddings=True)[0]
        archive_embs = np.array(self._embeddings)
        sims = archive_embs @ q_emb
        top_idxs = np.argsort(sims)[::-1][:self.max_examples]

        parts = []
        for idx in top_idxs:
            entry = self.entries[idx]
            parts.append(
                f"### {entry['problem_name']} (speedup: {entry['speedup']:.2f}x, "
                f"solved in {entry['num_attempts']} attempt(s))\n\n"
                f"Reference PyTorch code:\n```python\n{entry['ref_code'][:500]}\n```\n\n"
                f"Successful HIP kernel:\n```python\n{entry['kernel_code']}\n```"
            )
        return "\n\n" + "=" * 40 + "\n\n".join(parts)

    def _retrieve_fallback(self) -> str:
        """if we dont have the embedding model, just return the last few."""
        parts = []
        for entry in self.entries[-self.max_examples:]:
            parts.append(
                f"### {entry['problem_name']} (speedup: {entry['speedup']:.2f}x)\n\n"
                f"Successful HIP kernel:\n```python\n{entry['kernel_code']}\n```"
            )
        return "\n\n" + "=" * 40 + "\n\n".join(parts)

    def __len__(self):
        return len(self.entries)


# -----------------------------------------------------------------------
# rag — queries the chromadb index built from hip/rocm docs and examples
# -----------------------------------------------------------------------

def _retrieve_rag_context(query: str, db_path: str, top_k: int = 10) -> str:
    """look up relevant hip doc chunks from our chromadb index."""
    try:
        from sentence_transformers import SentenceTransformer
        import chromadb
    except ImportError:
        print("  rag not available (missing sentence_transformers or chromadb)")
        return ""

    try:
        client = chromadb.PersistentClient(path=db_path)
        collection = client.get_collection("hip_docs")
        embedder = SentenceTransformer("BAAI/bge-large-en-v1.5")

        # embed the pytorch reference code and find similar doc chunks
        q_emb = embedder.encode([query], normalize_embeddings=True).tolist()
        results = collection.query(query_embeddings=q_emb, n_results=top_k)

        docs = results["documents"][0]
        metas = results["metadatas"][0]
        parts = []
        for doc, meta in zip(docs, metas):
            source = meta.get("source", "unknown")
            header = " > ".join(filter(None, [meta.get("h1"), meta.get("h2"), meta.get("h3")]))
            label = f"[{source}]" + (f" {header}" if header else "")
            parts.append(f"{label}\n{doc}")
        return "\n\n---\n\n".join(parts)
    except Exception as e:
        print(f"  rag lookup failed: {e}")
        return ""


# -----------------------------------------------------------------------
# prompt construction — assembles the final prompt from all the pieces
# -----------------------------------------------------------------------

def build_initial_prompt(ref_arch_src: str, style: str = "one_shot",
                         rag_context: str = "",
                         archive_context: str = "") -> str:
    if style == "zero_shot":
        prompt = INITIAL_PROMPT_ZERO_SHOT.format(ref_arch_src=ref_arch_src)
    else:
        prompt = INITIAL_PROMPT_ONE_SHOT.format(
            ref_arch_src=ref_arch_src,
            example_input=EXAMPLE_INPUT,
            example_output=EXAMPLE_OUTPUT,
        )
    # stack context on top: rag docs first, then archive examples, then the actual task
    if archive_context:
        prompt = ARCHIVE_PREFIX_TEMPLATE.format(archive_examples=archive_context) + prompt
    if rag_context:
        prompt = RAG_PREFIX_TEMPLATE.format(rag_context=rag_context) + prompt
    return prompt


def build_feedback_prompt(ref_arch_src, previous_kernel, error_type, error_message, attempt_num):
    return FEEDBACK_PROMPT.format(
        ref_arch_src=ref_arch_src,
        previous_kernel=previous_kernel,
        error_type=error_type,
        error_message=error_message,
        attempt_num=attempt_num,
    )


def build_chat_messages(prompt: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]


# -----------------------------------------------------------------------
# evaluation — wraps kernelbench's eval to give us a clean result object
# checks: (1) does it compile? (2) is output correct? (3) how fast is it?
# -----------------------------------------------------------------------

@dataclass
class EvalResult:
    compiled: bool = False
    correct: bool = False
    speedup: float = 0.0
    runtime_us: float = -1.0
    ref_runtime_us: float = -1.0
    error_type: Optional[str] = None
    error_message: Optional[str] = None
    raw: Optional[KernelExecResult] = None

    @property
    def success(self) -> bool:
        return self.compiled and self.correct


def eval_hip_kernel(
    ref_src: str,
    kernel_src: str,
    device: int = 0,
    precision: str = "fp32",
    num_correct_trials: int = 5,
    num_perf_trials: int = 100,
    seed: int = 42,
    measure_performance: bool = True,
    build_dir: Optional[str] = None,
) -> EvalResult:
    torch_precision = get_torch_dtype_from_string(precision)
    try:
        # this calls kernelbench's eval which compiles with hipcc, checks
        # correctness against the pytorch ref, and benchmarks perf
        kb_result = eval_kernel_against_ref(
            original_model_src=ref_src,
            custom_model_src=kernel_src,
            seed_num=seed,
            num_correct_trials=num_correct_trials,
            num_perf_trials=num_perf_trials,
            measure_performance=measure_performance,
            device=device,
            backend="hip",
            precision=torch_precision,
            build_dir=build_dir,
            verbose=False,
        )
    except Exception as e:
        return EvalResult(
            error_type="runtime",
            error_message=f"eval crashed: {traceback.format_exc()}",
        )

    if kb_result is None:
        return EvalResult(
            error_type="runtime",
            error_message="eval returned None (probably a file lock issue, can retry)",
        )

    result = EvalResult(raw=kb_result)
    metadata = kb_result.metadata

    # gate 1: did it compile with hipcc?
    if not kb_result.compiled:
        result.error_type = "compilation"
        err = metadata.get("compilation_error", "unknown compilation error")
        result.error_message = str(err)
        return result

    result.compiled = True

    # gate 2: does the output match the pytorch reference?
    if not kb_result.correctness:
        result.error_type = "correctness"
        parts = []
        if "runtime_error" in metadata:
            parts.append(f"runtime error: {metadata['runtime_error']}")
        if "correctness_issue" in metadata:
            parts.append(f"correctness: {metadata['correctness_issue']}")
        if "max_difference" in metadata:
            parts.append(f"max diff: {metadata['max_difference']}")
        result.error_message = " | ".join(parts) if parts else "incorrect output"
        return result

    # gate 3: measure performance (speedup vs pytorch)
    result.correct = True
    result.runtime_us = kb_result.runtime
    result.ref_runtime_us = kb_result.ref_runtime
    if kb_result.runtime > 0 and kb_result.ref_runtime > 0:
        result.speedup = kb_result.ref_runtime / kb_result.runtime
    return result


# -----------------------------------------------------------------------
# data store — saves successful kernels + full conversation histories
# as jsonl records. this is what we use for offline rl later.
# -----------------------------------------------------------------------

@dataclass
class SyntheticRecord:
    level: int
    problem_id: int
    problem_name: str
    ref_arch_src: str
    kernel_src: str
    compiled: bool
    correct: bool
    speedup: float
    runtime_us: float
    ref_runtime_us: float
    attempt_num: int
    prompt_history: list[str] = field(default_factory=list)
    error_history: list[str] = field(default_factory=list)
    timestamp: str = ""
    model_name: str = ""

    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = time.strftime("%Y-%m-%dT%H:%M:%S")


class SyntheticDataStore:
    def __init__(self, output_dir: str, run_name: str = "default"):
        self.output_dir = os.path.join(output_dir, run_name)
        os.makedirs(self.output_dir, exist_ok=True)
        self.jsonl_path = os.path.join(self.output_dir, "synthetic_data.jsonl")
        self.kernels_dir = os.path.join(self.output_dir, "kernels")
        os.makedirs(self.kernels_dir, exist_ok=True)

    def save(self, record: SyntheticRecord) -> str:
        record_dict = asdict(record)
        with open(self.jsonl_path, "a") as f:
            f.write(json.dumps(record_dict, default=str) + "\n")
        kernel_filename = f"level{record.level}_problem{record.problem_id}_attempt{record.attempt_num}.py"
        kernel_path = os.path.join(self.kernels_dir, kernel_filename)
        with open(kernel_path, "w") as f:
            f.write(record.kernel_src)
        return kernel_path

    def save_failure(self, record: SyntheticRecord) -> None:
        failures_path = os.path.join(self.output_dir, "failures.jsonl")
        record_dict = asdict(record)
        with open(failures_path, "a") as f:
            f.write(json.dumps(record_dict, default=str) + "\n")

    def load_all(self) -> list[SyntheticRecord]:
        records = []
        if not os.path.exists(self.jsonl_path):
            return records
        with open(self.jsonl_path, "r") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(SyntheticRecord(**json.loads(line)))
        return records

    @property
    def count(self) -> int:
        if not os.path.exists(self.jsonl_path):
            return 0
        with open(self.jsonl_path, "r") as f:
            return sum(1 for line in f if line.strip())

    def summary(self) -> dict:
        records = self.load_all()
        if not records:
            return {"total": 0}
        speedups = [r.speedup for r in records if r.speedup > 0]
        return {
            "total": len(records),
            "avg_speedup": sum(speedups) / len(speedups) if speedups else 0,
            "max_speedup": max(speedups) if speedups else 0,
            "avg_attempts": sum(r.attempt_num for r in records) / len(records),
        }


# -----------------------------------------------------------------------
# agentic loop — the main generation loop
# for each problem: query the llm, eval the kernel, feed errors back
# -----------------------------------------------------------------------

def _extract_code(response: str) -> Optional[str]:
    """pull the python code out of the llm's markdown response."""
    if response is None:
        return None
    trimmed = response.strip()
    match = re.search(r"```(?:python|cpp)?\s*\n?(.*?)```", trimmed, re.DOTALL)
    if match:
        return match.group(1).strip()
    if "class ModelNew" in trimmed:
        return trimmed
    return None


def _ensure_hipcc_env(kernel_src: str) -> str:
    """if the model forgot to set CXX=hipcc, inject it automatically."""
    if 'os.environ["CXX"]' in kernel_src or "os.environ['CXX']" in kernel_src:
        return kernel_src
    lines = kernel_src.split("\n")
    insert_idx = 0
    for i, line in enumerate(lines):
        if line.startswith("import ") or line.startswith("from "):
            insert_idx = i + 1
        else:
            if insert_idx > 0:
                break
    if "import os" not in kernel_src:
        lines.insert(insert_idx, "import os")
        insert_idx += 1
    lines.insert(insert_idx, 'os.environ["CXX"] = "hipcc"')
    return "\n".join(lines)


def _query_llm(messages: list[dict], config: AgenticConfig) -> str:
    kwargs = {
        "model": config.model_name,
        "messages": messages,
        "temperature": config.temperature,
        "max_tokens": config.max_tokens,
    }
    if config.api_base:
        kwargs["api_base"] = config.api_base
    if config.api_key:
        kwargs["api_key"] = config.api_key

    # vertex ai needs these from env vars
    if config.model_name.startswith("vertex_ai/"):
        kwargs["vertex_project"] = os.environ.get("VERTEXAI_PROJECT")
        kwargs["vertex_location"] = os.environ.get("VERTEXAI_LOCATION")

    response = litellm.completion(**kwargs)
    return response.choices[0].message.content


def _truncate_error(error_msg: str, max_chars: int = 2000) -> str:
    if len(error_msg) <= max_chars:
        return error_msg
    half = max_chars // 2
    return error_msg[:half] + "\n\n... [truncated] ...\n\n" + error_msg[-half:]


def run_single_problem(
    problem_id: int,
    ref_arch_src: str,
    problem_name: str,
    config: AgenticConfig,
    store: SyntheticDataStore,
    archive: Optional["InnovationArchive"] = None,
) -> EvalResult:
    print(f"\n{'='*70}")
    print(f"problem {problem_id}: {problem_name}")
    print(f"{'='*70}")

    # optionally grab relevant hip docs from chromadb
    rag_context = ""
    if config.use_rag:
        print("  rag: looking up hip docs...")
        rag_context = _retrieve_rag_context(ref_arch_src, config.rag_db_path, config.rag_top_k)
        if rag_context:
            print(f"  rag: got {len(rag_context)} chars of context")
        else:
            print("  rag: nothing came back")

    # optionally grab similar solved kernels from the archive
    archive_context = ""
    if archive and len(archive) > 0:
        print(f"  archive: searching {len(archive)} prior kernels...")
        archive_context = archive.retrieve(ref_arch_src)
        if archive_context:
            print(f"  archive: pulled {len(archive_context)} chars of examples")

    prompt_history: list[str] = []
    error_history: list[str] = []
    last_kernel: Optional[str] = None
    best_result: Optional[EvalResult] = None

    for attempt in range(1, config.max_attempts + 1):
        print(f"\n--- attempt {attempt}/{config.max_attempts} ---")

        # first attempt or if we have no prior result, use the initial prompt
        # otherwise use the feedback prompt with the error from last attempt
        if attempt == 1 or best_result is None or last_kernel is None:
            prompt = build_initial_prompt(ref_arch_src, style=config.prompt_style,
                                          rag_context=rag_context,
                                          archive_context=archive_context)
        else:
            prompt = build_feedback_prompt(
                ref_arch_src=ref_arch_src,
                previous_kernel=last_kernel,
                error_type=best_result.error_type or "unknown",
                error_message=_truncate_error(best_result.error_message or "unknown error"),
                attempt_num=attempt,
            )

        prompt_history.append(prompt)
        messages = build_chat_messages(prompt)

        print(f"  querying {config.model_name}...")
        t0 = time.time()
        try:
            response = _query_llm(messages, config)
        except Exception as e:
            print(f"  model call failed: {e}")
            error_history.append(f"model error: {e}")
            continue
        print(f"  got response in {time.time() - t0:.1f}s")

        # try to extract the code block from the response
        kernel_src = _extract_code(response)
        if kernel_src is None:
            print("  couldn't find a code block in the response")
            error_history.append("no code block found in response")
            continue

        # make sure the hipcc env var is set even if the model forgot
        kernel_src = _ensure_hipcc_env(kernel_src)
        last_kernel = kernel_src

        build_dir = os.path.join(
            config.output_dir,
            f"build_level{config.level}_p{problem_id}_a{attempt}",
        )

        # compile with hipcc, check correctness, measure perf
        print("  compiling and running on the gpu...")
        t0 = time.time()
        result = eval_hip_kernel(
            ref_src=ref_arch_src,
            kernel_src=kernel_src,
            device=config.device,
            precision=config.precision,
            num_correct_trials=config.num_correct_trials,
            num_perf_trials=config.num_perf_trials,
            measure_performance=True,
            build_dir=build_dir,
        )
        print(f"  eval done in {time.time() - t0:.1f}s")

        best_result = result

        if not result.compiled:
            print(f"  compilation failed: {result.error_message[:200]}")
            error_history.append(f"compilation: {result.error_message}")
        elif not result.correct:
            print(f"  wrong output: {result.error_message[:200]}")
            error_history.append(f"correctness: {result.error_message}")
        else:
            # it worked! save the kernel and record
            print(f"  success! speedup: {result.speedup:.2f}x")
            print(f"           runtime: {result.runtime_us:.1f} us")
            print(f"           ref:     {result.ref_runtime_us:.1f} us")

            record = SyntheticRecord(
                level=config.level, problem_id=problem_id,
                problem_name=problem_name, ref_arch_src=ref_arch_src,
                kernel_src=kernel_src, compiled=True, correct=True,
                speedup=result.speedup, runtime_us=result.runtime_us,
                ref_runtime_us=result.ref_runtime_us, attempt_num=attempt,
                prompt_history=prompt_history, error_history=error_history,
                model_name=config.model_name,
            )
            path = store.save(record)
            print(f"  saved to {path}")

            # add to the archive so future problems can use this as context
            if archive is not None:
                archive.add(problem_name, ref_arch_src, kernel_src,
                            result.speedup, attempt)

            return result

    print(f"\n  gave up after {config.max_attempts} attempts for problem {problem_id}")
    failure_record = SyntheticRecord(
        level=config.level, problem_id=problem_id,
        problem_name=problem_name, ref_arch_src=ref_arch_src,
        kernel_src=last_kernel or "", compiled=best_result.compiled if best_result else False,
        correct=False, speedup=0.0, runtime_us=-1.0, ref_runtime_us=-1.0,
        attempt_num=config.max_attempts, prompt_history=prompt_history,
        error_history=error_history, model_name=config.model_name,
    )
    store.save_failure(failure_record)
    return best_result


# -----------------------------------------------------------------------
# retry support — loads a previous run's successes into the archive,
# figures out which problems failed, and only retries those
# -----------------------------------------------------------------------

def _load_archive_from_run(archive: InnovationArchive, run_dir: str) -> set[int]:
    """read successes from a previous run and put them in the archive."""
    jsonl_path = os.path.join(run_dir, "synthetic_data.jsonl")
    solved_ids = set()
    if not os.path.exists(jsonl_path):
        print(f"  no data file at {jsonl_path}")
        return solved_ids

    with open(jsonl_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("correct"):
                archive.add(
                    rec["problem_name"], rec["ref_arch_src"], rec["kernel_src"],
                    rec.get("speedup", 0.0), rec.get("attempt_num", 1),
                )
                solved_ids.add(rec["problem_id"])
    return solved_ids


def _find_failed_ids(run_dir: str) -> list[int]:
    """read the failures file to get problem ids that need retrying."""
    failures_path = os.path.join(run_dir, "failures.jsonl")
    failed_ids = []
    if not os.path.exists(failures_path):
        return failed_ids
    with open(failures_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            failed_ids.append(rec["problem_id"])
    return failed_ids


# -----------------------------------------------------------------------
# main loop — iterates over problems, calls run_single_problem for each
# -----------------------------------------------------------------------

def run_agentic_loop(config: AgenticConfig, retry_from: str = None) -> dict:
    print(f"setting gpu arch to {config.gpu_arch}...")
    set_gpu_arch([config.gpu_arch])

    print(f"loading kernelbench level {config.level} dataset...")
    dataset = construct_kernelbench_dataset(level=config.level, source="huggingface")
    num_problems = len(dataset)
    print(f"found {num_problems} problems")

    archive = InnovationArchive(max_examples=3)

    # if retrying, load all the successes from the previous run into
    # the archive so the model can see them as examples
    if retry_from:
        print(f"\n{'='*70}")
        print(f"retry mode — loading previous run from {retry_from}")
        print(f"{'='*70}")
        solved_ids = _load_archive_from_run(archive, retry_from)
        failed_ids = _find_failed_ids(retry_from)
        print(f"  loaded {len(solved_ids)} solved kernels into archive")
        print(f"  found {len(failed_ids)} failures to retry")

        if config.problem_ids:
            problem_ids = config.problem_ids
        elif failed_ids:
            problem_ids = failed_ids
        else:
            all_ids = set(range(1, num_problems + 1))
            problem_ids = sorted(all_ids - solved_ids)
            print(f"  no failures.jsonl found, retrying all unsolved: {problem_ids}")
    elif config.problem_ids:
        problem_ids = config.problem_ids
    else:
        problem_ids = list(range(1, num_problems + 1))

    if config.max_problems:
        problem_ids = problem_ids[: config.max_problems]

    print(f"running on {len(problem_ids)} problems: {problem_ids}")
    print(f"archive has {len(archive)} kernels "
          f"(will use up to {archive.max_examples} per problem)")

    run_name = time.strftime(f"hip_level{config.level}_%Y%m%d_%H%M%S")
    if retry_from:
        run_name += "_retry"
    store = SyntheticDataStore(config.synthetic_data_path, run_name=run_name)

    results: dict[int, EvalResult] = {}
    successes = 0
    total = len(problem_ids)

    for i, pid in enumerate(problem_ids):
        print(f"\n[{i+1}/{total}] problem {pid}...")
        try:
            problem = dataset.get_problem_by_id(pid)
            ref_arch_src = problem.code
            problem_name = problem.name
        except Exception as e:
            print(f"  couldn't load problem {pid}: {e}")
            continue

        try:
            result = run_single_problem(pid, ref_arch_src, problem_name, config, store, archive)
            results[pid] = result
            if result and result.success:
                successes += 1
        except Exception as e:
            print(f"  unexpected error on problem {pid}: {e}")
            traceback.print_exc()

        attempted = i + 1
        print(f"\n  progress: {successes}/{attempted} "
              f"({successes/attempted*100:.1f}%)")

    summary = {
        "run_name": run_name, "level": config.level,
        "total_problems": total, "successes": successes,
        "success_rate": successes / total if total > 0 else 0,
        "model": config.model_name, "gpu_arch": config.gpu_arch,
        "max_attempts": config.max_attempts,
        "store_summary": store.summary(),
    }
    summary_path = os.path.join(store.output_dir, "run_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*70}")
    print("done")
    print(f"{'='*70}")
    print(f"success rate: {successes}/{total} "
          f"({summary['success_rate']*100:.1f}%)")
    print(f"summary: {store.summary()}")
    print(f"results in {store.output_dir}")
    return summary


# -----------------------------------------------------------------------
# cli
# -----------------------------------------------------------------------

def parse_args() -> AgenticConfig:
    parser = argparse.ArgumentParser(
        description="hip agentic kernel generation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--level", type=int, default=1)
    parser.add_argument("--problem-ids", type=int, nargs="+", default=None)
    parser.add_argument("--max-problems", type=int, default=None)
    parser.add_argument("--model", type=str, default="vertex_ai/gemini-2.5-flash")
    parser.add_argument("--api-base", type=str, default=None)
    parser.add_argument("--api-key", type=str, default=None)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--max-attempts", type=int, default=5)
    parser.add_argument("--gpu-arch", type=str, default="gfx950",
                        help="gfx950 (MI350X) or gfx942 (MI300X)")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--precision", type=str, default="fp32",
                        choices=["fp32", "fp16", "bf16"])
    parser.add_argument("--num-correct-trials", type=int, default=5)
    parser.add_argument("--num-perf-trials", type=int, default=100)
    parser.add_argument("--prompt-style", type=str, default="one_shot",
                        choices=["zero_shot", "one_shot"])
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--synthetic-data-path", type=str, default=None)
    parser.add_argument("--use-rag", action="store_true",
                        help="pull hip docs from chromadb for each problem")
    parser.add_argument("--rag-db-path", type=str, default=None,
                        help="path to chromadb index (default: ./hip_rag_db)")
    parser.add_argument("--rag-top-k", type=int, default=10,
                        help="how many doc chunks to retrieve per problem")
    parser.add_argument("--retry-from", type=str, default=None,
                        help="path to previous run dir — loads successes and retries failures")
    args = parser.parse_args()

    config = AgenticConfig(
        level=args.level, problem_ids=args.problem_ids,
        model_name=args.model, temperature=args.temperature,
        max_tokens=args.max_tokens, api_base=args.api_base,
        api_key=args.api_key, max_attempts=args.max_attempts,
        max_problems=args.max_problems, gpu_arch=args.gpu_arch,
        precision=args.precision, device=args.device,
        num_correct_trials=args.num_correct_trials,
        num_perf_trials=args.num_perf_trials,
        prompt_style=args.prompt_style,
        use_rag=args.use_rag,
        rag_top_k=args.rag_top_k,
    )
    if args.output_dir:
        config.output_dir = args.output_dir
    if args.synthetic_data_path:
        config.synthetic_data_path = args.synthetic_data_path
    if args.rag_db_path:
        config.rag_db_path = args.rag_db_path
    return config, args.retry_from


def main():
    config, retry_from = parse_args()
    print("=" * 70)
    print("hip agentic kernel generation")
    print("=" * 70)
    print(f"  level:        {config.level}")
    print(f"  model:        {config.model_name}")
    print(f"  gpu arch:     {config.gpu_arch}")
    print(f"  max attempts: {config.max_attempts}")
    print(f"  precision:    {config.precision}")
    print(f"  prompt style: {config.prompt_style}")
    print(f"  use rag:      {config.use_rag}")
    if config.use_rag:
        print(f"  rag db:       {config.rag_db_path}")
        print(f"  rag top-k:    {config.rag_top_k}")
    print(f"  device:       {config.device}")
    if config.problem_ids:
        print(f"  problems:     {config.problem_ids}")
    elif config.max_problems:
        print(f"  max problems: {config.max_problems}")
    else:
        print(f"  problems:     all")
    print("=" * 70)
    if retry_from:
        print(f"  retry from:   {retry_from}")
    summary = run_agentic_loop(config, retry_from=retry_from)
    print(f"\ndone. success rate: {summary['success_rate']*100:.1f}%")


if __name__ == "__main__":
    main()
