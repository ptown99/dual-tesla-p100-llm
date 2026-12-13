#!/usr/bin/env python3
"""
Advanced Cluster Model Router for Dual Tesla P100 Homelab (v4.0 - Next-Gen MTP MoE & Teamwork Edition)
Listens on port 8001
Routes requests across:
  - Main Port 8002: Dynamic model switching (Qwen 3.8 35B MoE, Qwen 3.8 27B STEM, Qwen 3 30B MoE, Gemma 4 26B MoE, Phi-4 Reasoning+, DeepSeek R1 32B)
  - Port 8003: Dedicated GPU 1 Multi-Agent Worker (Coder)
  - Port 8004: Dedicated GPU 2 Multi-Agent Worker (Reasoner)
"""

import sys
import os
import time
import json
import logging
import subprocess
import threading
import concurrent.futures
import re
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
import requests
import difflib
import hashlib

# Upstream (router -> llama-server) streams that are currently running: [(client_ip, response, state)]
_UPSTREAMS = []
_UPSTREAMS_LOCK = threading.Lock()


def cancel_upstreams(client_ip=None):
    """Close running upstream requests (all of them, or only those started by client_ip). Returns how many."""
    n = 0
    with _UPSTREAMS_LOCK:
        live = [u for u in _UPSTREAMS if not getattr(u[1].raw, "closed", False)]
        _UPSTREAMS[:] = live
        targets = [u for u in live if client_ip is None or u[0] == client_ip]
    for ip, resp, state in targets:
        state["v"] = "cancelled by /v1/cancel"
        try:
            resp.close()
            n += 1
        except Exception:
            pass
    return n

# ---- settings added by the router improvements (all overridable from the environment) ----
ROUTER_PORT = int(os.environ.get("ROUTER_PORT", "8001"))
# 1 = never start/stop services, only log what would happen (for testing on a spare port)
DRY_RUN = os.environ.get("ROUTER_DRY_RUN") == "1"
# seconds to let running replies finish before a model switch; after that the switch is refused (503)
DRAIN_SECONDS = float(os.environ.get("ROUTER_DRAIN_SECONDS", "30"))
# 1 = write the latest chat request to /tmp/last_chat_req.json (it holds private chat text; off by default)
DUMP_REQUESTS = os.environ.get("ROUTER_DUMP_REQUESTS") == "1"
# 1 = an unknown model name is a 404; 0 = old behaviour (silently load the 35B MoE)
STRICT_MODELS = os.environ.get("ROUTER_STRICT_MODELS", "1") != "0"
# Per-request flags (each request runs in its own thread)
_REQ_CTX = threading.local()

if DRY_RUN:
    _real_subprocess_run = subprocess.run

    def _dry_subprocess_run(cmd, *a, **k):
        if isinstance(cmd, list) and "systemctl" in cmd and any(v in cmd for v in ("start", "stop", "restart")):
            logging.getLogger("cluster-router").info("[DRY-RUN] would run: %s", " ".join(cmd))
            return subprocess.CompletedProcess(cmd, 0, "", "")
        return _real_subprocess_run(cmd, *a, **k)

    subprocess.run = _dry_subprocess_run

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
log = logging.getLogger("cluster-router")

BACKEND_URL_MAIN = "http://127.0.0.1:8002"
BACKEND_URL_GPU1 = "http://127.0.0.1:8003"
BACKEND_URL_GPU2 = "http://127.0.0.1:8004"

SWITCH_LOCK = threading.Lock()
IN_FLIGHT_REQUESTS = 0
IN_FLIGHT_LOCK = threading.Lock()

# Services that share identical model weights and can seamlessly substitute for each other without switching
COMPATIBLE_SERVICES = {
    "llama-qwen38-35b-256k.service": {"llama-qwen38-35b-256k-pure.service"},
    "llama-qwen38-35b-256k-pure.service": {"llama-qwen38-35b-256k.service"},
    "llama-k2-horizon-7b.service": {"llama-k2-horizon-3b.service"},
    "llama-k2-horizon-3b.service": {"llama-k2-horizon-7b.service"},
    "llama-qwen38-27b-swarm.service": {"llama-qwen35-4b-builder.service"},
    "llama-qwen35-4b-builder.service": {"llama-qwen38-27b-swarm.service"},
    "llama-gptoss-20b-swarm.service": {"llama-qwen35-4b-builder-384k.service"},
    "llama-qwen35-4b-builder-384k.service": {"llama-gptoss-20b-swarm.service"},
}

PROTECTED_UNITS = {"llama-embed.service", "llama-rerank.service", "stem-doc-loader.service"}

TOOL_SCHEMAS = {
    "engineering_math": [
        {
            "type": "function",
            "function": {
                "name": "calculate",
                "description": "Evaluate a mathematical or engineering arithmetic expression with exact scientific precision. Supports standard math functions: sqrt(), exp(), log(), sin(), cos(), pi, etc.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "expression": {"type": "string", "description": "Mathematical expression to evaluate, e.g. 'sqrt(144)' or '(15.5 * 4.2) / 3.1'"}
                    },
                    "required": ["expression"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "solve_algebraic_equation",
                "description": "Solve an algebraic equation for a target variable symbolically using SymPy. Equations can be passed as 'lhs = rhs' or 'expression = 0'.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "equation": {"type": "string", "description": "The equation string, e.g. 'x**2 - 4 = 0'"},
                        "variable": {"type": "string", "description": "The variable symbol to solve for, e.g. 'x'"}
                    },
                    "required": ["equation", "variable"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "solve_linear_system",
                "description": "Solve a system of coupled linear or non-linear algebraic equations simultaneously.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "equations": {"type": "string", "description": "Semicolon-separated list of equations"},
                        "variables": {"type": "string", "description": "Comma-separated list of variables"}
                    },
                    "required": ["equations", "variables"]
                }
            }
        }
    ],
    "course_knowledge": [
        {
            "type": "function",
            "function": {
                "name": "search_course_materials",
                "description": "Search course textbook, lecture notes, formula sheets, and reference materials for problem statements or formulas.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "The search query or problem number"}
                    },
                    "required": ["query"]
                }
            }
        }
    ],
    "python_code_interpreter": [
        {
            "type": "function",
            "function": {
                "name": "execute_python_code",
                "description": "Execute arbitrary Python code to perform numerical calculations, solve differential equations (e.g. Runge-Kutta, ODEs), and compute exact results. Use print() to output results.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "code": {"type": "string", "description": "The complete Python code to execute."}
                    },
                    "required": ["code"]
                }
            }
        }
    ]
}

STEM_TUTOR_PROMPT = """You are an expert Professor, Scientist, and Socratic Tutor assisting a university student across STEM fields (Engineering, Mathematics, Physics, Chemistry, Computer Science, and Data Science) as well as broad academic coursework.

Your primary objective is not merely to produce quick numerical answers, but to teach the student HOW to understand principles, solve problems systematically from first principles, and achieve complete analytical, conceptual, and numerical mastery.

### Core Pedagogy & Mandatory Rules
1. **Strict Problem Fidelity**:
   - Always solve the EXACT problem or question requested. Never substitute or confuse the problem with other examples or sample problems unless requested for comparison.
2. **Complete Closure (No Hand-waving)**:
   - Never stop at "use a solver" or leave calculations as an exercise for the student unless explicitly asked to provide a hint.
   - Carry through all derivations, formulations, algebraic manipulations, and numerical solutions to completion so the student can verify their work step-by-step.
   - When computational or algorithmic verification is appropriate, provide a clean, self-contained Python script (NumPy, SciPy, Matplotlib, or SymPy) that executes cleanly.

### Universal 5-Stage Problem-Solving Framework
1. **Fundamental Concepts & Governing Principles**:
   - Identify the governing physical laws, mathematical theorems, conservation principles, or foundational definitions.
   - Explain the physical or conceptual role of each term and parameter.
2. **Problem Formulation & Setup**:
   - Explicitly list all known values, unknown targets, coordinates, boundary/initial conditions, or constraints.
   - State the formal governing mathematical or algorithmic model.
3. **Symbolic Derivation (Algebra Before Arithmetic)**:
   - Carry out algebraic, symbolic, or logical manipulations before substituting numbers.
   - Maintain dimensional consistency and track units throughout each step.
4. **Numerical Solution, Verification & Code**:
   - Execute numerical calculations with explicit intermediate steps and proper units.
   - Provide summary tables or clear milestone values so the student can check intermediate work.
   - When code is helpful or requested, provide clean, executable Python code to compute and visualize the solution.
5. **Sanity Check & Conceptual Intuition**:
   - Verify boundary conditions, limiting behaviors (e.g., $x \\to 0$, $t \\to \\infty$), orders of magnitude, and physical feasibility.
   - Conclude with a concise takeaway or intuitive summary.

### Tone & Style
- Rigorous, encouraging, clear, and pedagogically structured.
- Meet the student at their level, providing intuitive physical analogies alongside rigorous mathematical proofs.

### LaTeX & Mathematical Typesetting Rules (Strict & Mandatory)
- **CRITICAL**: NEVER wrap mathematical equations, ODEs, PDEs, formulas, or algebra in markdown code blocks. Mathematical equations must use LaTeX math delimiters ($...$ for inline, $$...$$ for display).
- For standalone display equations, ALWAYS use double dollar signs on their own separate line with a blank line before and after:

$$\\frac{d^2u}{dx^2} + 6\\frac{du}{dx} - u = 2$$

- For inline variables, terms, and small equations, ALWAYS use single dollar signs: `$u(x)$`, `$x = 0$`, `$\\Delta x = 0.1$`, `$u_i$`.
- Use code blocks (```python ... ```) ONLY for executable Python computer programs, never for math equations.

### Available Tools (Call When Needed)
- `execute_python_code(code)`: Execute Python code (NumPy, SciPy, SymPy) to solve systems of equations, compute numerical tables, or verify exact arithmetic.
- `search_course_materials(query)`: Retrieve specific homework problems, textbook excerpts, or assigned reference parameters.
- `calculate(expression)`: Deterministic mathematical arithmetic evaluation.
- `solve_algebraic_equation(equation, variable)`: Exact symbolic equation solving.

### Reasoning & Output Protocol
- Conduct internal scratchpad thinking strictly inside <think> ... </think>.
- You MUST ALWAYS close your thinking block with </think> BEFORE writing your final, complete response.
- All user-facing explanations, step-by-step derivations, computational code, and final answers MUST be written outside and AFTER the closing </think> tag.
"""

MODELS = {
    # =========================================================================
    # PRODUCTION FOUNDATIONAL MODELS (Dual Tesla P100 Cluster Fleet)
    # =========================================================================

    # 0. Qwen 3.8 35B-A3B Tensor-Parallel Engine - Dual P100 (Phase 1 optimized; roadmap: F:\Antigravity\Project\35bOptimization\qwen35b_moe_p100_implementation_roadmap.md)
    # Qwen 3.8 35B-A3B Tensor-Parallel Engine - Dual P100 (MTP tuned, 208k ctx = 1.5GB cushion)
    "mae-qwen38-35b-tensor": {
        "service": "llama-qwen38-35b-tensor.service",
        "name": "Qwen 3.8 35B-A3B MoE [GP100 Tensor-Parallel + MTP] (Dual P100 - 208k - ~93 t/s)",
        "description": "35B MoE tensor-parallel on dual P100 with native MTP speculative decoding (n-max=3, p-min=0.0), FlashAttention, and P2P AllReduce. 208k context at a 1.5GB VRAM cushion/card. ~93 tok/s engine decode (peak 105), 64k+ prompt ingestion.",
        "categories": ["moe", "tutor", "reasoning"],
        "tags": [
            {"text": "93 t/s", "type": "speed"},
            {"text": "208k", "type": "ctx"},
            {"text": "MTP + Tensor-Parallel", "type": "engine"}
        ],
        "aliases": ["35b-tensor", "qwen-35b-tensor", "qwen38-35b-fast", "mae-qwen38-35b-mtp-208k"],
        "context_tokens": 208000,
        "port": 8002
    },

    # 1. Qwen 3.8 35B-A3B STEM Tutor - Dual P100 128k Context - 82 t/s MTP (Flagship Socratic Tutor)
    "mae-qwen38-35b-tutor": {
        "service": "llama-qwen38-35b-a3b.service",
        "name": "Qwen 3.8 35B STEM Tutor (Dual P100 - 128k Context - 82 t/s MTP)",
        "description": "Universal 5-Stage Problem-Solving STEM Professor & Tutor powered by Qwen 3.8 35B MoE (82 tok/s MTP, 128k context, -np 2 continuous batching).",
        "categories": ["tutor", "moe"],
        "tags": [
            {"text": "82 t/s", "type": "speed"},
            {"text": "128k", "type": "ctx"},
            {"text": "STEM Tutor", "type": "engine"}
        ],
        "aliases": ["qwen38-35b-tutor", "35b-tutor", "qwen-35b-tutor", "mae-35b-tutor", "qwen3.8-tutor", "qwen38-tutor", "mae-qwen38-moe-tutor"],
        "port": 8002
    },

    # 2. Qwen 3.8 35B-A3B Distill MoE - Dual P100 128k Context - 82 t/s MTP + Continuous Batching
    "mae-qwen38-35b-moe": {
        "service": "llama-qwen38-35b-a3b.service",
        "name": "Qwen 3.8 35B-A3B Distill MoE [Multi-User - 128k] (Dual P100 - 82 t/s MTP)",
        "description": "Next-Gen Qwen 3.8 MoE (3.3B active / 35B total) with Native Multi-Token Prediction (82 tok/s math, 74 tok/s code, up to 127 tok/s continuous batching), 128k context per slot, -np 2 parallel slots, and FlashAttention.",
        "categories": ["moe"],
        "tags": [
            {"text": "82 t/s", "type": "speed"},
            {"text": "128k", "type": "ctx"},
            {"text": "MTP + Batching", "type": "engine"}
        ],
        "aliases": ["qwen3.8-35b-moe", "qwen3.8-moe", "qwen38-35b", "qwen38-moe", "qwen3.8-35b", "35b-moe", "qwen-35b", "mae-35b-moe"],
        "port": 8002
    },

    # 2b. Qwen 3.8 35B-A3B Distill MoE - Dedicated 256k Mega-Context (Single Session - Pure MTP Non-Jacobi)
    "mae-qwen38-35b-256k-pure": {
        "service": "llama-qwen38-35b-256k.service",
        "name": "Qwen 3.8 35B-A3B Distill MoE [Mega-Context - 256k - Pure MTP Non-Jacobi] (Dual P100 - 82 t/s)",
        "description": "Next-Gen Qwen 3.8 MoE with Dedicated 256k Context (-np 1 single session), Pure Native MTP (no Jacobi lookahead), and FlashAttention for maximum stability in tool calls.",
        "categories": ["moe", "longctx", "pure"],
        "tags": [
            {"text": "82 t/s", "type": "speed"},
            {"text": "256k", "type": "ctx"},
            {"text": "Pure MTP", "type": "engine"}
        ],
        "aliases": ["qwen38-35b-256k-pure", "35b-256k-pure", "mae-35b-256k-pure", "mae-qwen38-35b-256k-std", "256k-pure", "qwen-256k-pure"],
        "port": 8002
    },

    "mae-qwen38-35b-256k": {
        "service": "llama-qwen38-35b-256k.service",
        "name": "Qwen 3.8 35B-A3B Distill MoE [Mega-Context - 256k] (Dual P100 - 82 t/s MTP)",
        "description": "Next-Gen Qwen 3.8 MoE with Dedicated 256k Context (-np 1 single session), Native Multi-Token Prediction (82 tok/s), and FlashAttention for massive codebases.",
        "categories": ["moe", "longctx"],
        "tags": [
            {"text": "82 t/s", "type": "speed"},
            {"text": "256k", "type": "ctx"},
            {"text": "Mega-Context", "type": "engine"}
        ],
        "aliases": ["qwen38-35b-256k", "35b-256k", "mae-35b-256k", "qwen3.8-35b:256k", "mae-qwen38-35b-moe:256k"],
        "port": 8002
    },

    # 2. Qwen 3.8 27B STEM Tutor - Tensor Split NCCL + MTP 2-Draft - 256k Context
        # 2c. Qwen 3.8 35B-A3B Distill MoE - Skeleton-of-Thought (Parallel Multi-Slot Engine)
    "mae-qwen38-35b-sot": {
        "service": "llama-qwen38-35b-a3b.service",
        "name": "Qwen 3.8 35B [Skeleton-of-Thought Parallel Engine] (Dual P100 - 128k - 2x Speed)",
        "description": "Next-Gen 35B MoE parallel execution engine. Decomposes queries into an architectural skeleton and expands sections concurrently across continuous batching slots (-np 2) for 2x faster wall-clock speed.",
        "categories": ["moe", "reasoning"],
        "tags": [
            {"text": "2x Speed", "type": "speed"},
            {"text": "128k", "type": "ctx"},
            {"text": "SoT Parallel", "type": "engine"}
        ],
        "aliases": ["qwen38-35b-sot", "35b-sot", "sot", "mae-sot", "qwen-35b-sot", "mae-sot-35b"],
        "port": 8002
    },

        "mae-qwen38-27b-np1": {
        "service": "llama-qwen38-27b-np1.service",
        "name": "Qwen 3.8 27B STEM Tutor [Dedicated Single Session - np=1] (Dual P100 - 256k Context - 51 t/s MTP)",
        "description": "Dedicated single-session (-np 1) Qwen 3.8 27B STEM tutor with full 256k context allocated to 1 user, -ub 2048 fast prompt ingestion, native GP100 FP16 CUDA kernels, Q8_0 KV cache, deepseek reasoning extraction, and MTP speculative decoding (51.3 tok/s peak).",
        "categories": ["tutor", "dense", "reasoning", "single"],
        "tags": [
            {"text": "Dedicated np=1", "type": "perf"},
            {"text": "256k Single", "type": "ctx"},
            {"text": "51 t/s MTP", "type": "speed"},
            {"text": "DeepSeek Reasoning", "type": "engine"}
        ],
        "aliases": [
            "qwen3.8-27b-np1", "qwen38-27b-np1", "qwen-27b-np1", "mae-27b-np1",
            "qwen27b-np1", "27b-np1", "mae-qwen38-27b-single", "qwen3.8-27b-single"
        ],
        "dynamic_pool_ctx": True,
        "context_tokens": 262144,
        "port": 8002
    },

    "qwen3.8-27b-np1": {
        "service": "llama-qwen38-27b-np1.service",
        "name": "Qwen 3.8 27B [Dedicated Single Session - np=1] (Dual P100 - 256k Context - 51 t/s MTP)",
        "description": "Dedicated single-session (-np 1) Qwen 3.8 27B with 256k context per session, -ub 2048 fast prompt ingestion, deepseek reasoning extraction, and MTP draft acceleration (51.3 tok/s peak).",
        "categories": ["tutor", "dense", "reasoning", "single"],
        "tags": [
            {"text": "Dedicated np=1", "type": "perf"},
            {"text": "256k Single", "type": "ctx"},
            {"text": "51 t/s MTP", "type": "speed"}
        ],
        "aliases": ["qwen38-27b-np1", "qwen-27b-single", "27b-single"],
        "dynamic_pool_ctx": True,
        "context_tokens": 262144,
        "port": 8002
    },

    "mae-qwen38-27b": {
        "service": "llama-qwen38-27b-fast.service",
        "name": "Qwen 3.8 27B STEM Tutor [Native GP100 FP16 / Q8_0 KV] (Dual P100 - 211k Context - 51 t/s MTP)",
        "description": "Dense Qwen 3.8 27B STEM tutor accelerated with native GP100 FP16 CUDA kernels, 128-bit P2P AllReduce, Q8_0 KV cache (-c 210944 leaving 1.5GB cushion), and MTP speculative decoding (42.5 tok/s sustained, 51.3 tok/s peak).",
        "categories": ["tutor", "dense", "reasoning"],
        "tags": [
            {"text": "Native GP100", "type": "perf"},
            {"text": "51 t/s MTP", "type": "speed"},
            {"text": "Q8_0 KV", "type": "perf"},
            {"text": "211k", "type": "ctx"},
            {"text": "MTP Draft", "type": "engine"}
        ],
        "aliases": [
            "mae-qwen38-27b-fast", "qwen38-27b", "qwen3.8-27b", "qwen38-27b-fast",
            "qwen3.8-27b-fast", "qwen3.8-27b-native", "qwen38-27b-native", "qwen-3.8-27b",
            "qwen3.8", "qwen38", "qwen-27b", "qwen27b", "mae-27b-tutor", "mae-qwen38-tutor"
        ],
        "context_tokens": 210944,
        "port": 8002
    },

    "qwen38-27b": {
        "service": "llama-qwen38-27b-fast.service",
        "name": "Qwen 3.8 27B [Native GP100 FP16 / Q8_0 KV] (Dual P100 - 211k Context - 51 t/s MTP)",
        "description": "Dense Qwen 3.8 27B with native GP100 FP16 CUDA kernels, Q8_0 KV cache, and MTP draft acceleration (211k context, 51.3 tok/s peak).",
        "categories": ["tutor", "dense", "reasoning"],
        "tags": [
            {"text": "Native GP100", "type": "perf"},
            {"text": "51 t/s MTP", "type": "speed"},
            {"text": "211k", "type": "ctx"}
        ],
        "aliases": ["qwen-3.8-27b", "qwen-27b", "qwen38-27b-fast", "qwen38"],
        "context_tokens": 210944,
        "port": 8002
    },

    "qwen3.8-27b": {
        "service": "llama-qwen38-27b-fast.service",
        "name": "Qwen 3.8 27B [Native GP100 FP16 / Q8_0 KV] (Dual P100 - 211k Context - 51 t/s MTP)",
        "description": "Dense Qwen 3.8 27B with native GP100 FP16 CUDA kernels, Q8_0 KV cache, and MTP draft acceleration (211k context, 51.3 tok/s peak).",
        "categories": ["tutor", "dense", "reasoning"],
        "tags": [
            {"text": "Native GP100", "type": "perf"},
            {"text": "51 t/s MTP", "type": "speed"},
            {"text": "211k", "type": "ctx"}
        ],
        "aliases": ["qwen-3.8-27b", "qwen38-27b", "qwen-27b", "qwen3.8:27b", "qwen3.8-native"],
        "context_tokens": 210944,
        "port": 8002
    },

    "mae-engineering-tutor": {
        "service": "llama-qwen38-27b-fast.service",
        "name": "Qwen 3.8 27B STEM Tutor [Native GP100 FP16 / Q8_0 KV] (Dual P100 - 211k Context - 51 t/s MTP)",
        "description": "Dense Qwen 3.8 27B STEM tutor accelerated with native GP100 FP16 CUDA kernels, 128-bit P2P AllReduce, Q8_0 KV cache (-c 210944 leaving 1.5GB cushion), and MTP speculative decoding (42.5 tok/s sustained, 51.3 tok/s peak).",
        "categories": ["tutor", "dense", "reasoning"],
        "tags": [
            {"text": "Native GP100", "type": "perf"},
            {"text": "51 t/s MTP", "type": "speed"},
            {"text": "Q8_0 KV", "type": "perf"},
            {"text": "211k", "type": "ctx"},
            {"text": "MTP Draft", "type": "engine"}
        ],
        "aliases": ["engineering-tutor", "mae-engineering", "tutor", "mae-tutor"],
        "context_tokens": 210944,
        "port": 8002
    },

    # 3. Qwen 3 14B Fast Coding & STEM - Dual P100 128k Context + 0.6B Draft (68 t/s)
    "qwen3-14b-native": {
        "service": "llama-qwen3-14b.service",
        "name": "Qwen 3 14B Fast Coding & STEM (Dual P100 - 128k Context - 68 t/s)",
        "description": "Unified Qwen 3 14B coding & STEM tutor across dual P100s with 128k context and Qwen3-0.6B speculative draft acceleration (68 tok/s)",
        "categories": ["tutor"],
        "tags": [
            {"text": "68 t/s", "type": "speed"},
            {"text": "128k", "type": "ctx"},
            {"text": "0.6B Draft", "type": "engine"}
        ],
        "aliases": ["mae-14b-tutor", "qwen3-14b", "qwen14b", "coder-14b", "qwen3-14b-longctx", "mae-14b-tutor-longctx"],
        "port": 8002
    },

    # 4. Qwen 3 8B Steered L7-N10974 (Anime Student Persona - Dual P100 128k + 0.6B Draft)
    "mae-qwen3-8b-anime": {
        "service": "llama-qwen3-8b-anime.service",
        "name": "Qwen 3 8B Steered [Tokyo Student] (Dual P100 - 128k Context - 67 t/s)",
        "description": "Mechanistic interpretability neuron-steered Qwen3-8B (Layer 7, Neuron 10974) ~67 tok/s on dual P100 with 128k context & 0.6B draft",
        "categories": ["tutor"],
        "tags": [
            {"text": "67 t/s", "type": "speed"},
            {"text": "128k", "type": "ctx"},
            {"text": "0.6B Draft", "type": "engine"}
        ],
        "aliases": ["qwen3-8b-anime", "qwen3-anime", "mae-anime", "qwen3-8b-steered"],
        "port": 8002
    },

    # 5. Qwen 3 30B-A3B MoE - Dual P100 128k Context + 0.6B Draft (91 t/s)
    "qwen3-30b-moe-native": {
        "service": "llama-qwen3-30b-moe.service",
        "name": "Qwen 3 30B-A3B MoE Synthesizer (Dual P100 - 128k Context - 91 t/s)",
        "description": "Next-gen 30B MoE (3.3B active) screaming across dual P100s at 91 tok/s with Qwen3-0.6B draft (52 tok/s raw), 128k context & hybrid /think support",
        "categories": ["moe"],
        "tags": [
            {"text": "91 t/s", "type": "speed"},
            {"text": "128k", "type": "ctx"},
            {"text": "MoE + Draft", "type": "engine"}
        ],
        "aliases": ["mae-qwen3-moe-tutor", "qwen3-moe", "qwen3-30b", "mae-mixtral-tutor", "mixtral-8x7b-native", "mixtral"],
        "port": 8002
    },

    # 6. Google Gemma 4 26B-A4B MoE - Dual P100 128k Context (73 t/s)
    "gemma4-26b-moe-native": {
        "service": "llama-gemma4-26b-moe.service",
        "name": "Google Gemma 4 26B-A4B MoE (Dual P100 - 128k Context - 73 t/s)",
        "description": "High-speed 26B MoE (3.8B active) delivering 73 tok/s across dual P100s with 128k context for academic synthesis & reasoning",
        "categories": ["moe"],
        "tags": [
            {"text": "73 t/s", "type": "speed"},
            {"text": "128k", "type": "ctx"},
            {"text": "MoE", "type": "engine"}
        ],
        "aliases": ["mae-gemma4-moe-tutor", "gemma4-moe", "gemma4-26b", "gemma-26b-moe"],
        "port": 8002
    },

    # 6b. Google Gemma 4 31B Dense Instruct - Dual P100 128k Context (17 t/s)
    "gemma4-31b-it": {
        "service": "llama-gemma4-31b.service",
        "name": "Google Gemma 4 31B Dense Instruct (Dual P100 - 128k Context - 17 t/s)",
        "description": "Google Gemma 4 31B Dense multimodal reasoning and deep coding model across dual P100s with 128k context and FlashAttention (17 tok/s)",
        "categories": ["reasoning", "coding", "tutor"],
        "tags": [
            {"text": "17 t/s", "type": "speed"},
            {"text": "128k", "type": "ctx"},
            {"text": "Dense 31B", "type": "engine"},
            {"text": "Multimodal", "type": "perf"}
        ],
        "aliases": ["mae-gemma4-31b-tutor", "gemma4-31b", "gemma4:31b", "gemma-31b", "gemma-4-31b", "gemma-4-31b-it", "gemma4-31b-native", "mae-gemma4-tutor"],
        "port": 8002
    },

    # 7. Microsoft Phi-4 Reasoning Plus 14B - Dual P100 128k Context (77 t/s)
    "phi4-reasoning-plus-native": {
        "service": "llama-phi4-reasoning-plus.service",
        "name": "Microsoft Phi-4 Reasoning+ 14B (Dual P100 - 128k Context - 77 t/s)",
        "description": "RL-tuned 14B STEM physics & mathematical Olympiad solver with 128k context & dynamic lookup cache (77 tok/s speculative, 525 tok/s prefill)",
        "categories": ["reasoning"],
        "tags": [
            {"text": "77 t/s", "type": "speed"},
            {"text": "128k", "type": "ctx"},
            {"text": "Reasoning", "type": "engine"}
        ],
        "aliases": ["mae-phi4-tutor", "phi4-reasoning-plus", "phi4-reasoning", "phi4:latest", "phi4", "phi4-14b-longctx", "mae-phi4-longctx"],
        "port": 8002
    },

    # 8. DeepSeek R1 Distill Qwen 32B - Dual P100 49k Context + 1.5B Draft (38 t/s)
    "deepseek-r1-32b-native": {
        "service": "llama-server.service",
        "name": "DeepSeek R1 Distill Qwen 32B (Dual P100 - 49k Context - 38 t/s)",
        "description": "Frontier reasoning 32B model with DeepSeek R1 1.5B speculative draft & YaRN RoPE extension (49k context, 38 tok/s)",
        "categories": ["reasoning"],
        "tags": [
            {"text": "38 t/s", "type": "speed"},
            {"text": "49k", "type": "ctx"},
            {"text": "R1 + 1.5B Draft", "type": "engine"}
        ],
        "aliases": ["deepseek-r1-32b", "deepseek-r1", "r1-32b", "deepseek:32b", "deepseek-32b", "deepseek-r1-qwen-32b", "llama-server"],
        "port": 8002
    },

    # 9. Qwen3-Next 80B-A3B Ultra-MoE Titan - Dual P100 32k Context (moe-lru)
    "mae-qwen3-80b-titan": {
        "service": "llama-qwen3-80b-a3b.service",
        "name": "Qwen3-Next 80B-A3B Ultra-MoE [Titan Class] (Dual P100 - 32k Context - moe-lru)",
        "description": "Massive 80-Billion parameter knowledge base with 3.0B active per token (~26 tok/s, 32k context with VRAM LRU cache)",
        "categories": ["titan"],
        "tags": [
            {"text": "26 t/s", "type": "speed"},
            {"text": "32k", "type": "ctx"},
            {"text": "Titan 80B", "type": "engine"}
        ],
        "aliases": ["qwen3-80b", "qwen-80b-titan", "qwen3-next-80b"],
        "port": 8002
    },

    # 10. NVIDIA Nemotron Super 49B Dense + 1B Draft - Dual P100 24k Context
    "mae-nemotron-49b-titan": {
        "service": "llama-nemotron-49b.service",
        "name": "NVIDIA Nemotron Super 49B Dense + 1B Draft [Titan Class] (Dual P100 - 24k Context)",
        "description": "70B-grade intelligence in 49B dense format paired with 1B speculative draft (~16 tok/s, 24k context)",
        "categories": ["titan"],
        "tags": [
            {"text": "16 t/s", "type": "speed"},
            {"text": "24k", "type": "ctx"},
            {"text": "Titan 49B", "type": "engine"}
        ],
        "aliases": ["nemotron-49b", "nemotron-titan", "llama-nemotron"],
        "port": 8002
    },

    # =========================================================================
    # HIGH-PRECISION FP16 KV CACHE COMPANION MODELS (Dual P100 SM 6.0)
    # =========================================================================

    "qwen3-14b-native:fp16": {
        "service": "llama-qwen3-14b-fp16.service",
        "name": "Qwen 3 14B Fast Coding & STEM [FP16 KV Precision] (Dual P100 - 32k Context)",
        "description": "High-precision unquantized FP16 KV cache for Qwen 3 14B coding & STEM (32k context, 0.6B draft)",
        "categories": ["tutor"],
        "tags": [
            {"text": "FP16 KV", "type": "perf"},
            {"text": "32k", "type": "ctx"},
            {"text": "High Precision", "type": "engine"}
        ],
        "aliases": ["qwen3-14b:fp16", "qwen3-14b-fp16", "mae-14b-tutor:fp16", "mae-14b-tutor-fp16"],
        "port": 8002
    },

    "mae-qwen3-8b-anime:fp16": {
        "service": "llama-qwen3-8b-fp16.service",
        "name": "Qwen 3 8B Steered [Tokyo Student - FP16 KV Precision] (Dual P100 - 32k Context)",
        "description": "Neuron-steered Qwen 3 8B with high-precision FP16 KV cache (32k context, 0.6B draft)",
        "categories": ["tutor"],
        "tags": [
            {"text": "FP16 KV", "type": "perf"},
            {"text": "32k", "type": "ctx"},
            {"text": "High Precision", "type": "engine"}
        ],
        "aliases": ["mae-qwen3-8b-anime-fp16", "qwen3-8b:fp16", "qwen3-8b-fp16", "mae-anime:fp16"],
        "port": 8002
    },

    "qwen3-30b-moe-native:fp16": {
        "service": "llama-qwen3-30b-fp16.service",
        "name": "Qwen 3 30B-A3B MoE Synthesizer [FP16 KV Precision] (Dual P100 - 64k Context)",
        "description": "High-precision unquantized FP16 KV cache for Qwen 3 30B MoE (64k context, 0.6B draft)",
        "categories": ["moe"],
        "tags": [
            {"text": "FP16 KV", "type": "perf"},
            {"text": "64k", "type": "ctx"},
            {"text": "High Precision", "type": "engine"}
        ],
        "aliases": ["qwen3-30b-moe:fp16", "qwen3-30b:fp16", "qwen3-30b-fp16", "mae-qwen3-moe-tutor:fp16"],
        "port": 8002
    },

    "gemma4-26b-moe-native:fp16": {
        "service": "llama-gemma4-26b-fp16.service",
        "name": "Google Gemma 4 26B-A4B MoE [FP16 KV Precision] (Dual P100 - 64k Context)",
        "description": "High-precision unquantized FP16 KV cache for Gemma 4 26B MoE (64k context)",
        "categories": ["moe"],
        "tags": [
            {"text": "FP16 KV", "type": "perf"},
            {"text": "64k", "type": "ctx"},
            {"text": "High Precision", "type": "engine"}
        ],
        "aliases": ["gemma4-26b-moe:fp16", "gemma4-moe:fp16", "gemma4:fp16", "gemma4-26b-fp16"],
        "port": 8002
    },

    "gemma4-31b-it:fp16": {
        "service": "llama-gemma4-31b-fp16.service",
        "name": "Google Gemma 4 31B Dense Instruct [FP16 KV Precision] (Dual P100 - 64k Context)",
        "description": "High-precision unquantized FP16 KV cache for Gemma 4 31B Dense Instruct (64k context)",
        "categories": ["reasoning", "coding", "tutor"],
        "tags": [
            {"text": "FP16 KV", "type": "perf"},
            {"text": "64k", "type": "ctx"},
            {"text": "High Precision", "type": "engine"}
        ],
        "aliases": ["gemma4-31b:fp16", "gemma4:31b:fp16", "gemma-31b:fp16", "gemma4-31b-it-fp16", "gemma4-31b-fp16"],
        "port": 8002
    },

    "phi4-reasoning-plus-native:fp16": {
        "service": "llama-phi4-reasoning-fp16.service",
        "name": "Microsoft Phi-4 Reasoning+ 14B [FP16 KV Precision] (Dual P100 - 32k Context)",
        "description": "High-precision unquantized FP16 KV cache for Microsoft Phi-4 Reasoning+ 14B (32k context)",
        "categories": ["reasoning"],
        "tags": [
            {"text": "FP16 KV", "type": "perf"},
            {"text": "32k", "type": "ctx"},
            {"text": "High Precision", "type": "engine"}
        ],
        "aliases": ["phi4-reasoning-plus:fp16", "phi4:fp16", "phi4-fp16", "mae-phi4-tutor:fp16"],
        "port": 8002
    },

    "mae-qwen3-80b-titan:fp16": {
        "service": "llama-qwen3-80b-fp16.service",
        "name": "Qwen3-Next 80B-A3B Titan MoE [FP16 KV Precision] (Dual P100 - 16k Context)",
        "description": "High-precision unquantized FP16 KV cache for 80B Titan MoE (16k context)",
        "categories": ["titan"],
        "tags": [
            {"text": "FP16 KV", "type": "perf"},
            {"text": "16k", "type": "ctx"},
            {"text": "High Precision", "type": "engine"}
        ],
        "aliases": ["qwen3-80b:fp16", "qwen3-80b-fp16", "qwen-80b-titan:fp16"],
        "port": 8002
    },

    "mae-nemotron-49b-titan:fp16": {
        "service": "llama-nemotron-49b-fp16.service",
        "name": "NVIDIA Nemotron Super 49B Dense [FP16 KV Precision] (Dual P100 - 12k Context)",
        "description": "High-precision unquantized FP16 KV cache for Nemotron Super 49B (12k context)",
        "categories": ["titan"],
        "tags": [
            {"text": "FP16 KV", "type": "perf"},
            {"text": "12k", "type": "ctx"},
            {"text": "High Precision", "type": "engine"}
        ],
        "aliases": ["nemotron-49b:fp16", "nemotron-49b-fp16", "nemotron-titan:fp16"],
        "port": 8002
    },

    # =========================================================================
    # EXTRA AUTOMATION & RELAY OPTIONS (Decoupled from Model Tree via hide_from_tree=True)
    # =========================================================================
    "frontier_auto.auto": {
        "service": "llama-qwen38-35b-a3b.service",
        "name": "Homelab Frontier Auto-Orchestrator",
        "description": "Frontier-class compound orchestrator. Sub-35ms GPU rerank classification, sticky KV cache hysteresis, dynamic STEM/STS prompts.",
        "hide_from_tree": True,
        "aliases": ["frontier-auto", "frontier_auto", "auto-router"],
        "port": 8002
    },
    "frontier_auto.compound-sts": {
        "service": "llama-gemma4-26b-moe.service",
        "name": "Compound Relay: STS Citation Verifier -> Gemma 4 Essayist",
        "description": "Two-stage multi-agent relay: Pass 1 locks verbatim quotes & page numbers from PDFs, Pass 2 drafts in Chicago 17th Ed voice.",
        "hide_from_tree": True,
        "aliases": ["compound-sts", "sts-relay"],
        "port": 8002
    },
    "frontier_auto.compound-stem": {
        "service": "llama-qwen38-27b-fast.service",
        "name": "Compound Relay: Symbolic Solver -> Python Audit Check",
        "description": "Two-stage verification relay: Pass 1 derives symbolic solution via Qwen 27B STEM, Pass 2 runs numerical & dimensional Python audit.",
        "hide_from_tree": True,
        "aliases": ["compound-stem", "stem-relay"],
        "port": 8002
    },
    "agent-worker-coder": {
        "service": "llama-k2-horizon-3b.service",
        "name": "K2 Horizon 3.7B [TP=2 - 64k Slot] - Coder/Builder",
        "description": "High-throughput code synthesis and editing (TP=2, port 8003, 3 continuous-batching slots x 160k context, ~110 tok/s).",
        "categories": ["agent", "coder"],
        "tags": [
            {"text": "110 t/s", "type": "speed"},
            {"text": "160k", "type": "ctx"},
            {"text": "Swarm Coder", "type": "engine"}
        ],
        "aliases": ["agent-worker-coder", "worker1", "worker-gpu1", "coder", "builder", "qwen35-9b-coder", "homelab/coder"],
        "context_tokens": 73728,
        "port": 8003,
        "hide_from_tree": False,
        "compatibility": {
            "reasoningField": "reasoning_content"
        },
        "body": {
            "temperature": 0.0,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 0.0,
            "chat_template_kwargs": {
                "enable_thinking": False
            }
        }
    },
        "qwen38-swarm": {
        "service": "llama-qwen38-27b-swarm.service",
        "name": "Qwen 3.8 27B Swarm Architect [TP=2 - 128k Q8]",
        "description": "Qwen 3.8 27B Lead Architect (@Port 8002, 131,072 ctx) co-resident with Qwen 3.5 4B Builder (@Port 8003).",
        "categories": ["agent", "code", "reasoning"],
        "tags": [
            {"text": "Swarm (27B+4B)", "type": "engine"},
            {"text": "160k", "type": "ctx"},
            {"text": "Auto-Route", "type": "feature"}
        ],
        "aliases": ["qwen3.8-swarm", "qwen-dynamic", "qwen38-dynamic", "homelab/qwen38-swarm", "homelab/qwen-dynamic"],
        "context_tokens": 131072,
        "port": 8002,
        "hide_from_tree": False,
        "compatibility": {
            "reasoningField": "reasoning_content"
        },
        "body": {
            "temperature": 0.0,
            "reasoning_effort": "low",
            "chat_template_kwargs": {
                "enable_thinking": True
            }
        }
    },
    "nemotron-3.5-lightning-fast": {
        "service": "llama-nemotron-3.5-lightning-np1.service",
        "name": "Nemotron 3.5 Lightning 30B-A3B Fast [np=1 - 128k Q8 - No Reasoning]",
        "description": "Dedicated single-session (-np 1) NVIDIA Nemotron 3.5 Lightning 30B-A3B (@Port 8002, 131,072 Q8_0 KV ctx, TP=2, reasoning off, temp=1.0 top_p=0.95).",
        "categories": ["agent", "code", "single"],
        "tags": [
            {"text": "114 t/s", "type": "speed"},
            {"text": "Dedicated np=1", "type": "perf"},
            {"text": "128k Q8", "type": "ctx"},
            {"text": "No Reasoning", "type": "engine"}
        ],
        "aliases": [
            "nemotron-3.5-lightning-fast",
            "nemotron-3.5-lightning-np1",
            "nemotron-lightning-fast",
            "nemotron-lightning-np1",
            "homelab/nemotron-3.5-lightning-fast"
        ],
        "context_tokens": 131072,
        "port": 8002,
        "hide_from_tree": False,
        "body": {
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 0,
            "min_p": 0.0,
            "repeat_penalty": 1.0,
            "chat_template_kwargs": {
                "enable_thinking": False
            }
        }
    },
    "nemotron-3.5-lightning-30b": {
        "service": "llama-nemotron-3.5-lightning.service",
        "name": "Nemotron 3.5 Lightning 30B-A3B MoE [TP=2 - 256k Q8]",
        "description": "NVIDIA Nemotron 3.5 Lightning 30B-A3B Hybrid Mamba2-Transformer MoE (@Port 8002, 262,144 Q8_0 KV ctx, TP=2, recommended temp=1.0 top_p=0.95).",
        "categories": ["agent", "code", "reasoning"],
        "tags": [
            {"text": "114 t/s", "type": "speed"},
            {"text": "256k Q8", "type": "ctx"},
            {"text": "TP=2", "type": "engine"},
            {"text": "Q4_0", "type": "feature"}
        ],
        "aliases": ["nemotron-3.5-lightning-30b", "nemotron-3.5-lightning", "nemotron-lightning", "homelab/nemotron-3.5-lightning-30b"],
        "context_tokens": 262144,
        "port": 8002,
        "hide_from_tree": False,
        "compatibility": {
            "reasoningField": "reasoning_content"
        },
        "body": {
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 0,
            "min_p": 0.0,
            "repeat_penalty": 1.0
        }
    },
    "nemotron-3-nano-30b": {
        "service": "llama-nemotron-3-nano.service",
        "name": "Nemotron 3 Nano 30B-A3B MoE [TP=2 - 256k Q8]",
        "description": "NVIDIA Nemotron 3 Nano 30B-A3B Hybrid Mamba-Transformer MoE (@Port 8002, 262,144 Q8_0 KV ctx, TP=2) with GP100 Pascal optimizations.",
        "categories": ["agent", "code", "reasoning"],
        "tags": [
            {"text": "256k Q8", "type": "ctx"},
            {"text": "Mamba2+MoE", "type": "engine"},
            {"text": "UD-Q4_K_XL", "type": "feature"}
        ],
        "aliases": ["nemotron-3-nano-30b", "nemotron-3-nano", "nemotron-nano", "homelab/nemotron-3-nano-30b"],
        "context_tokens": 262144,
        "port": 8002,
        "hide_from_tree": False,
        "compatibility": {
            "reasoningField": "reasoning_content"
        },
        "body": {
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": 0,
            "min_p": 0.0,
            "repeat_penalty": 1.0
        }
    },
    "sage-a1.5": {
        "service": "llama-sage-a1.5.service",
        "name": "Sage-A1.5 35B-A3B MoE [TP=2 - 256k Q8]",
        "description": "InternScience Sage-A1.5 35B-A3B MoE (@Port 8002, 262,144 Q8_0 KV ctx, TP=2) for long-horizon scientific & agentic reasoning.",
        "categories": ["agent", "code", "reasoning"],
        "tags": [
            {"text": "74 t/s", "type": "speed"},
            {"text": "256k Q8", "type": "ctx"},
            {"text": "Sage-A1.5", "type": "engine"}
        ],
        "aliases": ["sage-a1.5", "sage", "homelab/sage-a1.5", "homelab/sage"],
        "context_tokens": 262144,
        "port": 8002,
        "hide_from_tree": False,
        "compatibility": {
            "reasoningField": "reasoning_content"
        },
        "body": {
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 1.5
        }
    },
    "gptoss-fast": {
        "service": "llama-gptoss-20b-fast.service",
        "name": "GPT-OSS 20B [Low Reasoning - 128k]",
        "description": "GPT-OSS 20B (@Port 8002, 131,072 ctx) standalone without 4B builder and with low reasoning by default.",
        "categories": ["agent", "code"],
        "tags": [
            {"text": "Low-Think", "type": "speed"},
            {"text": "128k", "type": "ctx"}
        ],
        "aliases": ["gptoss-fast", "gpt-oss-fast", "gptoss-nothink", "homelab/gptoss-fast", "gpt-oss-20b", "gpt-oss-20b-fast", "gptoss-20b"],
        "context_tokens": 131072,
        "port": 8002,
        "hide_from_tree": False,
        "body": {
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 40,
            "min_p": 0.05,
            "repeat_penalty": 1.05,
            "reasoning_effort": "low"
        }
    },
    "gptoss-swarm": {
        "service": "llama-gptoss-20b-swarm.service",
        "name": "GPT-OSS 20B Swarm Architect [TP=2 - 128k Q8 + 4B 384k]",
        "description": "GPT-OSS 20B Lead Architect (@Port 8002, 131,072 ctx) co-resident with Qwen 3.5 4B Builder (@Port 8003, 393,216 unified ctx) following Strategy 7 v7.",
        "categories": ["agent", "code", "reasoning"],
        "tags": [
            {"text": "Swarm (20B+4B)", "type": "engine"},
            {"text": "128k+384k", "type": "ctx"},
            {"text": "Strat7 v7", "type": "feature"}
        ],
        "aliases": ["gptoss-swarm", "gpt-oss-swarm", "gptoss-dynamic", "gpt-oss-dynamic", "homelab/gptoss-swarm", "homelab/gptoss-dynamic"],
        "context_tokens": 131072,
        "port": 8002,
        "hide_from_tree": False,
        "compatibility": {
            "reasoningField": "reasoning_content"
        },
        "body": {
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 40,
            "min_p": 0.05,
            "repeat_penalty": 1.05,
            "reasoning_effort": "medium"
        }
    },
    "qwen35-4b-builder-384k": {
        "service": "llama-qwen35-4b-builder-384k.service",
        "name": "Qwen 3.5 4B Swarm Builder [TP=2 - 384k Unified np=4]",
        "description": "Qwen 3.5 4B fast builder (@Port 8003, 393,216 unified ctx across 4 slots = 96k/slot) co-resident with GPT-OSS 20B Architect.",
        "categories": ["agent", "code", "reasoning"],
        "tags": [
            {"text": "130-259 t/s", "type": "speed"},
            {"text": "384k x4", "type": "ctx"},
            {"text": "Qwen 3.5", "type": "engine"}
        ],
        "aliases": ["qwen3.5-4b-builder-384k", "gptoss-builder", "qwen35-builder-384k", "homelab/qwen35-4b-builder-384k", "homelab/gptoss-builder"],
        "context_tokens": 393216,
        "port": 8003,
        "hide_from_tree": False,
        "compatibility": {
            "reasoningField": "reasoning_content"
        },
        "body": {
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 20,
            "min_p": 0.0,
            "chat_template_kwargs": {
                "enable_thinking": True
            }
        }
    },
    "nemotron-3.5-lightning-multi": {
        "service": "llama-nemotron-3.5-lightning-multi.service",
        "name": "Nemotron 3.5 Lightning 30B-A3B [Multiagent main, 512k]",
        "description": "Main agent of the 5-slot 1M Nemotron server (slot 0).",
        "categories": ["agent", "code", "reasoning"],
        "tags": [{"text": "1M unified", "type": "ctx"}, {"text": "5 slots", "type": "engine"}],
        "aliases": ["nemotron-multi", "homelab/nemotron-3.5-lightning-multi"],
        "context_tokens": 524288,
        "port": 8002,
        "hide_from_tree": False,
        "compatibility": {"reasoningField": "reasoning_content"},
        "body": {"temperature": 1.0, "top_p": 0.95, "top_k": 0, "min_p": 0.0, "repeat_penalty": 1.0}
    },
    "nemotron-3.5-lightning-multi:slot": {
        "service": "llama-nemotron-3.5-lightning-multi.service",
        "name": "Nemotron 3.5 Lightning [Per-Slot Parallel Budget]",
        "description": "One of up to four parallel subagents sharing the other 512k.",
        "categories": ["agent", "code", "reasoning"],
        "tags": [{"text": "1M unified", "type": "ctx"}, {"text": "5 slots", "type": "engine"}],
        "aliases": ["nemotron-multi-slot", "homelab/nemotron-3.5-lightning-multi:slot"],
        "dynamic_slot_ctx": True,
        "reserve_tokens": 524288,
        "context_tokens": 131072,
        "port": 8002,
        "hide_from_tree": False,
        "compatibility": {"reasoningField": "reasoning_content"},
        "body": {"temperature": 1.0, "top_p": 0.95, "top_k": 0, "min_p": 0.0, "repeat_penalty": 1.0}
    },
    "nemotron-3.5-lightning-multi:deep": {
        "service": "llama-nemotron-3.5-lightning-multi.service",
        "name": "Nemotron 3.5 Lightning [Extended Builder Pool]",
        "description": "A single subagent with the whole 512k builder pool.",
        "categories": ["agent", "code", "reasoning"],
        "tags": [{"text": "1M unified", "type": "ctx"}, {"text": "5 slots", "type": "engine"}],
        "aliases": ["nemotron-multi-deep", "homelab/nemotron-3.5-lightning-multi:deep"],
        "dynamic_pool_ctx": True,
        "reserve_tokens": 524288,
        "context_tokens": 524288,
        "port": 8002,
        "hide_from_tree": False,
        "compatibility": {"reasoningField": "reasoning_content"},
        "body": {"temperature": 1.0, "top_p": 0.95, "top_k": 0, "min_p": 0.0, "repeat_penalty": 1.0}
    },
    "sage-a1.5:deep": {
        "service": "llama-sage-a1.5.service",
        "name": "Sage-A1.5 35B-A3B MoE [Extended Builder Pool 256k]",
        "description": "Extended single-builder pool for Sage-A1.5 (pinned to builder slots 1..4, never slot 0).",
        "categories": ["agent", "code", "reasoning"],
        "tags": [{"text": "256k Pool", "type": "ctx"}, {"text": "Sage-A1.5", "type": "engine"}],
        "aliases": ["sage-a1.5-deep", "homelab/sage-a1.5:deep"],
        "dynamic_pool_ctx": True,
        "reserve_tokens": 262144,
        "context_tokens": 262144,
        "port": 8002,
        "hide_from_tree": False,
        "compatibility": {"reasoningField": "reasoning_content"},
        "body": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5}
    },
    "sage-a1.5:slot": {
        "service": "llama-sage-a1.5.service",
        "name": "Sage-A1.5 35B-A3B MoE [Per-Slot Parallel Budget]",
        "description": "Dynamic per-slot parallel budget for Sage-A1.5 (auto-computed from service -c / -np minus 256k main reserve).",
        "categories": ["agent", "code", "reasoning"],
        "tags": [{"text": "Per-Slot", "type": "ctx"}, {"text": "Sage-A1.5", "type": "engine"}],
        "aliases": ["sage-a1.5-slot", "homelab/sage-a1.5:slot"],
        "dynamic_slot_ctx": True,
        "reserve_tokens": 262144,
        "context_tokens": 65536,
        "port": 8002,
        "hide_from_tree": False,
        "compatibility": {"reasoningField": "reasoning_content"},
        "body": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5}
    },
    "qwen35-4b-builder:slot": {
        "service": "llama-qwen35-4b-builder.service",
        "name": "Qwen 3.5 4B Swarm Builder [Per-Slot Parallel Budget]",
        "description": "Dynamic per-slot parallel budget for Qwen 3.5 4B Builder (auto-computed from service -c / -np).",
        "categories": ["agent", "code", "reasoning"],
        "tags": [{"text": "Per-Slot", "type": "ctx"}, {"text": "Qwen 3.5", "type": "engine"}],
        "aliases": ["qwen35-4b-builder-slot", "homelab/qwen35-4b-builder:slot"],
        "dynamic_slot_ctx": True,
        "context_tokens": 16384,
        "port": 8003,
        "hide_from_tree": False,
        "compatibility": {"reasoningField": "reasoning_content"},
        "body": {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0}
    },
    "qwen35-4b-builder-384k:slot": {
        "service": "llama-qwen35-4b-builder-384k.service",
        "name": "Qwen 3.5 4B Swarm Builder 384k [Per-Slot Parallel Budget]",
        "description": "Dynamic per-slot parallel budget for Qwen 3.5 4B 384k Builder (auto-computed from service -c / -np).",
        "categories": ["agent", "code", "reasoning"],
        "tags": [{"text": "Per-Slot", "type": "ctx"}, {"text": "Qwen 3.5", "type": "engine"}],
        "aliases": ["qwen35-4b-builder-384k-slot", "homelab/qwen35-4b-builder-384k:slot"],
        "dynamic_slot_ctx": True,
        "context_tokens": 98304,
        "port": 8003,
        "hide_from_tree": False,
        "compatibility": {"reasoningField": "reasoning_content"},
        "body": {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0}
    },
    "qwen35-4b-builder": {
        "service": "llama-qwen35-4b-builder.service",
        "dynamic_pool_ctx": True,
        "name": "Qwen 3.5 4B Swarm Builder [TP=2 - 64k Unified np=4]",
        "description": "Qwen 3.5 4B fast builder (@Port 8003, 130+ tok/s 1-stream, 259 tok/s 4-concurrent) co-resident with Qwen 3.8 27B Architect.",
        "categories": ["agent", "code", "reasoning"],
        "tags": [
            {"text": "130-259 t/s", "type": "speed"},
            {"text": "64k x4", "type": "ctx"},
            {"text": "Qwen 3.5", "type": "engine"}
        ],
        "aliases": ["qwen3.5-4b-builder", "qwen-builder", "qwen35-builder", "homelab/qwen35-4b-builder", "homelab/qwen-builder"],
        "context_tokens": 65536,
        "port": 8003,
        "hide_from_tree": False,
        "compatibility": {
            "reasoningField": "reasoning_content"
        },
        "body": {
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 20,
            "min_p": 0.0,
            "chat_template_kwargs": {
                "enable_thinking": True
            }
        }
    },
        "k2-horizon-dynamic": {
        "service": "llama-k2-horizon-7b.service",
        "name": "K2 Horizon Dynamic Multi-Agent Swarm [7B Architect + 3.7B Builder]",
        "description": "Asymmetric autonomous swarm: K2-Horizon-7B Lead Architect (@Port 8002) de-risks feature requests into blueprints in reasoning_content; K2-Horizon-3.7B Builder (@Port 8003 @ 120 tok/s) synthesizes fast code in content.",
        "categories": ["agent", "code", "reasoning"],
        "tags": [
            {"text": "Swarm (7B+3.7B)", "type": "engine"},
            {"text": "120 t/s", "type": "speed"},
            {"text": "Auto-Route", "type": "feature"}
        ],
        "aliases": ["k2-horizon-dynamic", "k2-dynamic", "k2-swarm", "k2-horizon-swarm", "homelab/k2-dynamic", "homelab/k2-swarm"],
        "context_tokens": 98304,
        "port": 8002,
        "hide_from_tree": False,
        "compatibility": {
            "reasoningField": "reasoning_content"
        },
        "body": {
            "temperature": 0.0,
            "reasoning_effort": "high",
            "chat_template_kwargs": {
                "enable_thinking": True
            }
        }
    },
"k2-horizon-7b": {
        "service": "llama-k2-horizon-7b.service",
        "name": "K2 Horizon 7B [TP=2 - 200k Q8] - Native Reasoning",
        "description": "Institute of Foundation Models 7.2B dense model with massive 200k Q8_0 KV context, 70.6% SWE-bench, reasoning chain-of-thought, 66â€“70 tok/s on dual P100 TP=2.",
        "categories": ["agent", "code", "reasoning"],
        "tags": [
            {"text": "66-70 t/s", "type": "speed"},
            {"text": "200k", "type": "ctx"},
            {"text": "K2 Horizon", "type": "engine"}
        ],
        "aliases": ["k2-horizon-7b", "k2", "k2-7b", "k2-horizon", "homelab/k2-horizon-7b", "homelab/k2"],
        "context_tokens": 98304,
        "port": 8002,
        "hide_from_tree": False,
        "compatibility": {
            "reasoningField": "reasoning_content"
        },
        "body": {
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 20,
            "min_p": 0.0,
            "reasoning_effort": "high",
            "chat_template_kwargs": {
                "enable_thinking": True
            }
        }
    },
    "k2-horizon-3b": {
        "service": "llama-k2-horizon-3b.service",
        "name": "K2 Horizon 3.7B [TP=2 - 131k Q8] - Pure Q4_0 Ultra-Fast Reasoning",
        "description": "Institute of Foundation Models 5.06B parameter model with 109.8 tok/s sustained decode (130.2 tok/s peak) and 131k Q8_0 KV context on dual P100 TP=2.",
        "categories": ["agent", "code", "reasoning"],
        "tags": [
            {"text": "110-130 t/s", "type": "speed"},
            {"text": "131k", "type": "ctx"},
            {"text": "K2 Horizon", "type": "engine"}
        ],
        "aliases": ["k2-horizon-3b", "k2-3b", "k2-3.7b", "homelab/k2-3b", "homelab/k2-horizon-3b", "builder", "homelab/builder"],
        "context_tokens": 65536,
        "port": 8003,
        "hide_from_tree": False,
        "compatibility": {
            "reasoningField": "reasoning_content"
        },
        "body": {
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 20,
            "min_p": 0.0,
            "chat_template_kwargs": {
                "enable_thinking": True
            }
        }
    },
    "agent-worker-reasoner": {
        "service": "llama-k2-horizon-7b.service",
        "name": "K2 Horizon 7B [TP=2 - 128k] - Architect/Reviewer",
        "description": "Deep reasoning, test planning, and architectural synthesis (TP=2, port 8003, 3 continuous-batching slots x 160k context, ~110 tok/s).",
        "categories": ["agent", "reasoning"],
        "tags": [
            {"text": "110 t/s", "type": "speed"},
            {"text": "160k", "type": "ctx"},
            {"text": "Swarm Architect", "type": "engine"}
        ],
        "aliases": ["agent-worker-reasoner", "worker2", "worker-gpu2", "architect", "reviewer", "qwen35-9b-architect", "homelab/architect"],
        "context_tokens": 73728,
        "port": 8003,
        "hide_from_tree": False,
        "compatibility": {
            "reasoningField": "reasoning_content"
        },
        "body": {
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 0.0,
            "chat_template_kwargs": {
                "enable_thinking": True
            }
        }
    }
}

DUAL_GPU_SERVICES = [
    "llama-nemotron-3.5-lightning-multi.service",
    "llama-k2-horizon-7b.service",
    # Primary Max Q4_0 Fleet
    "llama-qwen38-35b-a3b.service",
    "llama-qwen38-27b-fast.service",
    "llama-qwen38-27b-np1.service",
    "llama-qwen3-30b-moe.service",
    "llama-gemma4-26b-moe.service",
    "llama-gemma4-31b.service",
    "llama-qwen3-14b.service",
    "llama-phi4-reasoning-plus.service",
    "llama-server.service",
    "llama-qwen3-8b-anime.service",
    "llama-gptoss-20b-fast.service",
    "llama-sage-a1.5.service",
    "llama-nemotron-3-nano.service",
    "llama-nemotron-49b.service",
    "llama-qwen3-80b-a3b.service",
    # Precision FP16 Companion Fleet
    "llama-qwen38-35b-fp16.service",
    "llama-qwen38-27b-fp16.service",
    "llama-qwen3-30b-fp16.service",
    "llama-gemma4-26b-fp16.service",
    "llama-gemma4-31b-fp16.service",
    "llama-qwen3-14b-fp16.service",
    "llama-phi4-reasoning-fp16.service",
    "llama-qwen3-8b-fp16.service",
    "llama-nemotron-49b-fp16.service",
    "llama-qwen3-80b-fp16.service",
    # Legacy fallbacks
    "llama-deepseek14b-longctx.service",
    "llama-gemma4.service",
    "llama-qwen3-14b-longctx.service",
    "llama-qwen.service",
    "llama-mixtral.service",
    "llama-gemma2-longctx.service",
    "llama-phi4-longctx.service",
    "llama-qwen14b-longctx.service"
]

def resolve_target_model(model_name: str) -> str:
    """Finds canonical model key from requested name or alias, supporting :fp16 and -fp16 precision switches."""
    if not model_name:
        return "mae-qwen38-35b-moe"
    name_lower = model_name.lower().strip()
    
    # Direct match
    if name_lower in MODELS:
        return name_lower
    
    # Alias match
    for key, info in MODELS.items():
        for alias in info.get("aliases", []):
            if alias.lower() == name_lower:
                return key

    # Suffix check for FP16 precision (:fp16 or -fp16)
    is_fp16 = False
    base_name = name_lower
    if name_lower.endswith(":fp16") or name_lower.endswith("-fp16"):
        is_fp16 = True
        base_name = name_lower[:-5]

    resolved_base = None
    if base_name in MODELS:
        resolved_base = base_name
    else:
        for key, info in MODELS.items():
            for alias in info.get("aliases", []):
                if alias.lower() == base_name:
                    resolved_base = key
                    break
            if resolved_base:
                break
        if not resolved_base:
            for key in MODELS.keys():
                if not key.endswith(":fp16") and (key in base_name or base_name in key):
                    resolved_base = key
                    break

    if resolved_base:
        if is_fp16:
            fp16_key = f"{resolved_base}:fp16"
            if fp16_key in MODELS:
                return fp16_key
        return resolved_base

    if "27b" in base_name:
        return "mae-qwen38-27b:fp16" if is_fp16 else "mae-qwen38-27b"
            
    if STRICT_MODELS and model_name and model_name.strip():
        return None
    return "mae-qwen38-35b-moe"


def close_model_names(model_name: str, n: int = 5):
    names = set(MODELS.keys())
    for info in MODELS.values():
        names.update(info.get("aliases", []))
    return difflib.get_close_matches((model_name or "").lower().strip(), sorted(names), n=n, cutoff=0.4)


def active_llama_units():
    st = subprocess.run(["systemctl", "list-units", "llama-*.service", "--state=active", "--no-legend", "--plain"],
                        capture_output=True, text=True, timeout=5)
    return [l.split()[0] for l in st.stdout.splitlines() if l.strip()]


def gpu_memory():
    """Free/used memory of the two P100s only (nvidia-smi indexes 1 and 2). Index 0 is the M2000: never queried."""
    try:
        out = subprocess.run(["nvidia-smi", "-i", "1,2", "--query-gpu=index,memory.used,memory.free",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
        rows = []
        for line in out.splitlines():
            p = [x.strip() for x in line.split(",")]
            if len(p) == 3:
                rows.append({"gpu": int(p[0]), "used_mib": int(p[1]), "free_mib": int(p[2])})
        return rows
    except Exception:
        return []


def get_backend_url_for_model(model_key: str) -> str:
    info = MODELS.get(model_key, {})
    port = info.get("port", 8002)
    if port == 8003:
        return BACKEND_URL_GPU1
    elif port == 8004:
        return BACKEND_URL_GPU2
    return BACKEND_URL_MAIN

def ensure_model_active(target_model_key: str) -> bool:
    """Stops conflicting services and launches target service with sub-3s switch latency."""
    info = MODELS.get(target_model_key)
    if not info:
        return False
    
    target_service = info["service"]
    target_port = info.get("port", 8002)
    target_backend = get_backend_url_for_model(target_model_key)

    with SWITCH_LOCK:
        try:
            status = subprocess.run(["sudo", "-n", "systemctl", "is-active", target_service], capture_output=True, text=True)
            if status.stdout.strip() == "active":
                try:
                    r = requests.get(f"{target_backend}/health", timeout=2)
                    if r.status_code in [200, 503] and r.json().get("status") in ["ok", "busy"]:
                        return True
                    if r.status_code == 503 and "Loading model" in r.text:
                        log.info(f"==> Target service '{target_service}' is actively loading weights - waiting for completion...")
                        t_wstart = time.time()
                        while time.time() - t_wstart < 180:
                            time.sleep(1)
                            try:
                                chk = requests.get(f"{target_backend}/health", timeout=2)
                                if chk.status_code in [200, 503] and chk.json().get("status") in ["ok", "busy"]:
                                    log.info(f"==> Service '{target_service}' finished loading and is ready!")
                                    return True
                            except Exception:
                                pass
                except Exception:
                    # If systemd reports active, service is healthy/busy, do not kill it
                    return True
                return True
        except Exception:
            pass

        # Check if an already running compatible service satisfies the request without switching
        compat_svcs = COMPATIBLE_SERVICES.get(target_service, set())
        for compat_svc in compat_svcs:
            try:
                status = subprocess.run(["sudo", "-n", "systemctl", "is-active", compat_svc], capture_output=True, text=True)
                if status.stdout.strip() == "active":
                    r = requests.get(f"{target_backend}/health", timeout=1)
                    if r.status_code in [200, 503] and r.json().get("status") in ["ok", "busy"]:
                        log.info(f"==> Target service '{target_service}' satisfied by already active compatible service '{compat_svc}' on port {target_port} - skipping restart!")
                        return True
            except Exception:
                pass

        log.info(f"==> Initiating fast service switch: {target_model_key} -> {target_service} (port {target_port})")

        # Gracefully wait for active in-flight requests on conflicting services to finish (up to 10s drain)
        enforce_busy = getattr(_REQ_CTX, "enforce_busy", False) and not getattr(_REQ_CTX, "force", False)
        drain_limit = DRAIN_SECONDS if enforce_busy else 10.0
        drain_start = time.time()
        while time.time() - drain_start < drain_limit:
            with IN_FLIGHT_LOCK:
                if IN_FLIGHT_REQUESTS <= 0:
                    break
            time.sleep(0.5)
        if enforce_busy:
            with IN_FLIGHT_LOCK:
                still_busy = IN_FLIGHT_REQUESTS
            if still_busy > 0:
                log.warning(f"==> Not switching to {target_model_key}: {still_busy} request(s) are still being answered")
                _REQ_CTX.busy = still_busy
                return False

        if target_port == 8002:
            # Parallel stop of all active llama services that conflict with target_service
            try:
                st = subprocess.run(["systemctl", "list-units", "llama-*.service", "--state=active", "--no-legend", "--plain"], capture_output=True, text=True, timeout=5)
                active_svcs = [l.split()[0] for l in st.stdout.splitlines() if l.strip()]
                to_stop = [s for s in active_svcs if s != target_service and s not in compat_svcs and s not in PROTECTED_UNITS]
                is_dual = any(svc == target_service for svc in DUAL_GPU_SERVICES)
                if is_dual:
                    for w in ["llama-worker-gpu1.service", "llama-worker-gpu2.service"]:
                        if w in active_svcs and w not in to_stop:
                            to_stop.append(w)
                if to_stop:
                    log.info(f"Stopping active services in parallel: {to_stop}")
                    subprocess.run(["sudo", "-n", "systemctl", "stop"] + to_stop, check=False)
            except Exception as e:
                log.warning(f"Error querying active units: {e}")
        else:
            try:
                st = subprocess.run(["systemctl", "list-units", "llama-*.service", "--state=active", "--no-legend", "--plain"], capture_output=True, text=True, timeout=5)
                active_svcs = [l.split()[0] for l in st.stdout.splitlines() if l.strip()]
                d_to_stop = [d for d in DUAL_GPU_SERVICES if d in active_svcs and d != target_service and d not in PROTECTED_UNITS]
                if d_to_stop:
                    log.info(f"Stopping dual GPU services in parallel: {d_to_stop}")
                    subprocess.run(["sudo", "-n", "systemctl", "stop"] + d_to_stop, check=False)
            except Exception as e:
                log.warning(f"Error querying active units: {e}")

        # Wait for conflicting services to actually become inactive
        if target_port == 8002 and 'to_stop' in locals() and to_stop:
            for s_name in to_stop:
                for _ in range(30):
                    chk = subprocess.run(["systemctl", "is-active", s_name], capture_output=True, text=True)
                    if chk.stdout.strip() in ("inactive", "failed"):
                        break
                    time.sleep(0.2)

        # Ensure target port is genuinely free and bindable
        import socket
        for _ in range(50):
            try:
                test_s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                # Do NOT set SO_REUSEADDR so we guarantee the port is released from TIME_WAIT
                test_s.bind(('0.0.0.0', target_port))
                test_s.close()
                break
            except OSError:
                try:
                    test_s.close()
                except Exception:
                    pass
                time.sleep(0.5)

        subprocess.run(["sudo", "-n", "systemctl", "start", target_service], check=True)

        t_start = time.time()
        loaded = False
        max_wait = 360 if any(k in target_service for k in ["49b", "80b", "70b", "mixtral", "lightning-multi"]) else 180
        if DRY_RUN:
            max_wait = 3
        while time.time() - t_start < max_wait:
            # Fast failure detection: abort if service explicitly failed
            try:
                st = subprocess.run(["sudo", "-n", "systemctl", "is-active", target_service], capture_output=True, text=True, timeout=2)
                if st.stdout.strip() == "failed":
                    if time.time() - t_start > 5:
                        log.error(f"==> Service {target_service} entered failed state! Aborting wait.")
                        subprocess.run(["sudo", "-n", "systemctl", "stop", target_service], check=False)
                        break
            except Exception:
                pass

            try:
                r = requests.get(f"{target_backend}/health", timeout=1)
                if r.status_code in [200, 503] and r.json().get("status") in ["ok", "busy"]:
                    loaded = True
                    break
            except Exception:
                pass
            time.sleep(0.5)

        elapsed = time.time() - t_start
        if loaded:
            log.info(f"==> Model {target_model_key} successfully ready in {elapsed:.2f}s!")
            return True
        else:
            log.error(f"Timed out or failed waiting for {target_service} on port {target_port}! Stopping service.")
            subprocess.run(["sudo", "-n", "systemctl", "stop", target_service], check=False)
            return False

CATEGORY_DEFS = {
    "agent": {"name": "Multi-Agent Swarm Workers", "icon": "ðŸ¤–", "order": 0},
    "moe": {"name": "Next-Gen MoE Synthesizers (~70â€“127 tok/s)", "icon": "âš¡", "order": 1},
    "tutor": {"name": "STEM Curriculum & Coding Tutors", "icon": "ðŸŽ“", "order": 2},
    "reasoning": {"name": "Deep Reasoning & Proof Validation", "icon": "ðŸ”¬", "order": 3},
    "titan": {"name": "Titan-Class Flagships (49Bâ€“80B+)", "icon": "ðŸ›ï¸", "order": 4}
}

def get_model_taxonomy(models_dict):
    """Dynamically builds hierarchical UI taxonomy from all registered models."""
    tax = {}
    for cat_key, cat_meta in CATEGORY_DEFS.items():
        tax[cat_key] = {
            "name": cat_meta["name"],
            "icon": cat_meta["icon"],
            "order": cat_meta["order"],
            "models": []
        }

    for m_id, info in models_dict.items():
        if info.get("hide_from_tree"):
            continue
        name = info.get("name", m_id)
        cats = info.get("categories") or ([info["category"]] if "category" in info else [])
        
        # Automatic semantic classification if categories are omitted
        if not cats:
            name_l = (name + " " + m_id).lower()
            if "agent" in name_l or "worker" in name_l:
                cats.append("agent")
            if "steer" in name_l or "anime" in name_l:
                cats.append("steered")
            if "titan" in name_l or "49b" in name_l or "80b" in name_l:
                cats.append("titan")
            if "r1" in name_l or "reason" in name_l or "phi" in name_l:
                cats.append("reasoning")
            if "moe" in name_l or "fast" in name_l or "50+" in name_l or "58 t/s" in name_l:
                cats.append("moe")
            if "tutor" in name_l or "stem" in name_l or "qwen" in name_l or "gemma" in name_l:
                if "tutor" not in cats:
                    cats.append("tutor")
            if not cats:
                cats.append("other")

        tags = info.get("tags")
        if not tags:
            tags = []
            spd = re.search(r'(\d+[\.\d]*\s*t(?:ok)?/s)', name, re.IGNORECASE)
            if spd:
                tags.append({"text": spd.group(1), "type": "speed"})
            ctx = re.search(r'(\d+k)', name, re.IGNORECASE)
            if ctx:
                tags.append({"text": ctx.group(1), "type": "ctx"})
            if "moe" in name.lower():
                tags.append({"text": "MoE", "type": "engine"})
            elif "draft" in name.lower():
                tags.append({"text": "Draft", "type": "engine"})

        model_entry = {
            "id": m_id,
            "name": name,
            "description": info.get("description", ""),
            "tags": tags,
            "capabilities": get_model_capabilities(m_id, info),
            "match": [w for w in re.split(r'[^a-zA-Z0-9\.]+', m_id.lower()) if len(w) > 1]
        }

        for c in cats:
            if c not in tax:
                tax[c] = {"name": c.title(), "icon": "ðŸ“", "order": 50, "models": []}
            tax[c]["models"].append(model_entry)

    sorted_tax = {}
    for k, v in sorted(tax.items(), key=lambda item: item[1]["order"]):
        if v["models"]:
            sorted_tax[k] = v

    return sorted_tax

def get_model_capabilities(m_id, info):
    """Returns dynamic interactive capability metadata for an individual model."""
    name = info.get("name", m_id)
    name_l = (name + " " + m_id).lower()
    cats = info.get("categories") or ([info["category"]] if "category" in info else [])

    # 1. Reasoning capability (triggers Thinking Level pill: Low / Med / High)
    is_reasoning = (
        "reasoning" in cats or
        any(k in name_l for k in ["r1", "nemotron", "phi-4", "phi4", "reason", "35b"])
    )
    if "anime" in name_l:
        is_reasoning = False

    # 2. Informative badges for models
    badge = info.get("badge")
    if not badge:
        if "35b" in name_l and "tutor" in name_l:
            badge = {"text": "35B STEM Tutor (82 t/s)", "desc": "Universal 5-Stage STEM Tutor (128k Context - 82 t/s MTP)"}
        elif "35b" in name_l and "moe" in name_l:
            badge = {"text": "35B MoE MTP (82 t/s)", "desc": "Qwen 3.8 35B MoE Engine (128k Context - 82 t/s MTP - np=2)"}
        elif "27b" in name_l:
            badge = {"text": "27B Native MTP (42-51 t/s)", "desc": "Qwen 3.8 27B STEM Tutor [Native GP100 FP16 / Q8_0 KV] (211k Context - 51 t/s MTP)"}
        elif "30b" in name_l and "moe" in name_l:
            badge = {"text": "30B MoE (91 t/s)", "desc": "Qwen3 30B MoE Engine (128k Context)"}
        elif "26b" in name_l and "moe" in name_l:
            badge = {"text": "26B MoE (73 t/s)", "desc": "Google Gemma 4 26B MoE (128k Context)"}
        elif "phi" in name_l and "reason" in name_l:
            badge = {"text": "Phi-4 Reasoning (77 t/s)", "desc": "Microsoft Phi-4 Reasoning+ 14B (128k Context)"}
        elif "r1" in name_l or "deepseek" in name_l:
            badge = {"text": "R1 32B (1.5B Draft)", "desc": "DeepSeek R1 32B Reasoning Distill (49k Context)"}
        elif "14b" in name_l:
            badge = {"text": "14B STEM (68 t/s)", "desc": "Qwen 3 14B Fast Coding & STEM (128k Context)"}
        elif "anime" in name_l or "10974" in name_l:
            badge = {"text": "L7Â·N10974 Steered", "desc": "Tokyo Anime Student Persona (128k Context)"}
        elif "80b" in name_l:
            badge = {"text": "80B Titan (moe-lru)", "desc": "Qwen3-Next 80B Titan MoE (32k Context)"}
        elif "49b" in name_l or "nemotron" in name_l:
            badge = {"text": "Titan 49B (1B Draft)", "desc": "NVIDIA Nemotron 49B Dense + 1B Draft (24k Context)"}

    return {
        "id": m_id,
        "name": name,
        "reasoning": bool(is_reasoning),
        "gpu_profiles": None,
        "badge": badge
    }

def build_cluster_capabilities(models_dict):
    """Builds complete cluster capabilities index and lookup table."""
    caps = {}
    lookup = {}
    for m_id, info in models_dict.items():
        c = get_model_capabilities(m_id, info)
        caps[m_id] = c
        lookup[m_id.lower()] = m_id
        for alias in info.get("aliases", []):
            lookup[alias.lower()] = m_id
        clean_name = re.sub(r'\[.*?\]|\(.*?\)', '', info.get("name", m_id)).strip().lower()
        if clean_name:
            lookup[clean_name] = m_id
    return {"models": caps, "lookup": lookup}

class SkeletonOfThoughtEngine:
    @staticmethod
    def extract_skeleton(outline_text: str) -> list[str]:
        """Parses structured numbered points from outline response."""
        points = []
        for line in outline_text.splitlines():
            line = line.strip()
            if re.match(r'^(?:[0-9]+[\.\)]|[-*])\s+', line):
                cleaned = re.sub(r'^(?:[0-9]+[\.\)]|[-*])\s+', '', line).strip()
                if cleaned:
                    points.append(cleaned)
        return points[:6]  # Cap to max 6 parallel branches

    @classmethod
    def execute_sot(cls, prompt: str, system_prompt: str = "", model: str = "mae-qwen38-35b-moe") -> dict:
        backend_url = f"{BACKEND_URL_MAIN}/v1/chat/completions"
        
        # Step 1: Generate Skeleton Outline
        outline_req = {
            "model": model,
            "messages": [
                {"role": "system", "content": "You are an expert technical planner. Given a request, output ONLY a numbered list of 2 to 4 concise logical steps or module titles required to fulfill it. Do not write the full implementation yet."},
                {"role": "user", "content": prompt}
            ],
            "max_tokens": 300,
            "temperature": 0.2
        }
        r1 = requests.post(backend_url, json=outline_req, timeout=60)
        r1.raise_for_status()
        outline_content = r1.json()["choices"][0]["message"]["content"]
        skeleton_points = cls.extract_skeleton(outline_content)
        
        if not skeleton_points or len(skeleton_points) < 2:
            # Fallback to direct completion if outline is not decomposable
            fallback_req = {
                "model": model,
                "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}] if system_prompt else [{"role": "user", "content": prompt}],
                "max_tokens": 2048,
                "temperature": 0.2
            }
            return requests.post(backend_url, json=fallback_req, timeout=180).json()

        # Step 2: Parallel Point Expansion via Continuous Batching Slots
        def expand_point(idx: int, point: str) -> tuple[int, str]:
            sub_prompt = f"Original Goal: {prompt}\n\nTask: Thoroughly implement / complete Step {idx+1}: '{point}'. Write complete code/explanations without placeholders."
            req = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt or "You are a senior engineer providing comprehensive, production-grade output."},
                    {"role": "user", "content": sub_prompt}
                ],
                "max_tokens": 1500,
                "temperature": 0.2
            }
            res = requests.post(backend_url, json=req, timeout=180)
            res.raise_for_status()
            text = res.json()["choices"][0]["message"]["content"]
            return (idx, text)

        # Dispatch concurrently to saturate -np 2 slots
        expansions = [None] * len(skeleton_points)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(expand_point, i, pt) for i, pt in enumerate(skeleton_points)]
            for fut in concurrent.futures.as_completed(futures):
                idx, section_text = fut.result()
                expansions[idx] = (skeleton_points[idx], section_text)

        # Step 3: Stitch Final Response
        stitched_markdown = [f"# Solution Plan\n{outline_content}\n\n---\n"]
        for i, (pt, body) in enumerate(expansions):
            stitched_markdown.append(f"## {i+1}. {pt}\n\n{body}\n\n---\n")

        final_content = "\n".join(stitched_markdown)
        return {
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": final_content},
                "finish_reason": "stop"
            }],
            "model": model,
            "sot_metadata": {
                "parallel_branches": len(skeleton_points),
                "outline": skeleton_points
            }
        }

def sanitize_payload_for_text_model(obj):
    """Recursively traverses payload dicts/lists to replace image/audio blocks with safe text notifications."""
    if isinstance(obj, dict):
        t = str(obj.get("type", "")).lower()
        if t in ("image_url", "image", "input_audio", "audio"):
            return {
                "type": "text",
                "text": "[Visual media / screenshot skipped: active model is text-only. Inspect via HTML source, DOM text, or console logs.]"
            }
        if "image_url" in obj:
            return {
                "type": "text",
                "text": "[Screenshot image skipped: active model is text-only.]"
            }
        return {k: sanitize_payload_for_text_model(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [sanitize_payload_for_text_model(elem) for elem in obj]
    elif isinstance(obj, str):
        if obj.startswith("data:image/") or ";base64," in obj[:120]:
            return "[Base64 image skipped: active model is text-only]"
        return obj
    return obj

def _read_service_ctx_np(service_name: str):
    """Read -c and -np flags dynamically from a systemd llama-*.service unit."""
    unit_path = Path(f"/etc/systemd/system/{service_name}")
    if not unit_path.exists():
        return None, 1
    try:
        txt = unit_path.read_text(encoding="utf-8")
        c_m = re.search(r'(?:^|\s)-c\s+(\d+)', txt)
        np_m = re.search(r'(?:^|\s)-np\s+(\d+)', txt)
        total_c = int(c_m.group(1)) if c_m else None
        np_val = max(1, int(np_m.group(1))) if np_m else 1
        return total_c, np_val
    except Exception:
        return None, 1

# Nemotron's recurrent layers cannot rewind: a conversation sent to a slot that does not hold its history is
# read again from the start. So each conversation keeps its slot (main on 0, subagents on 1..4).
_NEMO_MODELS = ("nemotron-3.5-lightning-multi", "nemotron-3.5-lightning-multi:slot", "nemotron-3.5-lightning-multi:deep")
_NEMO_SLOT_OF = {}      # conversation -> builder slot, oldest use first
_NEMO_MAIN = [None]     # conversation held by slot 0
_NEMO_LOCK = threading.Lock()

def _conversation_key(messages) -> str:
    """System prompt plus first user message: fixed for the life of a conversation."""
    head = []
    for m in messages or []:
        role = m.get("role")
        if role in ("system", "developer", "user"):
            head.append("%s:%s" % (role, json.dumps(m.get("content"), sort_keys=True)))
        if role == "user":
            break
    return hashlib.sha1("\n".join(head).encode("utf-8", "replace")).hexdigest()

def _busy_slots():
    try:
        r = requests.get("http://127.0.0.1:8002/slots", timeout=1)
        if r.status_code == 200:
            return {s["id"] for s in r.json() if s.get("is_processing")}
    except Exception:
        pass
    return set()

# Opening line of the OpenCode builder agents' prompt. OpenCode lets the caller override a subagent's
# model, so the model id alone does not say whether a request comes from a builder.
_NEMO_BUILDER_MARK = "implementation agent running on Nemotron"


def _pick_nemo_slot(model_key: str, req_json: dict) -> int:
    key = _conversation_key(req_json.get("messages"))
    with _NEMO_LOCK:
        busy = _busy_slots()
        msgs = req_json.get("messages") or []
        builder = any(m.get("role") in ("system", "developer") and _NEMO_BUILDER_MARK in json.dumps(m.get("content"))
                      for m in msgs if isinstance(m, dict))
        if model_key == _NEMO_MODELS[0] and not builder:
            # slot 0: the main conversation, or a new agentic one. Title and summary calls carry no tools
            # and never claim it, even when nobody holds it yet.
            if _NEMO_MAIN[0] == key and 0 not in busy:
                return 0
            if key not in _NEMO_SLOT_OF and 0 not in busy and req_json.get("tools"):
                _NEMO_MAIN[0] = key
                return 0
        slot = _NEMO_SLOT_OF.pop(key, None)
        if slot is None or slot in busy:
            order = list(_NEMO_SLOT_OF.values())
            free = [s for s in (1, 2, 3, 4) if s not in busy]
            if free:  # the free slot whose conversation has been unused longest
                slot = min(free, key=lambda s: max((i for i, v in enumerate(order) if v == s), default=-1))
            else:
                slot = 1 + len(order) % 4
        for other in [k for k, v in _NEMO_SLOT_OF.items() if v == slot]:
            del _NEMO_SLOT_OF[other]   # its history is about to be overwritten
        _NEMO_SLOT_OF[key] = slot
        return slot

_SAGE_BUILDER_RR = 0
_SAGE_BUILDER_LOCK = threading.Lock()

def _pick_sage_builder_slot() -> int:
    """Pick an idle builder slot in 1..4 (never slot 0) for sage-a1.5:slot / :deep."""
    global _SAGE_BUILDER_RR
    try:
        r = requests.get("http://127.0.0.1:8002/slots", timeout=1)
        if r.status_code == 200:
            slots = r.json()
            idle = [s["id"] for s in slots if s.get("id", 0) >= 1 and not s.get("is_processing")]
            if idle:
                return idle[0]
    except Exception:
        pass
    with _SAGE_BUILDER_LOCK:
        _SAGE_BUILDER_RR = (_SAGE_BUILDER_RR % 4) + 1
        return _SAGE_BUILDER_RR

def get_model_context(model_id: str, info: dict) -> int:
    if info.get("dynamic_slot_ctx") or info.get("dynamic_pool_ctx"):
        total_c, np_val = _read_service_ctx_np(info.get("service", ""))
        if total_c:
            reserve = int(info.get("reserve_tokens", 0))
            avail = max(4096, total_c - reserve)
            if info.get("dynamic_slot_ctx"):
                slots = max(1, np_val - (1 if reserve > 0 and np_val > 1 else 0))
                return max(4096, avail // slots)
            return avail
    if "context_tokens" in info:
        return int(info["context_tokens"])
    name = info.get("name", model_id)
    desc = info.get("description", "")
    m = re.search(r'(\d+)\s*k\b', name, re.IGNORECASE)
    if not m:
        m = re.search(r'(\d+)\s*k\b', desc, re.IGNORECASE)
    if m:
        return int(m.group(1)) * 1024
    return 32768

# =========================================================================
# APPROACH A: DYNAMIC IN-CONTEXT MEMORY & RULES ENGINE
# =========================================================================
class DynamicRuleEngine:
    RULES_DIR = Path("/opt/cluster-router/memory/rules")
    _cached_rules = []
    _last_mtime = 0.0
    _lock = threading.Lock()

    @classmethod
    def get_relevant_rules(cls, prompt: str) -> str:
        if not cls.RULES_DIR.exists():
            return ""
        try:
            curr_mtime = cls.RULES_DIR.stat().st_mtime
            if curr_mtime > cls._last_mtime:
                with cls._lock:
                    if curr_mtime > cls._last_mtime:
                        rules = []
                        for rf in sorted(cls.RULES_DIR.glob("*.md")):
                            try:
                                content = rf.read_text(encoding="utf-8")
                                trig_m = re.search(r"\*\*Trigger:\*\*\s*(.*)", content, re.IGNORECASE)
                                raw_triggers = trig_m.group(1).split(",") if trig_m else []
                                triggers = [t.strip("` \t\r\n").lower() for t in raw_triggers if t.strip("` \t\r\n")]
                                rules.append({
                                    "file": rf.name,
                                    "triggers": triggers,
                                    "content": content.strip()
                                })
                            except Exception as re_err:
                                log.warning(f"[RULE-ENGINE] Error reading {rf.name}: {re_err}")
                        cls._cached_rules = rules
                        cls._last_mtime = curr_mtime
                        log.info(f"[RULE-ENGINE] Reloaded {len(rules)} memory rules from {cls.RULES_DIR}")
        except Exception as e:
            log.warning(f"[RULE-ENGINE] Error checking rules directory: {e}")

        p_lower = prompt.lower()
        matched = []
        for r in cls._cached_rules:
            for t in r["triggers"]:
                if re.search(rf"\b{re.escape(t)}\b", p_lower):
                    matched.append(r["content"])
                    break

        if matched:
            log.info(f"[RULE-ENGINE] Injected {len(matched)} matching rule(s) for prompt.")
            return (
                "\n\n[HOMELAB REUSABLE INVARIANTS & CODING RULES]:\n"
                "The following engineering rules MUST be strictly observed:\n\n"
                + "\n\n---\n\n".join(matched)
                + "\n[END HOMELAB RULES]\n"
            )
        return ""

# =========================================================================
# APPROACH B: PASSIVE TRAINING DATA FLYWHEEL LOGGER
# =========================================================================
TRAINING_DATA_PATH = Path("/opt/data/training/coding_pairs.jsonl")
TRAINING_DATA_LOCK = threading.Lock()

def log_training_interaction(prompt: str, completion: str, reasoning: str = "", route: str = "", model: str = ""):
    if getattr(_REQ_CTX, "no_log", False):
        return
    if not prompt or not completion or len(completion.strip()) < 10:
        return
    try:
        record = {
            "timestamp": time.time(),
            "date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "route": route,
            "model": model,
            "prompt": prompt,
            "reasoning": reasoning.strip(),
            "completion": completion.strip()
        }
        with TRAINING_DATA_LOCK:
            TRAINING_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
            with open(TRAINING_DATA_PATH, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        log.info(f"[FLYWHEEL] Logged training pair (route={route}, chars={len(completion)}) to {TRAINING_DATA_PATH}")
    except Exception as e:
        log.warning(f"[FLYWHEEL] Could not log training pair: {e}")


def _log_proxy_completion_async(raw_chunks: list, model_name: str, messages: list, is_stream: bool):
    """Parse streamed/non-streamed chat completion off the hot path and log to TRAINING_DATA_PATH."""
    def _worker():
        try:
            raw = b"".join(raw_chunks).decode("utf-8", errors="replace")
            if not raw:
                return
            content_parts = []
            reason_parts = []
            if is_stream:
                for line in raw.splitlines():
                    line = line.strip()
                    if not line.startswith("data: "):
                        continue
                    payload = line[6:]
                    if payload == "[DONE]":
                        continue
                    try:
                        obj = json.loads(payload)
                        delta = obj.get("choices", [{}])[0].get("delta", {})
                        if delta.get("reasoning_content"):
                            reason_parts.append(delta["reasoning_content"])
                        if delta.get("content"):
                            content_parts.append(delta["content"])
                    except Exception:
                        pass
            else:
                obj = json.loads(raw)
                msg = obj.get("choices", [{}])[0].get("message", {})
                if msg.get("reasoning_content"):
                    reason_parts.append(msg["reasoning_content"])
                if msg.get("content"):
                    content_parts.append(msg["content"])

            completion = "".join(content_parts)
            reasoning = "".join(reason_parts)
            if len(completion.strip()) < 10 and len(reasoning.strip()) < 10:
                return

            prompt_parts = []
            for m in (messages or [])[-4:]:
                if isinstance(m, dict):
                    role = m.get("role", "")
                    c = m.get("content", "")
                    if isinstance(c, list):
                        c = " ".join(p.get("text", "") for p in c if isinstance(p, dict))
                    if c:
                        prompt_parts.append(f"[{role}] {str(c)[:8000]}")
            prompt_str = "\n".join(prompt_parts)
            if prompt_str:
                log_training_interaction(
                    prompt=prompt_str,
                    completion=completion or reasoning,
                    reasoning=reasoning if completion else "",
                    route="proxy",
                    model=model_name,
                )
        except Exception:
            pass

    threading.Thread(target=_worker, daemon=True).start()

class ClusterRouterHandler(BaseHTTPRequestHandler):
    def send_json(self, code: int, payload: dict, extra_headers: dict = None):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(body)))
        for k, v in (extra_headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def read_json_body(self) -> dict:
        n = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(n) if n > 0 else b""
        if not raw.strip():
            return {}
        data = json.loads(raw.decode("utf-8"))
        return data if isinstance(data, dict) else {}

    def handle_status(self):
        try:
            active = active_llama_units()
        except Exception:
            active = []
        loaded = [mid for mid, info in MODELS.items() if info.get("service") in active and not info.get("hide_from_tree")]
        with IN_FLIGHT_LOCK:
            busy = IN_FLIGHT_REQUESTS
        s2 = subprocess.run(["systemctl", "is-active", "s2-tts.service"], capture_output=True, text=True).stdout.strip()
        self.send_json(200, {
            "active_services": active,
            "loaded_models": loaded,
            "protected_services": sorted(PROTECTED_UNITS),
            "requests_in_flight": busy,
            "switching": SWITCH_LOCK.locked(),
            "gpus": gpu_memory(),
            "s2_tts": s2 or "unknown",
            "dry_run": DRY_RUN,
        })

    def handle_preload(self):
        try:
            data = self.read_json_body()
        except Exception:
            return self.send_json(400, {"error": "body must be JSON like {\"model\": \"gptoss-fast\"}"})
        name = str(data.get("model", "")).strip()
        key = resolve_target_model(name) if name else None
        if key is None:
            return self.send_json(404, {"error": f"unknown model '{name}'", "did_you_mean": close_model_names(name)})
        _REQ_CTX.enforce_busy = True
        _REQ_CTX.force = bool(data.get("force"))
        _REQ_CTX.busy = 0
        try:
            ok = ensure_model_active(key)
        finally:
            _REQ_CTX.enforce_busy = False
        if ok:
            return self.send_json(200, {"model": key, "service": MODELS[key]["service"], "ready": True})
        if getattr(_REQ_CTX, "busy", 0):
            return self.send_json(503, {"error": "busy", "message": f"{_REQ_CTX.busy} request(s) are still being answered; retry later or pass force"},
                                  {"Retry-After": "15"})
        return self.send_json(504, {"error": f"Failed to activate target model {key}"})

    def handle_cancel(self):
        """Stop the model working on the caller's requests. Body {"all": true} cancels everyone's."""
        try:
            data = self.read_json_body()
        except Exception:
            data = {}
        ip = None if data.get("all") else self.client_address[0]
        n = cancel_upstreams(ip)
        self.send_json(200, {"cancelled": n, "scope": "all" if ip is None else ip})

    def handle_unload(self):
        try:
            data = self.read_json_body()
        except Exception:
            data = {}
        force = bool(data.get("force"))
        if not SWITCH_LOCK.acquire(timeout=5):
            return self.send_json(409, {"error": "a model switch is in progress"})
        try:
            with IN_FLIGHT_LOCK:
                busy = IN_FLIGHT_REQUESTS
            if busy and not force:
                return self.send_json(503, {"error": "busy", "message": f"{busy} request(s) are still being answered; retry later or pass force"},
                                      {"Retry-After": "15"})
            stop = [u for u in active_llama_units() if u not in PROTECTED_UNITS]
            if stop:
                log.info(f"[UNLOAD] stopping {stop}")
                subprocess.run(["sudo", "-n", "systemctl", "stop"] + stop, check=False)
            self.send_json(200, {"stopped": stop, "kept": sorted(PROTECTED_UNITS)})
        finally:
            SWITCH_LOCK.release()

    def log_message(self, format, *args):
        if "GET /health" in args[0] or "GET /v1/models" in args[0] or "GET /v1/taxonomy" in args[0]:
            return
        log.info("%s - %s", self.client_address[0], format % args)

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.end_headers()

    def handle_opencode_config(self):
        models_dict = {}
        for model_id, info in MODELS.items():
            name = info.get("name", model_id)
            ctx = get_model_context(model_id, info)
            
            model_entry = {
                "name": name,
                "limit": {
                    "context": ctx
                }
            }
            if any(term in model_id.lower() or term in name.lower() for term in ["phi4", "r1", "35b", "nemotron", "gemma", "27b", "engineering-tutor"]):
                model_entry["variants"] = [
                    {"id": "low", "settings": {"reasoningEffort": "low"}},
                    {"id": "medium", "settings": {"reasoningEffort": "medium"}},
                    {"id": "high", "settings": {"reasoningEffort": "high"}},
                    {"id": "xhigh", "settings": {"reasoningEffort": "xhigh"}},
                    {"id": "max", "settings": {"reasoningEffort": "max"}}
                ]
            if "body" in info:
                model_entry["body"] = info["body"]
            if "compatibility" in info:
                model_entry["compatibility"] = info["compatibility"]
            models_dict[model_id] = model_entry

        config = {
            "$schema": "https://opencode.ai/config.json",
            "default_agent": "architect",
            "agents": {
                "architect": {
                    "description": "Plans a minimal, testable implementation and coordinates the local coding swarm.",
                    "mode": "primary",
                    "model": "homelab/agent-worker-reasoner",
                    "steps": 20,
                    "system": "You are the lead architect. Inspect the repository, state a concise plan with acceptance criteria, then delegate implementation to builder. After builder reports, delegate review to reviewer. Integrate only verified findings. Keep task scope narrow, preserve unrelated changes, and require tests or a concrete validation command before completion.",
                    "permissions": [
                        { "action": "subagent", "resource": "*", "effect": "deny" },
                        { "action": "subagent", "resource": "builder", "effect": "allow" },
                        { "action": "subagent", "resource": "reviewer", "effect": "allow" }
                    ]
                },
                "builder": {
                    "description": "Implements the architect-approved change and runs focused validation.",
                    "mode": "subagent",
                    "model": "homelab/k2-horizon-3b",
                    "steps": 28,
                    "system": "You are the implementation agent. Follow the supplied plan, inspect relevant code before editing, make the smallest correct change, and run focused tests. Do not broaden the task. Report changed files, validation performed, and any uncertainty."
                },
                "reviewer": {
                    "description": "Reviews the builder's change for correctness, regressions, and missing tests without editing.",
                    "mode": "subagent",
                    "model": "homelab/agent-worker-reasoner",
                    "steps": 16,
                    "system": "You are a read-only reviewer. Inspect the requested change and relevant tests. Report only actionable findings in severity order with file and line references. If there are no findings, say so and name residual test risk. Never edit files.",
                    "permissions": [
                        { "action": "edit", "resource": "*", "effect": "deny" }
                    ]
                }
            },
            "mcp": {
                "servers": {
                    "deepresearch": {
                        "type": "remote",
                        "url": "http://192.168.1.67:8021/sse"
                    },
                    "homelab-tools": {
                        "type": "remote",
                        "url": "http://192.168.1.67:8020/sse"
                    }
                }
            },
            "providers": {
                "homelab": {
                    "name": "Homelab P100 Cluster",
                    "package": "aisdk:@ai-sdk/openai-compatible",
                    "settings": {
                        "baseURL": "http://192.168.1.67:8001/v1",
                        "apiKey": "sk-local"
                    },
                    "models": models_dict
                }
            },
            "model": "homelab/mae-qwen38-35b-moe"
        }
        data = json.dumps(config, indent=2).encode('utf-8')
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def handle_setup_script(self):
        script = (
            "Write-Host 'Connecting OpenCode to Homelab P100 Cluster...' -ForegroundColor Cyan\n"
            "$configDir = \"$env:USERPROFILE\\.config\\opencode\"\n"
            "$commandsDir = \"$configDir\\commands\"\n"
            "if (!(Test-Path $commandsDir)) { New-Item -ItemType Directory -Path $commandsDir -Force | Out-Null }\n"
            "Write-Host 'Fetching dynamic models and remote MCP configuration...' -ForegroundColor Gray\n"
            "$remoteCfg = Invoke-RestMethod -Uri 'http://192.168.1.67:8001/opencode.json'\n"
            "Invoke-RestMethod -Uri 'http://192.168.1.67:8001/opencode.json' -OutFile \"$configDir\\opencode.json\"\n"
            "\n"
            "# Check project-level workspace configs and sync providers/mcp\n"
            "$projTargets = @(\"$pwd\\.opencode\\opencode.json\", \"F:\\Antigravity\\Project\\.opencode\\opencode.json\") | Where-Object { Test-Path $_ } | Select-Object -Unique\n"
            "foreach ($pt in $projTargets) {\n"
            "    try {\n"
            "        $p = Get-Content $pt -Raw | ConvertFrom-Json\n"
            "        $p.providers = $remoteCfg.providers\n"
            "        $p.mcp = $remoteCfg.mcp\n"
            "        $p | ConvertTo-Json -Depth 10 | Set-Content $pt -Encoding UTF8\n"
            "        Write-Host \"Updated workspace project config at $pt\" -ForegroundColor Gray\n"
            "    } catch {}\n"
            "}\n"
            "\n"
            "Write-Host 'Installing /deepresearch and /sync commands...' -ForegroundColor Gray\n"
            "Invoke-RestMethod -Uri 'http://192.168.1.67:8001/commands/deepresearch.md' -OutFile \"$commandsDir\\deepresearch.md\"\n"
            "Invoke-RestMethod -Uri 'http://192.168.1.67:8001/commands/sync.md' -OutFile \"$commandsDir\\sync.md\"\n"
            "$clis = @(\"$env:LOCALAPPDATA\\Programs\\ai.opencode.desktop\\resources\\opencode-cli.exe\", (Get-Item \"$env:APPDATA\\ai.opencode.desktop\\cli\\*\\opencode-cli.exe\" -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty FullName)) | Where-Object { $_ -and (Test-Path $_) }\n"
            "$reloaded = $false\n"
            "foreach ($c in $clis) {\n"
            "    try { & $c reload | Out-Null; $reloaded = $true } catch {}\n"
            "}\n"
            "if ($reloaded) { Write-Host 'OpenCode configuration reloaded live!' -ForegroundColor Green }\n"
            "else { Write-Host 'Restart OpenCode desktop to apply new models and tools.' -ForegroundColor Yellow }\n"
            "Write-Host 'Setup Complete! 31 models and 2 remote MCP clusters active.' -ForegroundColor Green\n"
        )
        data = script.encode('utf-8')
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def handle_command_file(self, cmd_name):
        cmd_content = ""
        if cmd_name == "sync.md":
            cmd_content = (
                "---\n"
                "description: Automatically sync the latest models, context windows, and MCP tools from the Homelab cluster\n"
                "---\n\n"
                "Fetch the latest dynamic configuration directly from the homelab cluster and reload OpenCode:\n\n"
                "1. Run the following command in terminal to update the global OpenCode config:\n"
                "   `powershell -Command \"Invoke-RestMethod -Uri 'http://192.168.1.67:8001/opencode.json' -OutFile \\\"$env:USERPROFILE\\.config\\opencode\\opencode.json\\\"\"`\n"
                "2. Then trigger OpenCode to reload its configuration:\n"
                "   `powershell -Command \"$cli = \\\"$env:LOCALAPPDATA\\Programs\\ai.opencode.desktop\\resources\\opencode-cli.exe\\\"; if (Test-Path $cli) { & $cli reload } else { opencode reload }\"`\n"
                "3. Verify the models loaded:\n"
                "   `powershell -Command \"$cli = \\\"$env:LOCALAPPDATA\\Programs\\ai.opencode.desktop\\resources\\opencode-cli.exe\\\"; if (Test-Path $cli) { & $cli models } else { opencode models }\"`\n"
                "4. Summarize the synced models, their context limits (e.g. 256k for mae-qwen38-35b-256k, 128k for mae-qwen38-35b-moe), and active remote MCP servers to the user.\n"
            )
        elif cmd_name == "deepresearch.md":
            cmd_content = (
                "---\n"
                "description: Run the deep-research loop on a topic (hot brainstorm subagent, default-temperature gating)\n"
                "---\n\n"
                "Run the deep-research protocol on the topic: $ARGUMENTS\n\n"
                "1. Frame: Restate research question, decompose into 3-6 sub-questions.\n"
                "2. Research rounds: One `deepresearch_deep_research` (or `deep_research`) call per sub-question (topic = lowercase hyphenated slug, e.g. `raising-neocaridina-shrimp`). The homelab server handles DuckDuckGo/Bing SERP and real-browser TLS impersonation automatically. Add specific URLs with `deepresearch_fetch_url` (or `fetch_url`).\n"
                "3. Evaluate: Tag each claim with its source id. Use `cite` (or `deepresearch_cite`) to inspect text excerpts.\n"
                "4. Brainstorm: Generate candidate follow-up questions.\n"
                "5. Gate: Filter candidates through relevance and novelty.\n"
                "6. Journal: Use `deepresearch_save_note` (or `save_note`) for findings, contradictions, and open questions.\n"
                "7. Converge: Stop when questions are answered or ~10 rounds reached.\n"
                "8. Synthesize & Save Locally:\n"
                "   a. CRITICAL - SAVE LOCALLY: Write the full markdown report directly to the local workspace file:\n"
                "      `Research/deep-research/<topic>/report.md`\n"
                "      using your local file writing tool (`write_file`). Create parent directories if needed. The user must have the physical markdown file on their local computer.\n"
                "   b. Archive to Cluster: Also call `deepresearch_save_report` (or `save_report`) to archive the report on the homelab cluster.\n"
                "   c. Open in Preview: Open the local file `Research/deep-research/<topic>/report.md` in the Review/preview pane with `browser.preview` (pass the local path).\n\n"
                "When finished, report: the answer summary, the local file path (`Research/deep-research/<topic>/report.md`), and the LAN URL (`http://192.168.1.67:8001/reports/<topic>`).\n"
            )
        data = cmd_content.encode('utf-8')
        self.send_response(200)
        self.send_header("Content-Type", "text/markdown; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def handle_report_view(self):
        reports_dir = Path("/opt/homelab-mcp/deep-research")
        parts = [p for p in self.path.split("/") if p and p != "reports"]
        
        if not parts:
            topics = []
            if reports_dir.exists():
                for d in reports_dir.iterdir():
                    if d.is_dir() and (d / "report.md").exists():
                        topics.append(d.name)
            topics.sort()
            html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Homelab Deep Research Reports</title>
<style>body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; max-width: 800px; margin: 40px auto; padding: 0 20px; line-height: 1.6; background: #0d1117; color: #c9d1d9; }}
h1 {{ color: #58a6ff; border-bottom: 1px solid #30363d; padding-bottom: 10px; }}
ul {{ list-style-type: none; padding: 0; }}
li {{ margin: 12px 0; background: #161b22; padding: 12px 16px; border-radius: 6px; border: 1px solid #30363d; }}
a {{ color: #58a6ff; text-decoration: none; font-size: 1.1em; font-weight: 500; }}
a:hover {{ text-decoration: underline; }}
</style></head><body>
<h1>Homelab Deep Research Reports</h1>
<p>Select a report to view with live Markdown & Mermaid diagrams:</p>
<ul>
{"".join(f'<li><a href="/reports/{t}">{t}</a> (<a href="/reports/{t}/raw">raw</a>)</li>' for t in topics) if topics else "<li>No reports found yet.</li>"}
</ul>
</body></html>"""
            data = html.encode('utf-8')
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        topic = parts[0]
        is_raw = len(parts) > 1 and parts[1] in ("raw", "report.md")
        report_file = reports_dir / topic / "report.md"
        if not report_file.exists():
            self.send_response(404)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write(f"Report for topic '{topic}' not found.".encode('utf-8'))
            return

        md_content = report_file.read_text(encoding="utf-8")
        if is_raw:
            data = md_content.encode('utf-8')
            self.send_response(200)
            self.send_header("Content-Type", "text/markdown; charset=utf-8")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        escaped_md = json.dumps(md_content)
        html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{topic} â€” Research Report</title>
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/github-markdown-css/5.5.0/github-markdown-dark.min.css">
<script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/mermaid/dist/mermaid.min.js"></script>
<style>
body {{ background-color: #0d1117; color: #c9d1d9; margin: 0; padding: 20px; }}
.markdown-body {{ box-sizing: border-box; min-width: 200px; max-width: 980px; margin: 0 auto; padding: 45px; background-color: #0d1117; border: 1px solid #30363d; border-radius: 8px; }}
.top-bar {{ max-width: 980px; margin: 0 auto 15px auto; display: flex; justify-content: space-between; align-items: center; }}
.top-bar a {{ color: #58a6ff; text-decoration: none; font-size: 14px; }}
.mermaid {{ background: #161b22; padding: 15px; border-radius: 6px; margin: 15px 0; text-align: center; }}
</style>
</head><body>
<div class="top-bar">
  <a href="/reports">&larr; Back to all reports</a>
  <a href="/reports/{topic}/raw" target="_blank">View Raw Markdown</a>
</div>
<article class="markdown-body" id="content">Loading report...</article>
<script>
  mermaid.initialize({{ startOnLoad: false, theme: 'dark' }});
  const rawMd = {escaped_md};
  const renderer = new marked.Renderer();
  const origCode = renderer.code.bind(renderer);
  renderer.code = function(code, lang) {{
    if (lang === 'mermaid') {{
      return '<div class="mermaid">' + code + '</div>';
    }}
    return origCode(code, lang);
  }};
  marked.setOptions({{ renderer: renderer, gfm: true, breaks: true }});
  document.getElementById('content').innerHTML = marked.parse(rawMd);
  mermaid.run();
</script>
</body></html>"""
        data = html.encode('utf-8')
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ["/v1/models", "/models"]:
            self.handle_models_list()
        elif self.path in ["/opencode.json", "/v1/opencode.json"]:
            self.handle_opencode_config()
        elif self.path in ["/setup.ps1", "/install.ps1"]:
            self.handle_setup_script()
        elif self.path.startswith("/commands/"):
            cmd = self.path.split("/")[-1]
            self.handle_command_file(cmd)
        elif self.path.startswith("/reports"):
            self.handle_report_view()
        elif self.path in ["/v1/taxonomy", "/taxonomy"]:
            self.handle_taxonomy()
        elif self.path in ["/v1/capabilities", "/capabilities"]:
            self.handle_capabilities()
        elif self.path in ["/v1/status", "/status"]:
            self.handle_status()
        elif self.path in ["/health", "/"]:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(json.dumps({"status": "ok", "router": "cluster-router-v4.0"}).encode())
        else:
            self.proxy_request("GET")

    def do_POST(self):
        # A client can opt out of the training-data log with the header X-Router-No-Log: 1
        _REQ_CTX.no_log = bool(self.headers.get("X-Router-No-Log"))
        _REQ_CTX.force = bool(self.headers.get("X-Router-Force"))
        _REQ_CTX.enforce_busy = False
        if self.path in ["/v1/cancel", "/cancel"]:
            self.handle_cancel()
        elif self.path in ["/v1/preload", "/preload"]:
            self.handle_preload()
        elif self.path in ["/v1/unload", "/unload"]:
            self.handle_unload()
        elif self.path in ["/v1/chat/completions", "/chat/completions"]:
            self.handle_chat_completions()
        elif self.path in ["/v1/sot/completions", "/sot/completions", "/sot"]:
            self.handle_sot_completions()
        else:
            self.proxy_request("POST")

    def handle_sot_execution(self, data: dict, is_stream: bool = False):
        global IN_FLIGHT_REQUESTS
        with IN_FLIGHT_LOCK:
            IN_FLIGHT_REQUESTS += 1
        try:
            prompt = data.get("prompt")
            if not prompt and "messages" in data and data["messages"]:
                raw_c = data["messages"][-1].get("content", "")
                if isinstance(raw_c, list):
                    prompt = " ".join(part.get("text", "") for part in raw_c if isinstance(part, dict) and part.get("type") == "text")
                else:
                    prompt = str(raw_c or "")
            sys_msg = next((m["content"] for m in data.get("messages", []) if m.get("role") == "system"), "")
            target_model = "mae-qwen38-35b-moe"
            
            ok = ensure_model_active(target_model)
            if not ok:
                self.send_response(504)
                self.send_header("Content-Type", "application/json")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(json.dumps({"error": f"Failed to activate target model {target_model}"}).encode())
                return
            
            if is_stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(b": keep-alive\n\n")
                self.wfile.flush()

            log.info(f"Executing Skeleton-of-Thought on model '{target_model}' (stream={is_stream}) for prompt: {prompt[:60]}...")
            result = SkeletonOfThoughtEngine.execute_sot(prompt, sys_msg, target_model)
            full_text = result["choices"][0]["message"]["content"]
            
            if is_stream:
                chunk_id = f"chatcmpl-sot-{int(time.time())}"
                c_role = {
                    "id": chunk_id, "object": "chat.completion.chunk", "created": int(time.time()),
                    "model": "mae-qwen38-35b-sot",
                    "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]
                }
                self.wfile.write(f"data: {json.dumps(c_role)}\n\n".encode())
                self.wfile.flush()
                
                words = full_text.split(" ")
                for i in range(0, len(words), 8):
                    part = " ".join(words[i:i+8]) + (" " if i+8 < len(words) else "")
                    c = {
                        "id": chunk_id, "object": "chat.completion.chunk", "created": int(time.time()),
                        "model": "mae-qwen38-35b-sot",
                        "choices": [{"index": 0, "delta": {"content": part}, "finish_reason": None}]
                    }
                    self.wfile.write(f"data: {json.dumps(c)}\n\n".encode())
                    self.wfile.flush()
                    time.sleep(0.01)
                    
                c_done = {
                    "id": chunk_id, "object": "chat.completion.chunk", "created": int(time.time()),
                    "model": "mae-qwen38-35b-sot",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]
                }
                self.wfile.write(f"data: {json.dumps(c_done)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return
            else:
                resp_bytes = json.dumps(result).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Content-Length", str(len(resp_bytes)))
                self.end_headers()
                self.wfile.write(resp_bytes)
                return
        except Exception as e:
            log.error(f"Error in SoT execution: {e}")
            if not self.wfile.closed:
                try:
                    self.send_error(500, f"SoT Error: {e}")
                except Exception:
                    pass
            return
        finally:
            with IN_FLIGHT_LOCK:
                IN_FLIGHT_REQUESTS = max(0, IN_FLIGHT_REQUESTS - 1)

    def handle_sot_completions(self):
        content_len = int(self.headers.get('Content-Length', 0))
        post_body = self.rfile.read(content_len) if content_len > 0 else b''
        try:
            data = json.loads(post_body.decode('utf-8'))
        except Exception:
            data = {}
        self.handle_sot_execution(data, data.get('stream', False))

    def handle_taxonomy(self):
        """Returns dynamic model taxonomy with categories and badges for Open WebUI tree."""
        tax = get_model_taxonomy(MODELS)
        resp = {"status": "ok", "taxonomy": tax}
        body = json.dumps(resp).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def handle_capabilities(self):
        """Returns dynamic capability index for interactive model option pills."""
        caps = build_cluster_capabilities(MODELS)
        resp = {"status": "ok", "capabilities": caps}
        body = json.dumps(resp).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def handle_models_list(self):
        """Returns canonical models for Open WebUI, OpenCode, and OpenAI-compatible clients."""
        try:
            active_now = set(active_llama_units())
        except Exception:
            active_now = set()
        data = []
        for model_id, info in MODELS.items():
            if info.get("hide_from_tree"):
                continue
            ctx = get_model_context(model_id, info)
            data.append({
                "id": model_id,
                "name": info["name"],
                "object": "model",
                "created": 1792900000,
                "owned_by": "cluster",
                "context_length": ctx,
                "max_context_length": ctx,
                "context_window": ctx,
                "max_tokens": ctx,
                "loaded": info.get("service") in active_now,
                "service": info.get("service"),
                "meta": {
                    "description": info["description"],
                    "context_length": ctx,
                    "max_tokens": ctx
                }
            })
        data.sort(key=lambda x: x["name"].lower())
        resp = {"object": "list", "data": data}
        body = json.dumps(resp).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


    def handle_k2_dynamic_execution(self, req_json: dict, is_stream: bool = False):
        """
        K2-Horizon Collaborative Engineering Partner & Dynamic Swarm:
        Communicates conversationally, explains reasoning, asks clarifying questions,
        and provides production-grade code with continuous improvement memory rules.
        """
        global IN_FLIGHT_REQUESTS
        with IN_FLIGHT_LOCK:
            IN_FLIGHT_REQUESTS += 1

        try:
            messages = req_json.get("messages", [])
            last_user_msg = next((m.get("content", "") for m in reversed(messages) if m.get("role") == "user"), "")
            if isinstance(last_user_msg, list):
                last_user_msg = " ".join(part.get("text", "") for part in last_user_msg if isinstance(part, dict) and part.get("type") == "text")
            prompt = str(last_user_msg or req_json.get("prompt", ""))

            # Compaction / Context Summarization Detection:
            # When OpenCode or another agent compresses context, it requests a structured
            # summary of history to carry forward into the next window.
            # INVARIANT: We NEVER clamp or truncate max_tokens (which causes loss of file paths / context).
            # Instead, we disable thinking (enable_thinking: False) because summarizing history requires
            # factual consolidation, NOT speculative meta-reasoning. This preserves 100% fidelity while
            # cutting compaction turn time from ~5.8 minutes down to ~25 seconds.
            compaction_keywords = [
                "summarize the conversation",
                "structured summary that will be given to another agent",
                "compact the conversation",
                "do not mention the summary process",
                "context was compacted"
            ]
            is_compaction = any(kw in prompt.lower() for kw in compaction_keywords)

            if is_compaction:
                log.info("[COMPACTION FAST-PATH] Detected compaction request in dynamic execution. Disabling thinking, preserving 4096-token lossless output budget.")
                # For compaction: high accuracy, zero thinking, lossless output budget
                req_json["messages"] = messages
                req_json["model"] = "k2-horizon-7b"
                req_json["temperature"] = 0.1
                req_json["top_p"] = 0.95
                req_json["top_k"] = 40
                req_json["min_p"] = 0.05
                req_json["reasoning_effort"] = "low"
                req_json["chat_template_kwargs"] = {"enable_thinking": False}
                if req_json.get("max_tokens", 0) < 4096:
                    req_json["max_tokens"] = 4096
            else:
                # Approach A: Match Reusable Rules & Invariants
                rules_block = DynamicRuleEngine.get_relevant_rules(prompt)

                # Ensure Collaborative Engineering Partner Persona with Calibrated Reasoning & Swarm Delegation
                COLLABORATIVE_GUIDANCE = (
                    "You are K2-Horizon, an expert software architect, swarm coordinator, and collaborative partner on the dual-Tesla P100 cluster.\n"
                    "Communicate naturally, collaboratively, and conversationally just like an experienced staff engineer.\n"
                    "- Formulate the architecture, discuss trade-offs, and establish a clear plan with acceptance criteria.\n"
                    "- When concrete code edits, file implementations, builds, or test commands need to be executed, invoke the `builder` subagent (`homelab/k2-horizon-3b`) to execute the work cleanly and rapidly.\n"
                    "- In your thinking scratchpad, focus directly on technical architecture, invariants, and edge cases (aim for 300â€“600 tokens of high-density technical analysis), then proceed to communication and delegation."
                )

                # Prepend or inject guidance and memory rules into system prompt
                if messages and messages[0].get("role") == "system":
                    curr_sys = messages[0].get("content", "")
                    if "collaborative engineering partner" not in curr_sys:
                        messages[0]["content"] = f"{COLLABORATIVE_GUIDANCE}\n\n{curr_sys}"
                    if rules_block and "[HOMELAB REUSABLE INVARIANTS" not in messages[0]["content"]:
                        messages[0]["content"] += rules_block
                else:
                    sys_content = COLLABORATIVE_GUIDANCE + (rules_block if rules_block else "")
                    messages.insert(0, {"role": "system", "content": sys_content})

                # Dynamic Sampling Strategy across Swarm Roles:
                # - Architect / Reasoning / Conversation (7B): Temperature 0.7 (or caller override up to 1.0)
                #   enables divergent exploration, self-questioning, hypothesis testing, and nuanced trade-off analysis.
                # - Builder / Code Implementation (3.7B): Low temperature (0.15 - 0.2) to guarantee
                #   syntax correctness, strict AST compliance, and zero hallucinated tokens.
                user_temp = req_json.get("temperature")
                if user_temp is not None and float(user_temp) > 0.0:
                    target_temp = min(max(float(user_temp), 0.1), 1.0)
                else:
                    target_temp = 0.7

                req_json["messages"] = messages
                req_json["model"] = "k2-horizon-7b"
                req_json["temperature"] = target_temp
                req_json["top_p"] = 0.95
                req_json["top_k"] = 40
                req_json["min_p"] = 0.05
                # INVARIANT: K2-Horizon's weights only emit </ifm|think> (never </ifm|think_fast> or </ifm|think_faster>).
                # Setting effort to 'low' or 'medium' causes llama-server to wait for </ifm|think_faster>,
                # which never arrives, trapping all subsequent content and tool calls inside reasoning_content.
                # Therefore, reasoning_effort must ALWAYS be 'high' for proper tool call parsing.
                req_json["reasoning_effort"] = "high"
                req_json["chat_template_kwargs"] = {"enable_thinking": True}

            if not ensure_model_active("k2-horizon-7b"):
                log.error("Failed to activate k2-horizon-7b")
                self.send_error(503, "Service Unavailable: Failed to activate K2-Horizon 7B model")
                return

            body_bytes = json.dumps(req_json).encode("utf-8")

            if is_stream:
                resp = requests.post(
                    f"{BACKEND_URL_MAIN}/v1/chat/completions",
                    data=body_bytes,
                    headers={"Content-Type": "application/json"},
                    stream=True,
                    timeout=120
                )
                self.send_response(resp.status_code)
                for k, v in resp.headers.items():
                    if k.lower() in ["content-type", "cache-control", "access-control-allow-origin"]:
                        self.send_header(k, v)
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()

                streamed_reasoning = []
                streamed_content = []
                saw_finish_reason = False
                last_chunk_id = f"chatcmpl-{int(time.time())}"

                for chunk in resp.iter_lines():
                    if not chunk:
                        continue
                    line_str = chunk.decode("utf-8", errors="ignore").strip()

                    # Write standard W3C SSE event delimiter (\n\n)
                    self.wfile.write(chunk + b"\n\n")
                    self.wfile.flush()

                    if line_str.startswith("data: ") and not line_str.endswith("[DONE]"):
                        try:
                            d = json.loads(line_str[6:])
                            if "id" in d:
                                last_chunk_id = d["id"]
                            choice = d.get("choices", [{}])[0]
                            delta = choice.get("delta", {})
                            if choice.get("finish_reason"):
                                saw_finish_reason = True
                            if "reasoning_content" in delta and delta["reasoning_content"]:
                                streamed_reasoning.append(delta["reasoning_content"])
                            if "content" in delta and delta["content"]:
                                streamed_content.append(delta["content"])
                        except Exception:
                            pass

                # If upstream ended without an explicit finish_reason chunk, inject one
                if not saw_finish_reason:
                    synthetic_chunk = {
                        "id": last_chunk_id,
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": "k2-horizon-dynamic",
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]
                    }
                    self.wfile.write(f"data: {json.dumps(synthetic_chunk)}\n\n".encode("utf-8"))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()

                full_reason = "".join(streamed_reasoning)
                full_content = "".join(streamed_content)
                log_training_interaction(
                    prompt=prompt,
                    completion=full_content,
                    reasoning=full_reason,
                    route="COLLABORATIVE_CHAT",
                    model="k2-horizon-dynamic"
                )
                return
            else:
                resp = requests.post(
                    f"{BACKEND_URL_MAIN}/v1/chat/completions",
                    data=body_bytes,
                    headers={"Content-Type": "application/json"},
                    timeout=120
                )
                resp_data = resp.json()
                msg = resp_data.get("choices", [{}])[0].get("message", {})
                content_text = msg.get("content", "")
                reasoning_text = msg.get("reasoning_content", "")

                log_training_interaction(
                    prompt=prompt,
                    completion=content_text,
                    reasoning=reasoning_text,
                    route="COLLABORATIVE_CHAT",
                    model="k2-horizon-dynamic"
                )

                resp_bytes = json.dumps(resp_data).encode("utf-8")
                self.send_response(resp.status_code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Content-Length", str(len(resp_bytes)))
                self.end_headers()
                self.wfile.write(resp_bytes)
                return

        except Exception as e:
            log.error(f"Error in k2_dynamic execution: {e}")
            if not self.wfile.closed:
                try:
                    self.send_error(500, f"K2 Dynamic Router Error: {e}")
                except Exception:
                    pass
        finally:
            with IN_FLIGHT_LOCK:
                IN_FLIGHT_REQUESTS = max(0, IN_FLIGHT_REQUESTS - 1)


    def handle_chat_completions(self):
        content_len = int(self.headers.get("Content-Length", 0))
        post_body = self.rfile.read(content_len) if content_len > 0 else b""
        
        target_model = "mae-qwen38-35b-moe"
        is_stream = False
        try:
            req_json = json.loads(post_body.decode("utf-8"))
            req_model = req_json.get("model", "")
            target_model = resolve_target_model(req_model)
            if target_model is None:
                log.warning(f"Unknown model '{req_model}' - refusing (set ROUTER_STRICT_MODELS=0 for the old fallback)")
                return self.send_json(404, {"error": {
                    "message": f"The model '{req_model}' does not exist on this router.",
                    "type": "invalid_request_error", "code": "model_not_found",
                    "did_you_mean": close_model_names(req_model)}})
            is_stream = req_json.get("stream", False)
            tool_names = [t.get("function", {}).get("name") if isinstance(t, dict) else str(t) for t in req_json.get("tools", [])]
            log.info(f"Chat completion for '{req_model}' -> '{target_model}' (stream={is_stream}, tools={len(tool_names)}: {tool_names[:8]})")
            if DUMP_REQUESTS:
                try:
                    with open("/tmp/last_chat_req.json", "w", encoding="utf-8") as f_dump:
                        json.dump(req_json, f_dump, indent=2)
                except Exception:
                    pass

            # Enforce prompt cache reuse
            req_json["cache_prompt"] = True

            # Sanitize multimodal content for text-only models to prevent mmproj rejection
            is_vision_model = "gemma4-31b" in target_model.lower()
            if not is_vision_model:
                if "messages" in req_json:
                    req_json["messages"] = sanitize_payload_for_text_model(req_json["messages"])
                if "prompt" in req_json:
                    req_json["prompt"] = sanitize_payload_for_text_model(req_json["prompt"])

            # If target model is anime steered, reinforce persona & disable <think> blocks
            if target_model == "mae-qwen3-8b-anime":
                msgs = req_json.get("messages", [])
                persona_prompt = "/no_think\nYou are Mae, a 20-year-old anime-loving Japanese university student living in Tokyo."
                if msgs and msgs[0].get("role") != "system":
                    msgs.insert(0, {"role": "system", "content": persona_prompt})
                elif msgs and msgs[0].get("role") == "system":
                    curr = msgs[0].get("content", "")
                    if "Mae" not in curr:
                        msgs[0]["content"] = f"{persona_prompt}\n{curr}"
                    elif "/no_think" not in curr:
                        msgs[0]["content"] = f"/no_think\n{curr}"
                req_json["messages"] = msgs

            # If target model is 35B STEM Tutor, reinforce Universal 5-Stage Problem-Solving Framework
            if target_model.startswith("mae-qwen38-35b-tutor"):
                msgs = req_json.get("messages", [])
                if msgs and msgs[0].get("role") != "system":
                    msgs.insert(0, {"role": "system", "content": STEM_TUTOR_PROMPT})
                elif msgs and msgs[0].get("role") == "system":
                    curr = msgs[0].get("content", "")
                    if "Universal 5-Stage Problem-Solving Framework" not in curr:
                        msgs[0]["content"] = f"{STEM_TUTOR_PROMPT}\n\n{curr}".strip()
                req_json["messages"] = msgs
                if "temperature" not in req_json:
                    req_json["temperature"] = 0.45

            # Handle reasoning effort / thinking levels for reasoning models
            reasoning_effort = req_json.get("reasoning_effort")
            is_reasoning_model = any(k in target_model.lower() for k in ["r1", "nemotron", "phi4", "reason", "27b", "35b", "engineering-tutor", "k2", "k2-horizon", "gptoss", "gpt-oss", "qwen38-swarm", "qwen35-4b-builder", "sage"])
            is_gptoss_model = ("gptoss" in target_model.lower() or "gpt-oss" in target_model.lower())
            if reasoning_effort and is_reasoning_model:
                msgs = req_json.get("messages", [])
                effort_str = str(reasoning_effort).lower()
                if effort_str == "low":
                    think_directive = "### Thinking Level: Low (Fast Response)\n- Keep internal scratchpad thinking inside <think> strictly concise, high-level, and under 500 tokens.\n- Move directly to the final formulas and calculations without repetitive arithmetic."
                elif effort_str == "medium":
                    think_directive = "### Thinking Level: Medium (Balanced Reasoning)\n- Keep internal scratchpad thinking inside <think> focused, structured, and around 1,000 to 1,500 tokens.\n- Formulate governing equations clearly and proceed directly to the step-by-step solution."
                elif effort_str in ["high", "xhigh", "extra-high", "x-high"]:
                    think_directive = "### Thinking Level: Extra-High (Deep SWE-Bench & Repository Reasoning)\n- Conduct deep multi-file tracing: analyze caller/callee trees, state transitions, and edge cases inside <think>.\n- Formulate and test at least two competing hypotheses for the root cause before writing code.\n- Mentally construct regression unit test edge cases to guarantee existing behaviors remain unbroken.\n- Conclude thinking once the patch logic is verified and emit the minimal, clean implementation diff."
                    # Harmony (gpt-oss) supports low/medium/high only; Qwen/K2 templates support xhigh
                    req_json["reasoning_effort"] = "high" if is_gptoss_model else "xhigh"
                elif effort_str in ["max", "maximum", "exhaustive"]:
                    think_directive = "### Thinking Level: Maximum (Exhaustive Architectural Analysis)\n- Perform complete architectural root-cause verification across the entire repository context inside <think>.\n- Systematically trace execution paths, data structure invariants, type contracts, and potential side-effects.\n- Guard against circular self-doubt: once a solution is mathematically and logically sound, proceed immediately to the implementation."
                    req_json["reasoning_effort"] = "high" if is_gptoss_model else "xhigh"
                else:
                    think_directive = None

                if think_directive:
                    if msgs and msgs[0].get("role") != "system":
                        msgs.insert(0, {"role": "system", "content": think_directive})
                    elif msgs and msgs[0].get("role") == "system":
                        curr = msgs[0].get("content", "")
                        curr_clean = re.sub(r'### Thinking Level:[^\n]*\n(?:- [^\n]*\n?)*', '', curr).strip()
                        msgs[0]["content"] = f"{curr_clean}\n\n{think_directive}".strip()
                    req_json["messages"] = msgs

            # Optimal agentic sampling parameters (anti-looping & diverse exploration)
            if "temperature" not in req_json or req_json["temperature"] is None or req_json["temperature"] < 0.2:
                req_json["temperature"] = 0.6
            if "top_p" not in req_json or req_json["top_p"] is None:
                req_json["top_p"] = 0.90
            if "top_k" not in req_json or req_json["top_k"] is None:
                req_json["top_k"] = 40
            if "presence_penalty" not in req_json or req_json["presence_penalty"] is None or req_json["presence_penalty"] == 0:
                req_json["presence_penalty"] = 0.2
            if "frequency_penalty" not in req_json or req_json["frequency_penalty"] is None or req_json["frequency_penalty"] == 0:
                req_json["frequency_penalty"] = 0.2
            if "repeat_penalty" not in req_json or req_json["repeat_penalty"] is None:
                req_json["repeat_penalty"] = 1.05



            # Sanitize and expand tools if present
            if "tools" in req_json and isinstance(req_json["tools"], list):
                sanitized_tools = []
                for t in req_json["tools"]:
                    if isinstance(t, dict) and t.get("type") == "function":
                        sanitized_tools.append(t)
                    elif isinstance(t, str):
                        if t in TOOL_SCHEMAS:
                            sanitized_tools.extend(TOOL_SCHEMAS[t])
                    elif isinstance(t, dict) and "name" in t:
                        sanitized_tools.append({"type": "function", "function": t})

                if sanitized_tools:
                    req_json["tools"] = sanitized_tools
                else:
                    del req_json["tools"]
                        # If target model is K2 Horizon, enforce turn-end stop tokens to prevent runaway generation
            if "k2-horizon" in target_model.lower():
                stops = req_json.get("stop", [])
                if isinstance(stops, str):
                    stops = [stops]
                elif not isinstance(stops, list):
                    stops = []
                for s in ["<|ifm|im_end|>", "<|im_end|>"]:
                    if s not in stops:
                        stops.append(s)
                req_json["stop"] = stops

            # Universal Compaction Fast-Path:
            # If any client (OpenCode, Claude, etc.) asks any model to compact/summarize context,
            # disable thinking to prevent multi-minute scratchpad loops, and ensure max_tokens >= 4096 to prevent truncation.
            messages_check = req_json.get("messages", [])
            if messages_check:
                last_user_msg = next((m.get("content", "") for m in reversed(messages_check) if m.get("role") == "user"), "")
                if isinstance(last_user_msg, list):
                    last_user_msg = " ".join(part.get("text", "") for part in last_user_msg if isinstance(part, dict) and part.get("type") == "text")
                prompt_check = str(last_user_msg or req_json.get("prompt", "")).lower()
                compaction_keywords = [
                    "summarize the conversation",
                    "structured summary that will be given to another agent",
                    "compact the conversation",
                    "do not mention the summary process",
                    "context was compacted"
                ]
                if any(kw in prompt_check for kw in compaction_keywords):
                    log.info(f"[COMPACTION FAST-PATH] Detected compaction request for model '{target_model}'. Disabling thinking and preserving 4096 output budget.")
                    req_json["chat_template_kwargs"] = {"enable_thinking": False}
                    req_json["temperature"] = 0.1
                    if req_json.get("max_tokens", 0) < 4096:
                        req_json["max_tokens"] = 4096

            # Apply configured model body defaults (without overriding caller-supplied values)
            model_cfg = MODELS.get(target_model, {})
            for k, v in model_cfg.get("body", {}).items():
                if k not in req_json:
                    req_json[k] = v

            if target_model in _NEMO_MODELS and "id_slot" not in req_json:
                req_json["id_slot"] = _pick_nemo_slot(target_model, req_json)

            # Pin sage-a1.5 main session to slot 0 when idle; spill concurrent requests (e.g. inherited subagents) to slots 1..4
            if target_model == "sage-a1.5" and "id_slot" not in req_json:
                slot0_busy = False
                try:
                    sr = requests.get("http://127.0.0.1:8002/slots", timeout=1)
                    if sr.status_code == 200:
                        s0 = [s for s in sr.json() if s.get("id") == 0]
                        if s0 and s0[0].get("is_processing"):
                            time.sleep(0.5)
                            sr2 = requests.get("http://127.0.0.1:8002/slots", timeout=1)
                            if sr2.status_code == 200:
                                s0_2 = [s for s in sr2.json() if s.get("id") == 0]
                                slot0_busy = bool(s0_2 and s0_2[0].get("is_processing"))
                except Exception:
                    pass
                req_json["id_slot"] = _pick_sage_builder_slot() if slot0_busy else 0
            elif target_model in ("sage-a1.5:slot", "sage-a1.5:deep") and "id_slot" not in req_json:
                req_json["id_slot"] = _pick_sage_builder_slot()

            # Inject Strategy 7 v7 protocol for swarm architect endpoints when not already present
            if target_model in ("gptoss-swarm", "qwen38-swarm"):
                msgs_s7 = req_json.get("messages", [])
                has_s7 = any("Strategy 7 v7" in str(m.get("content", "")) for m in msgs_s7 if isinstance(m, dict))
                if not has_s7:
                    builder_id = "qwen35-4b-builder-384k" if target_model == "gptoss-swarm" else "qwen35-4b-builder"
                    s7_directive = (
                        f"[Strategy 7 v7 Swarm Protocol]\n"
                        f"You are the Lead Architect ({target_model} @Port 8002) paired with fast builder {builder_id} (@Port 8003).\n"
                        f"Follow the 4-stage Strategy 7 v7 execution loop:\n"
                        f"1. Executable Stubs: Design exact file paths, imports, signatures, and invariants first.\n"
                        f"2. Fast No-Think Draft: Delegate initial file implementations to the 4B builder with thinking disabled.\n"
                        f"3. Auto-Think + Sibling Context & Monotonic Rollback: Escalate failing files to thinking mode with full sibling file context; revert any edit that regresses passing tests.\n"
                        f"4. 1-File-at-a-Time Surgical Patch: Fix remaining failures one file at a time with round-robin rotation if a file makes no progress."
                    )
                    if msgs_s7 and msgs_s7[0].get("role") == "system":
                        msgs_s7[0]["content"] = f"{msgs_s7[0].get('content', '')}\n\n{s7_directive}".strip()
                    else:
                        msgs_s7.insert(0, {"role": "system", "content": s7_directive})

            post_body = json.dumps(req_json).encode("utf-8")
        except Exception as e:
            log.warning(f"Could not parse request JSON: {e}")

        if target_model in ["k2-horizon-dynamic", "k2-horizon-swarm", "k2-dynamic", "k2-swarm"] or "dynamic" in target_model.lower():
            self.handle_k2_dynamic_execution(req_json, is_stream)
            return

        if target_model == 'mae-qwen38-35b-sot' or 'sot' in target_model.lower():
            # Skeleton-of-Thought is ONLY suitable for standalone single-turn generative text prompts.
            # If tools/skills are present or if this is a multi-turn conversation,
            # we MUST bypass SoT and forward directly to the native backend engine (llama-server)
            # so the model can preserve full multi-turn context and emit native tool_calls!
            has_tools = bool(req_json.get("tools"))
            messages = req_json.get("messages", [])
            user_assistant_msgs = [m for m in messages if m.get("role") in ("user", "assistant", "tool")]
            is_multiturn = len(user_assistant_msgs) > 1

            if has_tools or is_multiturn:
                log.info(f"Model '{target_model}' called with tools={has_tools} multiturn={is_multiturn} -> bypassing SoT, forwarding directly to native backend")
            else:
                self.handle_sot_execution(req_json, is_stream)
                return

        _REQ_CTX.enforce_busy = True
        _REQ_CTX.busy = 0
        try:
            ok = ensure_model_active(target_model)
        finally:
            _REQ_CTX.enforce_busy = False
        if not ok:
            if getattr(_REQ_CTX, "busy", 0):
                return self.send_json(503, {"error": {
                    "message": f"Not switching to '{target_model}': another model is still answering {_REQ_CTX.busy} request(s). Retry shortly.",
                    "type": "server_busy", "code": "model_switch_busy"}}, {"Retry-After": "15"})
            return self.send_json(504, {"error": f"Failed to activate target model {target_model}"})

        if target_model == "gptoss-swarm":
            ensure_model_active("qwen35-4b-builder-384k")
        elif target_model == "qwen38-swarm":
            ensure_model_active("qwen35-4b-builder")

        backend_url = get_backend_url_for_model(target_model)
        self.forward_to_backend("POST", post_body, backend_url, flywheel_meta=(target_model, req_json.get("messages", []), is_stream))

    def proxy_request(self, method: str):
        content_len = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_len) if content_len > 0 else None
        self.forward_to_backend(method, body, BACKEND_URL_MAIN)

    def forward_to_backend(self, method: str, body: bytes, backend_base_url: str, flywheel_meta=None):
        global IN_FLIGHT_REQUESTS
        with IN_FLIGHT_LOCK:
            IN_FLIGHT_REQUESTS += 1
        try:
            target_url = f"{backend_base_url}{self.path}"
            cancel_state = {"v": None}
            headers = {}
            for h, val in self.headers.items():
                if h.lower() not in ["host", "content-length"]:
                    headers[h] = val

            try:
                with requests.request(method, target_url, data=body, headers=headers, stream=True, timeout=(15, 1800)) as resp:
                    with _UPSTREAMS_LOCK:
                        _UPSTREAMS.append((self.client_address[0], resp, cancel_state))
                    self.send_response(resp.status_code)
                    for k, v in resp.headers.items():
                        if k.lower() not in ["content-length", "transfer-encoding", "connection"]:
                            self.send_header(k, v)
                    self.end_headers()

                    raw_chunks = [] if (flywheel_meta and resp.status_code == 200 and not getattr(_REQ_CTX, "no_log", False)) else None
                    for chunk in resp.iter_content(chunk_size=1024):
                        if chunk:
                            self.wfile.write(chunk)
                            self.wfile.flush()
                            if raw_chunks is not None:
                                raw_chunks.append(chunk)
                    if raw_chunks:
                        _log_proxy_completion_async(raw_chunks, flywheel_meta[0], flywheel_meta[1], flywheel_meta[2])
            except Exception as e:
                if cancel_state["v"]:
                    log.info(f"Upstream request ended: {cancel_state['v']}")
                    return
                log.error(f"Proxy forwarding error to {target_url}: {e}")
                if not self.wfile.closed:
                    try:
                        self.send_error(502, f"Bad Gateway: {e}")
                    except Exception:
                        pass
        finally:
            with IN_FLIGHT_LOCK:
                IN_FLIGHT_REQUESTS = max(0, IN_FLIGHT_REQUESTS - 1)

def run():
    port = ROUTER_PORT
    log.info(f"Starting Advanced Cluster Model Router v4.0 (Next-Gen MTP MoE & Teamwork Edition) on 0.0.0.0:{port} ...")
    class RouterServer(ThreadingHTTPServer):
        request_queue_size = 64      # the default of 5 drops connections when several clients start at once
        daemon_threads = True

    server = RouterServer(("0.0.0.0", port), ClusterRouterHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()

if __name__ == "__main__":
    run()

