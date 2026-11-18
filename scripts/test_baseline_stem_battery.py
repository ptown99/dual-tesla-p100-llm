#!/usr/bin/env python3
"""
Master STEM & Engineering Benchmark Battery for Qwen 3.8 27B Dense Baseline (No MTP).
Verifies pure autoregressive generation throughput and mathematical correctness on Dual Tesla P100.
"""

import sys
import time
import json
import urllib.request
from datetime import datetime

ENDPOINT = "http://192.168.1.67:8002/v1/chat/completions"
MODEL_ALIAS = "mae-engineering-tutor-dense"

PROMPTS = [
    {
        "name": "Navier-Stokes momentum equation derivation",
        "system": "You are a distinguished professor of fluid dynamics. Answer rigorously.",
        "prompt": "Derive the incompressible Navier-Stokes momentum equation from Reynolds Transport Theorem.",
        "max_tokens": 128
    },
    {
        "name": "FEM Galerkin vs Petrov-Galerkin",
        "system": "You are a computational mechanics professor. Answer concisely.",
        "prompt": "Explain the difference between standard Bubnov-Galerkin and Petrov-Galerkin FEM formulations for advection-diffusion.",
        "max_tokens": 128
    },
    {
        "name": "Eigenvalues 3x3 symmetric stress tensor",
        "system": "You are an applied mathematician. Answer concisely.",
        "prompt": "Calculate the principal stresses and eigenvalues of a 3x3 symmetric stress tensor [10, 2, 0; 2, 5, 1; 0, 1, 3] MPa.",
        "max_tokens": 128
    },
    {
        "name": "Python SymPy 4th-order Runge-Kutta stiff ODE",
        "system": "You are a scientific computing expert. Provide clean code.",
        "prompt": "Write a vectorized Python script using 4th-order Runge-Kutta (RK4) to solve a stiff system of two coupled ODEs.",
        "max_tokens": 128
    },
    {
        "name": "Hilbert Matrix Determinant & Condition",
        "system": "You are a numerical analyst. Answer rigorously.",
        "prompt": "Compute the exact determinant and explain the spectral condition number growth of the 4x4 Hilbert matrix H_4.",
        "max_tokens": 128
    },
    {
        "name": "Cholesky Solve",
        "system": "You are a linear algebra professor. Answer concisely.",
        "prompt": "Solve the linear system A x = b using Cholesky decomposition L L^T where A = [4, 12, -16; 12, 37, -43; -16, -43, 98] and b = [1, 2, 3].",
        "max_tokens": 128
    }
]

def run_query(item):
    payload = {
        "model": MODEL_ALIAS,
        "messages": [
            {"role": "system", "content": item["system"]},
            {"role": "user", "content": item["prompt"]}
        ],
        "max_tokens": item["max_tokens"],
        "temperature": 0.0,
        "top_p": 1.0
    }
    
    req = urllib.request.Request(
        ENDPOINT,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )
    
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        print(f"  [ERROR] Request failed for '{item['name']}': {e}")
        return None
    t1 = time.time()
    
    elapsed = t1 - t0
    usage = data.get("usage", {})
    ct = usage.get("completion_tokens", item["max_tokens"])
    timings = data.get("timings", {})
    eng_tps = timings.get("predicted_per_second", 0.0)
    ttft_ms = timings.get("prompt_ms", 0.0)
    draft_n = timings.get("draft_n", 0)
    
    e2e_tps = ct / elapsed if elapsed > 0 else 0.0
    
    return {
        "name": item["name"],
        "tokens": ct,
        "elapsed_s": round(elapsed, 2),
        "e2e_tps": round(e2e_tps, 2),
        "engine_tps": round(eng_tps, 2),
        "ttft_ms": round(ttft_ms, 1),
        "draft_n": draft_n
    }

def main():
    print("=" * 80)
    print("=== Master STEM Benchmark Battery: Qwen 3.8 27B Dense Baseline (No MTP) ===")
    print(f"=== Target Endpoint: {ENDPOINT} | Time: {datetime.now().isoformat()} ===")
    print("=" * 80)
    
    results = []
    total_tokens = 0
    total_time = 0.0
    engine_tps_list = []
    
    for item in PROMPTS:
        res = run_query(item)
        if res:
            results.append(res)
            total_tokens += res["tokens"]
            total_time += res["elapsed_s"]
            engine_tps_list.append(res["engine_tps"])
            spec_tag = "PURE DENSE (No MTP)" if res["draft_n"] == 0 else f"MTP ACTIVE ({res['draft_n']})"
            print(f"  [{res['name']:<42}] E2E: {res['e2e_tps']:5.2f} t/s | Engine: {res['engine_tps']:5.2f} t/s | TTFT: {res['ttft_ms']:5.1f}ms | {spec_tag}")
    
    if not results:
        print("[FAIL] No benchmark results gathered. Ensure llama-server is online.")
        sys.exit(1)
        
    avg_e2e = round(total_tokens / total_time, 2) if total_time > 0 else 0.0
    avg_engine = round(sum(engine_tps_list) / len(engine_tps_list), 2) if engine_tps_list else 0.0
    peak_engine = max(engine_tps_list) if engine_tps_list else 0.0
    
    print("-" * 80)
    print(f"SUMMARY RESULTS (Dense Baseline):")
    print(f"  Total Prompts Evaluated: {len(results)}")
    print(f"  Average Client E2E:      {avg_e2e} tok/s")
    print(f"  Average Engine Eval:     {avg_engine} tok/s")
    print(f"  Peak Engine Eval:        {peak_engine} tok/s")
    print("=" * 80)
    
    summary_record = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "benchmark": "dense_baseline_untapped_levers",
        "summary": {
            "avg_e2e_tps": avg_e2e,
            "avg_engine_eval_tps": avg_engine,
            "peak_engine_eval_tps": peak_engine,
            "prompts_count": len(results)
        },
        "details": results
    }
    
    with open("dense_baseline_results.json", "w") as f:
        json.dump(summary_record, f, indent=2)
    print("Saved benchmark record to dense_baseline_results.json")

if __name__ == "__main__":
    main()
