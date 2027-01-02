"""End-to-end verification and live HTTP/SSE benchmark for NorthStar-Kernel Server.

Spins up `northstar_kernel.server` on an ephemeral localhost port (127.0.0.1:0),
validates all OpenAI-compatible + telemetry endpoints, executes a 5-request live
SSE streaming benchmark (max_tokens=16 each) for both Q8_0 and Q4_0 AVX2 models,
shuts down cleanly, and writes verified metrics to:
  results/leaderboard_server_e2e.json
"""

from __future__ import annotations

from datetime import datetime, timezone
import http.client
import json
from pathlib import Path
import statistics
import sys
import threading
import time
from typing import Any

from northstar_kernel.server import SILICON_CLASS, create_server

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_PATH = REPO_ROOT / "results" / "leaderboard_server_e2e.json"


def _http_json(
    host: str,
    port: int,
    method: str,
    path: str,
    body: dict[str, Any] | None = None,
) -> tuple[int, dict[str, str], Any]:
    conn = http.client.HTTPConnection(host, port, timeout=30)
    try:
        headers: dict[str, str] = {}
        payload: bytes | None = None
        if body is not None:
            payload = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
            headers["Content-Length"] = str(len(payload))
        conn.request(method, path, body=payload, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8")
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        parsed = json.loads(raw) if raw else None
        return resp.status, resp_headers, parsed
    finally:
        conn.close()


def _http_text(host: str, port: int, method: str, path: str) -> tuple[int, dict[str, str], str]:
    conn = http.client.HTTPConnection(host, port, timeout=30)
    try:
        conn.request(method, path)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8")
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_headers, raw
    finally:
        conn.close()


def _http_sse_chat(
    host: str,
    port: int,
    model: str,
    prompt: str,
    max_tokens: int,
) -> dict[str, Any]:
    """Send a live stream=true POST /v1/chat/completions and measure client-side HTTP SSE timing."""
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "stream": True,
        }
    ).encode("utf-8")

    conn = http.client.HTTPConnection(host, port, timeout=30)
    t_start = time.perf_counter()
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=body,
            headers={
                "Content-Type": "application/json",
                "Content-Length": str(len(body)),
            },
        )
        resp = conn.getresponse()
        assert resp.status == 200, f"Expected 200 for SSE, got {resp.status}"
        ctype = resp.getheader("Content-Type", "")
        assert "text/event-stream" in ctype, f"Expected text/event-stream, got {ctype}"

        token_chunks: list[dict[str, Any]] = []
        final_chunk: dict[str, Any] | None = None
        saw_done = False
        token_times: list[float] = []

        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8").strip()
            if not line:
                continue
            if not line.startswith("data:"):
                continue
            data_str = line[len("data:") :].strip()
            if data_str == "[DONE]":
                saw_done = True
                break

            chunk = json.loads(data_str)
            now = time.perf_counter()
            choices = chunk.get("choices", [])
            assert len(choices) == 1, f"Malformed SSE choices: {chunk}"
            delta = choices[0].get("delta", {})
            finish_reason = choices[0].get("finish_reason")

            if "content" in delta and delta["content"] is not None:
                token_chunks.append(chunk)
                token_times.append(now)
            elif finish_reason is not None:
                final_chunk = chunk

        t_end = time.perf_counter()
    finally:
        conn.close()

    assert saw_done, "SSE stream did not terminate with data: [DONE]"
    assert len(token_chunks) == max_tokens, (
        f"Expected {max_tokens} token chunks, got {len(token_chunks)}"
    )
    assert final_chunk is not None, "Missing final SSE chunk with finish_reason & usage"
    assert "usage" in final_chunk, "Final SSE chunk missing usage metadata"

    e2e_ttft_ms = (token_times[0] - t_start) * 1000.0
    if len(token_times) > 1:
        e2e_itls = [
            (token_times[i] - token_times[i - 1]) * 1000.0
            for i in range(1, len(token_times))
        ]
        e2e_itl_ms = sum(e2e_itls) / len(e2e_itls)
    else:
        e2e_itl_ms = 0.0

    total_s = max(t_end - t_start, 1e-9)
    e2e_tok_per_sec = len(token_chunks) / total_s
    assembled_text = "".join(c["choices"][0]["delta"]["content"] for c in token_chunks)

    return {
        "model": model,
        "tokens_received": len(token_chunks),
        "saw_done": saw_done,
        "assembled_text": assembled_text.strip(),
        "client_e2e_ttft_ms": round(e2e_ttft_ms, 4),
        "client_e2e_itl_ms": round(e2e_itl_ms, 4),
        "client_e2e_total_ms": round(total_s * 1000.0, 4),
        "client_e2e_tok_per_sec": round(e2e_tok_per_sec, 2),
        "server_usage": final_chunk["usage"],
        "server_telemetry": final_chunk.get("northstar_telemetry", {}),
    }


def _parse_prometheus_metrics(text: str) -> dict[str, float]:
    values: dict[str, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) == 2:
            values[parts[0]] = float(parts[1])
    return values


def _summarize_benchmark(runs: list[dict[str, Any]]) -> dict[str, Any]:
    ttfts = [r["client_e2e_ttft_ms"] for r in runs]
    itls = [r["client_e2e_itl_ms"] for r in runs]
    tps = [r["client_e2e_tok_per_sec"] for r in runs]
    kernel_ms = [r["server_usage"]["kernel_ms"] for r in runs]
    return {
        "num_requests": len(runs),
        "max_tokens_per_request": runs[0]["tokens_received"],
        "total_tokens_streamed": sum(r["tokens_received"] for r in runs),
        "mean_e2e_ttft_ms": round(statistics.mean(ttfts), 4),
        "median_e2e_ttft_ms": round(statistics.median(ttfts), 4),
        "mean_e2e_itl_ms": round(statistics.mean(itls), 4),
        "median_e2e_itl_ms": round(statistics.median(itls), 4),
        "mean_e2e_tok_per_sec": round(statistics.mean(tps), 2),
        "peak_e2e_tok_per_sec": round(max(tps), 2),
        "mean_kernel_ms_per_req": round(statistics.mean(kernel_ms), 4),
        "mean_kernel_ms_per_tok": round(
            statistics.mean(kernel_ms) / runs[0]["tokens_received"], 4
        ),
        "requests": [
            {
                "request_index": idx,
                "client_e2e_ttft_ms": r["client_e2e_ttft_ms"],
                "client_e2e_itl_ms": r["client_e2e_itl_ms"],
                "client_e2e_tok_per_sec": r["client_e2e_tok_per_sec"],
                "server_kernel_ms": r["server_usage"]["kernel_ms"],
                "server_tok_per_sec": r["server_usage"]["tok_per_sec"],
            }
            for idx, r in enumerate(runs)
        ],
    }


def run_e2e_suite() -> dict[str, Any]:
    server = create_server(host="127.0.0.1", port=0)
    host, port = server.server_address[:2]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    endpoints_verified: dict[str, bool] = {}
    try:
        # 1. GET /health
        status, _, health = _http_json(host, port, "GET", "/health")
        assert status == 200, f"/health returned {status}"
        assert health["status"] == "ok"
        assert health["version"] == "4.4.0"
        assert isinstance(health["threads"], int) and health["threads"] >= 1
        assert health["silicon_class"] == SILICON_CLASS
        assert health["measured_on_silicon"] is True
        endpoints_verified["GET /health"] = True
        print(f"[PASS] GET /health -> version={health['version']} threads={health['threads']} dim={health['dim']}")

        # 2. GET /v1/models
        status, _, models_resp = _http_json(host, port, "GET", "/v1/models")
        assert status == 200, f"/v1/models returned {status}"
        assert models_resp["object"] == "list"
        model_ids = {m["id"] for m in models_resp["data"]}
        assert {"northstar-q8-avx2", "northstar-q4-avx2"}.issubset(model_ids)
        endpoints_verified["GET /v1/models"] = True
        print(f"[PASS] GET /v1/models -> {sorted(model_ids)}")

        # 3. GET /v1/silicon-receipt
        status, _, receipt = _http_json(host, port, "GET", "/v1/silicon-receipt")
        assert status == 200, f"/v1/silicon-receipt returned {status}"
        assert receipt["schema"].startswith("northstar_silicon_receipt.v")
        ver = receipt["live_sha256_verification"]
        assert ver["verified"] is True, f"Receipt SHA-256 verification failed: {ver}"
        assert ver["receipt_sha256_match"] is True
        assert ver["pinned_artifacts_matched"] == ver["pinned_artifacts_total"] > 0
        endpoints_verified["GET /v1/silicon-receipt"] = True
        print(
            f"[PASS] GET /v1/silicon-receipt -> verified={ver['verified']} "
            f"({ver['pinned_artifacts_matched']}/{ver['pinned_artifacts_total']} artifacts)"
        )

        # 4. POST /v1/chat/completions (non-streaming JSON) for both Q8 and Q4
        non_stream_results: dict[str, Any] = {}
        for model in ("northstar-q8-avx2", "northstar-q4-avx2"):
            status, _, resp = _http_json(
                host,
                port,
                "POST",
                "/v1/chat/completions",
                {
                    "model": model,
                    "messages": [{"role": "user", "content": f"Verify live AVX2 decode for {model}."}],
                    "max_tokens": 8,
                    "stream": False,
                },
            )
            assert status == 200, f"Non-streaming {model} returned {status}: {resp}"
            assert resp["object"] == "chat.completion"
            assert resp["model"] == model
            assert len(resp["choices"]) == 1
            assert len(resp["choices"][0]["message"]["content"]) > 0
            usage = resp["usage"]
            assert usage["completion_tokens"] == 8
            assert usage["kernel_ms"] > 0.0
            assert usage["ttft_ms"] > 0.0
            assert usage["itl_ms"] > 0.0
            assert usage["tok_per_sec"] > 0.0
            assert resp["northstar_telemetry"]["measured_on_silicon"] is True
            non_stream_results[model] = {
                "completion_tokens": usage["completion_tokens"],
                "kernel_ms": usage["kernel_ms"],
                "ttft_ms": usage["ttft_ms"],
                "itl_ms": usage["itl_ms"],
                "tok_per_sec": usage["tok_per_sec"],
            }
            print(
                f"[PASS] POST /v1/chat/completions (stream=false, {model}) -> "
                f"kernel_ms={usage['kernel_ms']:.3f} tok/s={usage['tok_per_sec']:.1f}"
            )
        endpoints_verified["POST /v1/chat/completions (stream=false)"] = True

        # 5. POST /v1/chat/completions (streaming SSE) smoke test + 5-request live benchmark (max_tokens=16)
        q8_runs: list[dict[str, Any]] = []
        for i in range(5):
            r = _http_sse_chat(
                host,
                port,
                model="northstar-q8-avx2",
                prompt=f"Benchmark live Q8 AVX2 streaming request #{i + 1}",
                max_tokens=16,
            )
            assert r["server_usage"]["kernel_ms"] > 0.0
            q8_runs.append(r)

        q4_runs: list[dict[str, Any]] = []
        for i in range(5):
            r = _http_sse_chat(
                host,
                port,
                model="northstar-q4-avx2",
                prompt=f"Benchmark live Q4 AVX2 streaming request #{i + 1}",
                max_tokens=16,
            )
            assert r["server_usage"]["kernel_ms"] > 0.0
            q4_runs.append(r)

        endpoints_verified["POST /v1/chat/completions (stream=true SSE)"] = True

        q8_summary = _summarize_benchmark(q8_runs)
        q4_summary = _summarize_benchmark(q4_runs)
        print(
            f"[PASS] 5-req SSE benchmark (northstar-q8-avx2, 16 tok): "
            f"TTFT={q8_summary['mean_e2e_ttft_ms']:.3f}ms, "
            f"ITL={q8_summary['mean_e2e_itl_ms']:.3f}ms, "
            f"tok/s={q8_summary['mean_e2e_tok_per_sec']:.1f}"
        )
        print(
            f"[PASS] 5-req SSE benchmark (northstar-q4-avx2, 16 tok): "
            f"TTFT={q4_summary['mean_e2e_ttft_ms']:.3f}ms, "
            f"ITL={q4_summary['mean_e2e_itl_ms']:.3f}ms, "
            f"tok/s={q4_summary['mean_e2e_tok_per_sec']:.1f}"
        )

        # 6. Unknown model returns 404 JSON error
        status, _, err_resp = _http_json(
            host,
            port,
            "POST",
            "/v1/chat/completions",
            {"model": "nonexistent-model", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert status == 404 and "error" in err_resp

        # 7. GET /metrics (Prometheus text exposition format)
        status, headers, metrics_text = _http_text(host, port, "GET", "/metrics")
        assert status == 200, f"/metrics returned {status}"
        assert "text/plain" in headers.get("content-type", "")
        prom = _parse_prometheus_metrics(metrics_text)
        expected_reqs = 2 + 5 + 5  # 2 non-streaming + 5 Q8 SSE + 5 Q4 SSE
        expected_toks = (2 * 8) + (5 * 16) + (5 * 16)
        assert prom["northstar_requests_total"] == expected_reqs, prom
        assert prom["northstar_tokens_generated_total"] == expected_toks, prom
        assert prom["northstar_kernel_ms_sum"] > 0.0, prom
        assert prom["northstar_ttft_ms_last"] > 0.0, prom
        assert prom["northstar_itl_ms_last"] > 0.0, prom
        endpoints_verified["GET /metrics"] = True
        print(
            f"[PASS] GET /metrics -> reqs={int(prom['northstar_requests_total'])} "
            f"toks={int(prom['northstar_tokens_generated_total'])} "
            f"kernel_ms_sum={prom['northstar_kernel_ms_sum']:.3f}"
        )

        report = {
            "schema": "northstar_server_e2e_leaderboard.v1",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "server_version": health["version"],
            "silicon_class": SILICON_CLASS,
            "measured_on_silicon": True,
            "threads": health["threads"],
            "kernel_dim": health["dim"],
            "endpoints_verified": endpoints_verified,
            "silicon_receipt_live_verification": ver,
            "non_streaming_verified": non_stream_results,
            "streaming_sse_benchmark_5req_16tok": {
                "northstar-q8-avx2": q8_summary,
                "northstar-q4-avx2": q4_summary,
            },
            "prometheus_metrics_snapshot": prom,
            "all_tests_passed": True,
        }
        OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"[PASS] Wrote verified leaderboard -> {OUTPUT_PATH}")
        return report
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)
        assert not thread.is_alive(), "Server thread did not shut down cleanly"
        print("[PASS] Server shut down cleanly.")


if __name__ == "__main__":
    run_e2e_suite()
    sys.exit(0)
