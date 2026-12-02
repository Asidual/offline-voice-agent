import json
import sys
import textwrap
from pathlib import Path

import httpx
import pytest

from ova.config import LLMCfg
from ova.engines.llm import LlamaClient, LlamaError, LlamaServer, LLMDone, TextDelta

LLMCFG = LLMCfg(
    server_binary=Path("llama-server.exe"),
    model_path=Path("model.gguf"),
    port=8080,
    ctx=4096,
    n_gpu_layers=99,
    temperature=0.2,
    seed=42,
    max_tokens=200,
    first_token_budget_ms=1500,
)

TIMINGS = {
    "prompt_n": 50,
    "predicted_n": 20,
    "prompt_per_second": 900.0,
    "predicted_per_second": 40.0,
}


def sse(*chunks: dict) -> str:
    return "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"


def delta(text: str) -> dict:
    return {"choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}]}


BODY = sse(
    {"choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]},
    delta('{"in_scope":'),
    delta('true,"call":null,"say":"Hi."'),
    delta(',"remember":null}'),
    {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "timings": TIMINGS},
)
FULL_TEXT = '{"in_scope":true,"call":null,"say":"Hi.","remember":null}'


def sse_transport(body: str, status: int = 200, seen: list | None = None) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        return httpx.Response(
            status, content=body.encode(), headers={"content-type": "text/event-stream"}
        )

    return httpx.MockTransport(handler)


async def test_stream_yields_deltas_then_done():
    seen: list[httpx.Request] = []
    c = LlamaClient("http://127.0.0.1:8080", LLMCFG, transport=sse_transport(BODY, seen=seen))
    evs = [e async for e in c.stream([{"role": "user", "content": "hi"}], grammar='root ::= "x"')]
    await c.aclose()
    text = "".join(e.text for e in evs if isinstance(e, TextDelta))
    assert text == FULL_TEXT
    assert evs[-1] == LLMDone(50, 20, 900.0, 40.0)
    assert sum(isinstance(e, LLMDone) for e in evs) == 1
    assert seen[0].url.path == "/v1/chat/completions"
    sent = json.loads(seen[0].content)
    assert sent["chat_template_kwargs"] == {"enable_thinking": False}
    assert sent["stream"] is True and sent["seed"] == 42
    assert sent["grammar"] == 'root ::= "x"' and sent["temperature"] == 0.2
    assert sent["max_tokens"] == 200
    assert sent["messages"] == [{"role": "user", "content": "hi"}]


async def test_stream_non_200_raises_with_body():
    body = '{"error":{"message":"Failed to parse grammar","code":400}}'
    c = LlamaClient("http://127.0.0.1:8080", LLMCFG, transport=sse_transport(body, status=400))
    with pytest.raises(LlamaError, match="400") as exc:
        [e async for e in c.stream([{"role": "user", "content": "hi"}], grammar="bad")]
    assert "Failed to parse grammar" in str(exc.value)
    await c.aclose()


async def test_stream_without_timings_still_ends_with_done():
    body = sse(delta("{}"), {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
    c = LlamaClient("http://127.0.0.1:8080", LLMCFG, transport=sse_transport(body))
    evs = [e async for e in c.stream([{"role": "user", "content": "hi"}], grammar='root ::= "x"')]
    await c.aclose()
    assert evs == [TextDelta("{}"), LLMDone(None, None, None, None)]  # unknown, not zero


def test_count_tokens_posts_to_tokenize():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"tokens": [1, 2, 3]})

    c = LlamaClient("http://127.0.0.1:8080", LLMCFG)
    c._sync.close()
    c._sync = httpx.Client(base_url="http://127.0.0.1:8080", transport=httpx.MockTransport(handler))
    assert c.count_tokens("hello world") == 3
    assert seen[0].url.path == "/tokenize" and json.loads(seen[0].content) == {
        "content": "hello world"
    }
    c._sync.close()


async def test_clients_ignore_system_proxies(monkeypatch):
    # The runtime is offline: a proxy from the environment or the Windows registry must never
    # see the 127.0.0.1 traffic (prompts, transcripts, memory).
    monkeypatch.setenv("HTTP_PROXY", "http://10.0.0.1:3128")
    monkeypatch.setenv("ALL_PROXY", "http://10.0.0.1:3128")
    c = LlamaClient("http://127.0.0.1:8080", LLMCFG)
    try:
        assert c._http.trust_env is False and c._sync.trust_env is False
        assert not c._http._mounts and not c._sync._mounts  # no proxy transports were set up
    finally:
        await c.aclose()


def test_health_check_ignores_system_proxies(monkeypatch):
    calls: list[dict] = []

    def fake_get(url, **kw):
        calls.append(kw)
        return httpx.Response(200)

    monkeypatch.setattr(httpx, "get", fake_get)
    assert LlamaServer._health_ok("http://127.0.0.1:8080/health")
    assert calls[0]["trust_env"] is False


def test_server_command_is_localhost_only_and_uses_config():
    cmd = LlamaServer(LLMCFG).command()
    assert cmd[0] == str(LLMCFG.server_binary)
    assert cmd[cmd.index("--host") + 1] == "127.0.0.1"
    assert cmd[cmd.index("-m") + 1] == str(LLMCFG.model_path)
    assert cmd[cmd.index("--port") + 1] == "8080" and cmd[cmd.index("-c") + 1] == "4096"
    assert cmd[cmd.index("-ngl") + 1] == "99"
    assert "-dev" not in cmd  # llama.cpp picks its devices unless the config names them


def test_server_command_passes_device_list():
    # `-ngl 0` alone still lets a GPU build offload large prompt batches (op offload) to the
    # GPU; `-dev none` keeps llama-server on the CPU.
    cmd = LlamaServer(LLMCFG.model_copy(update={"n_gpu_layers": 0, "device": "none"})).command()
    assert cmd[cmd.index("-dev") + 1] == "none"


FAKE_SERVER = textwrap.dedent(
    """
    import sys
    from http.server import BaseHTTPRequestHandler, HTTPServer

    port = int(sys.argv[sys.argv.index("--port") + 1])

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, *a):
            pass

    print("fake server listening", flush=True)
    HTTPServer(("127.0.0.1", port), H).serve_forever()
    """
)


def free_port() -> int:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def fake_cfg(module: str, port: int) -> LLMCfg:
    # `python -m <module> --port ...` stands in for `llama-server -m <model> --port ...`
    return LLMCFG.model_copy(
        update={"server_binary": Path(sys.executable), "model_path": Path(module), "port": port}
    )


def test_server_start_stop_idempotent_and_logs(tmp_path, monkeypatch):
    (tmp_path / "fake_llama_server.py").write_text(FAKE_SERVER, encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    server = LlamaServer(fake_cfg("fake_llama_server", free_port()), log_dir=tmp_path / "logs")
    with server:
        assert server.pid > 0
    server.stop()  # second stop is a no-op
    server.stop()
    logs = list((tmp_path / "logs").glob("llama-server-*.log"))
    assert len(logs) == 1 and "fake server listening" in logs[0].read_text(encoding="utf-8")


def test_server_start_returns_seconds(tmp_path, monkeypatch):
    (tmp_path / "fake_llama_server.py").write_text(FAKE_SERVER, encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    with LlamaServer(fake_cfg("fake_llama_server", free_port()), log_dir=tmp_path) as server:
        assert 0 < server.startup_s < 30


def test_server_early_exit_raises_with_log_tail(tmp_path):
    server = LlamaServer(fake_cfg("no_such_module_xyz", free_port()), log_dir=tmp_path)
    with pytest.raises(LlamaError, match="exited") as exc:
        server.start(timeout_s=20)
    assert "no_such_module_xyz" in str(exc.value)  # python's error text is in the log tail
    server.stop()


def test_server_health_timeout_raises_and_stops_process(tmp_path, monkeypatch):
    (tmp_path / "mute_server.py").write_text("import time\ntime.sleep(60)\n", encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    server = LlamaServer(fake_cfg("mute_server", free_port()), log_dir=tmp_path)
    with pytest.raises(LlamaError, match="did not become healthy"):
        server.start(timeout_s=1.5)
    assert server._proc is None  # the stuck process was stopped


def test_server_refuses_to_start_when_port_already_answers(tmp_path):
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from threading import Thread

    class Health(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args):
            pass

    stale = HTTPServer(("127.0.0.1", 0), Health)
    thread = Thread(target=stale.serve_forever, daemon=True)
    thread.start()
    port = stale.server_address[1]
    try:
        server = LlamaServer(fake_cfg("no_such_module_xyz", port), log_dir=tmp_path)
        with pytest.raises(LlamaError, match=f"port {port}.*already in use"):
            server.start(timeout_s=5)
        assert server.pid == 0 and not list(tmp_path.glob("*.log"))  # nothing was launched
    finally:
        stale.shutdown()
        stale.server_close()


def test_server_requires_process_alive_after_health_200(tmp_path, monkeypatch):
    server = LlamaServer(fake_cfg("no_such_module_xyz", free_port()), log_dir=tmp_path)

    def late_200(url):  # a foreign server answers only after our process is already gone
        server._proc.wait(timeout=20)
        return True

    monkeypatch.setattr(server, "_health_ok", late_200)
    with pytest.raises(LlamaError, match="exited early.*while /health answered"):
        server.start(timeout_s=20)
