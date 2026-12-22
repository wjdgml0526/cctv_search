import json
from pathlib import Path

import pytest

from cctv.finder import sandbox
from cctv.finder.sandbox import Sandbox, available

pytestmark = pytest.mark.skipif(bool(available()), reason=f"격리 실행 불가: {available()}")

PROBE = r'''
import json, os, socket
r = {}
try:
    socket.create_connection(("1.1.1.1", 80), timeout=2); r["net"] = "open"
except OSError: r["net"] = "blocked"
r["env"] = sorted(os.environ)
r["repo"] = os.path.exists(%r)
r["data"] = open("/data/in.txt").read()
for p in ("/app/cctv/x", "/x", "/data/y"):
    try:
        open(p, "w"); r[p] = "written"
    except OSError: r[p] = "refused"
open("/tmp/t", "w").write("ok")
open("/work/result.json", "w").write(json.dumps(r))
print("hello")
'''


@pytest.fixture
def sb(tmp_path):
    return Sandbox(tmp_path / "code", mem_gb=2)


def test_isolation(sb, tmp_path):
    (tmp_path / "in.txt").write_text("데이터")
    run = sb.run(PROBE % str(sandbox.ROOT), {"/data/in.txt": tmp_path / "in.txt"}, timeout_s=60)
    assert run.exit == 0 and run.stdout.strip() == "hello" and not run.reused
    r = run.result
    assert r["net"] == "blocked" and r["repo"] is False and r["data"] == "데이터"
    assert not any("KEY" in k or "TOKEN" in k for k in r["env"])
    assert r["/app/cctv/x"] == r["/x"] == r["/data/y"] == "refused"
    assert not (sandbox.ROOT / "cctv" / "x").exists()
    again = sb.run(PROBE % str(sandbox.ROOT), {"/data/in.txt": tmp_path / "in.txt"}, timeout_s=60)
    assert again.reused and again.result == r


def test_errors_timeout_and_bad_result(sb):
    err = sb.run("raise SystemExit('망가짐')", {}, timeout_s=30)
    assert err.exit == 1 and "망가짐" in err.stderr and err.result is None
    t = sb.run("import time\nwhile True: time.sleep(1)", {}, timeout_s=2)
    assert t.timed_out and t.exit is None and t.seconds < 15
    bad = sb.run("open('/work/result.json','w').write('{x')", {}, timeout_s=30)
    assert bad.result is None and "JSON" in bad.result_error
    big = sb.run(f"open('/work/result.json','w').write('1' * {sandbox.RESULT_MAX + 10})", {}, timeout_s=30)
    assert big.result is None and "넘어" in big.result_error
    loud = sb.run("print('x' * 100000)", {}, timeout_s=30)
    assert len(loud.stdout) < sandbox.STDOUT_KEEP + 100


def test_memory_limit_kills(sb):
    m = sb.run("x = bytearray(3 * 1024**3)\nprint('ok')", {}, timeout_s=60)
    assert m.exit != 0 and "ok" not in m.stdout
    f = sb.run("open('/tmp/big', 'wb').write(b'0' * (3 * 1024**3))\nprint('ok')", {}, timeout_s=60)
    assert f.exit != 0 and "ok" not in f.stdout  # tmpfs도 메모리 한도에 든다


@pytest.mark.skipif(not Path("/dev/nvidia0").exists(), reason="GPU 없음")
def test_gpu_only_when_asked(sb):
    code = "import json, torch\nopen('/work/result.json','w').write(json.dumps(torch.cuda.is_available()))"
    assert sb.run(code, {}, timeout_s=120, gpu=False).result is False
    assert sb.run(code, {}, timeout_s=120, gpu=True).result is True


def test_result_is_saved_as_json(sb, tmp_path):
    sb.run("open('/work/result.json','w').write('[1, 2]')", {}, timeout_s=30)
    saved = list((tmp_path / "code").glob("*.json"))
    assert len(saved) == 1 and json.loads(saved[0].read_text())["result"] == [1, 2]
