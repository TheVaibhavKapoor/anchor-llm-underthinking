import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from anchor.cascade import Cascade, Endpoint, collect, fit_threshold


def test_fit_threshold_hits_rate_and_handles_unfinished():
    recs = [{"tokens": t, "finished": True} for t in range(100, 1100, 10)]   # 100 runs
    r = fit_threshold(recs, 0.2)
    assert abs(r["expected_rate"] - 0.2) <= 0.02
    recs2 = recs[:70] + [{"tokens": 4000, "finished": False}] * 30
    r2 = fit_threshold(recs2, 0.2)
    assert r2["threshold"] == 4000 and r2["note"]


def _server():
    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            prompt = body["messages"][0]["content"]
            need = 5000 if "hard" in prompt else 300          # tokens this model would think
            big = body["model"] == "big"
            used = min(need, body["max_tokens"])
            finish = "stop" if (big or need <= body["max_tokens"]) else "length"
            out = {"choices": [{"message": {"content": f"{body['model']} answer"}, "finish_reason": finish}],
                   "usage": {"completion_tokens": used}}
            self.send_response(200); self.end_headers(); self.wfile.write(json.dumps(out).encode())

        def log_message(self, *a):
            pass
    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_port}/v1"


def test_cascade_escalates_only_long_requests(tmp_path):
    srv, url = _server()
    small, big = Endpoint("small", url), Endpoint("big", url)
    p = tmp_path / "l.jsonl"
    assert collect(["easy 1", "easy 2", "hard 1"], small, 2000, str(p)) == 3
    assert collect(["easy 1", "easy 2", "hard 1"], small, 2000, str(p)) == 0     # resumes
    thr = fit_threshold([json.loads(l) for l in p.read_text().splitlines()], 0.3)["threshold"]
    cas = Cascade(small, big, thr)
    easy, hard = cas("easy question"), cas("hard question")
    assert not easy["escalated"] and easy["model"] == "small"
    assert hard["escalated"] and hard["model"] == "big" and hard["small_tokens"] == thr
    srv.shutdown()
