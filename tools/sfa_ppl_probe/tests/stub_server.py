"""Loopback-only dry-run service: no model, hardware or inference."""

import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import sfa_case
from layerlab.policy import TOKEN_POLICIES, layer_route, make_case
from layerlab.runtime import write_json

case = make_case(sfa_case.PROFILE)
for rank in range(16):
    write_json(
        Path.cwd().parent / "audit" / f"bound-{rank}.json",
        {
            "profile": case["name"],
            "rank": rank,
            "step": "bound",
            "sfa_sha": sfa_case.SFA_SHA,
            "layers": [
                {
                    "layer": i,
                    "sfa": layer_route(case["name"], i),
                    "li": "int8" if i in case["li_int8"] else "bf16",
                }
                for i in range(78)
            ],
        },
    )


class Handler(BaseHTTPRequestHandler):
    def send(self, response):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(response).encode())

    def do_GET(self):
        self.send({"data": [{"id": "glm51-" + case["name"]}]})

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if case["name"] in TOKEN_POLICIES:
            root = Path.cwd().parent
            plan = json.loads((root / "active.json").read_text())
            for rank in range(16):
                write_json(root / f"mask-{rank}.json", {"request": plan["request"]})
        n = len(request["prompt"])
        value = {"bf16": -1.0, "fake": -2.0, "real": -3.0, "mix-tq4": -3.0, "c8": -1.0}.get(case["name"], -2.0)
        records = [None] + [{str(i): {"logprob": value, "rank": 1}} for i in request["prompt"][1:]]
        self.send({"usage": {"prompt_tokens": n}, "choices": [{"prompt_logprobs": records}]})


HTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
