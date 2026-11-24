"""TypeSafe Jev API backend (hosted comparator).

Follows https://docs.typesafe.ai/api and https://docs.typesafe.ai/images
(read 2026-10-18):

* POST https://api.typesafe.ai/v1/systemone, `Authorization: Bearer <key>`
* images need the `TypeSafe-Danger-Zone-Images: true` header (images are a
  "dreamer-ready" feature; format and accuracy can change between releases)
* each image is listed once in `assets` under a reference string, and the
  reference is written where the image belongs (here: in the `state`)
* images: PNG/JPEG, 280..1568 px per side
* each class question is a `noul` question; the answer's `noul` field is the
  probability of yes

Matched inputs: the API receives the same contact-sheet image, the same
shared-context text (as `state.context`) and the same question texts as the
local backend. The only addition is a short instruction suffix pointing at the
`contact_sheet` state field, as the docs recommend for structured state.
"""
from __future__ import annotations

import concurrent.futures as cf
import io
import json
import random
import threading
import time
import uuid
from typing import Sequence

import numpy as np

from ..config import resolve_path
from ..credentials import Secret, load_api_key
from .base import DecisionBackend, DecisionRequest, DecisionResult

RETRY_STATUS = {429, 500, 502, 503, 504, 529}


class JevAPIError(RuntimeError):
    pass


class BudgetExceeded(JevAPIError):
    """Raised before a request that could take total spending past `api.budget_usd`."""


class JevAPIBackend(DecisionBackend):
    name = "jev_api"

    def __init__(self, cfg: dict, session=None, require_key: bool = True):
        self.cfg = cfg
        self.endpoint = cfg.get("endpoint", "https://api.typesafe.ai/v1/systemone")
        self.model = cfg.get("model", "jev-1.13.0")
        self.transport = cfg.get("transport", "multipart")
        self.image_format = cfg.get("image_format", "jpg").lower()
        self.jpeg_quality = int(cfg.get("jpeg_quality", 90))
        self.state_key = cfg.get("state_image_key", "contact_sheet")
        self.suffix = cfg.get("instruction_suffix", "")
        self.timeout = float(cfg.get("timeout_s", 60))
        self.max_retries = int(cfg.get("max_retries", 6))
        self.backoff = float(cfg.get("backoff_s", 1.0))
        self.max_conc = int(cfg.get("max_concurrency", 4))
        self.long_context = bool(cfg.get("long_context", False))
        self.price_per_mtok = float(cfg.get("price_per_mtok", 0.042))
        self._key: Secret | None = None
        if require_key:
            self._key = load_api_key(cfg.get("env_var", "TYPESAFE_API_KEY"), cfg.get("key_file"))
        self._session = session
        self._lock = threading.Lock()
        self._tokens_in = 0
        self._tokens_out = 0
        self._n_requests = 0
        self._models_seen: set[str] = set()
        # spending cap shared by every process via a small ledger file
        self.budget = cfg.get("budget_usd")
        # unit tests build the backend without a ledger, so fake requests never reach the real file
        ledger = cfg.get("spend_ledger") or ("runs/api_spend.json" if self.budget is not None else None)
        self.ledger_path = resolve_path(ledger) if ledger else None
        self._max_req_cost = 0.0

    # ------------------------------------------------------------------ #
    def describe(self) -> dict:
        return {"name": self.name, "model": self.model, "image_format": self.image_format,
                "jpeg_quality": self.jpeg_quality, "instruction_suffix": self.suffix,
                "state_image_key": self.state_key}

    def stats(self) -> dict:
        return {"requests": self._n_requests, "input_tokens": self._tokens_in,
                "output_tokens": self._tokens_out,
                "est_cost_usd": round(self._tokens_in / 1e6 * self.price_per_mtok, 4),
                "models_answered": sorted(self._models_seen)}

    # ------------------------------------------------------------------ #
    def _ledger(self, add: dict | None = None) -> dict:
        """Read (and optionally add to) the cumulative spend ledger.

        A separate lock file serialises all threads and processes, and the
        ledger itself is replaced atomically, so a reader never sees a partly
        written file. (An earlier version unlocked before its buffered write
        reached the file; a concurrent reader then saw an empty ledger.)
        """
        import fcntl
        import os
        empty = {"requests": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "usage_missing": 0}
        if self.ledger_path is None:
            return empty
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.ledger_path.with_name(self.ledger_path.name + ".lock"), "a") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            try:
                if self.ledger_path.exists():
                    with open(self.ledger_path, encoding="utf-8") as fh:
                        led = json.load(fh)
                else:
                    led = dict(empty)
                if add:
                    for k, v in add.items():
                        led[k] = led.get(k, 0) + v
                    tmp = self.ledger_path.with_name(f"{self.ledger_path.name}.{os.getpid()}.tmp")
                    with open(tmp, "w", encoding="utf-8") as fh:
                        fh.write(json.dumps(led, indent=1))
                        fh.flush()
                        os.fsync(fh.fileno())
                    os.replace(tmp, self.ledger_path)
            finally:
                fcntl.flock(lk, fcntl.LOCK_UN)
        return led

    def _check_budget(self) -> None:
        if self.budget is None:
            return
        led = self._ledger()
        if led.get("usage_missing", 0):
            raise BudgetExceeded("a response carried no usage.input_tokens, so spending cannot be tracked; "
                                 "refusing further requests under a budget")
        # leave room for the requests that may be in flight concurrently
        reserve = max(self._max_req_cost, 1e-4) * max(self.max_conc, 1)
        if led["cost_usd"] + reserve > float(self.budget):
            raise BudgetExceeded(f"API budget reached: ${led['cost_usd']:.4f} spent of ${float(self.budget):.2f} "
                                 f"(ledger {self.ledger_path})")

    def _http(self):
        if self._session is None:
            import requests
            self._session = requests.Session()
        return self._session

    # ------------------------------------------------------------------ #
    def encode_image(self, image) -> tuple[bytes, str]:
        w, h = image.size
        if not (280 <= w <= 1568 and 280 <= h <= 1568):
            raise ValueError(f"contact sheet {w}x{h} is outside the API's 280..1568 px limits; "
                             "adjust contact_sheet.min_side/max_side")
        buf = io.BytesIO()
        if self.image_format == "png":
            image.convert("RGB").save(buf, "PNG")
            return buf.getvalue(), "png"
        image.convert("RGB").save(buf, "JPEG", quality=self.jpeg_quality, progressive=False)
        return buf.getvalue(), "jpg"

    def build_body(self, req: DecisionRequest, image_bytes: bytes, fmt: str) -> tuple[dict, str]:
        """JSON request body and the asset reference used for the image."""
        ref = f"img-{uuid.uuid4()}"
        state = {"context": req.shared_context, self.state_key: ref}
        questions = {}
        for q in req.questions:
            text = q.text + (self.suffix if self.suffix else "")
            questions[q.qid] = {"type": "noul", "instructions": text}
        if self.transport == "base64":
            import base64
            asset = {"type": "image", "format": fmt,
                     "data_base64": base64.b64encode(image_bytes).decode("ascii")}
        else:
            asset = {"type": "image", "part": "contact-sheet"}
        body = {"model": self.model, "state": state, "assets": {ref: asset}, "questions": questions}
        return body, ref

    def headers(self) -> dict:
        h = {"TypeSafe-Danger-Zone-Images": "true"}
        if self._key is not None:
            h["Authorization"] = f"Bearer {self._key.reveal()}"
        if self.long_context:
            h["TypeSafe-Danger-Zone-Long-Context"] = "true"
        return h

    def _post(self, body: dict, image_bytes: bytes, fmt: str):
        http = self._http()
        if self.transport == "base64":
            return http.post(self.endpoint, headers={**self.headers(), "Content-Type": "application/json"},
                             data=json.dumps(body), timeout=self.timeout)
        mime = "image/png" if fmt == "png" else "image/jpeg"
        files = [("request", (None, json.dumps(body), "application/json")),
                 ("contact-sheet", (f"sheet.{fmt}", image_bytes, mime))]
        return http.post(self.endpoint, headers=self.headers(), files=files, timeout=self.timeout)

    def score(self, req: DecisionRequest) -> DecisionResult:
        if self._key is None:
            raise JevAPIError("backend was created without an API key")
        image_bytes, fmt = self.encode_image(req.image)
        body, _ = self.build_body(req, image_bytes, fmt)
        self._check_budget()
        t0 = time.perf_counter()
        resp_json = None
        for attempt in range(self.max_retries + 1):
            try:
                r = self._post(body, image_bytes, fmt)
            except Exception as e:  # connection errors, timeouts
                if attempt >= self.max_retries:
                    raise JevAPIError(f"request {req.request_id} failed: {type(e).__name__}") from None
                self._sleep(attempt, None)
                continue
            if r.status_code == 200:
                resp_json = r.json()
                break
            if r.status_code in RETRY_STATUS and attempt < self.max_retries:
                self._sleep(attempt, r.headers.get("retry-after"))
                continue
            raise JevAPIError(f"request {req.request_id}: HTTP {r.status_code}: {_safe_text(r)}")
        dt = time.perf_counter() - t0
        # record spending first, even if the answers turn out to be unusable
        usage = resp_json.get("usage", {}) or {}
        tin, tout = int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))
        cost = tin / 1e6 * self.price_per_mtok
        self._max_req_cost = max(self._max_req_cost, cost)
        self._ledger({"requests": 1, "input_tokens": tin, "output_tokens": tout, "cost_usd": cost,
                      "usage_missing": int(tin == 0)})
        answers = resp_json.get("answers", {})
        p = np.full(len(req.questions), np.nan, np.float32)
        for i, q in enumerate(req.questions):
            a = answers.get(q.qid)
            if a is None or "noul" not in a:
                raise JevAPIError(f"request {req.request_id}: no noul answer for {q.qid}")
            p[i] = float(a["noul"])
        with self._lock:
            self._n_requests += 1
            self._tokens_in += int(usage.get("input_tokens", 0))
            self._tokens_out += int(usage.get("output_tokens", 0))
            if resp_json.get("model"):
                self._models_seen.add(resp_json["model"])
        return DecisionResult(req.request_id, p, latency_s=dt,
                              extra={"model": resp_json.get("model"), "usage": usage})

    def score_many(self, reqs: Sequence[DecisionRequest]) -> list[DecisionResult]:
        if self.max_conc <= 1 or len(reqs) <= 1:
            return [self.score(r) for r in reqs]
        with cf.ThreadPoolExecutor(self.max_conc) as ex:
            return list(ex.map(self.score, reqs))

    def _sleep(self, attempt: int, retry_after: str | None) -> None:
        try:
            wait = float(retry_after) if retry_after else None
        except ValueError:
            wait = None
        if wait is None:
            wait = self.backoff * (2 ** attempt) * (0.5 + random.random())
        time.sleep(min(wait, 60.0))


def _safe_text(r) -> str:
    try:
        return r.text[:300]
    except Exception:
        return "<unreadable body>"
