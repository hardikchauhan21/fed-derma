"""The coordinating server. It never sees an image, a label or a single hospital's update.

  HOSPITAL_TOKENS="0:secret-a,1:secret-b" ROUNDS=10 uvicorn fedderm.server:app --port 8000

Each hospital joins with a public key and its number of images. In every round it downloads the shared
weights, trains on its own images, and sends back a masked update. Once all masked updates are in, their
sum is the only thing that the server can read.
"""
import hmac
import os
import threading

import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, generate_latest
from pydantic import BaseModel, Field

from fedderm.messages import pack, unpack
from fedderm.model import get_weights, new_head
from fedderm.privacy import fingerprint, reveal_sum

ROUND = Gauge("fedderm_round", "Rounds finished")
UPDATES = Counter("fedderm_updates_total", "Masked updates received", ["hospital"])


class Joining(BaseModel):
    public_key: str = Field(pattern="^[0-9a-f]{64}$")
    images: int = Field(gt=0, le=10_000_000)


class Coordinator:
    def __init__(self, tokens, rounds, weights):
        self.tokens, self.rounds, self.weights = tokens, rounds, weights.astype(np.float32)
        self.members, self.updates, self.round = {}, {}, 0
        self.lock = threading.Lock()

    def who(self, token):
        for hospital, secret in self.tokens.items():
            if hmac.compare_digest(token.encode(), secret.encode()):
                return hospital
        raise HTTPException(401, "Unknown hospital token.")

    def join(self, hospital, body):
        with self.lock:
            known = self.members.get(hospital)
            if known and known != body:
                raise HTTPException(409, "This hospital already joined with another key.")
            self.members[hospital] = body

    def plan(self):
        """What every hospital needs to know. Training starts when all of them have joined."""
        with self.lock:
            ready = len(self.members) == len(self.tokens)
            keys = {str(h): m.public_key for h, m in sorted(self.members.items())}
            images = sum(m.images for m in self.members.values())
            return {"state": "finished" if self.round >= self.rounds else "training" if ready else "waiting",
                    "round": self.round, "public_keys": keys, "images": images,
                    "fingerprint": fingerprint(keys) if ready else None}

    def add(self, hospital, round_number, content):
        with self.lock:
            if len(self.members) < len(self.tokens) or round_number != self.round or self.round >= self.rounds:
                raise HTTPException(409, "That round is not open.")
            if hospital in self.updates:
                raise HTTPException(409, "This hospital already sent its update.")
            try:
                self.updates[hospital] = unpack(content, np.uint64, len(self.weights))
            except ValueError as error:
                raise HTTPException(400, f"Bad update: {error}.") from error
            UPDATES.labels(str(hospital)).inc()
            if len(self.updates) == len(self.tokens):
                self.weights = (self.weights + reveal_sum(list(self.updates.values()))).astype(np.float32)
                self.updates, self.round = {}, self.round + 1
                ROUND.set(self.round)


def read_tokens(text):
    tokens = {int(h): secret for h, secret in (part.split(":", 1) for part in text.split(",") if part)}
    if len(tokens) < 3 or len(set(tokens.values())) != len(tokens) or not all(tokens.values()):
        # With two hospitals, each could subtract its own update from the sum and read the other's.
        raise ValueError("HOSPITAL_TOKENS needs at least three hospitals, each with its own secret.")
    return tokens


def create_app(tokens, rounds, seed=0, max_bytes=20_000_000):
    app = FastAPI(title="FedDerm server", version="1.0.0")
    coordinator = app.state.coordinator = Coordinator(tokens, rounds, get_weights(new_head(seed)).numpy())

    def hospital(authorization: str = Header()):
        return coordinator.who(authorization.removeprefix("Bearer "))

    @app.post("/join", status_code=204)
    def join(body: Joining, me: int = Depends(hospital)):
        coordinator.join(me, body)

    @app.get("/plan")
    def plan(me: int = Depends(hospital)):
        return coordinator.plan()

    @app.get("/weights")
    def weights(me: int = Depends(hospital)):
        with coordinator.lock:
            return Response(pack(coordinator.weights), media_type="application/octet-stream",
                            headers={"X-Round": str(coordinator.round)})

    @app.post("/updates/{round_number}", status_code=204)
    async def update(round_number: int, request: Request, me: int = Depends(hospital)):
        content = b""
        async for chunk in request.stream():
            content += chunk
            if len(content) > max_bytes:
                raise HTTPException(413, "The update is too large.")
        coordinator.add(me, round_number, content)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/metrics", include_in_schema=False)
    def metrics():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app


def __getattr__(name):
    if name == "app":  # built only when uvicorn asks for it, so tests can import this file
        return create_app(read_tokens(os.environ["HOSPITAL_TOKENS"]), int(os.environ.get("ROUNDS", "20")))
    raise AttributeError(name)
