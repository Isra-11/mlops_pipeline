"""Récepteur de webhook GitHub : déclenche un déploiement Prefect."""

import hashlib
import hmac
import os

from fastapi import FastAPI, HTTPException, Request
from prefect.deployments import run_deployment

BRANCH = os.environ.get("WEBHOOK_BRANCH", "refs/heads/main")
DEPLOYMENT = os.environ.get("WEBHOOK_DEPLOYMENT", "code/ml-pipeline-code")

app = FastAPI()


def is_valid_signature(secret, body, signature):
    """Vérifie la signature X-Hub-Signature-256 envoyée par GitHub."""
    if not secret or not signature:
        return False
    expected = "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature)


@app.post("/webhook")
async def webhook(request: Request):
    """Reçoit l'événement GitHub, le vérifie et lance le déploiement."""
    body = await request.body()
    secret = os.environ.get("WEBHOOK_SECRET", "")
    signature = request.headers.get("X-Hub-Signature-256", "")
    if not is_valid_signature(secret, body, signature):
        raise HTTPException(status_code=401, detail="Signature invalide")

    event = request.headers.get("X-GitHub-Event", "")
    if event == "ping":
        return {"status": "pong"}
    if event != "push":
        return {"status": "ignoré", "raison": f"événement {event}"}

    payload = await request.json()
    if payload.get("ref") != BRANCH:
        return {"status": "ignoré", "raison": f"branche {payload.get('ref')}"}

    flow_run = await run_deployment(name=DEPLOYMENT, timeout=0)
    return {"status": "lancé", "deployment": DEPLOYMENT, "flow_run": str(flow_run.id)}
