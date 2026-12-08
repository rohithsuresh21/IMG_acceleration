"""Serves the web studio and the generation API. Needs an NVIDIA GPU."""
import base64
import io
import threading
import time

import uvicorn
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from LLM_pipeline import smart_generate
from model_loading import GenerationSession, model_id

app = FastAPI()
session = None
lock = threading.Lock()


class Prompt(BaseModel):
    prompt: str


@app.post("/generate")
def generate(body: Prompt):
    global session
    with lock:
        session = session or GenerationSession(model_id)
        start = time.time()
        image, enhanced = smart_generate(body.prompt, session)
        out = io.BytesIO()
        image.save(out, format="PNG")
        return {"image": base64.b64encode(out.getvalue()).decode(), "prompt": enhanced, "seconds": round(time.time() - start, 2)}


@app.post("/reset")
def reset():
    with lock:
        if session:
            session.reset()
    return {"ok": True}


app.mount("/", StaticFiles(directory="web", html=True))

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
