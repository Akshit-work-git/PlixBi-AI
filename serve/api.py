import argparse
import json
import time
import uuid
from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import StreamingResponse, HTMLResponse
from pydantic import BaseModel, Field
from serve.inference import Generator

app = FastAPI(title="PlixBi API", description="Local intelligence, served privately.", version="1.0")
generator: Generator | None = None


class Message(BaseModel): role: str; content: str
class ChatRequest(BaseModel):
    model: str = "PlixBi"; messages: list[Message]; stream: bool = False; max_tokens: int = Field(256, ge=1, le=4096)
    temperature: float = Field(0.8, ge=0); top_p: float = Field(0.95, gt=0, le=1); top_k: int = Field(50, ge=0); repetition_penalty: float = Field(1.05, gt=0)


def chunk(request_id, model, delta, finish=None):
    return {"id": request_id, "object": "chat.completion.chunk", "created": int(time.time()), "model": model, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}


@app.post("/v1/chat/completions")
def completions(req: ChatRequest):
    if generator is None: raise RuntimeError("server model is not initialized")
    rid = "chatcmpl-" + uuid.uuid4().hex; messages = [m.model_dump() for m in req.messages]
    kwargs = dict(max_new_tokens=req.max_tokens, temperature=req.temperature, top_p=req.top_p, top_k=req.top_k, repetition_penalty=req.repetition_penalty)
    if req.stream:
        def events():
            yield "data: " + json.dumps(chunk(rid, req.model, {"role": "assistant"})) + "\n\n"
            for text in generator.stream_chat(messages, **kwargs): yield "data: " + json.dumps(chunk(rid, req.model, {"content": text})) + "\n\n"
            yield "data: " + json.dumps(chunk(rid, req.model, {}, "stop")) + "\n\n"; yield "data: [DONE]\n\n"
        return StreamingResponse(events(), media_type="text/event-stream")
    text = generator.chat(messages, **kwargs)
    from sft.chat import render_chat
    prompt_tokens = len(generator.tokenizer.encode(render_chat(messages, add_generation_prompt=True)))
    completion_tokens = len(generator.tokenizer.encode(text))
    return {"id": rid, "object": "chat.completion", "created": int(time.time()), "model": req.model, "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}], "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "total_tokens": prompt_tokens + completion_tokens}}


@app.get("/", response_class=HTMLResponse)
def index(): return (Path(__file__).parent / "static" / "index.html").read_text(encoding="utf-8")


def main():
    global generator
    p = argparse.ArgumentParser(); p.add_argument("--config", required=True); p.add_argument("--checkpoint", required=True); p.add_argument("--adapter"); p.add_argument("--tokenizer", required=True); p.add_argument("--host", default="127.0.0.1"); p.add_argument("--port", type=int, default=8000); args = p.parse_args()
    generator = Generator(args.config, args.checkpoint, args.tokenizer, adapter=args.adapter)
    import uvicorn; uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__": main()
