import argparse
import json
import os
from pathlib import Path
import requests
from serve.inference import Generator


def remote_answer(url, model, prompt, api_key):
    r = requests.post(url.rstrip("/") + "/v1/chat/completions", headers={"Authorization": f"Bearer {api_key}"}, json={"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0}, timeout=120)
    r.raise_for_status(); return r.json()["choices"][0]["message"]["content"]


def main():
    p=argparse.ArgumentParser();p.add_argument("--config",required=True);p.add_argument("--checkpoint",required=True);p.add_argument("--tokenizer",required=True);p.add_argument("--prompts",required=True,help="JSONL with a prompt field");p.add_argument("--other-url",required=True);p.add_argument("--other-model",required=True);p.add_argument("--api-key-env",default="OPENAI_API_KEY");p.add_argument("--output",default="artifacts/eval/comparison.jsonl");a=p.parse_args()
    gen=Generator(a.config,a.checkpoint,a.tokenizer);out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);key=os.environ.get(a.api_key_env,"")
    with open(a.prompts,encoding="utf-8") as src,out.open("w",encoding="utf-8") as dst:
        for line in src:
            prompt=json.loads(line)["prompt"];local=gen.chat([{"role":"user","content":prompt}],temperature=0,max_new_tokens=256);other=remote_answer(a.other_url,a.other_model,prompt,key);dst.write(json.dumps({"prompt":prompt,"local":local,"other":other},ensure_ascii=False)+"\n")


if __name__=="__main__":main()
