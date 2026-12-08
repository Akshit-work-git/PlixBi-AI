import argparse
import json
from pathlib import Path
from tokenizer import ChatTokenizer
from sft.chat import encode_chat_for_sft

EXAMPLES = [
 [{"role":"system","content":"Use tools when needed."},{"role":"user","content":"What is 817 * 43?"},{"role":"assistant","content":"<|tool|>{\"name\":\"calculator\",\"arguments\":{\"expression\":\"817*43\"}}<|eos|>"},{"role":"tool_result","content":"35131"},{"role":"assistant","content":"817 × 43 is 35,131."}],
 [{"role":"system","content":"Use tools when needed."},{"role":"user","content":"Search for the history of the transformer architecture."},{"role":"assistant","content":"<|tool|>{\"name\":\"search\",\"arguments\":{\"query\":\"Transformer deep learning architecture history\"}}<|eos|>"},{"role":"tool_result","content":"Search results returned relevant sources."},{"role":"assistant","content":"The Transformer was introduced in the 2017 paper Attention Is All You Need. Let me summarize the retrieved sources."}],
 [{"role":"system","content":"Use tools when needed."},{"role":"user","content":"Use Python to list the first ten squares."},{"role":"assistant","content":"<|tool|>{\"name\":\"code\",\"arguments\":{\"source\":\"print([i*i for i in range(10)])\"}}<|eos|>"},{"role":"tool_result","content":"{\"stdout\":\"[0, 1, 4, 9, 16, 25, 36, 49, 64, 81]\\n\",\"exit_code\":0}"},{"role":"assistant","content":"The first ten squares are 0, 1, 4, 9, 16, 25, 36, 49, 64, and 81."}],
]


def main():
    p=argparse.ArgumentParser();p.add_argument("--tokenizer",required=True);p.add_argument("--output",default="artifacts/sft/tools.jsonl");p.add_argument("--max-length",type=int,default=1024);a=p.parse_args();t=ChatTokenizer(a.tokenizer);o=Path(a.output);o.parent.mkdir(parents=True,exist_ok=True)
    with o.open("w") as f:
        for messages in EXAMPLES:
            ids,labels=encode_chat_for_sft(t,messages,a.max_length);f.write(json.dumps({"input_ids":ids,"labels":labels})+"\n")


if __name__=="__main__":main()
