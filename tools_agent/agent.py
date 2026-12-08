import argparse
import json
import re
from serve.inference import Generator
from tools_agent.tools import execute

SYSTEM = '''You are a careful assistant with tools. To call one, emit only JSON between tool tags:
<|tool|>{"name":"calculator|search|code","arguments":{...}}<|eos|>
Use tool results, never invent them. Give a normal answer when no tool is needed.'''


def run_agent(gen, prompt, max_rounds=5):
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
    for _ in range(max_rounds):
        answer = gen.chat(messages, max_new_tokens=384); match = re.search(r"\{.*\}", answer, re.S)
        if not match: return answer
        try: call = json.loads(match.group()); result = execute(call)
        except Exception as exc: result = {"error": str(exc)}
        messages.extend([{"role": "assistant", "content": answer}, {"role": "tool_result", "content": json.dumps(result)}])
    return "I could not complete the tool workflow within the allowed rounds."


def main():
    p = argparse.ArgumentParser(); p.add_argument("--config", required=True); p.add_argument("--checkpoint", required=True); p.add_argument("--tokenizer", required=True); p.add_argument("--prompt", required=True); args = p.parse_args()
    print(run_agent(Generator(args.config, args.checkpoint, args.tokenizer), args.prompt))


if __name__ == "__main__": main()
