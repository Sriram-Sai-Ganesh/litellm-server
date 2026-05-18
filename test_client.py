#!/usr/bin/env python3

import os

from openai import OpenAI

base_url = os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:18003/v1")
api_key = os.environ["LITELLM_MASTER_KEY"]
model = os.environ.get("MODEL", "qwen-2.5-3b-ins")

client = OpenAI(
    base_url=base_url,
    api_key=api_key,
)

resp = client.chat.completions.create(
    model=model,
    messages=[
        {"role": "system", "content": "You are a concise assistant."},
        {"role": "user", "content": "Say hello and tell me what model alias I used."},
    ],
)

print(resp.choices[0].message.content)
