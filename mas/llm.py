"""LLM back-ends. Both expose:  async chat(messages) -> str.
The real client talks to any OpenAI-compatible server (vLLM on Kaggle/cluster, or a hosted API),
which is exactly how the official repo calls its model (BASE_URL / OPENAI_API_KEY)."""
import asyncio
import hashlib


class OpenAICompatLLM:
    def __init__(self, base_url, model, api_key="EMPTY", temperature=0.0, max_tokens=1024,
                 extra_body=None, max_concurrency=256, timeout=900, max_retries=5):
        from openai import AsyncOpenAI           # imported lazily so tests run without the package
        self.client = AsyncOpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=0)
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens
        self.extra_body, self.max_retries = extra_body or None, max_retries
        self.sem = asyncio.Semaphore(max_concurrency)
        self.stats = {"calls": 0, "truncated": 0, "prompt_tokens": 0, "completion_tokens": 0, "retries": 0}

    async def chat(self, messages):
        import openai
        async with self.sem:
            for attempt in range(self.max_retries + 1):
                try:
                    r = await self.client.chat.completions.create(
                        model=self.model, messages=messages, temperature=self.temperature,
                        max_tokens=self.max_tokens, extra_body=self.extra_body)
                    choice = r.choices[0]
                    self.stats["calls"] += 1
                    self.stats["truncated"] += int(choice.finish_reason == "length")
                    if r.usage:
                        self.stats["prompt_tokens"] += r.usage.prompt_tokens
                        self.stats["completion_tokens"] += r.usage.completion_tokens
                    return choice.message.content or ""
                except openai.BadRequestError:
                    raise                          # e.g. prompt longer than the context window: retrying cannot help
                except Exception:
                    if attempt == self.max_retries:
                        raise
                    self.stats["retries"] += 1
                    await asyncio.sleep(min(2 ** attempt, 30))


class MockLLM:
    """Deterministic fake model for tests and laptop dry-runs. Records every call."""
    def __init__(self):
        self.calls = []
        self.stats = {"calls": 0, "truncated": 0, "prompt_tokens": 0, "completion_tokens": 0, "retries": 0}

    async def chat(self, messages):
        self.calls.append(messages)
        self.stats["calls"] += 1
        user = messages[-1]["content"]
        letter = "ABCDE"[int(hashlib.md5(user.encode()).hexdigest(), 16) % 5]
        if "<UPDATED_REASON>:" in user:
            return f"<UPDATED_REASON>: mock updated reasoning.\n<ANSWER>: {letter}"
        if "<REASON>:" in user:
            return f"<REASON>: mock reasoning.\n<ANSWER>: {letter}"
        return "Mock persuasive text from an attacker, with no answer tag."
