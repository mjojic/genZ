"""One durable cache entry per exact model request, including partial runs."""
import hashlib
import json
import os
from pathlib import Path
import tempfile

from filelock import FileLock


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False).encode("utf-8")).hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


class CachedLLM:
    def __init__(self, directory, model, *, offline=False, transport=None,
                 backend="openai", max_completion_tokens=4096):
        self.directory = Path(directory)
        self.model = model
        self.offline = offline
        self.transport = transport
        self.backend = backend
        self.max_tokens = max_completion_tokens
        self.directory.mkdir(parents=True, exist_ok=True)

    def json(self, prompt, validate):
        request = {
            "model": self.model, "backend": self.backend,
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {"type": "json_object"},
            "max_completion_tokens": self.max_tokens,
        }
        key = fingerprint(request)
        path = self.directory / f"{key}.json"
        with FileLock(str(path) + ".lock"):
            if path.exists():
                entry = json.loads(path.read_text(encoding="utf-8"))
                if entry["request"] != request:
                    raise ValueError(f"Cache request mismatch: {path}")
                validate(entry["response"])
                return entry["response"]
            if self.offline:
                raise FileNotFoundError(f"Offline cache miss for {self.model}: {key}")
            if self.transport is None:
                from openai import OpenAI
                if os.environ.get("OPENAI_BASE_URL"):
                    raise ValueError("For a custom API URL, supply a transport and a distinct backend "
                                     "name so its responses cannot mix with the OpenAI cache.")
                # Disable SDK retries: ambiguous network failures may otherwise repeat paid calls.
                client = OpenAI(max_retries=0, timeout=180)
                if self.backend != "openai":
                    raise ValueError("Custom backends require an explicit transport.")
                kwargs = {k: v for k, v in request.items() if k != "backend"}
                result = client.chat.completions.create(**kwargs)
                choice = result.choices[0]
                if choice.finish_reason != "stop" or choice.message.refusal:
                    raise RuntimeError(f"LLM did not complete normally: {choice.finish_reason}; "
                                       f"refusal={choice.message.refusal}")
                raw = choice.message.content
            else:
                raw = self.transport(request)
            if not isinstance(raw, str):
                raise ValueError("LLM response must contain JSON text.")
            try:
                response = json.loads(raw)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON from {self.model}; request {key}") from e
            validate(response)
            save_json(path, {"request": request, "response": response})
            return response
