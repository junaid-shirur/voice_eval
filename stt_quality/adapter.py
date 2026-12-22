"""Grid transcription adapter for the Juspay STT quality eval.

The endpoint is the OpenAI-compatible audio route exposed by Grid:

    POST https://grid.ai.juspay.net/v1/audio/transcriptions
    Authorization: Bearer <GRID_AI_API>
    model=openai/juspay_stt_alpha_v1
    language=<iso>
    response_format=verbose_json
    file=@clip.wav

The dashboard passes the Grid key as the optional first argument to run.sh;
run.sh exports it as GRID_AI_API.  The key is never logged here.
"""
from __future__ import annotations

import os
import threading
import time
from typing import Optional

import requests

DEFAULT_BASE_URL = "https://grid.ai.juspay.net/v1"
DEFAULT_MODEL = "openai/juspay_stt_alpha_v1"


class TranscriptionError(RuntimeError):
    """A single clip failed but the run can continue."""


class FatalTranscriptionError(TranscriptionError):
    """Auth/route/model problem: stop the whole run."""


class GridTranscriptionAdapter:
    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        model: str = DEFAULT_MODEL,
        api_key: Optional[str] = None,
        *,
        max_retries: int = 5,
        timeout: tuple[float, float] = (15.0, 180.0),
    ) -> None:
        self.base_url = (base_url or DEFAULT_BASE_URL).rstrip("/")
        self.model = model or DEFAULT_MODEL
        self.api_key = api_key or os.environ.get("GRID_AI_API", "")
        if not self.api_key:
            raise FatalTranscriptionError("GRID_AI_API is empty; no Grid key was supplied")
        self.max_retries = max(0, int(max_retries))
        self.timeout = timeout
        self._local = threading.local()

    def _session(self) -> requests.Session:
        session = getattr(self._local, "session", None)
        if session is None:
            session = requests.Session()
            session.headers.update(
                {
                    "Authorization": f"Bearer {self.api_key}",
                    "Accept": "application/json",
                    "User-Agent": "juspay-stt-quality-eval/1.0",
                }
            )
            self._local.session = session
        return session

    def _sleep_for_retry(self, attempt: int, response: Optional[requests.Response]) -> None:
        retry_after = None
        if response is not None:
            raw = response.headers.get("Retry-After")
            if raw:
                try:
                    retry_after = float(raw)
                except ValueError:
                    retry_after = None
        delay = retry_after if retry_after is not None else min(2 ** attempt, 30)
        time.sleep(max(0.0, min(delay, 60.0)))

    def transcribe(self, audio_path: str, language: str) -> str:
        url = f"{self.base_url}/audio/transcriptions"
        last_error: Optional[Exception] = None

        for attempt in range(self.max_retries + 1):
            try:
                with open(audio_path, "rb") as audio:
                    files = {
                        "file": (
                            os.path.basename(audio_path),
                            audio,
                            "audio/wav",
                        )
                    }
                    data = {
                        "model": self.model,
                        "response_format": "verbose_json",
                    }
                    if language:
                        data["language"] = language
                    response = self._session().post(
                        url,
                        files=files,
                        data=data,
                        timeout=self.timeout,
                    )
            except (requests.Timeout, requests.ConnectionError) as exc:
                last_error = exc
                if attempt < self.max_retries:
                    self._sleep_for_retry(attempt, None)
                    continue
                raise TranscriptionError(f"network error after retries: {exc}") from exc

            if response.status_code == 200:
                try:
                    body = response.json()
                except ValueError as exc:
                    raise TranscriptionError(
                        f"non-JSON 200 response: {response.text[:300]}"
                    ) from exc
                text = body.get("text")
                if not isinstance(text, str) or not text.strip():
                    raise TranscriptionError("Grid returned an empty transcript")
                return text.strip()

            body = response.text[:500].replace("\n", " ")
            if response.status_code in (401, 403, 404):
                raise FatalTranscriptionError(
                    f"Grid rejected the request (HTTP {response.status_code}): {body}"
                )
            if response.status_code == 413:
                raise TranscriptionError(f"audio too large (HTTP 413): {body}")
            if response.status_code == 429 or 500 <= response.status_code < 600:
                last_error = TranscriptionError(
                    f"HTTP {response.status_code}: {body}"
                )
                if attempt < self.max_retries:
                    self._sleep_for_retry(attempt, response)
                    continue
                raise last_error
            # 400 and other 4xx are clip-level problems; retrying usually does not help.
            raise TranscriptionError(f"HTTP {response.status_code}: {body}")

        raise TranscriptionError(f"request failed: {last_error}")
