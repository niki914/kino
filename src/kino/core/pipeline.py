from __future__ import annotations

from collections.abc import Callable, Sequence

from kino.core.types import (
    ASREngine,
    AudioContext,
    AudioInterceptor,
    TextContext,
    TextInterceptor,
    TranscribeRequest,
    TranscriptResult,
)


def _compose(interceptors, terminal):
    """OkHttp onion: first interceptor is outermost; it may mutate or short-circuit by not calling next."""
    def run_at(index, ctx):
        if index >= len(interceptors):
            return terminal(ctx)
        return interceptors[index].intercept(ctx, lambda c: run_at(index + 1, c))

    return run_at


class AudioInterceptorChain:
    def __init__(
        self,
        interceptors: Sequence[AudioInterceptor] | None = None,
        terminal: Callable[[AudioContext], AudioContext] | None = None,
    ):
        self.interceptors = list(interceptors or [])
        self.terminal = terminal or (lambda ctx: ctx)

    def proceed(self, ctx: AudioContext) -> AudioContext:
        return _compose(self.interceptors, self.terminal)(0, ctx)

    __call__ = proceed


class TextInterceptorChain:
    def __init__(
        self,
        interceptors: Sequence[TextInterceptor] | None = None,
        terminal: Callable[[TextContext], TextContext] | None = None,
    ):
        self.interceptors = list(interceptors or [])
        self.terminal = terminal or (lambda ctx: ctx)

    def proceed(self, ctx: TextContext) -> TextContext:
        return _compose(self.interceptors, self.terminal)(0, ctx)

    __call__ = proceed


class ASRPipeline:
    def __init__(
        self,
        engine: ASREngine,
        audio_interceptors: list[AudioInterceptor] | None = None,
        text_interceptors: list[TextInterceptor] | None = None,
    ):
        self.engine = engine
        self.audio_interceptors = list(audio_interceptors or [])
        self.text_interceptors = list(text_interceptors or [])

    def run(self, req: TranscribeRequest) -> TranscriptResult:
        audio_ctx = AudioInterceptorChain(self.audio_interceptors).proceed(
            AudioContext(request=req)
        )
        result = self.engine.transcribe(audio_ctx.request)
        text_ctx = TextInterceptorChain(self.text_interceptors).proceed(
            TextContext(request=audio_ctx.request, result=result)
        )
        return text_ctx.result

    __call__ = run
