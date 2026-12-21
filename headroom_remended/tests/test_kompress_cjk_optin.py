"""Opt-in CJK prose compression through TextCrusher."""

from __future__ import annotations

from headroom.transforms import kompress_compressor as kc
from headroom.transforms.content_router import (
    ContentRouter,
    ContentRouterConfig,
    _below_min_tokens_without_cjk_override,
    _estimate_tokens,
)
from headroom.transforms.kompress_compressor import (
    KOMPRESS_CJK_ENV,
    KompressCompressor,
    KompressConfig,
    KompressResult,
)

_JAPANESE_PROMPT = (
    "こんにちは！いつも本当にありがとうございます。あなたの優秀なサポートには毎回助けられていて、"
    "とても感謝しています。さて、今日も一つお願いしたいことがあるのですが、今お時間よろしいでしょうか？"
    "実はですね、先ほど取引先の山田様から少し長めのメールが届きまして、私自身も今ちょっとバタバタしていて"
    "会議の準備などもあり、全部を細かく読み込んでいる余裕がない状態なんです。そこで大変恐縮なのですが、"
    "これから貼り付けるメールの文章を、私に代わって読んでいただき、要するに何が言いたいのか、"
    "重要なポイントだけを簡潔に3つくらいの箇条書きでまとめて教えていただけると本当に助かります。"
    "お忙しいところすみませんが、どうぞよろしくお願いいたします。なお、専門用語などはなるべく避けて、"
    "パッと見てすぐ分かるような表現にしてもらえると嬉しいです。"
)


def _fail_model_load(*args, **kwargs):
    raise AssertionError("CJK opt-in should not load the Kompress model")


def test_cjk_compression_is_opt_in(monkeypatch) -> None:
    monkeypatch.delenv(KOMPRESS_CJK_ENV, raising=False)
    monkeypatch.setattr(kc, "_load_kompress", _fail_model_load)
    compressor = KompressCompressor(KompressConfig(enable_ccr=False))

    result = compressor.compress(_JAPANESE_PROMPT)

    assert result.compressed == _JAPANESE_PROMPT
    assert result.compression_ratio == 1.0


def test_opt_in_uses_cjk_text_crusher_and_reduces_japanese_tokens(monkeypatch) -> None:
    monkeypatch.setenv(KOMPRESS_CJK_ENV, "1")
    monkeypatch.setattr(kc, "_load_kompress", _fail_model_load)
    compressor = KompressCompressor(KompressConfig(enable_ccr=False))

    result = compressor.compress(_JAPANESE_PROMPT)

    assert result.compressed != _JAPANESE_PROMPT
    assert "3つ" in result.compressed
    assert "避けて" in result.compressed
    assert result.tokens_saved > 0
    assert result.model_used == "headroom-text-crusher-cjk"


def test_opt_in_ccr_marker_still_requires_net_savings(monkeypatch) -> None:
    monkeypatch.setenv(KOMPRESS_CJK_ENV, "1")
    compressor = KompressCompressor(KompressConfig(enable_ccr=True))
    monkeypatch.setattr(compressor, "_store_in_ccr", lambda *args, **kwargs: "testhash")

    result = compressor.compress(_JAPANESE_PROMPT)

    assert result.compressed != _JAPANESE_PROMPT
    assert "segments compressed to" in result.compressed
    assert result.tokens_saved > 0


def test_opt_in_batch_routes_cjk_through_text_crusher(monkeypatch) -> None:
    monkeypatch.setenv(KOMPRESS_CJK_ENV, "1")
    monkeypatch.setattr(kc, "_load_kompress", _fail_model_load)
    compressor = KompressCompressor(KompressConfig(enable_ccr=False))

    [result] = compressor.compress_batch([_JAPANESE_PROMPT])

    assert result.compressed != _JAPANESE_PROMPT
    assert result.tokens_saved > 0


def test_router_does_not_wait_for_kompress_model_for_cjk(monkeypatch) -> None:
    monkeypatch.setenv(KOMPRESS_CJK_ENV, "1")

    class _CjkCompressor:
        background_loads = 0

        def is_ready(self):
            return False

        def uses_cjk_text_crusher(self, content):
            return True

        def ensure_background_load(self):
            self.background_loads += 1

        def compress(self, content, **kwargs):
            return KompressResult(
                compressed="shortened Japanese text",
                original=content,
                original_tokens=20,
                compressed_tokens=10,
                compression_ratio=0.5,
            )

    compressor = _CjkCompressor()
    router = ContentRouter(ContentRouterConfig(relevance_split=False, lossless_then_lossy=False))
    monkeypatch.setattr(router, "_get_kompress", lambda: compressor)

    compressed, _ = router._try_ml_compressor(_JAPANESE_PROMPT, "")

    assert compressed == "shortened Japanese text"
    assert compressor.background_loads == 0


def test_router_uses_cjk_compression_without_ml_dependencies(monkeypatch) -> None:
    monkeypatch.setenv(KOMPRESS_CJK_ENV, "1")
    router = ContentRouter(
        ContentRouterConfig(
            enable_kompress=True,
            relevance_split=False,
            lossless_then_lossy=False,
            ccr_inject_marker=False,
        )
    )
    monkeypatch.setattr(router, "_get_kompress", lambda: None)

    compressed, tokens_after = router._try_ml_compressor(_JAPANESE_PROMPT, "")

    assert compressed != _JAPANESE_PROMPT
    assert tokens_after < _estimate_tokens(_JAPANESE_PROMPT)


def test_cjk_opt_in_bypasses_the_message_minimum_only_for_cjk(monkeypatch) -> None:
    monkeypatch.setenv(KOMPRESS_CJK_ENV, "1")
    assert not _below_min_tokens_without_cjk_override(_JAPANESE_PROMPT, 180, 250)
    assert _below_min_tokens_without_cjk_override("This is an English prompt.", 10, 250)

    monkeypatch.delenv(KOMPRESS_CJK_ENV)
    assert _below_min_tokens_without_cjk_override(_JAPANESE_PROMPT, 180, 250)
