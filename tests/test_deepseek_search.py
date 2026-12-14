# -*- coding: utf-8 -*-
"""DeepSeek Search provider 回归测试（src/search/searcher.py）。"""
from __future__ import annotations


class TestDeepSeekSearchProvider:
    def test_query_is_truncated_to_service_limit(self, monkeypatch):
        """DeepSeek Search 的 query 上限只有 128 字符，必须单独截断。

        其它通道上限不同（IQS 500 / Tavily 1500），沿用任何一个都会让
        DeepSeek 请求被 400 拒绝，进而静默降级到慢速 DDG 并可能超 L4 预算。
        """
        from src.search import searcher

        seen = {}

        def fake_post(url, *, json=None, headers=None, use_proxy=False,
                      timeout=8):
            seen["json"] = json
            seen["headers"] = headers
            return {"results": [{"title": "t", "url": "u", "content": "c"}]}

        monkeypatch.setattr(searcher, "_http_post", fake_post)
        monkeypatch.setattr(searcher.config, "DEEPSEEK_SEARCH_API_KEY", "fake-key")

        out = searcher._deepseek("字" * 500, 3, False)

        assert len(seen["json"]["query"]) == 128
        assert seen["json"]["count"] == 3
        assert seen["json"]["need_content"] is True
        assert seen["headers"]["Authorization"] == "Bearer fake-key"
        assert out == [{"title": "t", "href": "u", "body": "c"}]

    def test_content_falls_back_to_summary(self, monkeypatch):
        """need_content 关闭或页面解析失败时 content 为空，要用 summary 兜底。"""
        from src.search import searcher

        def fake_post(url, *, json=None, headers=None, use_proxy=False,
                      timeout=8):
            return {"results": [{"title": "t", "url": "u",
                                 "content": "", "summary": "s"}]}

        monkeypatch.setattr(searcher, "_http_post", fake_post)
        monkeypatch.setattr(searcher.config, "DEEPSEEK_SEARCH_API_KEY", "fake-key")

        out = searcher._deepseek("q", 3, False)
        assert out[0]["body"] == "s"

    def test_skipped_without_key(self, monkeypatch):
        """没配 key 时必须零请求返回空，保证链路无缝降级。"""
        from src.search import searcher

        called = {"n": 0}

        def fake_post(*args, **kwargs):
            called["n"] += 1
            return None

        monkeypatch.setattr(searcher, "_http_post", fake_post)
        monkeypatch.setattr(searcher.config, "DEEPSEEK_SEARCH_API_KEY", "")

        assert searcher._deepseek("q", 3, False) == []
        assert called["n"] == 0
