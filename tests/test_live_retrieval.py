from serve import launch
from serve.launch import _rank_search_results


def test_search_ranking_rejects_unrelated_formula_pages():
    results = [
        {
            "title": "Electric Current Formula",
            "url": "https://example.com/electric-current",
            "snippet": "The formula for electric current is charge divided by time.",
        },
        {
            "title": "F1 driver standings",
            "url": "https://www.formula1.com/en/results.html/2026/drivers.html",
            "snippet": "Official Formula 1 driver championship standings and points.",
        },
    ]

    ranked = _rank_search_results(
        '"Formula 1" driver standings 2026 official', results, 5
    )

    assert ranked[0]["url"].startswith("https://www.formula1.com/")


def test_search_ranking_deduplicates_urls():
    result = {
        "title": "Official Formula 1 standings",
        "url": "https://www.formula1.com/results?season=2026",
        "snippet": "Formula 1 drivers and standings.",
    }

    ranked = _rank_search_results("Formula 1 standings", [result, result], 5)

    assert len(ranked) == 1


def test_google_is_the_first_live_search_provider(monkeypatch):
    expected = [{"title": "Google result", "url": "https://example.com", "snippet": "Current fact", "engine": "Google"}]
    monkeypatch.setattr(launch, "_google_search", lambda query, limit: expected)
    assert launch.search_web("current fact") == expected
