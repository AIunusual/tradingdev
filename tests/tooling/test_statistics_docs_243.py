"""Issue #243 acceptance checks for the statistics documentation navigation."""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest
from tooling.documentation import check_local_links

if TYPE_CHECKING:
    from tradingdev.domain.statistics.comparison import AlignedReturns

ROOT = Path(__file__).resolve().parents[2]
GUIDE = ROOT / "src/tradingdev/domain/statistics/__init__.py"
BOOTSTRAP = ROOT / "docs/statistics_bootstrap_methods.md"
INTEGRATION = ROOT / "docs/statistics_leaderboard_integration.md"


def _read(path: Path) -> str:
    assert path.exists(), f"missing issue #243 deliverable: {path.relative_to(ROOT)}"
    return path.read_text(encoding="utf-8")


def _missing(text: str, required: tuple[str, ...]) -> list[str]:
    return [token for token in required if token not in text]


def _python_blocks(text: str) -> list[str]:
    return re.findall(r"```python\n(.*?)```", text, flags=re.DOTALL)


def test_package_guide_routes_research_questions_without_restating_contracts() -> None:
    text = _read(GUIDE)
    required = (
        "不讀取",
        "MCP",
        "period_pnl",
        "summarize_performance",
        "summarize_breakeven",
        "sharpe_interval_outcome",
        "probabilistic_sharpe_ratio",
        "deflated_sharpe_ratio",
        "plateau_summary",
        "analyze_parameter_plateau",
        "get_parameter_plateau",
        "docs/parameter_plateau.md",
        "difference_interval",
        "compare_to_benchmark",
        "docs/statistics_analysis.md",
        "docs/statistics_bootstrap_methods.md",
        "docs/statistics_leaderboard_integration.md",
    )
    assert not _missing(text, required), _missing(text, required)
    assert "接線尚未接入" not in text
    assert "sharpe_confidence_interval" not in text
    ast.parse(text)
    for relative in (
        "docs/statistics_analysis.md",
        "docs/statistics_bootstrap_methods.md",
        "docs/statistics_leaderboard_integration.md",
        "docs/parameter_plateau.md",
        "src/tradingdev/domain/statistics/performance.py",
        "src/tradingdev/domain/statistics/comparison.py",
    ):
        assert (ROOT / relative).exists(), relative


def test_bootstrap_doc_separates_evidence_from_unverified_assumptions() -> None:
    text = _read(BOOTSTRAP)
    required = (
        "文獻結果",
        "專案設計",
        "實測範圍",
        "未驗證假設",
        "stationary bootstrap",
        "Politis",
        "區塊",
        "percentile",
        "PSR",
        "DSR",
        "iid",
        "校準結果",
        "tooling.sharpe_calibration",
        "test_statistics_sharpe_calibration.py",
    )
    assert not _missing(text, required), _missing(text, required)
    assert "完全未處理相依" not in text
    assert "普遍覆蓋率保證" not in text


def test_integration_doc_maps_exact_current_main_entry_points() -> None:
    text = _read(INTEGRATION)
    required = (
        "domain/ranking.py",
        "rank_candidates",
        "RankingService.rank_candidates",
        "representative_id",
        "version",
        "RunService.compare_runs",
        "load_ml_report",
        "rank_signal_entries",
        "ml_report_block",
        "PlateauService",
        "analyze_parameter_plateau",
        "get_parameter_plateau",
        "parameter_plateau.md",
        "signal.",
        "run.",
        "時間交集",
        "頻率",
        "成本",
        "缺失證據",
        "顯著性檢定",
        "已實作",
        "尚未接入",
    )
    assert not _missing(text, required), _missing(text, required)
    for stale in (
        "負責人",
        "進度表",
        "sharpe_confidence_interval",
        "leaderboard(",
        "plateau 的試驗與網格函式",
    ):
        assert stale not in text, f"stale integration prose: {stale}"


def test_integration_examples_use_public_entries_and_synthetic_inputs() -> None:
    blocks = _python_blocks(_read(INTEGRATION))
    assert blocks, "integration doc must contain a public Python data-flow example"
    example = "\n".join(blocks)
    assert "rank_candidates" in example
    assert "align_returns" in example
    for private in ("pickle", ".pkl", "cache", "workspace", "open(", "sqlite"):
        assert private not in example, f"private input in example: {private}"


def test_integration_examples_execute_and_report_insufficient_overlap() -> None:
    namespace: dict[str, object] = {}
    for block in _python_blocks(_read(INTEGRATION)):
        exec(compile(block, "statistics_leaderboard_integration.md", "exec"), namespace)
    aligned = cast("AlignedReturns", namespace["aligned"])
    assert aligned.overlap == 2
    assert aligned.sufficient is False


def test_existing_contract_links_to_both_new_navigation_docs() -> None:
    contract = _read(ROOT / "docs/statistics_analysis.md")
    required = (
        "statistics_bootstrap_methods.md",
        "statistics_leaderboard_integration.md",
    )
    assert not _missing(contract, required), _missing(contract, required)


def test_new_markdown_links_resolve_locally() -> None:
    check_local_links(ROOT, [BOOTSTRAP, INTEGRATION])


@pytest.mark.parametrize(
    "path",
    [BOOTSTRAP, INTEGRATION],
)
def test_documented_headings_stay_unique(path: Path) -> None:
    headings = [
        line.strip().lstrip("#").strip()
        for line in _read(path).splitlines()
        if line.startswith("# ")
    ]
    assert len(headings) == len(set(headings)), f"duplicate top-level heading: {path}"
