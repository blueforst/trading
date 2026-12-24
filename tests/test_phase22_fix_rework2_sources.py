"""Phase 22-FIX 返工复验 · E：纯规则来源核验里「未解析」与「没有读取」分开说，测试盯的是原始字节读取而不只是解析器。

复验清单的原话：来源核验把「大小 / SHA-256 与登记不符」也叫作「打开之前拒绝、一个字节都不读」，可身份核对本身就把 ``summary.json`` 与
``daily_nav.csv`` 整个读进来算摘要——读是读了、只是没解析；而既有用例只把解析器（``_read_summary`` / ``pl.read_csv``）换成必失败，
所以看不出文件其实被打开过。对来历不明的文件做哈希，证明不了「从未打开」。

修后（``compare_p9.rule_source_verdict``）：没登记、或文件大小（``stat``，不读内容）与登记不符的，三件文件一个都不打开；大小都相符才读字节算
SHA-256（只读字节、不解析）。判词记下每个文件实际被碰到的程度（``reads``：``parsed`` / ``bytes`` / ``stat`` / 没碰）与拒绝的具体原因
（``blocked_because``：``unregistered`` / ``identity_size`` / ``identity_digest``），文案只在真没打开时才说「没有打开」。
这里的用例把 ``Path.open`` 整个换成带记账的原样转发：谁被打开、以什么模式打开，都记在账上。
"""
from __future__ import annotations

import hashlib
from collections import defaultdict
from pathlib import Path
from typing import Any

import pytest

import test_phase22_fix as F
from src.indep_ai import compare_p9 as c9

SEALED_RUN, DEV_END = F.SEALED_RUN, F.DEV_END
CONTENT_FILES = ("summary.json", "daily_nav.csv")  # 可能含封存期行情衍生数字的两件：没过身份核对之前不许解析


@pytest.fixture
def ledger(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """核验期间每一次 ``Path.open``（``read_text`` / ``read_bytes`` / CSV 读取最终都经过它）：(文件, 模式)。"""
    opened: list[tuple[str, str]] = []
    real = Path.open

    def spy(self: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        opened.append((self.as_posix(), str(mode)))
        return real(self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", spy)
    return opened


def _modes(ledger: list[tuple[str, str]], path: Path) -> list[str]:
    return [mode for opened, mode in ledger if opened == path.as_posix()]


def _names(root: Path, ledger: list[tuple[str, str]]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = defaultdict(list)
    for opened, mode in ledger:
        out[Path(opened).relative_to(root).as_posix()].append(mode)
    return dict(out)


@pytest.mark.parametrize(
    "case, because",
    [("未登记", "unregistered"), ("汇总加长一字节", "identity_size"), ("净值不在", "identity_size")],
)
def test_e_a_source_blocked_by_registration_or_size_is_never_opened_not_even_for_a_digest(
    strict_rule_sources: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ledger: list[tuple[str, str]], case: str, because: str
) -> None:
    """没登记、或大小（``stat``）已经对不上：汇总与净值一个字节都不读——不是「没解析」，是连打开都没有。"""
    F._in_window_tree(tmp_path)
    files = c9.rule_source_files(tmp_path, SEALED_RUN)
    if case != "未登记":
        F._register(tmp_path)
        if case == "汇总加长一字节":
            files["summary.json"].write_bytes(files["summary.json"].read_bytes() + b" ")
        else:
            files["daily_nav.csv"].unlink()
    F._forbid(monkeypatch)
    ledger.clear()
    verdict = c9.rule_source_verdict(tmp_path, SEALED_RUN)
    assert verdict["status"] == "blocked_source" and verdict["blocked_because"] == because and "identity" not in verdict
    assert not set(_names(tmp_path, ledger)) & set(CONTENT_FILES), ledger  # 原始字节层面的证据：两件内容文件没有被打开过
    looked = {"config_snapshot.yaml": "parsed", "summary.json": None, "daily_nav.csv": None} if case == "未登记" else {
        "config_snapshot.yaml": "parsed", "summary.json": "stat", "daily_nav.csv": None if case == "净值不在" else "stat",
    }
    assert verdict["reads"] == looked and verdict["config_end"] == "2026-05-31"  # 判词自己的记账必须与账上一致
    assert "读了字节" not in verdict["reason"]
    if case == "未登记":
        assert "没有打开" in verdict["reason"]  # 没登记：汇总与净值确实一个都没打开
    # 第三轮独立验收（E 项文案）：大小不符时配置快照已经解析过，所以不说「没有打开任何文件」，只说「未打开汇总和净值文件」
    else:
        assert "未打开汇总和净值文件" in verdict["reason"] and "没有打开" not in verdict["reason"]
    with pytest.raises(F.ec.SealedSourceError, match="blocked_source"):
        c9.load_rule_run(F.RULE_RUN, tmp_path)


@pytest.mark.parametrize("name", CONTENT_FILES)
def test_e_a_same_size_tamper_is_refused_after_reading_bytes_without_parsing_them(
    strict_rule_sources: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ledger: list[tuple[str, str]], name: str
) -> None:
    """大小相符、内容被改过一个比特：只能靠读字节算 SHA-256 认出来——这时读是读了（只读字节、不解析），判词必须这么说。"""
    F._in_window_tree(tmp_path)
    F._register(tmp_path)
    path = c9.rule_source_files(tmp_path, SEALED_RUN)[name]
    raw = path.read_bytes()
    path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    assert path.stat().st_size == len(raw)
    F._forbid(monkeypatch)
    ledger.clear()
    verdict = c9.rule_source_verdict(tmp_path, SEALED_RUN)
    assert verdict["status"] == "blocked_source" and verdict["blocked_because"] == "identity_digest"
    assert _modes(ledger, path) == ["rb"] and all(mode == "rb" for other, mode in ledger if Path(other).name in CONTENT_FILES)  # 只以二进制方式打开过
    assert verdict["reads"] == {"config_snapshot.yaml": "parsed", "summary.json": "bytes", "daily_nav.csv": "bytes"}
    assert f"{name} 的 SHA-256" in verdict["reason"] and "没有解析" in verdict["reason"]
    assert "没有打开" not in verdict["reason"] and "一个字节都不读" not in verdict["reason"]


def test_e_a_passing_source_opens_every_file_as_bytes_first_and_parses_only_afterwards(
    strict_rule_sources: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ledger: list[tuple[str, str]]
) -> None:
    """过了三道闸的来源：身份核对时三件都读过字节；真正解析汇总是在这之后（``reads`` 如实记 ``parsed``，由 :func:`load_rule_run` 完成）。"""
    F._in_window_tree(tmp_path)
    F._register(tmp_path)
    monkeypatch.setattr(c9, "_read_summary", F._load_summary)
    ledger.clear()
    verdict = c9.rule_source_verdict(tmp_path, SEALED_RUN)
    assert verdict["status"] == "within_dev_window" and verdict["blocked_because"] is None and verdict["reads"] == {
        "config_snapshot.yaml": "parsed", "summary.json": "bytes", "daily_nav.csv": "bytes",
    }
    assert sorted(Path(name).name for name in _names(tmp_path, ledger)) == ["config_snapshot.yaml", "daily_nav.csv", "summary.json"]
    assert _modes(ledger, c9.rule_source_files(tmp_path, SEALED_RUN)["summary.json"]) == ["rb"]  # 到这里为止：只读过字节
    c9.load_rule_run(F.RULE_RUN, tmp_path)
    assert _modes(ledger, c9.rule_source_files(tmp_path, SEALED_RUN)["summary.json"]) == ["rb", "rb", "r"]  # 第二次核验再读一遍字节，然后才解析


def test_e_file_identity_reads_in_chunks_and_matches_a_one_shot_digest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """身份核对分块读（单次最多 1 MiB），结果与一次读完的 SHA-256 / 大小相同——不为算摘要把整份净值读进内存。"""
    path = tmp_path / "big.bin"
    raw = bytes(range(256)) * (1 << 14)  # 4 MiB
    path.write_bytes(raw)
    sizes: list[int] = []
    real = Path.open

    class Counted:
        def __init__(self, handle: Any) -> None:
            self.handle = handle

        def read(self, *args: Any, **kwargs: Any) -> Any:
            chunk = self.handle.read(*args, **kwargs)
            sizes.append(len(chunk))
            return chunk

        def __enter__(self) -> Any:
            return self

        def __exit__(self, *exc: Any) -> Any:
            return self.handle.__exit__(*exc)

    def spy(self: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        handle = real(self, mode, *args, **kwargs)
        return Counted(handle) if self == path else handle

    monkeypatch.setattr(Path, "open", spy)
    assert c9.file_identity(path) == {"sha256": hashlib.sha256(raw).hexdigest(), "size": len(raw)}
    assert sum(sizes) == len(raw) and 0 < max(sizes) <= (1 << 20)
    assert c9.file_size(path) == len(raw) and not sizes[len(sizes):]  # 大小只查 stat：不读任何内容
    assert c9.file_identity(tmp_path / "absent.bin") is None and c9.file_size(tmp_path / "absent.bin") is None


def test_e_the_label_and_the_docstring_tell_not_parsed_from_never_opened() -> None:
    label = c9.T3_UNAVAILABLE_LABELS["blocked_source"]
    assert "没有打开" in label and "没有解析" in label and "SHA-256" in label
    assert {"blocked_source", "middle_date", "late_last_date", "unverifiable", "sealed"} <= c9.T3_UNAVAILABLE_LABELS.keys()
    assert c9.RULE_SOURCE_FILES == ("config_snapshot.yaml", "summary.json", "daily_nav.csv")
