"""L1 四层流水线入口：数据 → 成交概率 → 信号 → AS 报价 → 回测 → GP 校验。

用法（在 qmtmm-v1 目录下）::

    uv run python -m qmtmm.l1 --symbol 159981
    uv run python -m qmtmm.l1 --symbol all --days 5

每个标的产出到 ``.tmp/l1/<代码>/``：

- ``fill_model.json`` / ``lambda_curve.csv``：成交概率层
- ``edge_by_delta.csv``：价差 − 逆向选择分解
- ``signal.json``：信号层诊断
- ``backtest_<标签>.csv``：逐日回测明细
- ``trades_<标签>.csv``：成交明细
- ``sweep_rho.csv`` / ``sweep_g.csv``：敏感性与参数扫描
- ``gp.json``：GP 转移矩阵与最优动作
- ``summary.txt``：全部关键数字
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
from pathlib import Path

import numpy as np

from qmtmm.l1 import as_l1, backtest_l1, fill_prob, gp_l1, signals
from qmtmm.l1.data import (
    DayBook,
    InstrumentSpec,
    book_quality,
    describe,
    load_export_period,
    load_period,
    spec_for,
)
from qmtmm.l1.params import queue_alpha, trend_beta

PROJECT_ROOT = Path(__file__).resolve().parents[3]
OUTPUT_ROOT = PROJECT_ROOT / ".tmp" / "l1"


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    """把字典列表写成 CSV。"""
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


class _Tee:
    """同时写控制台与文件，方便留档。"""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.lines: list[str] = []

    def __call__(self, text: str = "") -> None:
        print(text)
        self.lines.append(text)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")


def _median_spread(books) -> float:
    """价差中位数（tick）。"""
    return float(np.median(np.concatenate([book.spread_ticks for book in books])))


def run_walk_forward(
    spec: InstrumentSpec,
    books: list[DayBook],
    struct_days: int = 15,
    short_days: int = 5,
) -> tuple[list[dict[str, object]], dict[str, float]]:
    """按天滚动重拟合，模拟实盘「开盘前标定、日内冻结」。

    结构性参数（κ/A、α）用长窗口（默认 15 天）——它们变化慢，需要样本量才能估稳；
    短期参数（信号系数、β）用短窗口——它们随行情漂，用一个月前拟合的
    系数预测今天等于自废武功。

    Args:
        spec: 标的静态口径。
        books: 交易日列表，按时间升序。
        struct_days: 结构性参数的训练窗口（交易日）。
        short_days: 短期参数的训练窗口（交易日）。

    Returns:
        ``(逐日明细, 汇总)``。逐日明细可直接写 CSV。

    Raises:
        ValueError: 可用交易日不够，一天都测不了。
    """
    start = max(struct_days, short_days)
    if len(books) <= start:
        raise ValueError(
            f"只有 {len(books)} 个交易日，结构窗口 {struct_days} + 短期窗口 "
            f"{short_days} 之后没有可测样本"
        )
    rows: list[dict[str, object]] = []
    for k in range(start, len(books)):
        struct_train = books[max(0, k - struct_days) : k]
        short_train = books[max(0, k - short_days) : k]
        model = fill_prob.fit_fill_model(struct_train)
        alpha = float(queue_alpha(struct_train)["alpha"])
        ridge = signals.fit_ridge(short_train, test_days=0)
        beta = float(trend_beta(short_train, horizons=(20,))[0]["beta"])
        median_spread = float(
            np.median(np.concatenate([book.spread_ticks for book in struct_train]))
        )
        config = as_l1.ASConfig.from_spec(
            spec,
            price=float(short_train[-1].mid[-1]),
            median_spread_ticks=median_spread,
            max_delta_frac=2.0,
            trend_beta=beta,
        )
        config.ira = 1.0
        config.target_lots = 200.0
        quoter = as_l1.ASQuoter(config, model, ridge, tick=spec.tick)
        backtest_config = backtest_l1.BacktestConfig(
            initial_lots=0.0,
            t_plus_one=spec.t_plus_one,
            maker_fee=spec.fee_rate,
            taker_fee=spec.fee_rate,
            queue_alpha=float(np.clip(alpha, 0.05, 2.0)),
        )
        result = backtest_l1.Backtester(
            quoter, model, backtest_config, tick=spec.tick, lot_size=spec.lot
        ).run([books[k]], label=str(books[k].day))
        rows.append(
            {
                "day": books[k].day,
                "pnl": result.total_pnl,
                "spread_income": result.spread_income_yuan,
                "fee": result.fee_total,
                "inventory": result.inventory_pnl,
                "fills": result.fills,
                "capture": result.capture_mean,
                "markout20": result.markout_mean.get(20, 0.0),
                "kappa": float(model.fit_for(median_spread).kappa),
                "alpha": alpha,
                "beta": beta,
                "abs_position": result.mean_abs_position,
            }
        )
    summary = {
        "pnl": float(sum(float(row["pnl"]) for row in rows)),
        "spread_income": float(sum(float(row["spread_income"]) for row in rows)),
        "fee": float(sum(float(row["fee"]) for row in rows)),
        "inventory": float(sum(float(row["inventory"]) for row in rows)),
        "fills": float(sum(float(row["fills"]) for row in rows)),
        "capture": float(np.mean([float(row["capture"]) for row in rows])),
        "markout20": float(np.mean([float(row["markout20"]) for row in rows])),
        "days": float(len(rows)),
    }
    return rows, summary


def run_symbol(
    spec: InstrumentSpec,
    data_dir: Path,
    days: int | None,
    say,
    export_path: Path | None = None,
    walk_forward: bool = False,
    struct_days: int = 15,
    short_days: int = 5,
) -> dict[str, object]:
    """跑完单个标的的全流程并落盘。

    Args:
        spec: 标的静态口径。
        data_dir: tick 目录。
        days: 最多读取的交易日数。
        say: 打印函数。
        export_path: QMT 导出文件；给出时优先用它并做盘口质量检验。
        walk_forward: 是否追加一版按天滚动重拟合的回测（无未来函数）。
        struct_days: 结构性参数（κ/A、α）的训练窗口。
        short_days: 短期参数（信号、β）的训练窗口。

    Returns:
        汇总字典。
    """
    out_dir = OUTPUT_ROOT / spec.symbol
    out_dir.mkdir(parents=True, exist_ok=True)
    if export_path is not None:
        # 质检要看全部交易日，limit 只限制最终参与回测的天数
        raw_books = load_export_period(export_path, spec, limit=None, max_inside_share=1.0)
        say(f"\n----- 导出文件质检：{export_path.name} -----")
        say(f"{'日期':<12}{'行数':>7}{'档位':>5}{'价差中位':>9}{'成交在价差内':>12}{'成交打盘口':>11}")
        books = []
        for book in raw_books:
            quality = book_quality(book)
            flag = "" if quality["inside_share"] <= 0.25 else "  ← 丢弃"
            say(
                f"{book.day:<12}{book.n:>7.0f}{book.levels:>5.0f}"
                f"{quality['spread_median']:>9.1f}{quality['inside_share']:>12.1%}"
                f"{quality['touch_share']:>11.1%}{flag}"
            )
            if quality["inside_share"] <= 0.25:
                books.append(book)
        if len(books) < len(raw_books):
            say(
                f"  质检：{len(raw_books)} 天里只有 {len(books)} 天盘口自洽。"
                "成交价严格落在价差内部说明至少一边是错位的，"
                "这类数据不能用来估 λ 或回测。"
            )
        if not books:
            say(f"  回落到逐日回放 CSV：{data_dir}")
            books = load_period(data_dir, spec, limit=days)
        elif days is not None:
            books = books[-days:]
    else:
        books = load_period(data_dir, spec, limit=days)
    if not books:
        say(f"[{spec.symbol}] 没有可用交易日：{export_path or data_dir}")
        return {}

    info = describe(books)
    say(f"\n===== {spec.symbol} {spec.name} =====")
    say(
        f"数据：{info['days']:.0f} 天 / {info['snapshots']:.0f} 快照 / "
        f"{info['hours']:.1f} 小时，价差中位 {info['spread_median']:.0f} tick，"
        f"p90 {info['spread_p90']:.0f} tick"
    )

    # ---------------- 1. 成交概率层 ----------------
    model = fill_prob.fit_fill_model(books)
    fill_prob.save_model(model, out_dir / "fill_model.json")
    _write_csv(out_dir / "lambda_curve.csv", fill_prob.lambda_table(model))
    say(f"成交概率：Brier={model.brier:.3f}，观察窗 {model.horizon} 快照")
    say(f"{'价差桶':<8}{'样本占比':>8}{'A':>10}{'κ(1/tick)':>12}{'伪R²':>8}{'1/κ':>8}")
    for label, fit in model.fits.items():
        say(
            f"{label:<8}{model.coverage[label]:>8.1%}{fit.a:>10.4f}"
            f"{fit.kappa:>12.3f}{fit.r2:>8.2f}{1.0 / fit.kappa:>8.1f}"
        )
    say(
        "  触价概率(20 快照内)："
        + "  ".join(
            f"δ={d:.1f}→{model.hit_prob(d, info['spread_median']):.1%}"
            for d in (0.5, 1.0, 2.0, 3.0)
        )
    )

    # ---------------- 2. 价差 − 逆向选择 ----------------
    edge_rows = fill_prob.analyze_edge(books, model, forward=20)
    _write_csv(
        out_dir / "edge_by_delta.csv",
        [
            {
                "bucket": row.bucket,
                "delta_ticks": row.delta_ticks,
                "hits": row.hits,
                "capture": row.capture,
                "drift": row.drift,
                "edge": row.edge,
                "median_edge": row.median_edge,
            }
            for row in edge_rows
        ],
    )
    main_bucket = model.bucket_of(info["spread_median"])
    seen: set[float] = set()
    say("价差 − 逆向选择（买侧，20 快照后平仓）：")
    for row in edge_rows:
        if row.bucket != main_bucket or row.delta_ticks in seen:
            continue
        seen.add(row.delta_ticks)
        if row.delta_ticks > 4:
            break
        say(
            f"  δ={row.delta_ticks:>4.1f}  触价 {row.hits:>6}  "
            f"capture {row.capture:>5.2f}  drift {row.drift:>6.2f}  "
            f"edge {row.edge:>6.2f}  中位 {row.median_edge:>6.2f}"
        )
    best = fill_prob.best_delta(edge_rows, main_bucket)
    best_row = next(
        (row for row in edge_rows if row.bucket == main_bucket and row.delta_ticks == best),
        None,
    )
    say(
        f"  → 净边际最高的最小 δ = {best:.1f} tick"
        + (
            f"（edge {best_row.edge:+.2f} tick）"
            if best_row is not None
            else "（全部为负）"
        )
    )

    # ---------------- 3. 信号层 ----------------
    ridge = signals.fit_ridge(books, horizon=5, test_days=min(3, max(1, len(books) // 5)))
    markov = signals.fit_markov_table(books, horizon=5, test_days=min(3, max(1, len(books) // 5)))
    (out_dir / "signal.json").write_text(
        json.dumps(signals.summarize(ridge, markov), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    say(
        f"信号：测试 R²={ridge.test_r2:.4f}  IC={ridge.test_ic:+.3f}  "
        f"方向命中={ridge.test_hit:.1%}  马尔可夫准确率={markov.accuracy:.1%}"
    )
    top = ridge.coefficients()[:3]
    say("  主要系数：" + "  ".join(f"{name}={value:+.3f}" for name, value in top))

    # ---------------- 3.5 参数标定 ----------------
    alpha = queue_alpha(books)
    betas = trend_beta(books, horizons=(20,))
    beta20 = betas[0] if betas else {"beta": 0.0, "se": 0.0, "r2": 0.0}
    say(
        f"参数标定：插队系数 α={alpha['alpha']:.3f}"
        f"（买 {alpha['alpha_bid']:.3f} / 卖 {alpha['alpha_ask']:.3f}，"
        f"截断占比 {alpha['clipped']:.0%}）；"
        f"趋势项 β(h=20)={beta20['beta']:+.3f}±{beta20['se']:.3f}"
        f"（R²={beta20['r2']:.4f}）"
    )

    # ---------------- 4. AS 回测 ----------------
    median_spread = _median_spread(books)
    fitted_beta = float(np.clip(beta20["beta"], -1.0, 1.0))
    config = as_l1.ASConfig.from_spec(
        spec,
        price=float(books[0].mid[0]),
        median_spread_ticks=median_spread,
        max_delta_frac=2.0,
        trend_beta=fitted_beta,
    )
    quoter = as_l1.ASQuoter(config, model, ridge, tick=spec.tick)
    base = backtest_l1.BacktestConfig(
        # 每日以空仓开始：第一笔买入几秒内就成交，卖单随即挂得出来，双边循环
        # 很快补齐。实测底仓 0 与 200 手的 PnL 差在 ±300 元内（159981 -162、
        # 159980 +73、159985 +305），但空仓省掉了「底仓算不算方向暴露」的争议，
        # 也让跨标的对比不受底仓口径干扰。
        initial_lots=0.0,
        t_plus_one=spec.t_plus_one,
        maker_fee=spec.fee_rate,
        taker_fee=spec.fee_rate,
        queue_alpha=float(np.clip(alpha["alpha"], 0.05, 2.0)),
    )
    result = backtest_l1.Backtester(
        quoter, model, base, tick=spec.tick, lot_size=spec.lot
    ).run(books, label="base")
    _write_csv(out_dir / "backtest_base.csv", result.per_day)
    backtest_l1.write_trades(result.trades, out_dir / "trades_base.csv")
    _write_csv(
        out_dir / "equity_base.csv",
        [
            {"index": index, "equity": float(value), "position": float(pos)}
            for index, (value, pos) in enumerate(zip(result.equity, result.position, strict=True))
        ],
    )
    say(
        f"AS 回测：单笔量 {config.order_lots:.0f} 手，上限 {config.max_lots:.0f} 手，"
        f"G={config.g_ticks_per_lot:.5f} tick/手"
    )

    if walk_forward:
        try:
            wf_rows, wf_summary = run_walk_forward(spec, books, struct_days, short_days)
        except ValueError as error:
            say(f"  walk-forward 跳过：{error}")
        else:
            _write_csv(out_dir / "backtest_walkforward.csv", wf_rows)
            days_wf = max(wf_summary["days"], 1.0)
            say(
                f"\nWalk-forward（结构性 {struct_days} 天 / 短期 {short_days} 天，"
                f"可测 {int(days_wf)} 天，参数逐日重拟合、无未来函数）："
            )
            say(
                f"  PnL={wf_summary['pnl']:+,.0f}  日均 {wf_summary['pnl'] / days_wf:+,.1f}  "
                f"价差 {wf_summary['spread_income']:+,.0f}  费 {wf_summary['fee']:,.0f}  "
                f"库存 {wf_summary['inventory']:+,.0f}  成交 {int(wf_summary['fills'])}"
            )
            say(
                f"  每手：capture {wf_summary['capture']:+.2f}  "
                f"markout20 {wf_summary['markout20']:+.2f}"
                f"  ｜ 对照全样本 {result.total_pnl:+,.0f}（含样本内拟合，偏高）"
            )
    say(
        f"  PnL={result.total_pnl:+,.0f}（gross {result.pnl_gross:+,.0f} / 费 {result.fee_total:,.0f}）  "
        f"成交 {result.fills}  报价 {result.quotes}  成交率 {result.fill_rate:.2%}"
    )
    say(
        f"  分解：价差收入 {result.spread_income_yuan:+,.0f}  库存漂移 "
        f"{result.inventory_pnl:+,.0f}（其中隔夜跳空 {result.overnight_pnl:+,.0f}）"
        f"  手续费 {-result.fee_total:+,.0f}"
    )
    say(
        f"  每手成交：吃价差 {result.capture_mean:+.2f}  markout20 "
        f"{result.markout_mean[20]:+.2f} → 价差净边际 {result.edge_mean:+.2f}；"
        f"库存漂移 {result.inventory_ticks_per_fill:+.2f} → 全成本 "
        f"{result.edge_mean + result.inventory_ticks_per_fill:+.2f} tick"
        f"（等待期 {result.pre_fill_mean:+.2f} 已含在库存漂移里）"
    )
    say(
        f"  capture {result.capture_mean:+.2f}  tick，markout(1/5/20) "
        f"{result.markout_mean[1]:+.2f}/{result.markout_mean[5]:+.2f}/{result.markout_mean[20]:+.2f}，"
        f"edge {result.edge_mean:+.2f}"
    )
    say(
        f"  |库存| 均值 {result.mean_abs_position:.0f} / 峰值 {result.max_abs_position:.0f}，"
        f"半衰期 {result.half_life_seconds:.0f} 秒，IR {result.ir:+.2f}，"
        f"价差收入 {result.spread_income_per_hour:.0f} tick·手/小时"
    )

    # 尾盘清仓：从"最后一刻一把清"到"提前 30 分钟开始分批清"逐档对比。
    # 隔夜跳空是 ETF 的主要亏损来源，清仓成本则取决于提前多久开始清。
    snap_dt = float(np.median(np.concatenate([book.dt for book in books])))
    say("尾盘清仓（默认最后一刻一次清完，下面给出各窗口对比）：")
    flat_rows: list[dict[str, object]] = []
    for minutes in (0, 1, 5, 15, 30):
        flat_config = dataclasses.replace(
            base, flat_at_close=True, flatten_minutes=float(minutes), flatten_window=0
        )
        flat_result = backtest_l1.Backtester(
            quoter, model, flat_config, tick=spec.tick, lot_size=spec.lot
        ).run(books, label=f"flat{minutes}m")
        window = flat_config.window_snapshots(snap_dt)
        row = dict(flat_result.summary())
        row["window_minutes"] = float(minutes)
        row["window_snapshots"] = float(window)
        flat_rows.append(row)
        tag = "最后一刻" if minutes == 0 else f"提前 {minutes:>2d} 分钟"
        say(
            f"  {tag}（{window:>4d} 快照）  PnL {flat_result.total_pnl:>+9,.0f}  "
            f"隔夜 {flat_result.overnight_pnl:>+7,.0f}  清仓成本 {flat_result.flatten_cost:>+7,.0f}  "
            f"价差收入 {flat_result.spread_income_yuan:>+7,.0f}  成交 {flat_result.fills:>6}  "
            f"日末仓位 {abs(float(flat_result.position[-1])):>5.0f}"
        )
    _write_csv(out_dir / "sweep_flatten.csv", flat_rows)

    # 对照：完全不清仓，用来量化"默认清仓"替掉了多少隔夜风险
    no_flat = backtest_l1.Backtester(
        quoter,
        model,
        dataclasses.replace(base, flat_at_close=False, flatten_minutes=0.0),
        tick=spec.tick,
        lot_size=spec.lot,
    ).run(books, label="no_flat")
    _write_csv(out_dir / "backtest_noflat.csv", no_flat.per_day)
    say(
        f"  对照（不清仓）：PnL={no_flat.total_pnl:+,.0f}，隔夜 "
        f"{no_flat.overnight_pnl:+,.0f}，日末仓位 {abs(float(no_flat.position[-1])):.0f}，"
        f"清仓前后差 {result.total_pnl - no_flat.total_pnl:+,.0f}"
    )

    # 用"价差 − 逆向选择"给出的最小 δ 做地板，测一版更深的报价
    if best > config.min_delta_ticks:
        floor_config = as_l1.ASConfig.from_spec(
            spec,
            price=float(books[0].mid[0]),
            median_spread_ticks=median_spread,
            max_delta_frac=max(2.0, 2.0 * best / max(median_spread, 1.0)),
            trend_beta=fitted_beta,
        )
        floor_config.min_delta_ticks = float(best)
        floor_quoter = as_l1.ASQuoter(floor_config, model, ridge, tick=spec.tick)
        floor_result = backtest_l1.Backtester(
            floor_quoter, model, base, tick=spec.tick, lot_size=spec.lot
        ).run(books, label=f"floor={best:.1f}")
        _write_csv(out_dir / "backtest_floor.csv", floor_result.per_day)
        say(
            f"  δ 地板 {best:.1f} tick：PnL={floor_result.total_pnl:+,.0f}  "
            f"成交 {floor_result.fills}  |库存| {floor_result.mean_abs_position:.0f}  "
            f"edge {floor_result.edge_mean:+.2f}  价差收入 {floor_result.spread_income_yuan:+,.0f}"
        )

    # ---------------- 5. ρ 与 G 扫描 ----------------
    rho_results = backtest_l1.sweep_rho(
        books, quoter, model, base, tick=spec.tick, lot_size=spec.lot
    )
    _write_csv(
        out_dir / "sweep_rho.csv",
        [dict(row.summary()) for row in rho_results],
    )
    say("ρ 敏感性（盈亏 vs 成交折损率）：")
    for row in rho_results:
        say(
            f"  ρ×{row.label.split('=')[-1]:>4}  PnL {row.total_pnl:>9,.0f}  "
            f"成交 {row.fills:>6}  edge {row.edge_mean:>+6.2f}  |库存| {row.mean_abs_position:>5.0f}"
        )

    alpha_rows: list[dict[str, object]] = []
    say("插队系数敏感性（α 取 0.70~0.80，其余参数不变）：")
    base_alpha = base.queue_alpha
    for value in backtest_l1.ALPHA_BAND:
        variant = dataclasses.replace(base, queue_alpha=value)
        variant_result = backtest_l1.Backtester(
            quoter, model, variant, tick=spec.tick, lot_size=spec.lot
        ).run(books, label=f"alpha={value:.2f}")
        row = dict(variant_result.summary())
        alpha_rows.append(row)
        say(
            f"  α={value:.2f}  PnL {variant_result.total_pnl:>9,.0f}  "
            f"成交 {variant_result.fills:>6}  |库存| {variant_result.mean_abs_position:>5.0f}  "
            f"全成本 {variant_result.edge_mean + variant_result.inventory_ticks_per_fill:>+5.2f} tick"
        )
    _write_csv(out_dir / "sweep_alpha.csv", alpha_rows)
    base.queue_alpha = base_alpha

    g_rows: list[dict[str, object]] = []
    for offset in (1.0, 2.0, 4.0, 8.0):
        variant = as_l1.ASConfig.from_spec(
            spec,
            price=float(books[0].mid[0]),
            median_spread_ticks=median_spread,
            max_delta_frac=2.0,
            trend_beta=fitted_beta,
        )
        variant.g_ticks_per_lot = offset / variant.max_lots
        variant_quoter = as_l1.ASQuoter(variant, model, ridge, tick=spec.tick)
        variant_result = backtest_l1.Backtester(
            variant_quoter, model, base, tick=spec.tick, lot_size=spec.lot
        ).run(books, label=f"g={offset:g}")
        row = dict(variant_result.summary())
        row["g_offset_at_max"] = offset
        g_rows.append(row)
        say(
            f"  满仓偏移 {offset:>4.0f} tick  PnL {variant_result.total_pnl:>9,.0f}  "
            f"成交 {variant_result.fills:>6}  |库存| {variant_result.mean_abs_position:>5.0f}  "
            f"IR {variant_result.ir:>+5.2f}"
        )
    _write_csv(out_dir / "sweep_g.csv", g_rows)

    # 报价距离 × 报价时段：贴盘口 vs 退远 vs 只在宽价差挂。
    # 这两项直接决定单笔质量：δ 太小时 capture 收不回手续费，窄价差时段的
    # 逆向选择又最重，两个问题要分开处理。
    quote_rows: list[dict[str, object]] = []
    say("报价距离 × 报价时段（δ 地板 tick / 最小报价价差 tick）：")
    say(
        f"  {'基准（当前 AS）':<22} PnL {result.total_pnl:>+9,.0f}  成交 {result.fills:>6}  "
        f"edge {result.edge_mean:>+5.2f}  价差 {result.spread_income_yuan:>+6,.0f}  "
        f"库存 {result.inventory_pnl:>+7,.0f}  |q| {result.mean_abs_position:>4.0f}"
    )
    for floor, min_spread in (
        (10.0, 0.0),
        (12.0, 0.0),
        (12.0, 9.0),
        (12.0, 15.0),
        (20.0, 9.0),
        (20.0, 15.0),
    ):
        variant_cfg = dataclasses.replace(
            config,
            min_delta_ticks=floor,
            max_delta_frac=200.0,
            min_spread_to_quote=min_spread,
        )
        variant_quoter = as_l1.ASQuoter(variant_cfg, model, ridge, tick=spec.tick)
        variant_result = backtest_l1.Backtester(
            variant_quoter, model, base, tick=spec.tick, lot_size=spec.lot
        ).run(books, label=f"d{floor:g}_s{min_spread:g}")
        row = dict(variant_result.summary())
        row["delta_floor"] = floor
        row["min_spread"] = min_spread
        quote_rows.append(row)
        say(
            f"  δ≥{floor:>4.0f} / spread≥{min_spread:>4.0f}      PnL {variant_result.total_pnl:>+9,.0f}  "
            f"成交 {variant_result.fills:>6}  edge {variant_result.edge_mean:>+5.2f}  "
            f"价差 {variant_result.spread_income_yuan:>+6,.0f}  "
            f"库存 {variant_result.inventory_pnl:>+7,.0f}  "
            f"|q| {variant_result.mean_abs_position:>4.0f}"
        )
    _write_csv(out_dir / "sweep_quote.csv", quote_rows)

    # ---------------- 6. GP 原型 ----------------
    # 价差状态上限取 90 分位：截得太狠会把大量样本压到最后一个状态上，
    # 状态上限最多 12，再高会让 (2Q+1)·S 的稠密求解变慢。
    all_spreads = np.concatenate([book.spread_ticks for book in books])
    s_max = int(min(12, max(2, np.quantile(all_spreads, 0.9) + 1)))
    gp_model = gp_l1.fit_transition(books, s_max=s_max)
    gp_result = gp_l1.solve_gp(gp_model, model, q_max=20, penalty_ticks=4.0)
    (out_dir / "gp.json").write_text(
        json.dumps(gp_l1.summarize(gp_model, gp_result), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    check = gp_l1.cross_check(gp_result, spread=1)
    p_text = "<1e-12" if gp_model.homogeneity_p < 1e-12 else f"{gp_model.homogeneity_p:.2e}"
    say(
        f"GP：价差状态 1..{s_max}，同质性 p={p_text}"
        f"（<0.05 说明转移矩阵时变），策略迭代 {gp_result.iterations} 轮"
    )
    say(
        f"  与 AS 交叉校验：{'同向' if check['consistent'] > 0 else '无法校验/反向'}"
        f"（买侧斜率 {check['bid_slope']:+.3f}，卖侧 {check['ask_slope']:+.3f}，"
        f"动作分化 {check['variation']:.0%}）"
    )
    say(
        "  平稳分布："
        + "  ".join(f"s={i + 1}:{p:.2f}" for i, p in enumerate(gp_model.stationary))
    )
    if gp_model.stationary[-1] > 0.2:
        say(
            f"  注意：{gp_model.stationary[-1]:.0%} 的样本价差 ≥{s_max} 被截断到末端状态，"
            "GP 结论只看方向，不看具体档位"
        )

    return {
        "symbol": spec.symbol,
        "days": info["days"],
        "snapshots": info["snapshots"],
        "spread_median": median_spread,
        "brier": model.brier,
        "kappa": model.fit_for(median_spread).kappa,
        "best_delta": best,
        "signal_ic": ridge.test_ic,
        "pnl": result.total_pnl,
        "gross": result.pnl_gross,
        "fee": result.fee_total,
        "fills": result.fills,
        "capture": result.capture_mean,
        "edge": result.edge_mean,
        "markout20": result.markout_mean[20],
        "mean_abs_position": result.mean_abs_position,
        "half_life": result.half_life_seconds,
        "ir": result.ir,
        "homogeneity_p": gp_model.homogeneity_p,
        "gp_consistent": check["consistent"],
    }


def main() -> None:
    """命令行入口。"""
    parser = argparse.ArgumentParser(description="L1 做市四层流水线")
    parser.add_argument("--symbol", default="159981", help="证券代码，或 all")
    parser.add_argument("--days", type=int, default=None, help="最多读取的交易日数")
    parser.add_argument(
        "--data-root",
        default=str(PROJECT_ROOT / "data"),
        help="数据根目录，下面是 <代码>/ticks/",
    )
    parser.add_argument(
        "--export-dir",
        default=str(PROJECT_ROOT.parent),
        help="QMT 导出的跨日 tick 文件所在目录，文件名含 <代码> 与 tick",
    )
    parser.add_argument(
        "--walk-forward",
        action="store_true",
        help="追加按天滚动重拟合的回测（结构性参数用 --struct-days、短期参数用 --short-days）",
    )
    parser.add_argument(
        "--struct-days", type=int, default=15, help="结构性参数窗口（κ/A、α），默认 15 天"
    )
    parser.add_argument(
        "--short-days", type=int, default=5, help="短期参数窗口（信号、β），默认 5 天"
    )
    parser.add_argument(
        "--source",
        choices=("auto", "replay", "export"),
        default="auto",
        help="auto：有导出文件就用它并质检，否则读逐日回放 CSV",
    )
    args = parser.parse_args()

    symbols = ["159981", "113052"] if args.symbol == "all" else [args.symbol]
    output_dir = OUTPUT_ROOT
    output_dir.mkdir(parents=True, exist_ok=True)
    say = _Tee(output_dir / "summary.txt")
    summary: list[dict[str, object]] = []
    export_dir = Path(args.export_dir)
    for symbol in symbols:
        spec = spec_for(symbol)
        data_dir = Path(args.data_root) / symbol / "ticks"
        export_path = None
        if args.source in ("auto", "export"):
            matches = sorted(export_dir.glob(f"*{symbol}*tick*.csv"))
            if matches:
                export_path = matches[-1]
            elif args.source == "export":
                say(f"[{symbol}] {export_dir} 下没有找到 *{symbol}*tick*.csv")
        result = run_symbol(
            spec,
            data_dir,
            args.days,
            say,
            export_path=export_path,
            walk_forward=args.walk_forward,
            struct_days=args.struct_days,
            short_days=args.short_days,
        )
        if result:
            summary.append(result)

    if summary:
        say("\n===== 汇总 =====")
        say(
            f"{'代码':<8}{'天数':>4}{'PnL':>10}{'gross':>10}{'费':>8}"
            f"{'成交':>7}{'edge':>7}{'|q|':>6}{'IR':>7}{'同质p':>9}"
        )
        for row in summary:
            say(
                f"{row['symbol']:<8}{row['days']:>4.0f}{row['pnl']:>10,.0f}"
                f"{row['gross']:>10,.0f}{row['fee']:>8,.0f}{row['fills']:>7.0f}"
                f"{row['edge']:>7.2f}{row['mean_abs_position']:>6.0f}"
                f"{row['ir']:>7.2f}{row['homogeneity_p']:>9.1e}"
            )
        _write_csv(output_dir / "summary.csv", summary)
    say.save()
    print(f"\n输出目录：{output_dir}")


if __name__ == "__main__":
    main()
