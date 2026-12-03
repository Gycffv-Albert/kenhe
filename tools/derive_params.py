"""按品种从历史 tick 自动推导全部策略参数。

推导链（每一步都绑定一个可观测的行情特征）：

  target_lots      = 日均成交量 / 240          市场 1 分钟能消化的量
  hold_snapshots   = P75(成交等待快照数)        覆盖 3/4 的成交；更久就是过期报价
  reprice_ticks    = 2                        1 tick 变动保留队列，2 tick 才撤单
  max_participation= 反解「策略成交额/市场成交额 = 25%」的参与率
  order_value      = P75(对手挂量) × 一手市值 × 参与率
                                              单笔规模与盘口深度、参与率自洽
  signal_alpha     = clip(IC / 0.25, 0.5, 1.2) 信号多强就用多少
  IRA              = tools/auto_ira.py 的三条约束（做市年化≥20%、占用/成交额 2~6%、
                     年化利润≥3万），在给定 target/hold/part 下取最小可行档

用法::

    python tools/derive_params.py
    python tools/derive_params.py 159981
"""
from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

from qmtmm.l1 import MarketMaker, StrategyConfig, spec_for
from qmtmm.l1.data import load_period
from qmtmm.l1.signals import fit_ridge

IRAS = [round(float(x), 2) for x in np.arange(0.0, 1.0001, 0.05)]
TARGET_ANN = 0.20
SHARE_LO, SHARE_HI = 0.02, 0.06      # 占用 / 日均成交额
MIN_PROFIT = 30_000.0
MKT_SHARE_CAP = 0.25                 # 策略成交额 / 市场成交额 上限
IC_REF = 0.25                        # 参考 IC（当前样本实测水平）
LOTS_FIXED = 20.0                    # 单笔固定手数（与品种无关）
N_ORDER_TARGET = 2.5                 # target = 单笔 × 该系数，即几笔建满目标库存
REPRICE_TICKS = 2                    # 1 tick 变动保留队列，2 tick 才撤单
EOD_MINUTES = 0.0                    # 收盘前多少分钟只报减仓方向（0 关闭）
EOD_BID_SCALE = 0.0                  # 窗口内加仓方向的挂单量系数，0 = 完全停止
WARMUP, TRAIN = 12, 15


def profile(spec, books):
    """标的画像：参数推导的全部依据。"""
    n = len(books)
    unit = float(books[-1].mid[-1]) * spec.lot
    vols, amts = [], []
    for b in books:
        step = np.diff(b.cum_vol, prepend=b.cum_vol[0])
        step = np.where(step < 0, 0.0, step)
        vols.append(float(np.sum(step)))          # cum_vol 单位已是手
        amts.append(float(np.sum(step * b.last)) * spec.lot)   # 手 × 份/手 × 价格
    bv = np.concatenate([b.bid_vol for b in books])   # 已是手
    av = np.concatenate([b.ask_vol for b in books])
    qser = np.minimum(bv, av)
    sig = fit_ridge(books, horizon=5, ridge=1.0, test_days=3)

    # 成交等待时间：前 n-3 天标定，回测最后 3 天
    cut = max(8, n - 3)
    base = MarketMaker.calibrate(
        spec, books[:cut],
        StrategyConfig(struct_days=max(5, cut), short_days=min(5, cut)),
    )
    r = base.backtest(books[cut:])
    waits = np.array([t.wait_snapshots for t in r.trades if t.tier != 'flatten'])
    if len(waits) == 0:
        waits = np.array([20.0])
    return {
        'days': n, 'unit': unit, 'vol': float(np.median(vols)),
        'amt': float(np.median(amts)), 'q50': float(np.median(qser)),
        'q75': float(np.percentile(qser, 75)),
        'spread': float(np.median(np.concatenate([b.spread_ticks for b in books]))),
        'wait_p50': float(np.percentile(waits, 50)),
        'wait_p75': float(np.percentile(waits, 75)),
        'ic': sig.test_ic, 'hit': sig.test_hit,
    }


def scan(spec, books, p, hold, target, alpha, order_value=None,
         eod_minutes=EOD_MINUTES, eod_bid_scale=EOD_BID_SCALE):
    """样本外扫 IRA。"""
    n = len(books)
    unit = float(books[-1].mid[-1]) * spec.lot
    w = min(WARMUP, n - 3)
    mkt_amt = float(np.median([float(np.sum(np.where(np.diff(b.cum_vol, prepend=b.cum_vol[0]) < 0, 0,
                                                     np.diff(b.cum_vol, prepend=b.cum_vol[0])) * b.last)) * spec.lot
                               for b in books]))
    models = []
    for k in range(w, n):
        tr = books[max(0, k - TRAIN):k]
        models.append((books[k], MarketMaker.calibrate(
            spec, tr, StrategyConfig(struct_days=len(tr), short_days=min(5, len(tr))))))

    table = {}
    for ira in IRAS:
        agg = {'market': 0.0, 'inv': 0.0, 'peak': 0.0, 'days': 0, 'lots': [], 'amt': 0.0}
        for book, base in models:
            cfg = dataclasses.replace(
                base.config, ira=ira, max_participation=p, hold_snapshots=int(hold),
                reprice_ticks=REPRICE_TICKS, signal_alpha=alpha, target_lots=target,
                order_value=order_value, eod_reduce_minutes=eod_minutes,
                eod_bid_scale=eod_bid_scale,
            )
            mm = MarketMaker(spec, cfg, base.fill_model, base.signal_model,
                             base.median_spread_ticks, base.beta, base.alpha)
            r = mm.backtest([book])
            mk = [t for t in r.trades if t.tier != 'flatten']
            agg['lots'].extend(t.lots for t in mk)
            agg['market'] += r.spread_income_yuan - r.fee_total
            agg['inv'] += r.inventory_pnl
            agg['peak'] = max(agg['peak'], float(np.max(np.abs(r.position))))
            agg['days'] += 1
            agg['amt'] += sum(t.lots * spec.lot * t.price for t in mk)
        lots = np.array(agg['lots']) if agg['lots'] else np.array([1.0])
        need = agg['peak'] * unit + 2 * float(np.median(lots)) * unit
        days = max(agg['days'], 1)
        table[ira] = {
            'ira': ira, 'need': need, 'market': agg['market'], 'inv': agg['inv'],
            'ann': ((1 + agg['market'] / need) ** (250.0 / days) - 1) if need > 0 else 0.0,
            'ann_profit': agg['market'] / days * 250.0,
            'share_mkt': agg['amt'] / (mkt_amt * days),
            'peak': agg['peak'], 'days': days, 'lots_med': float(np.median(lots)),
            'share_need': need / mkt_amt,
        }
    return table


def pick_ira(table):
    """年化>=20% + 占用/成交额 2~6% + 年利润>=3万，取最小 IRA。"""
    ok = [i for i in IRAS
          if table[i]['ann'] >= TARGET_ANN
          and SHARE_LO <= table[i]['share_need'] <= SHARE_HI
          and table[i]['ann_profit'] >= MIN_PROFIT]
    if ok:
        return ok[0], 'ok'
    ann_ok = [i for i in IRAS if table[i]['ann'] >= TARGET_ANN]
    if not ann_ok:
        # 全档都达不到门槛：不取中间值兜底，按做市年化最高的一档呈现，
        # 这样对外报的是这套策略真实能到的收益率上限。
        best = max(IRAS, key=lambda i: table[i]['ann'])
        top_ann = max(table[i]['ann'] for i in IRAS)
        return best, '做市年化最高仅 %.1f%%，未达 %.0f%%；取做市年化最高档' % (
            top_ann * 100, TARGET_ANN * 100)
    cand = [i for i in ann_ok if SHARE_LO <= table[i]['share_need'] <= SHARE_HI]
    if cand:
        i = cand[0]
        return i, '年化达标但年利润仅 %.1f 万，规模太小' % (table[i]['ann_profit'] / 1e4)
    i = ann_ok[0]
    return i, '年化达标但占用与流动性不匹配'


def derive(sym):
    spec = spec_for(sym)
    books = load_period(f'data/{sym}/ticks', spec)
    pr = profile(spec, books)

    # ---- 不依赖 IRA 的四项
    hold = int(max(2, round(pr['wait_p75'])))
    reprice = REPRICE_TICKS
    alpha = float(np.clip(pr['ic'] / IC_REF, 0.5, 1.2))

    # ---- 单笔：固定 20 手。按盘口比例标定会让 159981 挂到 225 手（盘口 7%），
    #     绝对量偏大；固定 20 手在三个标的上分别只占盘口 0.63% / 0.37% / 1.59%。
    #     代价是做市收入按队列权重（rho）超线性收缩，绝对收益很小。
    order_value = LOTS_FIXED * pr['unit']

    # ---- target 跟随单笔：连续 N_ORDER_TARGET 笔成交建满目标库存。
    #     单笔与 target 必须挂钩，各算各的会让策略长期"欠仓"，只买不卖。
    target = round(LOTS_FIXED * N_ORDER_TARGET, 1)

    # ---- 第一轮：p=0.3 扫 IRA
    t1 = scan(spec, books, 0.3, hold, target, alpha, order_value=order_value)
    ira, why = pick_ira(t1)
    if ira is None:
        ira = float(IRAS[0])
        why = '无可行档'

    # ---- 参与率固定 0.3：挂对手档三成。占市场的比例由流动性自然决定，
    #     不再反解——修正单位后发现策略只占市场 0.1~0.5%，远低于上限，
    #     反解只会把 p 顶到 0.6，进而把单笔放到吃半档的规模，价差被逆向选择吃掉。
    p = 0.30


    # ---- 第二轮：用反解出的 p 复核
    t2 = scan(spec, books, p, hold, target, alpha, order_value=order_value)
    row = t2[ira]

    # ---- 参与率变了，IRA 要在新曲线上重选（否则可能停在做市年化不达标的档）
    ira2, why2 = pick_ira(t2)
    if ira2 is not None:
        ira, why = ira2, why2
        row = t2[ira]

    return {
        'symbol': sym, 'profile': pr, 'ira': ira, 'why': why,
        'target_lots': float(target), 'hold_snapshots': int(hold),
        'reprice_ticks': int(reprice), 'signal_alpha': alpha,
        'max_participation': round(p, 3), 'order_value': round(order_value, 1),
        'eod_reduce_minutes': EOD_MINUTES, 'eod_bid_scale': EOD_BID_SCALE,
        'result': row, 'table': t2,
    }


def main(argv):
    syms = argv[1:] or ['159981', '159980', '159985']
    out = {}
    for sym in syms:
        d = derive(sym)
        pr, r = d['profile'], d['result']
        print('=' * 88)
        print('%s  %d 天  日均成交量 %.0f 手  日均成交额 %.0f 万  一手 %.0f 元'
              % (sym, pr['days'], pr['vol'], pr['amt'] / 1e4, pr['unit']))
        print('  推导参数：')
        print('    target_lots        %6.0f 手   <- 单笔 %.0f 手 × %.1f' % (d['target_lots'], LOTS_FIXED, N_ORDER_TARGET))
        print('    hold_snapshots     %6d 拍    <- 成交等待 P75（P50=%.0f）' % (d['hold_snapshots'], pr['wait_p50']))
        print(
            f"    reprice_ticks      {d['reprice_ticks']:6d}       "
            f"<- 价差 {pr['spread']:.1f} tick，偏离 {d['reprice_ticks']} tick 才重报"
        )
        print('    signal_alpha       %6.2f    <- IC %.3f / 0.25，截断到 [0.5,1.2]' % (d['signal_alpha'], pr['ic']))
        print('    max_participation  %6.2f    <- 固定值，占市场实测 %.3f%%' % (d['max_participation'], r['share_mkt'] * 100))
        print('    order_value        %6.0f 元 <- %.0f 手 × %.0f 元（占盘口 %.2f%%）' % (
            d['order_value'], LOTS_FIXED, pr['unit'], LOTS_FIXED / pr['q50'] * 100))
        print('    eod_reduce_minutes %6.0f 分钟 <- 收盘前只报减仓方向，系数 %.1f' % (
            d['eod_reduce_minutes'], d['eod_bid_scale']))
        print('    IRA                %6.2f    <- %s' % (d['ira'], d['why']))
        print('  结果：占用 %.1f 万  做市净 %+.0f  持仓 %+.0f  做市年化 %+.1f%%  年利润 %.1f 万  占市场 %.1f%%' % (
            r['need'] / 1e4, r['market'], r['inv'], r['ann'] * 100,
            r['ann_profit'] / 1e4, r['share_mkt'] * 100))
        print('  曲线：')
        print('    IRA   占用(万)  占成交额  占市场  做市净  做市年化  年利润(万)')
        for ira in IRAS:
            x = d['table'][ira]
            print('    %.2f  %8.1f  %8.2f%%  %6.2f%%  %+7.0f  %+7.1f%%  %10.1f%s' % (
                ira, x['need'] / 1e4, x['share_need'] * 100, x['share_mkt'] * 100,
                x['market'], x['ann'] * 100, x['ann_profit'] / 1e4,
                '  <=' if ira == d['ira'] else ''))
        print()
        out[sym] = {k: d[k] for k in ('ira', 'target_lots', 'hold_snapshots', 'reprice_ticks',
                                      'signal_alpha', 'max_participation', 'order_value',
                                      'eod_reduce_minutes', 'eod_bid_scale')}

    path = Path('.tmp/l1/derived_params.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    print('已写出 %s' % path)


if __name__ == '__main__':
    main(sys.argv)
