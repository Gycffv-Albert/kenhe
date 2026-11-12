(() => {
  "use strict";

  const byId = (id) => document.getElementById(id);
  const currencyFormatter = new Intl.NumberFormat("zh-CN", {
    style: "currency",
    currency: "CNY",
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });
  const countFormatter = new Intl.NumberFormat("zh-CN");
  const state = {
    snapshot: null,
    refreshMs: 1000,
    seriesMode: "day",
    chartPoints: [],
    chartLayout: null,
    hoverIndex: null,
    pollTimer: null,
    polling: false,
    connectionError: false,
  };

  const numberValue = (value, fallback = 0) => {
    const parsed = Number(value);
    return Number.isFinite(parsed) ? parsed : fallback;
  };

  const formatCurrency = (value, signed = false) => {
    const number = numberValue(value);
    const formatted = currencyFormatter.format(Math.abs(number));
    if (number < -0.000001) {
      return `-${formatted}`;
    }
    if (signed && number > 0.000001) {
      return `+${formatted}`;
    }
    return formatted;
  };

  const formatPercent = (value, signed = true) => {
    const number = numberValue(value) * 100;
    const prefix = signed && number > 0.000001 ? "+" : "";
    return `${prefix}${number.toFixed(2)}%`;
  };

  const formatBps = (value) => {
    const number = numberValue(value);
    const prefix = number > 0.000001 ? "+" : "";
    return `${prefix}${number.toFixed(2)} bp`;
  };

  const formatPrice = (value) => {
    const number = numberValue(value);
    return number > 0 ? number.toFixed(4) : "--";
  };

  const formatCount = (value) => countFormatter.format(numberValue(value));

  const formatClock = (value, fallback = "--:--:--") => {
    if (!value) {
      return fallback;
    }
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) {
      return fallback;
    }
    return date.toLocaleTimeString("zh-CN", {
      hour12: false,
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });
  };

  const formatShortTime = (value) => {
    if (!value) {
      return "--";
    }
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) {
      return String(value).slice(0, 8);
    }
    return date.toLocaleTimeString("zh-CN", {
      hour12: false,
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });
  };

  const formatElapsed = (startedAt, finishedAt) => {
    if (!startedAt) {
      return "策略尚未启动";
    }
    const start = new Date(startedAt).getTime();
    const end = finishedAt ? new Date(finishedAt).getTime() : Date.now();
    if (!Number.isFinite(start) || !Number.isFinite(end) || end < start) {
      return "运行时间 --";
    }
    const seconds = Math.floor((end - start) / 1000);
    const hours = Math.floor(seconds / 3600);
    const minutes = Math.floor((seconds % 3600) / 60);
    const remainder = seconds % 60;
    return `已运行 ${String(hours).padStart(2, "0")}:${String(minutes).padStart(2, "0")}:${String(remainder).padStart(2, "0")}`;
  };

  const setTone = (element, value) => {
    if (!element) {
      return;
    }
    element.classList.remove("rise", "fall", "neutral");
    const number = numberValue(value);
    if (number > 0.000001) {
      element.classList.add("rise");
    } else if (number < -0.000001) {
      element.classList.add("fall");
    } else {
      element.classList.add("neutral");
    }
  };

  const setMicroState = (element, label, tone = "neutral") => {
    if (!element) {
      return;
    }
    element.textContent = label;
    element.classList.remove("positive", "negative", "warning", "neutral");
    element.classList.add(tone);
  };

  const renderConnection = () => {
    const pill = byId("connection-pill");
    const label = byId("connection-text");
    const snapshot = state.snapshot;
    pill.classList.remove(
      "status-live",
      "status-idle",
      "status-error",
      "status-loading",
    );
    if (state.connectionError) {
      pill.classList.add("status-error");
      label.textContent = "数据中断";
      return;
    }
    if (!snapshot) {
      pill.classList.add("status-loading");
      label.textContent = "连接中";
      return;
    }
    if (snapshot.status === "running") {
      pill.classList.add("status-live");
      label.textContent = "运行中";
      return;
    }
    if (snapshot.status === "error") {
      pill.classList.add("status-error");
      label.textContent = "运行异常";
      return;
    }
    pill.classList.add("status-idle");
    label.textContent = snapshot.status === "stopped" ? "已停止" : "准备中";
  };

  const renderClock = () => {
    const now = new Date();
    byId("clock").textContent = now.toLocaleTimeString("zh-CN", {
      hour12: false,
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });
    const marketTime = state.snapshot?.market_time;
    if (marketTime) {
      const date = new Date(marketTime);
      if (!Number.isNaN(date.getTime())) {
        byId("market-date").textContent = date.toLocaleDateString("zh-CN", {
          month: "2-digit",
          day: "2-digit",
        });
      }
    }
    if (state.snapshot) {
      byId("runtime-note").textContent = formatElapsed(
        state.snapshot.started_at,
        state.snapshot.finished_at,
      );
    }
  };

  const renderKpis = (snapshot) => {
    const pnl = snapshot.pnl || {};
    const account = snapshot.account || {};
    const dayPnl = numberValue(pnl.day);
    const totalPnl = numberValue(pnl.total);
    const drawdown = numberValue(pnl.max_drawdown);

    byId("day-pnl").textContent = formatCurrency(dayPnl, true);
    byId("day-pnl-pct").textContent = formatPercent(pnl.day_pct);
    setTone(byId("day-pnl"), dayPnl);
    setTone(byId("day-pnl-pct"), dayPnl);

    byId("total-pnl").textContent = formatCurrency(totalPnl, true);
    byId("total-pnl-pct").textContent = formatPercent(pnl.total_pct);
    setTone(byId("total-pnl"), totalPnl);
    setTone(byId("total-pnl-pct"), totalPnl);

    byId("equity").textContent = formatCurrency(account.equity);
    byId("equity-note").textContent =
      `日初权益 ${formatCurrency(account.day_start_equity)}`;
    byId("max-drawdown").textContent = formatPercent(drawdown, false);
    setTone(byId("max-drawdown"), drawdown);

    byId("mode-badge").textContent =
      snapshot.mode === "live" ? "实盘" : "模拟";
    const risk = snapshot.risk || {};
    if (snapshot.status === "error") {
      byId("pnl-state").textContent = snapshot.error_message || "运行异常";
    } else if (snapshot.status === "stopped") {
      byId("pnl-state").textContent = snapshot.stop_reason
        ? `已停止 · ${snapshot.stop_reason}`
        : "已停止";
    } else if (risk.forced_exit) {
      byId("pnl-state").textContent =
        `退出流程 · ${risk.exit_reason || "进行中"}`;
    } else if (risk.feed_stalled) {
      byId("pnl-state").textContent = "行情停滞，暂停报价";
    } else {
      byId("pnl-state").textContent = "实时权益已更新";
    }
  };

  const renderMarket = (snapshot) => {
    const market = snapshot.market || {};
    const risk = snapshot.risk || {};
    byId("instrument-code").textContent = market.code || "--";
    byId("bid-price").textContent = formatPrice(market.bid);
    byId("ask-price").textContent = formatPrice(market.ask);
    byId("mid-price").textContent = formatPrice(market.mid);
    byId("spread").textContent =
      market.spread > 0 ? `${formatPrice(market.spread)} / ${numberValue(market.spread_bps).toFixed(1)} bp` : "--";
    byId("trend").textContent = formatBps(market.trend_bps);
    byId("fair-price").textContent = formatPrice(market.fair);
    setTone(byId("trend"), market.trend_bps);

    if (risk.feed_stalled) {
      setMicroState(byId("feed-state"), "停滞", "negative");
    } else if (market.paused) {
      setMicroState(byId("feed-state"), "停牌", "warning");
    } else if (market.bid > 0 && market.ask > 0) {
      setMicroState(byId("feed-state"), "正常", "positive");
    } else {
      setMicroState(byId("feed-state"), "等待行情", "neutral");
    }
  };

  const renderPosition = (snapshot) => {
    const position = snapshot.position || {};
    const amount = numberValue(position.amount);
    const unrealized = numberValue(position.unrealized_pnl);
    const utilization = Math.max(0, numberValue(position.inventory_utilization));

    byId("position-amount").textContent = formatCount(amount);
    byId("position-value").textContent = formatCurrency(position.market_value);
    byId("avg-cost").textContent = formatPrice(position.avg_cost);
    byId("unrealized-pnl").textContent = formatCurrency(unrealized, true);
    byId("closeable-amount").textContent = formatCount(position.closeable);
    byId("inventory-utilization").textContent = formatPercent(utilization, false);
    byId("inventory-value").textContent = formatCurrency(position.market_value);
    byId("inventory-limit").textContent =
      `上限 ${formatCurrency(position.max_inventory_notional)}`;
    byId("inventory-bar").style.width =
      `${Math.min(100, Math.max(0, utilization * 100))}%`;
    byId("inventory-bar").style.backgroundColor =
      utilization >= 1 ? "var(--negative)" : utilization >= 0.8 ? "var(--warning)" : "var(--positive)";
    setTone(byId("unrealized-pnl"), unrealized);
    setMicroState(
      byId("position-side"),
      amount > 0 ? "持仓中" : "空仓",
      amount > 0 ? "warning" : "positive",
    );
  };

  const renderRisk = (snapshot) => {
    const risk = snapshot.risk || {};
    const openOrders = Array.isArray(snapshot.open_orders)
      ? snapshot.open_orders
      : [];
    const issues = [];
    if (risk.feed_stalled) {
      issues.push("行情停滞");
    }
    if (risk.order_query_unknown) {
      issues.push("委托未知");
    }
    if (risk.forced_exit) {
      issues.push("退出流程");
    }
    if (risk.position_stop) {
      issues.push("持仓止损");
    }
    if (risk.buy_pause) {
      issues.push("买入暂停");
    }
    if (risk.sell_pause) {
      issues.push("卖出暂停");
    }

    if (snapshot.status === "error") {
      setMicroState(byId("risk-summary"), "运行异常", "negative");
    } else if (issues.length) {
      setMicroState(byId("risk-summary"), issues[0], "negative");
    } else if (snapshot.status === "running") {
      setMicroState(byId("risk-summary"), "正常", "positive");
    } else {
      setMicroState(byId("risk-summary"), "未运行", "neutral");
    }

    byId("risk-exit").textContent = risk.forced_exit
      ? `已触发 · ${risk.exit_reason || "exit"}`
      : "未触发";
    byId("risk-feed").textContent = risk.feed_stalled ? "行情停滞" : "正常";
    byId("risk-orders").textContent = risk.order_query_unknown
      ? "查询未知"
      : "正常";
    byId("risk-buy-markout").textContent = formatBps(risk.buy_markout_bps);
    byId("risk-sell-markout").textContent = formatBps(risk.sell_markout_bps);
    byId("risk-quotes").textContent = openOrders.length
      ? `${openOrders.length} 笔活动委托`
      : "无活动委托";
    byId("risk-feed").classList.toggle("negative", Boolean(risk.feed_stalled));
    byId("risk-orders").classList.toggle(
      "negative",
      Boolean(risk.order_query_unknown),
    );
  };

  const appendCell = (row, text, className = "") => {
    const cell = document.createElement("td");
    cell.textContent = text;
    if (className) {
      cell.className = className;
    }
    row.appendChild(cell);
  };

  const renderOrders = (snapshot) => {
    const orders = Array.isArray(snapshot.open_orders)
      ? snapshot.open_orders
      : [];
    const body = byId("orders-body");
    body.replaceChildren();
    byId("open-order-count").textContent = formatCount(orders.length);

    if (!orders.length) {
      const row = document.createElement("tr");
      row.className = "empty-row";
      const cell = document.createElement("td");
      cell.colSpan = 5;
      cell.textContent = "暂无活动委托";
      row.appendChild(cell);
      body.appendChild(row);
      setMicroState(byId("order-state"), "空闲", "neutral");
      return;
    }

    const sides = new Set(orders.map((order) => order.side));
    setMicroState(
      byId("order-state"),
      sides.size > 1 ? "双边挂单" : "单边挂单",
      "positive",
    );
    orders.forEach((order) => {
      const row = document.createElement("tr");
      appendCell(
        row,
        order.side === "BUY" ? "买入" : "卖出",
        order.side === "BUY" ? "side-buy" : "side-sell",
      );
      appendCell(row, formatCount(order.amount));
      appendCell(row, formatPrice(order.limit));
      appendCell(row, formatCount(order.remaining));
      appendCell(row, formatShortTime(order.time));
      body.appendChild(row);
    });
  };

  const renderEvents = (snapshot) => {
    const events = Array.isArray(snapshot.events) ? snapshot.events : [];
    const list = byId("events-list");
    list.replaceChildren();
    byId("event-count").textContent = `${events.length} 条`;
    if (!events.length) {
      const item = document.createElement("li");
      item.className = "event-empty";
      item.textContent = "等待运行日志";
      list.appendChild(item);
      return;
    }
    events
      .slice()
      .reverse()
      .slice(0, 10)
      .forEach((event) => {
        const item = document.createElement("li");
        item.className = "event-item";
        const time = document.createElement("span");
        time.className = "event-time";
        time.textContent = (event.time || "").slice(-8);
        const level = document.createElement("span");
        level.className = "event-level";
        const rawLevel = String(event.level || "INFO").toUpperCase();
        level.textContent = rawLevel === "WARNING" ? "WARN" : rawLevel;
        if (rawLevel === "ERROR") {
          level.classList.add("error");
        } else if (rawLevel === "WARNING") {
          level.classList.add("warning");
        }
        const message = document.createElement("span");
        message.className = "event-message";
        message.textContent = event.message || "";
        item.append(time, level, message);
        list.appendChild(item);
      });
  };

  const renderFooter = (snapshot) => {
    byId("strategy-version").textContent =
      `策略版本 ${snapshot.strategy_version || "--"}`;
    byId("runtime-label").textContent =
      `运行模式 ${snapshot.mode === "live" ? "LIVE" : "PAPER"} / ${snapshot.runtime || "--"}`;
    byId("last-update").textContent =
      `最后更新 ${formatShortTime(snapshot.updated_at)}`;
  };

  const chartValue = (point) => numberValue(
    state.seriesMode === "total" ? point.total_pnl : point.day_pnl,
  );

  const drawChart = () => {
    const canvas = byId("pnl-chart");
    const tooltip = byId("chart-tooltip");
    const points = state.chartPoints;
    const empty = byId("chart-empty");
    const hasData = points.length > 0;
    empty.hidden = hasData;
    if (!hasData) {
      const context = canvas.getContext("2d");
      context.clearRect(0, 0, canvas.width, canvas.height);
      state.chartLayout = null;
      return;
    }

    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (width <= 0 || height <= 0) {
      return;
    }
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const pixelWidth = Math.round(width * dpr);
    const pixelHeight = Math.round(height * dpr);
    if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
      canvas.width = pixelWidth;
      canvas.height = pixelHeight;
    }
    const context = canvas.getContext("2d");
    context.setTransform(dpr, 0, 0, dpr, 0, 0);
    context.clearRect(0, 0, width, height);

    const styles = getComputedStyle(document.documentElement);
    const colors = {
      line: styles.getPropertyValue("--line").trim(),
      grid: "#e8e4da",
      text: styles.getPropertyValue("--ink-faint").trim(),
      ink: styles.getPropertyValue("--ink").trim(),
      rise: styles.getPropertyValue("--rise").trim(),
      fall: styles.getPropertyValue("--fall").trim(),
      surface: styles.getPropertyValue("--surface").trim(),
    };
    const padding = { top: 18, right: 16, bottom: 28, left: 70 };
    const plotWidth = Math.max(1, width - padding.left - padding.right);
    const plotHeight = Math.max(1, height - padding.top - padding.bottom);
    const values = points.map(chartValue);
    let minValue = Math.min(...values);
    let maxValue = Math.max(...values);
    const rawRange = maxValue - minValue;
    const valuePadding = rawRange > 0.000001
      ? rawRange * 0.18
      : Math.max(Math.abs(maxValue) * 0.08, 1);
    minValue -= valuePadding;
    maxValue += valuePadding;
    const valueRange = Math.max(maxValue - minValue, 0.000001);
    const xAt = (index) => points.length === 1
      ? padding.left + plotWidth / 2
      : padding.left + index / (points.length - 1) * plotWidth;
    const yAt = (value) =>
      padding.top + (maxValue - value) / valueRange * plotHeight;

    context.font = '10px "Cascadia Mono", Consolas, monospace';
    context.textBaseline = "middle";
    context.lineWidth = 1;
    for (let index = 0; index <= 4; index += 1) {
      const ratio = index / 4;
      const y = padding.top + ratio * plotHeight;
      const value = maxValue - ratio * valueRange;
      context.strokeStyle = colors.grid;
      context.beginPath();
      context.moveTo(padding.left, y + 0.5);
      context.lineTo(width - padding.right, y + 0.5);
      context.stroke();
      context.fillStyle = colors.text;
      context.textAlign = "right";
      context.fillText(formatChartAxis(value), padding.left - 10, y);
    }

    if (minValue < 0 && maxValue > 0) {
      const zeroY = yAt(0);
      context.save();
      context.setLineDash([4, 4]);
      context.strokeStyle = colors.line;
      context.beginPath();
      context.moveTo(padding.left, zeroY);
      context.lineTo(width - padding.right, zeroY);
      context.stroke();
      context.restore();
    }

    const lineColor = values[values.length - 1] >= 0
      ? colors.rise
      : colors.fall;
    const areaColor = values[values.length - 1] >= 0
      ? "rgba(197, 61, 52, 0.09)"
      : "rgba(8, 123, 105, 0.08)";
    const legend = byId("chart-legend-line");
    legend.classList.remove("positive", "negative", "rise", "fall");
    legend.classList.add(values[values.length - 1] >= 0 ? "rise" : "fall");

    context.beginPath();
    points.forEach((point, index) => {
      const x = xAt(index);
      const y = yAt(chartValue(point));
      if (index === 0) {
        context.moveTo(x, y);
      } else {
        context.lineTo(x, y);
      }
    });
    context.lineTo(xAt(points.length - 1), padding.top + plotHeight);
    context.lineTo(xAt(0), padding.top + plotHeight);
    context.closePath();
    context.fillStyle = areaColor;
    context.fill();

    context.beginPath();
    points.forEach((point, index) => {
      const x = xAt(index);
      const y = yAt(chartValue(point));
      if (index === 0) {
        context.moveTo(x, y);
      } else {
        context.lineTo(x, y);
      }
    });
    context.strokeStyle = lineColor;
    context.lineWidth = 2;
    context.lineJoin = "round";
    context.lineCap = "round";
    context.stroke();

    const lastIndex = points.length - 1;
    context.fillStyle = lineColor;
    context.beginPath();
    context.arc(xAt(lastIndex), yAt(values[lastIndex]), 3.5, 0, Math.PI * 2);
    context.fill();
    context.strokeStyle = colors.surface;
    context.lineWidth = 2;
    context.stroke();

    context.fillStyle = colors.text;
    context.textBaseline = "bottom";
    const labelIndexes = points.length === 1
      ? [0]
      : [0, Math.floor((points.length - 1) / 2), points.length - 1];
    labelIndexes.forEach((index, labelIndex) => {
      context.textAlign = labelIndex === 0
        ? "left"
        : labelIndex === labelIndexes.length - 1
          ? "right"
          : "center";
      context.fillText(
        formatShortTime(points[index].time),
        xAt(index),
        height - 6,
      );
    });

    state.chartLayout = {
      width,
      height,
      padding,
      plotWidth,
      points,
      xAt,
      yAt,
    };
    if (state.hoverIndex !== null && points[state.hoverIndex]) {
      const index = state.hoverIndex;
      const x = xAt(index);
      const y = yAt(chartValue(points[index]));
      context.save();
      context.strokeStyle = colors.ink;
      context.globalAlpha = 0.35;
      context.setLineDash([3, 3]);
      context.beginPath();
      context.moveTo(x, padding.top);
      context.lineTo(x, padding.top + plotHeight);
      context.stroke();
      context.restore();
      context.fillStyle = colors.ink;
      context.beginPath();
      context.arc(x, y, 4, 0, Math.PI * 2);
      context.fill();

      tooltip.hidden = false;
      tooltip.replaceChildren();
      const time = document.createElement("span");
      time.textContent = formatShortTime(points[index].time);
      const amount = document.createElement("strong");
      amount.textContent = formatCurrency(chartValue(points[index]), true);
      tooltip.append(time, amount);
      const tooltipWidth = 150;
      const left = x + 12 + tooltipWidth > width
        ? Math.max(8, x - tooltipWidth - 12)
        : x + 12;
      tooltip.style.left = `${left}px`;
      tooltip.style.top = `${Math.max(8, y - 52)}px`;
    } else {
      tooltip.hidden = true;
    }
  };

  const formatChartAxis = (value) => {
    const absolute = Math.abs(value);
    if (absolute >= 10000) {
      return `${(value / 10000).toFixed(1)}万`;
    }
    if (absolute >= 100) {
      return value.toFixed(0);
    }
    return value.toFixed(2);
  };

  const renderChart = (snapshot) => {
    const series = Array.isArray(snapshot.series) ? snapshot.series : [];
    state.chartPoints = series.filter((point) =>
      Number.isFinite(numberValue(
        state.seriesMode === "total" ? point.total_pnl : point.day_pnl,
        Number.NaN,
      )),
    );
    state.hoverIndex = null;
    byId("chart-title").textContent = state.seriesMode === "total"
      ? "本次运行累计曲线"
      : "日内收益曲线";
    byId("series-window").textContent =
      `最近 ${state.chartPoints.length} 个采样点`;
    drawChart();
  };

  const renderSnapshot = (snapshot) => {
    state.snapshot = snapshot;
    state.connectionError = false;
    renderConnection();
    renderKpis(snapshot);
    renderMarket(snapshot);
    renderPosition(snapshot);
    renderRisk(snapshot);
    renderOrders(snapshot);
    renderEvents(snapshot);
    renderChart(snapshot);
    renderFooter(snapshot);
    renderClock();
  };

  const renderFetchError = () => {
    state.connectionError = true;
    renderConnection();
    if (state.snapshot) {
      byId("pnl-state").textContent = "数据连接中断，等待恢复";
      setMicroState(byId("risk-summary"), "数据中断", "negative");
    }
  };

  const schedulePoll = () => {
    window.clearTimeout(state.pollTimer);
    const interval = document.hidden ? Math.max(state.refreshMs, 5000) : state.refreshMs;
    state.pollTimer = window.setTimeout(poll, interval);
  };

  const poll = async () => {
    if (state.polling) {
      return;
    }
    state.polling = true;
    try {
      const response = await fetch("/api/snapshot", {
        cache: "no-store",
        headers: { Accept: "application/json" },
      });
      if (!response.ok) {
        throw new Error(`snapshot request failed: ${response.status}`);
      }
      const snapshot = await response.json();
      state.refreshMs = Math.max(
        250,
        numberValue(snapshot.dashboard_refresh_seconds, 1) * 1000,
      );
      renderSnapshot(snapshot);
    } catch (error) {
      renderFetchError();
    } finally {
      state.polling = false;
      schedulePoll();
    }
  };

  const setSeriesMode = (mode) => {
    state.seriesMode = mode;
    byId("series-day").classList.toggle("is-active", mode === "day");
    byId("series-total").classList.toggle("is-active", mode === "total");
    if (state.snapshot) {
      renderChart(state.snapshot);
    }
  };

  const handleChartPointer = (event) => {
    const layout = state.chartLayout;
    if (!layout || !layout.points.length) {
      return;
    }
    const canvas = byId("pnl-chart");
    const rect = canvas.getBoundingClientRect();
    const x = Math.max(0, Math.min(rect.width, event.clientX - rect.left));
    const ratio = (x - layout.padding.left) / Math.max(layout.plotWidth, 1);
    const index = Math.round(
      Math.max(0, Math.min(1, ratio)) * (layout.points.length - 1),
    );
    if (index !== state.hoverIndex) {
      state.hoverIndex = index;
      drawChart();
    }
  };

  const bindEvents = () => {
    byId("series-day").addEventListener("click", () => setSeriesMode("day"));
    byId("series-total").addEventListener("click", () => setSeriesMode("total"));
    const canvas = byId("pnl-chart");
    canvas.addEventListener("pointermove", handleChartPointer);
    canvas.addEventListener("pointerleave", () => {
      state.hoverIndex = null;
      drawChart();
    });
    document.addEventListener("visibilitychange", () => {
      if (!document.hidden) {
        window.clearTimeout(state.pollTimer);
        poll();
      }
    });
    const resizeObserver = new ResizeObserver(() => drawChart());
    resizeObserver.observe(canvas.parentElement);
  };

  bindEvents();
  renderClock();
  window.setInterval(renderClock, 1000);
  poll();
})();
