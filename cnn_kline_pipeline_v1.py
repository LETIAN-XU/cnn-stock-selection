#!/usr/bin/env python3
"""Small, dependency-light CNN K-line feature and on-demand image pipeline.

The module is deliberately independent from the retired dataset/image trees.
It consumes the active qfq source and keeps rendered images
in a bounded in-memory LRU cache so a full PNG tree is never required.
"""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw


PRICE_RENAME = {
    "日期": "date", "股票代码": "symbol", "开盘": "open", "收盘": "close",
    "最高": "high", "最低": "low", "成交量": "volume", "成交额": "amount",
    "振幅": "amplitude", "涨跌幅": "pct_change", "涨跌额": "change", "换手率": "turnover",
}
PRICE_FIELDS = ["date", "open", "high", "low", "close", "volume", "amount"]
FORMAL_IMAGE_SIZE = 320
MA_STYLES = {
    "ma5": ("#1F78B4", 2), "ma10": ("#F2A900", 2), "ma20": ("#D95F5F", 1),
    "ma30": ("#2CA25F", 1), "ma60": ("#8E6BBE", 1),
}


def prepare_features(raw: pd.DataFrame, ticker: str, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """Normalize one qfq ticker and derive the PDF-aligned indicators."""
    d = raw.rename(columns={k: v for k, v in PRICE_RENAME.items() if k in raw.columns}).copy()
    missing = set(PRICE_FIELDS) - set(d.columns)
    if missing:
        raise ValueError(f"{ticker}: missing columns {sorted(missing)}")
    d["date"] = pd.to_datetime(d["date"], errors="raise")
    d = d.drop_duplicates("date", keep="last").set_index("date").sort_index()
    d = d.reindex(calendar)
    d.index.name = "date"
    d["ticker"] = ticker
    for c in ["open", "high", "low", "close", "volume", "amount"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    valid = d[["open", "high", "low", "close"]].gt(0).all(axis=1) & d["volume"].ge(0)
    d.loc[~valid, ["open", "high", "low", "close", "volume", "amount"]] = np.nan
    for window in (5, 10, 20, 30, 60):
        d[f"ma{window}"] = d["close"].rolling(window, min_periods=window).mean()
    ema12 = d["close"].ewm(span=12, adjust=False, min_periods=12, ignore_na=False).mean()
    ema26 = d["close"].ewm(span=26, adjust=False, min_periods=26, ignore_na=False).mean()
    d["macd_dif"] = ema12 - ema26
    d["macd_dea"] = d["macd_dif"].ewm(span=9, adjust=False, min_periods=9, ignore_na=False).mean()
    d["macd_hist"] = 2.0 * (d["macd_dif"] - d["macd_dea"])
    d["valid"] = valid
    d["image_ready_i60"] = (
        valid.astype(np.int8).rolling(60, min_periods=60).sum().eq(60)
        & d[["ma5", "ma10", "ma20", "ma30", "ma60", "macd_dif", "macd_dea", "macd_hist"]].notna().all(axis=1)
    )
    return d.reset_index()


class KlineImageLRU:
    """Bounded in-memory image cache keyed by ticker/date/window."""

    def __init__(self, max_images: int = 256, image_size: int = FORMAL_IMAGE_SIZE):
        if max_images < 1:
            raise ValueError("max_images must be positive")
        self.max_images = int(max_images)
        self.image_size = int(image_size)
        self._cache: OrderedDict[tuple, Image.Image] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key: tuple) -> Image.Image | None:
        image = self._cache.get(key)
        if image is None:
            self.misses += 1
            return None
        self.hits += 1
        self._cache.move_to_end(key)
        return image.copy()

    def put(self, key: tuple, image: Image.Image) -> None:
        self._cache[key] = image.copy()
        self._cache.move_to_end(key)
        while len(self._cache) > self.max_images:
            self._cache.popitem(last=False)

    @property
    def size(self) -> int:
        return len(self._cache)

    def stats(self) -> dict:
        return {"max_images": self.max_images, "current_images": self.size, "hits": self.hits, "misses": self.misses}


def _draw_chart(features: pd.DataFrame, end_pos: int, window: int, image_size: int) -> Image.Image:
    if window not in (20, 40, 60):
        raise ValueError("window must be 20, 40 or 60")
    start = int(end_pos) - window + 1
    if start < 0 or end_pos >= len(features):
        raise ValueError("insufficient bars for requested window")
    cols = ["open", "high", "low", "close", "volume", "ma5", "ma10", "ma20", "ma30", "ma60", "macd_dif", "macd_dea", "macd_hist"]
    frame = features.iloc[start : end_pos + 1]
    # The final image window must be fully valid.  Indicators are calculated
    # on the complete pre-window history by ``prepare_features``; warm-up NaNs
    # are therefore never silently drawn into a formal image.
    if frame[cols].isna().any().any():
        raise ValueError("window contains missing OHLCV/MA/MACD values")
    scale = 4
    canvas = image_size * scale
    image = Image.new("RGB", (canvas, canvas), "#D3D6DC")
    draw = ImageDraw.Draw(image)
    left, right = 5 * scale, (image_size - 5) * scale
    price_top, price_bottom = 4 * scale, 94 * scale
    volume_top, volume_bottom = 101 * scale, 126 * scale
    macd_top, macd_bottom = 133 * scale, 156 * scale
    n = len(frame)
    step = (right - left) / n
    candle_width = max(2 * scale, int(step * 0.55))
    up, down = "#E31A1C", "#079447"
    price_values = np.concatenate([frame[c].to_numpy(float) for c in ["high", "low", *MA_STYLES]])
    price_values = price_values[np.isfinite(price_values)]
    pmin, pmax = float(np.nanmin(price_values)), float(np.nanmax(price_values))
    pad = max((pmax - pmin) * 0.05, max(abs(pmax), 1.0) * 0.001)
    pmin, pmax = pmin - pad, pmax + pad
    span = max(pmax - pmin, 1e-12)
    py = lambda v: int(price_bottom - (float(v) - pmin) / span * (price_bottom - price_top))
    xs = [int(left + (i + 0.5) * step) for i in range(n)]
    for i, x in enumerate(xs):
        o, h, l, c = (float(frame.iloc[i][k]) for k in ("open", "high", "low", "close"))
        color = up if c >= o else down
        draw.line((x, py(h), x, py(l)), fill=color, width=scale)
        y1, y2 = sorted((py(o), py(c)))
        if y2 - y1 < scale:
            y2 = y1 + scale
        draw.rectangle((x - candle_width // 2, y1, x + candle_width // 2, y2), fill=color)
    for key, (color, width) in MA_STYLES.items():
        points = [(x, py(v)) for x, v in zip(xs, frame[key]) if np.isfinite(v)]
        if len(points) >= 2:
            draw.line(points, fill=color, width=width * scale // 2 or 1)
    vmax = max(float(frame["volume"].max()), 1e-12)
    for i, x in enumerate(xs):
        c = float(frame.iloc[i]["close"]); o = float(frame.iloc[i]["open"])
        h = int(float(frame.iloc[i]["volume"]) / vmax * (volume_bottom - volume_top))
        draw.rectangle((x - candle_width // 2, volume_bottom - h, x + candle_width // 2, volume_bottom), fill=up if c >= o else down)
    macd = np.concatenate([frame[k].to_numpy(float) for k in ("macd_dif", "macd_dea", "macd_hist")])
    macd = macd[np.isfinite(macd)]
    mabs = max(float(np.max(np.abs(macd))), 1e-12)
    zero = (macd_top + macd_bottom) // 2
    my = lambda v: int(zero - float(v) / mabs * ((macd_bottom - macd_top) / 2))
    draw.line((left, zero, right, zero), fill="#7A7F87", width=scale)
    for x, v in zip(xs, frame["macd_hist"]):
        if np.isfinite(v):
            y = my(v); draw.rectangle((x - max(scale, candle_width // 3), min(zero, y), x + max(scale, candle_width // 3), max(zero, y)), fill=up if v >= 0 else down)
    dif_points = [(x, my(v)) for x, v in zip(xs, frame["macd_dif"]) if np.isfinite(v)]
    dea_points = [(x, my(v)) for x, v in zip(xs, frame["macd_dea"]) if np.isfinite(v)]
    if len(dif_points) >= 2:
        draw.line(dif_points, fill=MA_STYLES["ma5"][0], width=scale)
    if len(dea_points) >= 2:
        draw.line(dea_points, fill=MA_STYLES["ma10"][0], width=scale)
    return image.resize((image_size, image_size), Image.Resampling.LANCZOS)


class OnDemandKlineRenderer:
    """Renderer with bounded ticker-frame and image caches for training use."""

    def __init__(self, frame_loader, max_images: int = 256, max_ticker_frames: int = 8, image_size: int = FORMAL_IMAGE_SIZE):
        self.frame_loader = frame_loader
        self.image_size = image_size
        self.images = KlineImageLRU(max_images=max_images, image_size=image_size)
        self.max_ticker_frames = int(max_ticker_frames)
        self.frames: OrderedDict[str, pd.DataFrame] = OrderedDict()

    def _frame(self, ticker: str) -> pd.DataFrame:
        if ticker in self.frames:
            self.frames.move_to_end(ticker)
            return self.frames[ticker]
        frame = self.frame_loader(ticker)
        self.frames[ticker] = frame
        self.frames.move_to_end(ticker)
        while len(self.frames) > self.max_ticker_frames:
            self.frames.popitem(last=False)
        return frame

    def render(self, ticker: str, signal_date: str | pd.Timestamp, window: int) -> Image.Image:
        frame = self._frame(ticker)
        date = pd.Timestamp(signal_date)
        positions = np.flatnonzero(frame["date"].to_numpy(dtype="datetime64[ns]") == np.datetime64(date))
        if len(positions) != 1:
            raise KeyError(f"{ticker}: signal date not unique/present: {date.date()}")
        pos = int(positions[0])
        key = (ticker, date.strftime("%Y%m%d"), int(window), self.image_size)
        cached = self.images.get(key)
        if cached is not None:
            return cached
        image = _draw_chart(frame, pos, window, self.image_size)
        self.images.put(key, image)
        return image.copy()

    def stats(self) -> dict:
        return {"image_cache": self.images.stats(), "ticker_frame_cache_size": len(self.frames), "max_ticker_frames": self.max_ticker_frames}


__all__ = ["prepare_features", "KlineImageLRU", "OnDemandKlineRenderer"]
