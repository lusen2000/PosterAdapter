"""Plain data types shared by parser, planner and renderer."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Element:
    type: str                      # brand / headline / subhead / body / price / date / cta / disclaimer / logo / image
    text: str = ""
    bbox: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)  # normalized x0,y0,x1,y1
    priority: int = 1              # 1 keep, 2 secondary, 3 droppable
    style: dict = field(default_factory=dict)  # color, pill, bold, score, hpx
    asset: str | None = None       # filename inside the assets folder
    aspect: float | None = None    # asset width / height


@dataclass
class Background:
    kind: str = "flat"             # flat / gradient / photo
    color: str = "#ffffff"         # flat colour, or dominant colour for photo backgrounds
    grad_from: str = "#ffffff"
    grad_to: str = "#ffffff"
    angle: float = 90.0
    asset: str | None = None       # full-bleed artwork image inside the assets folder
    texture: float = 0.0           # share of non-text pixels with local luma texture (artwork backdrop)


@dataclass
class Spec:
    width: int
    height: int
    background: Background
    elements: list[Element] = field(default_factory=list)
    palette: list[str] = field(default_factory=list)
    note: str = ""
