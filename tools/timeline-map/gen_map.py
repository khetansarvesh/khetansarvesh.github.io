#!/usr/bin/env python3
"""
Generates the night-toned satellite-style city map that sits behind the timeline game.

Everything is drawn procedurally from a fixed seed: shorelines, piers, bridges, street grids,
blocks, lots, roofs, rooftop clutter, trees and shadows. No photo or map imagery is used.

Layout: an island between two rivers. Three wide avenues cross it at 30 %, 50 % and 70 % of the
height and continue over the water as bridges. The game draws its three tracks on those rows,
so the page must always show the map at full board height (see #timeline-map in the layout).

Usage:  python gen_map.py OUT_DIR [--preview]
Writes OUT_DIR/timeline-map.png (lossless master), OUT_DIR/timeline-map.webp and OUT_DIR/timeline-streets.png;
the last two go to assets/img.
Needs numpy, opencv-python-headless, shapely and pillow.
"""
import math
import random
import sys
import time

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union
from shapely.prepared import prep

SEED = 2026
WM, HM = 2880, 1440            # size of the finished map in pixels
SS = 2                         # supersampling factor while drawing
ROWS = [0.30 * HM, 0.50 * HM, 0.70 * HM]   # avenue centre lines = the game's three tracks
AVE_HALF = 13                  # half-width of those avenues

rnd = random.Random(SEED)
nrng = np.random.default_rng(SEED)
U = rnd.uniform
chance = lambda p: rnd.random() < p


def RX(x):                     # the layout was drafted on a 1315 x 746 sheet; these map it onto the image
    return 335 + 1.68 * x


def RY(y):
    return 1.93 * y


def R(pts):
    return [(RX(x), RY(y)) for x, y in pts]


def chaikin(pts, n=3):
    """Round the corners of an open polyline."""
    p = np.asarray(pts, float)
    for _ in range(n):
        q = np.empty((2 * len(p) - 2, 2))
        q[0::2] = 0.75 * p[:-1] + 0.25 * p[1:]
        q[1::2] = 0.25 * p[:-1] + 0.75 * p[1:]
        p = np.vstack([p[:1], q, p[-1:]])
    return p


def polys_of(g):
    """Polygons inside any shapely geometry."""
    if g is None or g.is_empty:
        return []
    if isinstance(g, Polygon):
        return [g]
    if hasattr(g, 'geoms'):
        out = []
        for h in g.geoms:
            out += polys_of(h)
        return out
    return []


# ── Drawing surface ────────────────────────────────────────────────────────────────────────────
class Canvas:
    """Albedo (what colour a surface is), height (for shadows) and a vegetation mask, supersampled."""

    def __init__(self, w, h, ox=0, oy=0):
        self.w, self.h, self.ox, self.oy = w, h, ox, oy
        self.alb = np.zeros((h * SS, w * SS, 3), np.uint8)
        self.hgt = np.zeros((h * SS, w * SS), np.float32)
        self.veg = np.zeros((h * SS, w * SS), np.uint8)

    def fx(self, pts):
        a = (np.asarray(pts, np.float64).reshape(-1, 2) - (self.ox, self.oy)) * (SS * 16)
        return np.round(a).astype(np.int32)

    def poly(self, pts, alb=None, hgt=None, veg=None):
        p = [self.fx(pts)]
        if alb is not None:
            cv2.fillPoly(self.alb, p, alb, cv2.LINE_8, 4)
        if hgt is not None:
            cv2.fillPoly(self.hgt, p, float(hgt), cv2.LINE_8, 4)
        if veg is not None:
            cv2.fillPoly(self.veg, p, int(veg), cv2.LINE_8, 4)

    def shape(self, g, alb=None, hgt=None, veg=None):
        for pg in polys_of(g):
            rings = [self.fx(pg.exterior.coords)] + [self.fx(r.coords) for r in pg.interiors]
            if alb is not None:
                cv2.fillPoly(self.alb, rings, alb, cv2.LINE_8, 4)
            if hgt is not None:
                cv2.fillPoly(self.hgt, rings, float(hgt), cv2.LINE_8, 4)
            if veg is not None:
                cv2.fillPoly(self.veg, rings, int(veg), cv2.LINE_8, 4)

    def disc(self, x, y, r, alb=None, hgt=None, veg=None):
        c = (int(round((x - self.ox) * SS * 16)), int(round((y - self.oy) * SS * 16)))
        rr = max(1, int(round(r * SS * 16)))
        if alb is not None:
            cv2.circle(self.alb, c, rr, alb, -1, cv2.LINE_8, 4)
        if hgt is not None:
            cv2.circle(self.hgt, c, rr, float(hgt), -1, cv2.LINE_8, 4)
        if veg is not None:
            cv2.circle(self.veg, c, rr, int(veg), -1, cv2.LINE_8, 4)

    def line(self, pts, width, alb=None, hgt=None, closed=False):
        p = [self.fx(pts)]
        t = max(1, int(round(width * SS)))
        if alb is not None:
            cv2.polylines(self.alb, p, closed, alb, t, cv2.LINE_8, 4)
        if hgt is not None:
            cv2.polylines(self.hgt, p, closed, float(hgt), t, cv2.LINE_8, 4)

    def blit(self, sub, mask_geom):
        """Copy a sub-canvas into this one through a polygon mask."""
        m = np.zeros(sub.hgt.shape, np.uint8)
        for pg in polys_of(mask_geom):
            cv2.fillPoly(m, [sub.fx(pg.exterior.coords)] + [sub.fx(r.coords) for r in pg.interiors], 255, cv2.LINE_8, 4)
        x0, y0 = int(round((sub.ox - self.ox) * SS)), int(round((sub.oy - self.oy) * SS))
        x1, y1 = x0 + m.shape[1], y0 + m.shape[0]
        cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, self.hgt.shape[1]), min(y1, self.hgt.shape[0])
        if cx1 <= cx0 or cy1 <= cy0:
            return
        sl = (slice(cy0 - y0, cy1 - y0), slice(cx0 - x0, cx1 - x0))
        dl = (slice(cy0, cy1), slice(cx0, cx1))
        mb = m[sl] > 0
        for name in ('alb', 'hgt', 'veg'):
            getattr(self, name)[dl][mb] = getattr(sub, name)[sl][mb]


def col(v, tint=(1, 1, 1)):
    """Albedo 0..1 (optionally tinted) -> colour triple."""
    return tuple(int(max(0, min(255, round(255 * v * t)))) for t in tint)


class Frame:
    """A street grid's own axes: u along the streets, v across them (not necessarily at right angles)."""

    def __init__(self, ang_u, ang_v=None, origin=(0, 0)):
        au = math.radians(ang_u)
        av = math.radians(ang_u + 90 if ang_v is None else ang_v)
        self.ox, self.oy = origin
        self.ux, self.uy, self.vx, self.vy = math.cos(au), math.sin(au), math.cos(av), math.sin(av)
        det = self.ux * self.vy - self.uy * self.vx
        self.iu = (self.vy / det, -self.vx / det)
        self.iv = (-self.uy / det, self.ux / det)

    def xy(self, u, v):
        return (self.ox + u * self.ux + v * self.vx, self.oy + u * self.uy + v * self.vy)

    def uv(self, x, y):
        x -= self.ox
        y -= self.oy
        return (x * self.iu[0] + y * self.iu[1], x * self.iv[0] + y * self.iv[1])

    def rect(self, u0, v0, u1, v1):
        return [self.xy(u0, v0), self.xy(u1, v0), self.xy(u1, v1), self.xy(u0, v1)]


# ── Layout ─────────────────────────────────────────────────────────────────────────────────────
A_Y, B_Y, C_Y = ROWS
ST = 11                        # ordinary street width (property line to property line)

SHORE_L = [(47, -10), (55, 50), (75, 110), (100, 170), (112, 215), (125, 265), (140, 300), (152, 350), (160, 400),
           (185, 440), (200, 470), (212, 520), (228, 580), (243, 640), (258, 700), (272, 756)]
SHORE_R = [(1075, -10), (1090, 30), (1105, 70), (1118, 100), (1130, 140), (1145, 190), (1160, 240), (1170, 280),
           (1185, 330), (1195, 380), (1205, 440), (1215, 500), (1222, 520), (1215, 560), (1200, 590), (1150, 625),
           (1080, 665), (1020, 705), (975, 735), (955, 756)]
EAST_HWY = [(1062, -10), (1080, 40), (1095, 80), (1105, 120), (1113, 160), (1122, 200), (1131, 240), (1142, 280),
            (1155, 330), (1168, 380), (1180, 430), (1188, 480), (1190, 520), (1183, 560), (1168, 590), (1130, 618),
            (1080, 648), (1020, 688), (975, 718), (935, 756)]
FAR_R = [(1280, -10), (1300, 60), (1330, 150), (1362, 260), (1385, 380), (1390, 480), (1370, 580), (1320, 660),
         (1250, 715), (1215, 756)]


def headland(pts, reach=62, top=395, bottom=515, fade=150):
    """Push the east shore out between rows 2 and 3, so that the last landmark roof stands on land."""
    ease = lambda t: t * t * (3 - 2 * t)
    pull = lambda y: ease(min(1, max(0, 1 - max(top - y, y - bottom, 0) / fade)))
    return [(x + reach * pull(y), y) for x, y in pts]


SHORE_R, EAST_HWY = headland(SHORE_R), headland(EAST_HWY)


# Diagonal avenues the car can drive on, as points in image pixels. Wherever one crosses two of the ROWS, the
# game has a lane: keep DIAGONALS in _layouts/timeline.html the same. Ends beyond the rows are scenery.
DIAGONALS = [
    [(700, -30), (1060, 432), (1330, 720), (1560, 1008), (1612, 1150)],
    [(1800, -30), (1510, 432), (1200, 720), (900, 1008)],
    [(480, -30), (700, 432), (930, 720), (1180, 1008), (1400, 1470)],
    [(1290, -30), (1650, 432), (1920, 720)],
    [(2060, -30), (1960, 432), (1680, 720)],
    [(1640, 720), (1800, 1008)],
    [(1800, 720), (1500, 1008)],
    [(1900, -30), (2190, 432), (2380, 720)],
]


def stack(a, b, n, gap):
    """n equal intervals between a and b separated by gap."""
    size = (b - a - (n - 1) * gap) / n
    return [(a + i * (size + gap), a + i * (size + gap) + size) for i in range(n)]


def between(cuts, widths, a, b):
    """Intervals left between street centre lines `cuts` (with `widths`) inside [a, b]."""
    out, start = [], a
    for c, w in zip(cuts, widths):
        if c - w / 2 > start:
            out.append((start, c - w / 2))
        start = c + w / 2
    if b > start:
        out.append((start, b))
    return out


def jittered(a, b, lo, hi, gap):
    """Random-sized intervals covering [a, b]."""
    out, x = [], a
    while x < b:
        s = U(lo, hi)
        out.append((x, x + s))
        x += s + (gap() if callable(gap) else gap)
    return out


def build_layout():
    L = {}
    shore_l, shore_r = chaikin(R(SHORE_L)), chaikin(R(SHORE_R))
    L['shore_l'], L['shore_r'] = shore_l, shore_r
    land = Polygon(list(shore_l) + list(shore_r[::-1])).buffer(0)
    far_r = chaikin(R(FAR_R))
    far = Polygon(list(far_r) + [(WM + 60, HM + 60), (WM + 60, -60)]).buffer(0)
    L['land'], L['far'] = land, far

    west = LineString(shore_l).offset_curve(-25)                  # west-side highway centre line
    if west.centroid.x < LineString(shore_l).centroid.x:
        west = LineString(shore_l).offset_curve(25)
    east = LineString(chaikin(R(EAST_HWY)))
    L['west'], L['east'] = west, east
    west_strip = Polygon(list(shore_l) + list(west.coords)[::-1]).buffer(0).buffer(15)
    east_strip = Polygon(list(east.coords) + list(shore_r[::-1])).buffer(0).buffer(13)
    L['west_strip'], L['east_strip'] = west_strip.intersection(land), east_strip.intersection(land)
    core = land.difference(west_strip).difference(east_strip)

    # Wide avenues and diagonals that cut through the grids
    aves = {
        'sixth':     (LineString([(RX(405), -30), (RX(405), B_Y)]), 20),
        'seventh':   (LineString([(RX(325), -30), (RX(325), B_Y)]), 18),
        'hudson':    (LineString([(RX(208), -30), (RX(208), A_Y)]), 15),
        'greenwich': (LineString([(RX(296), -30), (RX(405), RY(100))]), 16),
        'bowery':    (LineString(chaikin(R([(655, -10), (700, 150), (722, 260), (738, 373)]) + [(RX(748), RY(450)), (RX(757), RY(600))], 2)), 22),
        'third':     (LineString([(RX(720), -30), (RX(707), RY(150))]), 16),
        'approach':  (LineString(chaikin([(RX(757), RY(596)), (RX(800), RY(640)), (RX(850), RY(690)), (RX(950), RY(760))], 2)), 34),
        'lafayette': (LineString([(RX(650), B_Y), (RX(612), HM + 30)]), 20),
        'westbway':  (LineString([(RX(405), B_Y), (RX(367), HM + 30)]), 18),
        'lredge':    (LineString([(RX(757), RY(600)), (RX(890), C_Y)]), 14),
        'canal':     (LineString([(RX(215), RY(560)), (RX(405), RY(640)), (RX(640), RY(700))]), 16),
    }
    aves.update({f'diagonal{i}': (LineString(p), 18) for i, p in enumerate(DIAGONALS)})
    L['aves'] = aves
    rows = [box(-80, y - AVE_HALF, WM + 80, y + AVE_HALF) for y in ROWS]
    L['rows'] = rows
    carve = unary_union([ln.buffer(w / 2, cap_style=2) for ln, w in aves.values()] + rows)
    L['carve'] = carve

    # Parks and other places that replace whole blocks: (kind, polygon)
    rows_n = stack(-14, A_Y - AVE_HALF, 6, ST) + stack(A_Y + AVE_HALF, B_Y - AVE_HALF, 4, ST)   # block rows of the north grid
    sp = []

    def special(kind, x0, y0, x1, y1, ang=0.0):
        fr = Frame(ang, origin=((x0 + x1) / 2, (y0 + y1) / 2))
        hw, hh = (x1 - x0) / 2, (y1 - y0) / 2
        sp.append(dict(kind=kind, frame=fr, cell=(-hw, -hh, hw, hh), poly=Polygon(fr.rect(-hw, -hh, hw, hh))))

    special('park', RX(455), rows_n[2][0], RX(556), rows_n[3][1])               # the square in the north-centre grid
    special('park', RX(890) + 11, rows_n[2][0], RX(947) - 10, rows_n[3][1])     # the east-side square
    special('complex', RX(528), rows_n[6][0], RX(590), rows_n[7][1])            # courtyard institution
    special('linear', RX(776), C_Y + AVE_HALF, RX(802), RY(596))
    special('depot', RX(1035), RY(545), RX(1150), RY(622), -35)                 # rows of long sheds, lower right
    special('rotary', RX(362), RY(548), RX(408), RY(594))
    special('arena', RX(338), RY(430), RX(392), RY(470), -11)
    L['special'] = sp
    special_u = unary_union([d['poly'].buffer(ST - 2) for d in sp])

    P = lambda pts: Polygon(pts).buffer(0)
    x6, xb = RX(405), RX(650)
    bow = [(RX(655), -30), (RX(700), RY(150)), (RX(722), RY(260)), (RX(738), B_Y)]
    districts = [
        dict(name='wvn', poly=P([(-300, -30), (x6, -30), (x6, A_Y), (-300, A_Y)]), frame=Frame(-32),
             us=lambda a, b: jittered(a, b, 66, 104, 13), vs=lambda a, b: jittered(a, b, 42, 56, 13)),
        dict(name='wvs', poly=P([(-300, A_Y), (x6, A_Y), (x6, B_Y), (-300, B_Y)]), frame=Frame(-17),
             us=lambda a, b: jittered(a, b, 74, 112, 13), vs=lambda a, b: jittered(a, b, 46, 60, 13)),
        dict(name='north', poly=P([(x6, -30), (WM + 300, -30), (WM + 300, B_Y), (x6, B_Y)]), frame=Frame(0),
             us=lambda a, b: between([RX(x) for x in (445, 520, 598, 682, 767, 830, 890, 947, 1007, 1066, 1127)],
                                     [14, 18, 18, 15, 19, 19, 20, 17, 21, 17, 14], x6 + 10, b),
             vs=lambda a, b: rows_n, merge=0.04),
        dict(name='ll', poly=P([(-300, B_Y), (x6, B_Y), (RX(367), HM + 30), (-300, HM + 30)]), frame=Frame(-11),
             us=lambda a, b: jittered(a, b, 78, 116, ST), vs=lambda a, b: jittered(a, b, 54, 76, ST)),
        dict(name='soho', poly=P([(x6, B_Y), (xb, B_Y), (RX(612), HM + 30), (RX(367), HM + 30)]),
             frame=Frame(0, 96, origin=(x6, B_Y)),
             us=lambda a, b: stack(10, RX(650) - x6 - 10, 5, 15),
             vs=lambda a, b: stack(AVE_HALF, C_Y - B_Y - AVE_HALF, 3, ST) + stack(C_Y - B_Y + AVE_HALF + 2, C_Y - B_Y + AVE_HALF + 480, 6, ST)),
        dict(name='les', poly=P([(xb, B_Y), (WM + 300, B_Y), (WM + 300, C_Y), (RX(890), C_Y), (RX(757), RY(600)),
                                 (RX(850), RY(690)), (RX(950), HM + 30), (RX(612), HM + 30)]), frame=Frame(0),
             us=lambda a, b: stack(RX(612) + 4, RX(776) - ST, 4, ST) + [(RX(776), RX(802))] + stack(RX(802) + ST, RX(903), 3, ST)
             + between([RX(985), RX(1068), RX(1150)], [18, 16, 16], RX(903) + ST, b),
             vs=lambda a, b: stack(B_Y + AVE_HALF, C_Y - AVE_HALF, 2, ST) + stack(C_Y + AVE_HALF, C_Y + AVE_HALF + 480, 4, ST), merge=0.04),
        dict(name='lr', poly=P([(RX(890), C_Y), (WM + 300, C_Y), (WM + 300, HM + 30), (RX(950), HM + 30),
                                (RX(850), RY(690)), (RX(757), RY(600))]), frame=Frame(-35),
             us=lambda a, b: jittered(a, b, 84, 124, ST), vs=lambda a, b: jittered(a, b, 56, 78, ST)),
        dict(name='far', poly=far, base=far.buffer(-12), frame=Frame(14),
             us=lambda a, b: jittered(a, b, 90, 150, ST), vs=lambda a, b: jittered(a, b, 56, 84, ST)),
    ]
    blocks = []
    far_line = LineString(far_r)
    for d in districts:
        area = d['poly'].intersection(d.get('base', core)).difference(carve)
        if area.is_empty:
            continue
        fr = d['frame']
        uvs = [fr.uv(x, y) for pg in polys_of(area) for x, y in pg.exterior.coords]
        ua, ub = min(p[0] for p in uvs) - 20, max(p[0] for p in uvs) + 20
        va, vb = min(p[1] for p in uvs) - 20, max(p[1] for p in uvs) + 20
        prepared = prep(area)
        vs_all = d['vs'](va, vb)
        for (u0, u1) in d['us'](ua, ub):
            vs, j = [], 0
            while j < len(vs_all):                           # now and then two blocks share one site
                if j + 1 < len(vs_all) and vs_all[j + 1][0] - vs_all[j][1] < ST + 3 and chance(d.get('merge', 0)):
                    vs.append((vs_all[j][0], vs_all[j + 1][1], True))
                    j += 2
                else:
                    vs.append((*vs_all[j], False))
                    j += 1
            for (v0, v1, merged) in vs:
                cell = Polygon(fr.rect(u0, v0, u1, v1))
                if not prepared.intersects(cell):
                    continue
                whole = prepared.contains(cell) and not special_u.intersects(cell)
                shp = cell if whole else cell.intersection(area).difference(special_u)
                for pg in polys_of(shp):
                    pg = pg.buffer(-1.5).buffer(1.5, join_style=2) if not whole else pg   # drop needle-thin corners
                    for q in polys_of(pg):
                        if q.area > 260 and q.buffer(-5).area > 20:
                            zone = 'works' if d['name'] == 'far' and q.distance(far_line) < 70 else None
                            blocks.append(dict(d=d['name'], frame=fr, poly=q, cell=(u0, v0, u1, v1), whole=whole, zone=zone, merged=merged and whole))
    L['blocks'] = blocks
    L['core'] = core
    return L


def preview_layout(L, path):
    """Flat-colour sketch of the layout, for checking the geometry."""
    cv_ = Canvas(WM, HM)
    cv_.alb[:] = (10, 16, 20)
    cv_.shape(L['far'], (40, 40, 40))
    cv_.shape(L['land'], (40, 40, 40))
    cv_.shape(L['west_strip'], (60, 60, 30))
    cv_.shape(L['east_strip'], (30, 60, 30))
    for b in L['blocks']:
        h = hash(b['d']) % 5
        cv_.shape(b['poly'], [(150, 150, 150), (170, 150, 130), (130, 150, 170), (150, 170, 130), (160, 140, 160)][h])
    for d in L['special']:
        cv_.shape(d['poly'], (30, 90, 40))
    for ln, w in L['aves'].values():
        cv_.line(list(ln.coords), 1, (220, 60, 60))
    for ln in (L['west'], L['east']):
        cv_.line(list(ln.coords), 1, (220, 200, 60))
    for r in L['rows']:
        cv_.shape(r.intersection(box(0, 0, WM, HM)).difference(L['land']).difference(L['far']), (90, 90, 120))
    img = cv2.resize(cv_.alb, (WM, HM), interpolation=cv2.INTER_AREA)
    Image.fromarray(img).save(path)


# ── Materials (albedo, 0..1) ───────────────────────────────────────────────────────────────────
ASPHALT = col(0.132, (0.99, 1.0, 1.02))
SIDEWALK = col(0.205)
AVENUE = col(0.158, (0.99, 1.0, 1.02))     # wide roads get more sun and are paler
BOULEVARD = col(0.172, (0.99, 1.0, 1.02))  # the three avenues under the game's tracks
YARD = col(0.105, (1.0, 1.0, 0.95))
COURT = col(0.09)
GRASS = (25, 33, 23)
WATER = (8, 13, 16)
TINTS = [(1.0, 0.76, 0.66), (1.0, 0.88, 0.76), (1.0, 0.84, 0.7), (1.0, 0.92, 0.82), (0.84, 0.95, 1.0), (0.9, 1.0, 0.92), (1.0, 0.8, 0.7)]


def tree_col():
    g = U(0.07, 0.125)
    return col(g, (U(0.72, 0.86), 1.0, U(0.66, 0.82)))


def roof_alb(st, k=1.0):
    """Pick a roof colour: mostly greys from white coating to black tar, a few faintly tinted."""
    r = rnd.random()
    b, l, m, d = st['pal']
    if r < b:
        v = U(0.66, 0.86)
    elif r < b + l:
        v = U(0.47, 0.66)
    elif r < b + l + m:
        v = U(0.32, 0.50)
    elif r < b + l + m + d:
        v = U(0.15, 0.32)
    else:
        t = rnd.choice(TINTS)
        v = U(0.34, 0.62)
        return tuple(min(1.0, v * k * c) for c in t)
    w = U(-0.03, 0.05)                                      # slightly warm or cool grey
    return (min(1.0, v * k * (1 + w)), min(1.0, v * k), min(1.0, v * k * (1 - w)))


def sc(a, k):
    return tuple(int(max(0, min(255, round(255 * c * k)))) for c in a)


def sc1(a, k):
    """The same albedo, lighter or darker."""
    return tuple(min(1.0, c * k) for c in a)


class Loc:
    """A lot's own axes: a runs along the street front, b goes back from it."""

    def __init__(self, cv_, o, da, db):
        self.cv, self.o, self.da, self.db = cv_, o, da, db

    def pt(self, a, b):
        return (self.o[0] + a * self.da[0] + b * self.db[0], self.o[1] + a * self.da[1] + b * self.db[1])

    def rect(self, a0, b0, a1, b1, alb=None, hgt=None, veg=None):
        self.cv.poly([self.pt(a0, b0), self.pt(a1, b0), self.pt(a1, b1), self.pt(a0, b1)], alb, hgt, veg)

    def disc(self, a, b, r, alb=None, hgt=None, veg=None):
        x, y = self.pt(a, b)
        self.cv.disc(x, y, r, alb, hgt, veg)


# ── Rooftop clutter ────────────────────────────────────────────────────────────────────────────
def clutter(loc, a0, b0, a1, b1, alb, h, amount=1.0, big=False):
    """Stair bulkheads, tanks, skylights, vents and plant on the roof rectangle a0..a1, b0..b1."""
    w, d = a1 - a0, b1 - b0
    if w < 4 or d < 5:
        return
    area = w * d
    if chance(0.72 * amount):                                # stair bulkhead
        bw, bl = min(w - 1.5, U(2.2, 3.6)), min(d - 2, U(2.6, 4.8))
        x, y = U(a0 + 0.6, a1 - bw - 0.6), U(b0 + d * 0.2, b1 - bl - 0.8)
        loc.rect(x, y, x + bw, y + bl, sc(alb, U(0.65, 1.35)), h + U(1.8, 3.0))
    n = int(area / 260 + rnd.random() * 1.2) if big else 0
    for _ in range(n):                                       # more bulkheads and plant rooms on big roofs
        bw, bl = U(3, 7), U(3, 7)
        x, y = U(a0 + 1, max(a0 + 1.1, a1 - bw - 1)), U(b0 + 1, max(b0 + 1.1, b1 - bl - 1))
        loc.rect(x, y, x + bw, y + bl, sc(alb, U(0.6, 1.4)), h + U(2, 5))
    if chance((0.12 if not big else 0.5) * amount) and w > 6:  # wooden water tank
        for _ in range(1 if not big else rnd.randint(1, 2)):
            x, y = U(a0 + 2.5, a1 - 2.5), U(b0 + 2.5, b1 - 2.5)
            loc.rect(x - 2.2, y - 2.2, x + 2.2, y + 2.2, sc(alb, 0.7), h + 2.5)
            loc.disc(x, y, U(1.7, 2.3), col(U(0.16, 0.26), (1.0, 0.85, 0.7)), h + U(5, 7))
    for _ in range(int(U(0, 1.2) * amount + area / (220 if big else 170))):   # skylights, hatches, units
        x, y = U(a0 + 0.8, a1 - 2.2), U(b0 + 0.8, b1 - 2.2)
        k = rnd.random()
        if k < 0.3:
            loc.rect(x, y, x + U(1.2, 2.4), y + U(1.6, 3.2), col(U(0.75, 0.95), (0.93, 1.0, 1.06)), h + 0.5)
        elif k < 0.55:
            loc.rect(x, y, x + U(1.2, 2.2), y + U(1.4, 2.6), col(U(0.05, 0.12)), h + 0.3)
        else:
            s = U(1.3, 2.4)
            loc.rect(x, y, x + s, y + s * U(0.8, 1.3), sc(alb, U(1.15, 1.6)) if chance(0.6) else col(U(0.5, 0.7)), h + U(0.8, 1.6))
    for _ in range(int(U(0, 1.0) * amount + area / 260)):       # vents and chimneys
        x, y = U(a0 + 0.5, a1 - 1.2), U(b0 + 0.5, b1 - 1.2)
        s = U(0.7, 1.2)
        loc.rect(x, y, x + s, y + s, col(U(0.04, 0.1)) if chance(0.65) else col(U(0.7, 0.9)), h + U(0.6, 1.8))
    if chance(0.3 * amount) and area > 60:                   # patch of newer or older roofing
        pw, pl = U(0.3, 0.7) * w, U(0.25, 0.6) * d
        x, y = U(a0, a1 - pw), U(b0, b1 - pl)
        loc.rect(x, y, x + pw, y + pl, sc(alb, U(0.78, 1.22)), h)
    if big and chance(0.3):                                  # rows of rooftop units
        x, y, n = U(a0 + 2, a0 + w * 0.5), U(b0 + 2, b1 - 5), rnd.randint(2, 6)
        for i in range(n):
            if x + i * 3.4 + 2.4 < a1 - 1:
                loc.rect(x + i * 3.4, y, x + i * 3.4 + 2.4, y + 2.6, col(U(0.55, 0.8)), h + 1.2)
    if big and chance(0.16) and w > 14 and d > 14:           # dark solar array or planted roof
        pw, pl = U(6, w * 0.55), U(5, d * 0.5)
        x, y = U(a0 + 1.5, a1 - pw - 1.5), U(b0 + 1.5, b1 - pl - 1.5)
        if chance(0.6):
            for i in range(int(pl / 2.2)):
                loc.rect(x, y + i * 2.2, x + pw, y + i * 2.2 + 1.5, (16, 20, 34), h + 0.4)
        else:
            loc.rect(x, y, x + pw, y + pl, (24, 36, 22), h + 0.3)


def edges(loc, a0, b0, a1, b1, alb, h, front=True):
    """Parapet lines: party wall along one side, coping along the street front."""
    e = rnd.random()
    if e < 0.55:
        loc.rect(a0, b0, a0 + 0.75, b1, sc(alb, U(0.5, 0.72)), h + 0.6)
    elif e < 0.8:
        loc.rect(a0, b0, a0 + 0.75, b1, sc(alb, U(1.2, 1.45)), h + 0.6)
    if front and chance(0.55):
        loc.rect(a0, b0, a1, b0 + 0.8, sc(alb, U(1.12, 1.4)), h + 0.5)
    if chance(0.3):
        loc.rect(a0, b1 - 0.8, a1, b1, sc(alb, U(0.6, 0.85)), h + 0.4)


# ── Buildings ──────────────────────────────────────────────────────────────────────────────────
def new_run(st, k):
    lo, hi = st['h']
    r = rnd.random()                                         # most buildings in a street are about the same height
    h = U(lo + (hi - lo) * 0.3, lo + (hi - lo) * 0.62) if r < 0.68 else U(lo, lo + (hi - lo) * 0.3) if r < 0.86 else U(lo + (hi - lo) * 0.62, hi * 1.25)
    return dict(h=h, alb=roof_alb(st, k), df=U(*st['depth']), wells=chance(0.5))


def building(loc, w, d, st, run):
    """One building on a lot w wide and d deep; returns the depth it occupies."""
    alb, h = run['alb'], run['h'] * U(0.97, 1.03)
    if w <= 11.5:                                            # tenement or row house
        bd = d if d < 15 else max(11, d * run['df'])
        loc.rect(0, 0, w, bd, sc(alb, 1), h)
        if bd > 12 and chance(0.4):                          # front and back of the roof re-covered at different times
            y = bd * U(0.3, 0.7)
            f = U(0.72, 1.3)
            if chance(0.5):
                loc.rect(0, y, w, bd, sc(alb, f), h - (0.8 if chance(0.3) else 0))
            else:
                loc.rect(0, 0, w, y, sc(alb, f), h)
        edges(loc, 0, 0, w, bd, alb, h)
        if run['wells'] and bd > 15 and w > 5:               # light wells along the party walls
            nl, nw, y = U(3, 6.5), U(1.3, 2.3), U(bd * 0.3, bd * 0.62)
            side = rnd.random()
            if side < 0.7:
                loc.rect(0, y, nw, y + nl, COURT, 0)
            if side > 0.3:
                loc.rect(w - nw, y, w, y + nl, COURT, 0)
        if d - bd > 5 and chance(0.3):                       # low extension into the yard
            ew, el = w * U(0.4, 0.75), U(3, min(9, d - bd - 1))
            x = 0 if chance(0.5) else w - ew
            loc.rect(x, bd, x + ew, bd + el, sc(alb, U(0.7, 1.05)), h * U(0.3, 0.6))
        clutter(loc, 0.8, 0.8, w, bd - 0.5, alb, h, st.get('clutter', 1.0))
        return bd
    bd = d if d < 18 else max(14, d * min(1.0, run['df'] + 0.12))
    big = w > 22 and bd > 22
    shape = rnd.random()
    tower = big and chance(st.get('tower', 0.03))
    if tower:
        h = U(*st['h']) * U(1.7, 2.7)
    loc.rect(0, 0, w, bd, sc(alb, 1), h)
    edges(loc, 0, 0, w, bd, alb, h)
    courts = []
    if not tower:
        if shape < 0.24 and bd > 16:                         # U: court open to the back
            cw, cl = w * U(0.25, 0.5), bd * U(0.3, 0.6)
            x = U(w * 0.2, w * 0.8 - cw)
            courts.append((x, bd - cl, x + cw, bd))
        elif shape < 0.38:                                   # L: missing back corner
            cw, cl = w * U(0.3, 0.55), bd * U(0.3, 0.55)
            x = 0 if chance(0.5) else w - cw
            courts.append((x, bd - cl, x + cw, bd))
        elif shape < 0.58 and bd > 16:                       # H: notches on both sides
            cw, cl, y = w * U(0.14, 0.26), bd * U(0.2, 0.4), bd * U(0.3, 0.5)
            courts += [(0, y, cw, y + cl), (w - cw, y, w, y + cl)]
        elif shape < 0.74 and w > 15 and bd > 18:            # O: inner court
            cw, cl = w * U(0.25, 0.5), bd * U(0.25, 0.45)
            x, y = U(3.5, w - cw - 3.5), U(4, bd - cl - 3.5)
            courts.append((x, y, x + cw, y + cl))
        elif shape < 0.82 and w > 20:                        # E: two courts open to the back
            cw, cl = w * U(0.14, 0.2), bd * U(0.35, 0.6)
            courts += [(w * 0.22, bd - cl, w * 0.22 + cw, bd), (w * 0.62, bd - cl, w * 0.62 + cw, bd)]
    for c in courts:
        loc.rect(*c, COURT, 0)
    if big and not courts and chance(0.6):                   # set-back upper floors or roof-top plant floor
        m = U(2.5, min(w, bd) * 0.28)
        a2 = roof_alb(st) if chance(0.5) else alb
        hh = h + (U(3, 7) if not tower else U(4, 10))
        loc.rect(m, m, w - m, bd - m, sc(a2, 1), hh)
        edges(loc, m, m, w - m, bd - m, a2, hh, False)
        clutter(loc, m + 1, m + 1, w - m - 1, bd - m - 1, a2, hh, 1.0, True)
    elif not courts:
        clutter(loc, 0.8, 0.8, w, bd - 0.5, alb, h, st.get('clutter', 1.0), big)
    else:                                                    # clutter beside the courts
        c = courts[0]
        if c[0] > 5:
            clutter(loc, 0.8, 0.8, c[0] - 0.5, bd - 0.8, alb, h, 1.0, False)
        if w - c[2] > 5:
            clutter(loc, c[2] + 0.5, 0.8, w - 0.8, bd - 0.8, alb, h, 1.0, False)
        if c[1] > 5:
            clutter(loc, 0.8, 0.8, w - 0.8, c[1] - 0.5, alb, h, 1.0, False)
    return bd


def lot_widths(total, st):
    """Cut a street front of length `total` into lot widths."""
    out, left = [], total
    while left > 0.5:
        r, w = rnd.random(), 0
        for p, lo, hi in st['lot_w']:
            if r < p:
                w = U(lo, hi)
                break
            r -= p
        w = w or U(8, 12)
        if left - w < 6:
            w = left
        out.append(w)
        left -= w
    return out


def rows_block(sub, fr, cell, st, k):
    """Ordinary block: buildings along every street front, yards in the middle."""
    u0, v0, u1, v1 = cell
    swap = (v1 - v0) > (u1 - u0)
    Ls, Dd = (v1 - v0, u1 - u0) if swap else (u1 - u0, v1 - v0)
    es = (fr.vx, fr.vy) if swap else (fr.ux, fr.uy)
    et = (fr.ux, fr.uy) if swap else (fr.vx, fr.vy)
    o = fr.xy(u0, v0)
    P = lambda s, t: (o[0] + s * es[0] + t * et[0], o[1] + s * es[1] + t * et[1])
    neg = lambda e: (-e[0], -e[1])
    lots = []                                                # (origin, a-axis, b-axis, width, depth)
    s_a, s_b = 0.0, Ls
    two = Dd >= st['two_row']
    if two and Ls > 70:
        for end in (0, 1):                                   # lots facing the avenues at each end
            if chance(st.get('cap', 0.8)):
                c = U(15, 24)
                t = 0.0
                for w in lot_widths(Dd, st):
                    lots.append((P(0, t), et, es, w, c) if end == 0 else (P(Ls, t), et, neg(es), w, c))
                    t += w
                if end == 0:
                    s_a = c
                else:
                    s_b = Ls - c
    if two:
        mid = Dd * U(0.45, 0.55)
        for side in (0, 1):
            s = s_a
            for w in lot_widths(s_b - s_a, st):
                lots.append((P(s, 0), es, et, w, mid) if side == 0 else (P(s, Dd), es, neg(et), w, Dd - mid))
                s += w
    else:
        s = s_a
        for w in lot_widths(s_b - s_a, st):
            lots.append((P(s, 0), es, et, w, Dd) if chance(0.5) else (P(s, Dd), es, neg(et), w, Dd))
            s += w
    run = new_run(st, k)
    for (o2, da, db, w, d) in lots:
        if not chance(st.get('run', 0.3)):
            h0 = run['h']
            run = new_run(st, k)
            if chance(0.6):
                run['h'] = h0 * U(0.92, 1.08)                # same cornice line, different roof
        else:
            f = U(0.9, 1.1)
            run = dict(run, h=run['h'] * U(0.96, 1.04), alb=tuple(min(1, c * f) for c in run['alb']))
        if chance(st.get('gap', 0.02)) and w < 14:           # the odd empty lot
            continue
        if w > 9 and chance(st.get('alley', 0.05)):          # narrow gap beside the building
            g = U(1.8, 3.2)
            o2 = (o2[0] + da[0] * g, o2[1] + da[1] * g)
            w -= g
        loc = Loc(sub, o2, da, db)
        bd = building(loc, w, d, st, run)
        yard = d - bd
        if yard > 3.5 and chance(st['tree']):
            for _ in range(1 + (yard > 9 and chance(0.5))):
                loc.disc(U(1.5, w - 1.5), bd + U(2, max(2.1, yard - 1.5)), U(1.8, min(4.2, 0.9 + yard * 0.45)), tree_col(), U(4, 8), 1)
        elif yard > 4 and chance(0.2):                       # shed
            x = U(0, w - 3)
            loc.rect(x, d - U(2.5, 4), x + U(2.5, 4), d - 0.3, col(U(0.2, 0.5)), U(1.5, 2.5))


# ── Other kinds of block ───────────────────────────────────────────────────────────────────────
def scatter_trees(cv_, poly, density, rmin=2.4, rmax=5.2, keep_out=None):
    """Tree crowns scattered over a polygon (density per 100 square pixels)."""
    minx, miny, maxx, maxy = poly.bounds
    pp = prep(poly)
    for _ in range(int((maxx - minx) * (maxy - miny) * density / 100)):
        x, y = U(minx, maxx), U(miny, maxy)
        if not pp.contains(Point(x, y)) or (keep_out and any((x - kx) ** 2 + (y - ky) ** 2 < kr * kr for kx, ky, kr in keep_out)):
            continue
        cv_.disc(x, y, U(rmin, rmax), tree_col(), U(4.5, 9.5), 1)


def park_block(sub, fr, cell, st, k, poly=None):
    """Lawns, paths and a lot of trees."""
    u0, v0, u1, v1 = cell
    poly = poly or Polygon(fr.rect(u0, v0, u1, v1))
    sub.shape(poly, GRASS, 0, 1)
    w, d = u1 - u0, v1 - v0
    path = col(0.3)
    cu, cv2_ = (u0 + u1) / 2 + U(-0.1, 0.1) * w, (v0 + v1) / 2 + U(-0.1, 0.1) * d
    c = fr.xy(cu, cv2_)
    sub.line(fr.rect(u0 + 3, v0 + 3, u1 - 3, v1 - 3), 1.2, path, closed=True)
    keep = []
    if min(w, d) > 60:
        for (a, b) in ((u0, v0), (u1, v0), (u1, v1), (u0, v1)):
            m = fr.xy((a + cu) / 2 + U(-8, 8), (b + cv2_) / 2 + U(-8, 8))
            sub.line(chaikin([fr.xy(a, b), m, c], 2), 1.1, path)
        r = U(7, 11)
        sub.disc(c[0], c[1], r, col(0.33), 0, 0)
        sub.disc(c[0], c[1], r * 0.4, (40, 58, 66), 0.3, 0)
        keep.append((c[0], c[1], r + 2))
        for _ in range(rnd.randint(1, 3)):                   # open lawns
            p = fr.xy(U(u0 + 12, u1 - 12), U(v0 + 12, v1 - 12))
            keep.append((p[0], p[1], U(8, 15)))
    else:
        sub.line([fr.xy(u0, v0), fr.xy(u1, v1)], 1.1, path)
    scatter_trees(sub, poly.buffer(-2), 5.2, keep_out=keep)


def courts_block(sub, fr, cell, st, k):
    """Long thin park: ball courts and play areas in a row, trees between."""
    u0, v0, u1, v1 = cell
    sub.shape(Polygon(fr.rect(u0, v0, u1, v1)), GRASS, 0, 1)
    swap = (v1 - v0) > (u1 - u0)
    a, b = (v0, v1) if swap else (u0, u1)
    lo, hi = (u0, u1) if swap else (v0, v1)
    x = a + 4
    while x < b - 20:
        ln = U(22, 46)
        kind = rnd.random()
        r = (lo + 4, x, hi - 4, min(b - 4, x + ln)) if swap else (x, lo + 4, min(b - 4, x + ln), hi - 4)
        if kind < 0.6:
            tone = rnd.choice([(36, 42, 38), (46, 40, 36), (42, 43, 45), (34, 41, 46)])
            sub.poly(fr.rect(*r), tone, 0, 0)
            sub.line(fr.rect(r[0] + 1.5, r[1] + 1.5, r[2] - 1.5, r[3] - 1.5), 0.5, sc((1, 1, 1), 0.42), closed=True)
        else:
            scatter_trees(sub, Polygon(fr.rect(*r)), 6, 2.2, 4.2)
        x += ln + U(3, 8)
    scatter_trees(sub, Polygon(fr.rect(u0, v0, u1, v1)).boundary.buffer(3.5), 4.5, 2.0, 3.6)


def cars_grid(loc, a0, b0, a1, b1, fill=0.7):
    """Rows of parked cars filling a rectangle."""
    b = b0 + 1
    while b + 4.6 < b1:
        a = a0 + 1
        while a + 2.1 < a1:
            if chance(fill):
                v = rnd.choice([0.07, 0.1, 0.3, 0.42, 0.55, 0.66])
                loc.rect(a, b, a + 2.0, b + 4.4, col(v, (U(0.9, 1.1), 1, U(0.9, 1.1))), 0.9)
            a += 2.8
        b += 5.4 if int((b - b0) / 5.4) % 2 == 0 else 9.5


def towers_block(sub, fr, cell, st, k):
    """Housing estate: tall slabs and cross-shaped towers standing in green space."""
    u0, v0, u1, v1 = cell
    w, d = u1 - u0, v1 - v0
    loc = Loc(sub, fr.xy(u0, v0), (fr.ux, fr.uy), (fr.vx, fr.vy))
    loc.rect(0, 0, w, d, GRASS, 0, 1)
    brick = rnd.choice([(0.36, 0.26, 0.21), (0.40, 0.31, 0.25), (0.42, 0.40, 0.37), (0.55, 0.53, 0.5), (0.3, 0.27, 0.26)])
    for _ in range(3):                                       # paths
        p0, p1 = (U(0, w), 0), (U(0, w), d)
        loc.cv.line([loc.pt(*p0), loc.pt(U(0, w), d / 2), loc.pt(*p1)], 1.0, col(0.3))
    spots, tries = [], 0
    n = max(1, int(w * d / 2300))
    while len(spots) < n and tries < 60:
        tries += 1
        s = U(11, 16)
        x, y = U(s + 2, w - s - 2), U(s + 2, d - s - 2)
        if all(abs(x - px) > s + ps + 5 or abs(y - py) > s + ps + 5 for px, py, ps in spots):
            spots.append((x, y, s))
    for x, y, s in spots:
        h, a = U(22, 44), sc1(brick, U(0.85, 1.15))
        t = s * U(0.3, 0.42)
        if chance(0.55):                                     # cross
            loc.rect(x - s, y - t, x + s, y + t, sc(a, 1), h)
            loc.rect(x - t, y - s, x + t, y + s, sc(a, 1), h)
        elif chance(0.5):                                    # slab
            loc.rect(x - s, y - t, x + s, y + t, sc(a, 1), h)
        else:                                                # Z
            loc.rect(x - s, y - t * 1.6, x + t * 0.4, y - t * 0.1, sc(a, 1), h)
            loc.rect(x - t * 0.4, y + t * 0.1, x + s, y + t * 1.6, sc(a, 1), h)
            loc.rect(x - t * 0.6, y - t, x + t * 0.6, y + t, sc(a, 1), h)
        loc.rect(x - 2, y - 2, x + 2, y + 2, sc(a, U(0.7, 1.3)), h + 3)
        for _ in range(4):
            px, py = x + U(-t, t), y + U(-t, t)
            loc.rect(px, py, px + 1, py + 1, col(U(0.05, 0.12)), h + 1)
    if w > 60 and d > 40 and chance(0.6):                    # car park
        cw, cl = U(20, 34), U(16, 24)
        x, y = U(2, w - cw - 2), U(2, d - cl - 2)
        if all(abs(x + cw / 2 - px) > cw / 2 + ps + 2 or abs(y + cl / 2 - py) > cl / 2 + ps + 2 for px, py, ps in spots):
            loc.rect(x, y, x + cw, y + cl, col(0.19), 0, 0)
            cars_grid(loc, x, y, x + cw, y + cl)
    keep = [(*loc.pt(x, y), s + 3) for x, y, s in spots]
    scatter_trees(sub, Polygon(fr.rect(u0 + 1, v0 + 1, u1 - 1, v1 - 1)), 3.2, 2.2, 4.6, keep)


def complex_block(sub, fr, cell, st, k):
    """One large institutional building with courtyards."""
    u0, v0, u1, v1 = cell
    w, d = u1 - u0, v1 - v0
    loc = Loc(sub, fr.xy(u0, v0), (fr.ux, fr.uy), (fr.vx, fr.vy))
    loc.rect(0, 0, w, d, col(0.24), 0)
    m = U(1.5, 5)
    alb, h = roof_alb(st, k), U(11, 21)
    loc.rect(m, m, w - m, d - m, sc(alb, 1), h)
    loc.cv.line([loc.pt(m, m), loc.pt(w - m, m), loc.pt(w - m, d - m), loc.pt(m, d - m)], 0.7, sc(alb, 1.35), h + 0.6, closed=True)
    wing = U(11, 17)
    nx = max(1, int((w - 2 * m - wing) / U(34, 60)))
    ny = max(1, int((d - 2 * m - wing) / U(34, 60)))
    cw, cl = (w - 2 * m - wing * (nx + 1)) / nx, (d - 2 * m - wing * (ny + 1)) / ny
    if cw > 6 and cl > 6:
        for i in range(nx):
            for j in range(ny):
                if chance(0.85):
                    x, y = m + wing + i * (cw + wing), m + wing + j * (cl + wing)
                    if chance(0.3):
                        loc.rect(x, y, x + cw, y + cl, sc(alb, U(0.7, 1.2)), h * U(0.3, 0.6))    # low infill
                    else:
                        loc.rect(x, y, x + cw, y + cl, COURT if chance(0.6) else GRASS, 0)
                        if cw > 12 and chance(0.5):
                            loc.disc(x + cw / 2, y + cl / 2, U(2.5, 4), tree_col(), 6, 1)
    for _ in range(int(w * d / 380)):
        x, y = U(m + 1, w - m - wing), U(m + 1, d - m - wing)
        if chance(0.5):
            clutter(loc, x, y, x + wing - 2, y + wing - 2, alb, h, 1.0, True)
    if chance(0.35):                                         # a taller wing
        a2 = roof_alb(st, k)
        x = m if chance(0.5) else w - m - wing
        loc.rect(x, m, x + wing, d - m, sc(a2, 1), h + U(6, 16))
        clutter(loc, x + 1, m + 1, x + wing - 1, d - m - 1, a2, h + 16, 1.0, True)


def school_block(sub, fr, cell, st, k):
    """H-shaped school and its yard."""
    u0, v0, u1, v1 = cell
    w, d = u1 - u0, v1 - v0
    loc = Loc(sub, fr.xy(u0, v0), (fr.ux, fr.uy), (fr.vx, fr.vy))
    loc.rect(0, 0, w, d, col(0.21), 0)
    alb, h = roof_alb(st, k * 0.8), U(9, 14)
    bw = w * U(0.5, 0.7)
    x0 = 2 if chance(0.5) else w - bw - 2
    t = min(d * 0.3, U(10, 15))
    loc.rect(x0, 2, x0 + t, d - 2, sc(alb, 1), h)
    loc.rect(x0 + bw - t, 2, x0 + bw, d - 2, sc(alb, 1), h)
    loc.rect(x0, d / 2 - t / 2, x0 + bw, d / 2 + t / 2, sc(alb, 1), h)
    clutter(loc, x0 + 1, 3, x0 + t - 1, d - 3, alb, h, 1.2, True)
    clutter(loc, x0 + bw - t + 1, 3, x0 + bw - 1, d - 3, alb, h, 1.2, True)
    yx0, yx1 = (x0 + bw + 3, w - 3) if x0 < 3 else (3, x0 - 3)
    if yx1 - yx0 > 14:
        loc.rect(yx0, 4, yx1, d - 4, rnd.choice([(40, 46, 44), (48, 42, 38), (30, 44, 34)]), 0, 0)
        loc.cv.line([loc.pt(yx0 + 2, 6), loc.pt(yx1 - 2, 6), loc.pt(yx1 - 2, d - 6), loc.pt(yx0 + 2, d - 6)], 0.5, col(0.4), closed=True)
    scatter_trees(sub, Polygon(fr.rect(u0, v0, u1, v1)).boundary.buffer(3), 3.5, 1.8, 3.2)


def lot_block(sub, fr, cell, st, k):
    """Car park or cleared site."""
    u0, v0, u1, v1 = cell
    w, d = u1 - u0, v1 - v0
    loc = Loc(sub, fr.xy(u0, v0), (fr.ux, fr.uy), (fr.vx, fr.vy))
    if chance(0.7):
        loc.rect(0, 0, w, d, col(0.2), 0)
        cars_grid(loc, 2, 2, w - 2, d - 2, U(0.45, 0.85))
    else:
        loc.rect(0, 0, w, d, col(0.26, (1.0, 0.9, 0.76)), 0)
        for _ in range(6):
            x, y = U(2, w - 12), U(2, d - 10)
            loc.rect(x, y, x + U(4, 12), y + U(3, 9), col(U(0.2, 0.4), (1.0, 0.9, 0.75)), U(0, 1.5))
    if w > 40 and chance(0.5):
        loc.rect(1, 1, U(8, 14), U(7, 12), sc(roof_alb(st, k), 1), U(4, 8))


def sheds_block(sub, fr, cell, st, k):
    """Depots and works: big ribbed roofs, tanks, yards."""
    u0, v0, u1, v1 = cell
    w, d = u1 - u0, v1 - v0
    loc = Loc(sub, fr.xy(u0, v0), (fr.ux, fr.uy), (fr.vx, fr.vy))
    loc.rect(0, 0, w, d, col(U(0.2, 0.26)), 0)
    y = 2.0
    while y < d - 14:
        dl = min(d - 2 - y, U(22, 60))
        x = 2.0
        while x < w - 14:
            wl = min(w - 2 - x, U(30, 90))
            if chance(0.82):
                alb = rnd.choice([(0.64, 0.68, 0.73), (0.55, 0.57, 0.6), (0.4, 0.42, 0.44), (0.72, 0.74, 0.76), (0.3, 0.31, 0.33), (0.48, 0.44, 0.4)])
                alb = sc1(alb, U(0.8, 1.1) * k)
                h = U(5, 11)
                loc.rect(x, y, x + wl, y + dl, sc(alb, 1), h)
                step = U(2.4, 4.5)
                along = chance(0.5)
                n = int((dl if along else wl) / step)
                for i in range(1, n):                        # roof ribs / monitors
                    f = 0.86 if i % 2 else 1.1
                    if along:
                        loc.rect(x, y + i * step, x + wl, y + i * step + 0.7, sc(alb, f), h + 0.3)
                    else:
                        loc.rect(x + i * step, y, x + i * step + 0.7, y + dl, sc(alb, f), h + 0.3)
                clutter(loc, x + 1, y + 1, x + wl - 1, y + dl - 1, alb, h, 0.5, True)
            elif chance(0.5):
                for i in range(rnd.randint(1, 3)):           # storage tanks
                    r = U(4, 8)
                    cx, cy = x + r + 1 + i * (2 * r + 2), y + r + 1
                    if cx + r < x + wl and cy + r < y + dl:
                        loc.disc(cx, cy, r, col(U(0.5, 0.8)), U(5, 9))
                        loc.disc(cx, cy, r * 0.25, col(0.3), 9.5)
            else:
                cars_grid(loc, x, y, x + wl, y + dl, 0.5)
            x += wl + U(2, 6)
        y += dl + U(2, 8)


def plaza_block(sub, poly):
    sub.shape(poly, col(0.27), 0, 0)
    scatter_trees(sub, poly.buffer(-1.5), 2.6, 1.8, 3.2)


def frontage(sub, poly, cell_poly, st, k):
    """Buildings along the sides of a block that a diagonal avenue has cut."""
    ring = list(poly.exterior.coords)
    cb = cell_poly.boundary
    ccw = Polygon(ring).exterior.is_ccw
    for (x0, y0), (x1, y1) in zip(ring[:-1], ring[1:]):
        ln = math.hypot(x1 - x0, y1 - y0)
        if ln < 16 or cb.distance(Point((x0 + x1) / 2, (y0 + y1) / 2)) < 1.0:
            continue
        da = ((x1 - x0) / ln, (y1 - y0) / ln)
        db = (-da[1], da[0]) if ccw else (da[1], -da[0])     # points into the block
        s, run = 0.0, new_run(st, k)
        for w in lot_widths(ln, st):
            if not chance(0.4):
                run = new_run(st, k)
            loc = Loc(sub, (x0 + da[0] * s, y0 + da[1] * s), da, db)
            building(loc, w, U(15, 24), st, dict(run, df=1.0))
            s += w


KINDS = dict(rows=rows_block, park=park_block, towers=towers_block, complex=complex_block, school=school_block,
             lot=lot_block, sheds=sheds_block, linear=courts_block)


# ── District styles ────────────────────────────────────────────────────────────────────────────
BASE = dict(lot_w=[(0.6, 5.6, 8.4), (0.26, 9, 14), (0.14, 15, 28)], depth=(0.52, 0.8), h=(6, 13.5), tree=0.28,
            two_row=34, pal=(0.18, 0.29, 0.29, 0.17), mix=dict(rows=0.9, towers=0.02, complex=0.03, school=0.02, lot=0.015, park=0.015),
            street_tree=0.45)
STYLES = dict(
    wvn=dict(BASE, lot_w=[(0.74, 5.0, 7.6), (0.2, 8, 12), (0.06, 13, 22)], depth=(0.5, 0.8), h=(5, 11), tree=0.5, street_tree=0.6,
             mix=dict(rows=0.93, complex=0.03, school=0.02, park=0.02)),
    wvs=dict(BASE, lot_w=[(0.4, 7.5, 10.5), (0.35, 11, 17), (0.25, 18, 34)], depth=(0.7, 1.0), h=(8, 15), tree=0.2,
             mix=dict(rows=0.84, complex=0.08, sheds=0.03, lot=0.03, school=0.02)),
    north=BASE,
    ll=dict(BASE, lot_w=[(0.2, 8, 11), (0.4, 12, 19), (0.4, 20, 40)], depth=(0.85, 1.0), h=(9, 18), tree=0.05, tower=0.1,
            mix=dict(rows=0.76, complex=0.12, lot=0.05, towers=0.03, sheds=0.02, park=0.02), street_tree=0.25),
    soho=dict(BASE, lot_w=[(0.25, 14, 20), (0.5, 21, 32), (0.25, 33, 46)], depth=(0.86, 1.0), h=(10, 19), tree=0.03, clutter=1.3,
              mix=dict(rows=0.93, complex=0.03, lot=0.04), street_tree=0.15, cap=0.3, alley=0.3, run=0.1, pal=(0.16, 0.3, 0.3, 0.19)),
    les=dict(BASE, lot_w=[(0.3, 9, 13), (0.45, 14, 22), (0.25, 23, 34)], depth=(0.72, 1.0), h=(7, 14), tree=0.12,
             mix=dict(rows=0.9, towers=0.02, complex=0.03, school=0.02, lot=0.02, park=0.01), two_row=60, alley=0.2, run=0.15,
             pal=(0.16, 0.3, 0.3, 0.19)),
    ct=dict(BASE, lot_w=[(0.35, 8, 11), (0.4, 12, 18), (0.25, 19, 32)], depth=(0.6, 0.95), h=(8, 16), tree=0.15,
            mix=dict(rows=0.88, complex=0.07, school=0.02, lot=0.02, park=0.01), alley=0.12),
    noho=dict(BASE, lot_w=[(0.22, 9, 13), (0.43, 14, 24), (0.35, 25, 42)], depth=(0.8, 1.0), h=(9, 19), tree=0.06, clutter=1.2,
              mix=dict(rows=0.9, complex=0.06, lot=0.03, park=0.01), alley=0.2, run=0.12, cap=0.5, street_tree=0.25,
              pal=(0.13, 0.27, 0.32, 0.22)),
    east=dict(BASE, lot_w=[(0.3, 8, 11), (0.35, 12, 18), (0.35, 20, 40)], depth=(0.7, 1.0), h=(9, 16), tree=0.2, tower=0.08,
              mix=dict(rows=0.3, towers=0.4, complex=0.14, school=0.08, lot=0.04, park=0.04)),
    works=dict(BASE, mix=dict(sheds=0.7, lot=0.15, complex=0.15), street_tree=0.05),
    lr=dict(BASE, lot_w=[(0.3, 8, 11), (0.35, 12, 18), (0.35, 20, 40)], depth=(0.75, 1.0), h=(9, 17), tree=0.15, tower=0.1,
            mix=dict(rows=0.4, towers=0.34, complex=0.08, sheds=0.04, school=0.05, lot=0.04, park=0.05), pal=(0.08, 0.2, 0.36, 0.3)),
    far=dict(BASE, lot_w=[(0.3, 8, 11), (0.3, 12, 18), (0.4, 20, 44)], depth=(0.8, 1.0), h=(6, 12), tree=0.1,
             mix=dict(rows=0.6, sheds=0.25, lot=0.08, complex=0.07), street_tree=0.1),
)


def style_for(blk):
    """District style, with a few zones that override it."""
    x, y = blk['poly'].centroid.coords[0]
    d = blk['d']
    if blk.get('zone'):
        return STYLES[blk['zone']]
    if d == 'north' and x > RX(1010) and y < RY(150):
        return STYLES['works']
    if d == 'north' and x > RX(1070):
        return STYLES['east']
    if d == 'north' and y < 60 and RX(890) < x < RX(1010):
        return STYLES['east']
    if d == 'les' and x > RX(905):
        return STYLES['east']
    if d == 'north' and x < RX(770) and y > A_Y:
        return STYLES['noho']
    if d == 'north' and x < RX(690):
        return STYLES['ct']
    return STYLES[d]


def pick_kind(st, cell, whole, merged=False):
    u0, v0, u1, v1 = cell
    if merged:
        return rnd.choice(['complex', 'complex', 'complex', 'towers', 'school', 'park'])
    small = min(u1 - u0, v1 - v0) < 40 or not whole
    r = rnd.random()
    for kind, p in st['mix'].items():
        if r < p:
            if small and kind in ('towers', 'complex', 'school', 'park', 'sheds'):
                return 'rows'
            return kind
        r -= p
    return 'rows'


def draw_block(cv_, blk, kind=None):
    fr, poly, cell = blk['frame'], blk['poly'], blk['cell']
    st = style_for(blk)
    minx, miny, maxx, maxy = poly.bounds
    ox, oy = math.floor(minx) - 2, math.floor(miny) - 2
    sub = Canvas(math.ceil(maxx) - ox + 3, math.ceil(maxy) - oy + 3, ox, oy)
    sub.alb[:] = YARD
    k = (U(0.55, 0.85) if chance(0.18) else U(0.84, 1.12)) * blk.get('tone', 1.0)   # each block lighter or darker than the next
    kind = kind or pick_kind(st, cell, blk['whole'], blk.get('merged'))
    cell_poly = Polygon(fr.rect(*cell))
    if poly.area < 900 and not blk['whole'] and poly.area < 0.35 * cell_poly.area:
        plaza_block(sub, poly) if chance(0.4) else frontage(sub, poly, Polygon(), st, k)
    else:
        KINDS[kind](sub, fr, cell, st, k)
        if not blk['whole'] and kind == 'rows':
            frontage(sub, poly, cell_poly, st, k)
    cv_.blit(sub, poly)
    blk['kind'], blk['style'] = kind, st


# ── Streets, shore, piers, bridges ─────────────────────────────────────────────────────────────
def shore_x(shore, y):
    return float(np.interp(y, shore[:, 1], shore[:, 0]))


def car_col():
    v = rnd.choice([0.06, 0.08, 0.12, 0.28, 0.38, 0.46, 0.56, 0.62])
    return col(v, (U(0.92, 1.08), 1, U(0.92, 1.08)))


def car(cv_, x, y, da, ln=None):
    ln = ln or U(4.0, 5.2)
    hx, hy, wx, wy = da[0] * ln / 2, da[1] * ln / 2, -da[1] * 1.05, da[0] * 1.05
    cv_.poly([(x - hx - wx, y - hy - wy), (x + hx - wx, y + hy - wy), (x + hx + wx, y + hy + wy), (x - hx + wx, y - hy + wy)], car_col(), 0.9, 0)


def draw_ground(cv_, L):
    cv_.shape(L['far'], ASPHALT, 0, 0)
    cv_.shape(L['land'], ASPHALT, 0, 0)
    both = unary_union([L['land'], L['far']])
    for ln, w in L['aves'].values():
        if w >= 16:
            cv_.shape(ln.buffer(w / 2, cap_style=2).intersection(L['land']), AVENUE, 0, 0)
    for r in L['rows']:
        band = r.intersection(both)
        cv_.shape(band, BOULEVARD, 0, 0)
        for pg in polys_of(band):                            # resurfaced stretches, lane by lane
            x0, y0, x1, y1 = pg.bounds
            x = x0
            while x < x1:
                ln_, lane = U(30, 150), rnd.randint(0, 3)
                yy = y0 + (y1 - y0) * lane / 4
                q = box(x, yy, min(x1, x + ln_), yy + (y1 - y0) / 4).intersection(pg)
                cv_.shape(q, col(U(0.145, 0.195)), 0, 0)
                x += ln_ * U(0.3, 1.2)
    cv_.shape(L['west_strip'], col(0.24), 0, 0)
    cv_.shape(L['east_strip'], GRASS, 0, 1)
    for b in L['blocks']:
        cv_.shape(b['poly'].buffer(2.2), SIDEWALK, 0, 0)


def street_furniture(cv_, L):
    """Trees on the pavements and cars parked along the kerbs."""
    for b in L['blocks']:
        st, poly = b['style'], b['poly']
        ring = list(poly.exterior.coords)
        sgn = 1 if poly.exterior.is_ccw else -1
        for (x0, y0), (x1, y1) in zip(ring[:-1], ring[1:]):
            ln = math.hypot(x1 - x0, y1 - y0)
            if ln < 14:
                continue
            da = ((x1 - x0) / ln, (y1 - y0) / ln)
            n = (da[1] * sgn, -da[0] * sgn)                  # points out of the block
            boulevard = abs(da[1]) < 0.05 and any(abs(abs(y0 - r) - AVE_HALF) < 3 for r in ROWS)   # faces a track avenue
            s = U(3, 10)
            while s < ln - 3:
                if boulevard and chance(0.86):
                    cv_.disc(x0 + da[0] * s + n[0] * 3.4, y0 + da[1] * s + n[1] * 3.4, U(2.1, 3.3), tree_col(), U(4.5, 7), 1)
                elif not boulevard and chance(st['street_tree']):
                    cv_.disc(x0 + da[0] * s + n[0] * 2.4, y0 + da[1] * s + n[1] * 2.4, U(1.5, 2.3), tree_col(), U(3.5, 6), 1)
                s += U(6, 13) if not boulevard else U(5.5, 9)
            s = U(5, 9)
            while s < ln - 8:
                if chance(0.5):
                    car(cv_, x0 + da[0] * s + n[0] * 3.9, y0 + da[1] * s + n[1] * 3.9, da)
                s += U(5.6, 6.6)


def along(line, step_lo, step_hi):
    """Points and unit tangents along a line at random spacing."""
    s, total = U(0, step_hi), line.length
    while s < total - 1:
        p, q = line.interpolate(s), line.interpolate(s + 1)
        d = math.hypot(q.x - p.x, q.y - p.y) or 1
        yield p.x, p.y, ((q.x - p.x) / d, (q.y - p.y) / d)
        s += U(step_lo, step_hi)


def draw_roads(cv_, L):
    land = L['land']
    for key, half, lanes in (('west', 15, (3.5, 7.5, 11.5)), ('east', 13, (3.2, 7, 10.5))):
        ln = L[key]
        cv_.shape(ln.buffer(half, cap_style=2).intersection(land), AVENUE, 0, 0)
        for off in (-half + 0.6, half - 0.6):
            cv_.line(list(ln.offset_curve(off).coords), 0.6, col(0.27))
        cv_.line(list(ln.coords), 1.3, col(0.29))
        for off in lanes:
            for sgn in (-1, 1):
                for x, y, da in along(ln, 9, 34):
                    car(cv_, x - da[1] * off * sgn, y + da[0] * off * sgn, da)
        if key == 'west':
            for x, y, da in along(ln, 7, 13):
                cv_.disc(x, y, U(1.2, 1.8), tree_col(), 4, 1)
    # the west shore: promenade, trees, sea wall
    sl = LineString(L['shore_l'])
    for x, y, da in along(sl.offset_curve(-4.5 if sl.offset_curve(-4.5).centroid.x > sl.centroid.x else 4.5), 5, 11):
        cv_.disc(x, y, U(1.4, 2.2), tree_col(), 4.5, 1)
    cv_.line(L['shore_l'], 1.0, col(0.36))
    # avenues on the three track rows: lane lines only, the middle stays clear
    for y in ROWS:
        xa, xb = shore_x(L['shore_l'], y) + 30, shore_x(L['shore_r'], y) - 30
        for off in (-AVE_HALF * 0.52, AVE_HALF * 0.52):
            x = xa
            while x < xb:
                cv_.line([(x, y + off), (x + 6, y + off)], 0.6, col(0.27))
                x += 16
    # zebra crossings over those avenues at every side street, open in the middle like the lane lines
    for b in L['blocks']:
        ring = list(b['poly'].exterior.coords)
        for (x0, y0), (x1, y1) in zip(ring[:-1], ring[1:]):
            r = next((r for r in ROWS if abs(y0 - (r - AVE_HALF)) < 0.6 and abs(y1 - (r - AVE_HALF)) < 0.6), None)
            if r is None or abs(x1 - x0) < 14:
                continue
            for xc in (min(x0, x1) - 2.4, max(x0, x1) + 2.4):
                if not land.contains(Point(xc, r)):
                    continue
                yy = r - AVE_HALF + 3
                while yy < r + AVE_HALF - 3:
                    if abs(yy + 0.45 - r) > 5:
                        cv_.poly([(xc - 1.5, yy), (xc + 1.5, yy), (xc + 1.5, yy + 0.9), (xc - 1.5, yy + 0.9)], col(0.36))
                    yy += 2.1
    # wide avenues: a few cars under way
    for name, (ln, w) in L['aves'].items():
        if w < 16 or name.startswith('diagonal'):            # the game draws its own lane line on the diagonals
            continue
        for off in (-w * 0.2, w * 0.2):
            for x, y, da in along(ln, 14, 50):
                if land.contains(Point(x, y)) and not any(abs(y - r) < AVE_HALF + 2 for r in ROWS):
                    car(cv_, x - da[1] * off, y + da[0] * off, da)
        if name in ('bowery', 'approach'):
            cv_.line(list(ln.coords), 1.0, col(0.26))


def riverside(cv_, L):
    """Park between the east highway and the water: ball fields, a track, trees, a path by the sea wall."""
    strip = L['east_strip'].difference(L['east'].buffer(14.5))
    east, sr = L['east'], LineString(L['shore_r'])
    keep = []
    for f in (0.27, 0.33, 0.39, 0.45, 0.52, 0.6, 0.66, 0.705):
        p = sr.interpolate(f, normalized=True)
        q = east.interpolate(east.project(p))
        w = p.distance(q) - 14
        if w < 22:
            continue
        cx, cy = (p.x + q.x) / 2 - (p.x - q.x) * 0.12, (p.y + q.y) / 2
        r = min(15, w / 2 - 2)
        kind = rnd.random()
        if kind < 0.6:                                       # ball field
            cv_.disc(cx, cy, r, (34, 48, 27), 0, 1)
            ang = U(0, 6.28)
            cv_.disc(cx + math.cos(ang) * r * 0.55, cy + math.sin(ang) * r * 0.55, r * 0.42, col(0.37, (1.0, 0.8, 0.6)), 0, 0)
        elif kind < 0.8:                                     # running track
            cv_.disc(cx, cy, r, col(0.3, (1.0, 0.7, 0.58)), 0, 0)
            cv_.disc(cx, cy, r - 2.2, (30, 44, 25), 0, 1)
        else:                                                # paved circle
            cv_.disc(cx, cy, r * 0.8, col(0.3), 0, 0)
            cv_.disc(cx, cy, r * 0.45, (30, 44, 25), 0, 1)
        keep.append((cx, cy, r + 1))
    scatter_trees(cv_, strip.buffer(-2.5), 4.2, 2.0, 4.4, keep)
    off = sr.offset_curve(4)
    if off.centroid.x > sr.centroid.x:
        off = sr.offset_curve(-4)
    path = off.intersection(strip)
    for g in getattr(path, 'geoms', [path]):
        if g.geom_type == 'LineString' and g.length > 20:
            cv_.line(list(g.coords), 1.3, col(0.3))
    cv_.line(L['shore_r'], 1.0, col(0.34))


def pier(cv_, x, y, length, width, ang, shed=0.0, tone=0.23):
    """A pier starting at (x, y) and running `length` in direction `ang` (degrees)."""
    fr = Frame(ang, origin=(x, y))
    cv_.poly(fr.rect(-6, -width / 2, length, width / 2), col(tone), 1.4, 0)
    cv_.line(fr.rect(-6, -width / 2, length, width / 2), 0.7, col(tone * 1.5), closed=True)
    if shed:
        a0, a1 = length * (1 - shed) + 2, length - 3
        alb = sc1(rnd.choice([(0.34, 0.35, 0.37), (0.42, 0.42, 0.42), (0.3, 0.33, 0.36)]), U(0.85, 1.15))
        cv_.poly(fr.rect(a0, -width / 2 + 2, a1, width / 2 - 2), sc(alb, 1), 5.5, 0)
        cv_.line([fr.xy(a0, 0), fr.xy(a1, 0)], 0.7, sc(alb, 1.3), 6)
        s = a0 + 4
        while s < a1 - 2:
            cv_.line([fr.xy(s, -width / 2 + 2), fr.xy(s, width / 2 - 2)], 0.5, sc(alb, 0.8))
            s += U(5, 9)
    else:
        for _ in range(int(length / 14)):
            s, t = U(2, length - 6), U(-width / 2 + 1.5, width / 2 - 3)
            cv_.poly(fr.rect(s, t, s + U(2, 5), t + U(1.5, 3)), col(U(0.12, 0.5)), U(1.5, 3), 0)


def square_pier(cv_, cx, cy, size, ang):
    """The big square pier: a ring of sheds with parking on the roof around a playing field."""
    fr = Frame(ang, origin=(cx, cy))
    s = size / 2
    loc = Loc(cv_, fr.xy(-s, -s), (fr.ux, fr.uy), (fr.vx, fr.vy))
    loc.rect(0, 0, size, size, col(0.2), 1.4, 0)
    alb = (0.33, 0.34, 0.36)
    loc.rect(3, 3, size - 3, size - 3, sc(alb, 1), 6, 0)
    loc.cv.line([loc.pt(3, 3), loc.pt(size - 3, 3), loc.pt(size - 3, size - 3), loc.pt(3, size - 3)], 0.9, sc(alb, 1.45), 6.5, closed=True)
    ring = size * 0.23
    for i in range(4):                                       # cars parked on the roof deck, in bays
        for j in range(int((size - 12) / 2.9)):
            t = 6 + j * 2.9
            for lane in (5.5, ring - 9.5):
                if chance(0.55):
                    r = [(t, lane, t + 2.0, lane + 4.4), (size - lane - 4.4, t, size - lane, t + 2.0),
                         (t, size - lane - 4.4, t + 2.0, size - lane), (lane, t, lane + 4.4, t + 2.0)][i]
                    loc.rect(*r, car_col(), 6.9)
    loc.rect(ring, ring, size - ring, size - ring, col(0.17), 1.4, 0)
    loc.rect(ring + 5, ring + 5, size - ring - 5, size - ring - 5, (24, 37, 22), 1.4, 1)
    m = ring + 8
    loc.cv.line([loc.pt(m, m), loc.pt(size - m, m), loc.pt(size - m, size - m), loc.pt(m, size - m)], 0.6, col(0.36), closed=True)
    loc.cv.line([loc.pt(size / 2, m), loc.pt(size / 2, size - m)], 0.6, col(0.36))
    loc.cv.line([loc.pt(m, ring + (size - 2 * ring) * 0.5), loc.pt(size - m, ring + (size - 2 * ring) * 0.5)], 0.5, col(0.3))
    for _ in range(26):
        a, b = U(4, size - 8), U(4, size - 8)
        if not (ring - 3 < a < size - ring and ring - 3 < b < size - ring):
            loc.rect(a, b, a + U(2, 5), b + U(2, 4), sc(alb, U(0.7, 1.4)), 6 + U(1, 3))


def draw_piers(cv_, L):
    sl, sr = L['shore_l'], L['shore_r']
    at = lambda y: (shore_x(sl, RY(y)) + 2, RY(y))
    # west shore, top to bottom (the three bridges sit between them)
    fr = Frame(-12, origin=(RX(-4), RY(40)))
    cv_.poly(fr.rect(-40, -44, 84, 44), col(0.2), 1.4, 0)
    alb = (0.31, 0.33, 0.36)
    cv_.poly(fr.rect(-36, -40, 80, 40), sc(alb, 1), 7, 0)
    cv_.line(fr.rect(-36, -40, 80, 40), 0.9, sc(alb, 1.4), 7.4, closed=True)
    loc = Loc(cv_, fr.xy(-36, -40), (fr.ux, fr.uy), (fr.vx, fr.vy))
    for i in range(1, 9):
        loc.rect(0, i * 9, 116, i * 9 + 0.7, sc(alb, 0.82 if i % 2 else 1.18), 7.2)
    clutter(loc, 2, 2, 114, 78, alb, 7, 1.0, True)
    pier(cv_, *at(96), 62, 13, 168, 0.0)
    pier(cv_, *at(150), 150, 17, 164, 0.75)
    pier(cv_, *at(185), 86, 12, 166, 0.0)
    square_pier(cv_, shore_x(sl, RY(306)) - 84, RY(306), 172, -9)
    pier(cv_, *at(425), 118, 14, 167, 0.6)
    pier(cv_, *at(462), 146, 16, 169, 0.0)
    pier(cv_, *at(585), 70, 12, 170, 0.0)
    pier(cv_, *at(628), 150, 20, 171, 0.5)
    pier(cv_, *at(668), 176, 22, 172, 0.3)
    fr = Frame(-10, origin=at(728))
    cv_.poly(fr.rect(-92, -22, 6, 22), col(0.2), 1.4, 0)
    cv_.poly(fr.rect(-88, -18, 2, 18), col(0.42, (1.0, 0.86, 0.68)), 7, 0)
    cv_.line(fr.rect(-88, -18, 2, 18), 0.8, col(0.58, (1.0, 0.88, 0.72)), 7.4, closed=True)
    # east shore: one long wharf shed below the bend
    seg = [(x, y) for x, y in sr if RY(612) < y < RY(712)]
    wharf = LineString(seg)
    outer = wharf.offset_curve(26)
    if outer.centroid.x < wharf.centroid.x:
        outer = wharf.offset_curve(-26)
    quay = Polygon(list(wharf.coords) + list(outer.coords)[::-1]).buffer(0)
    cv_.shape(quay, col(0.24), 1.4, 0)
    cv_.shape(quay.buffer(-4), col(0.36), 6, 0)
    for g in polys_of(quay.buffer(-4)):
        cv_.line(list(g.exterior.coords), 0.7, col(0.5), 6.3, closed=True)
    # far shore: finger piers and a couple of quays
    far = np.asarray(L['far'].exterior.coords)
    fx = lambda y: min(x for x, yy in far if abs(yy - y) < 60 and x < WM - 10) if any(abs(yy - y) < 60 and x < WM - 10 for x, yy in far) else WM
    for y, ln, w, shed in ((60, 70, 26, 0.8), (120, 96, 18, 0.5), (205, 60, 14, 0), (268, 120, 22, 0.6), (345, 150, 12, 0), (560, 110, 24, 0.7),
                           (610, 84, 14, 0), (880, 100, 18, 0.5), (935, 140, 24, 0.8), (1120, 90, 16, 0), (1180, 120, 22, 0.6), (1260, 80, 14, 0)):
        pier(cv_, fx(y) + 14, y, ln, w, 180 + U(-6, 6), shed, 0.22)


def bridge(cv_, y, x0, x1, kind, towers=(), sign=1):
    """A bridge deck along row y from x0 to x1. Towers and trusses cast their own shadows."""
    dh = AVE_HALF - 3.5
    steel = (0.30, 0.34, 0.39)
    H = 11
    cv_.poly([(x0, y - dh), (x1, y - dh), (x1, y + dh), (x0, y + dh)], col(0.16), H, 0)
    for s in (-1, 1):
        e0, e1 = y + s * dh, y + s * (dh - 4.6)
        cv_.poly([(x0, e0), (x1, e0), (x1, e1), (x0, e1)], sc(steel, 0.8), H + 1.2, 0)
        cv_.line([(x0, e0), (x1, e0)], 0.8, sc(steel, 1.5), H + 1.6)
        cv_.line([(x0, e1), (x1, e1)], 0.6, sc(steel, 1.25), H + 1.6)
        x = x0
        while x < x1:                                        # lattice
            cv_.line([(x, e0), (x + 4.6, e1), (x + 9.2, e0)], 0.5, sc(steel, 1.3), H + 1.6)
            x += 9.2
        cv_.line([(x0, y + s * dh * 0.36), (x1, y + s * dh * 0.36)], 0.5, col(0.25))
    if kind == 'truss':                                      # braces over the roadway
        x = x0
        while x < x1:
            cv_.line([(x, y - dh + 4.6), (x, y + dh - 4.6)], 0.9, sc(steel, 0.95), H + 9)
            cv_.line([(x, y - dh + 4.6), (x + 13, y + dh - 4.6)], 0.5, sc(steel, 0.8), H + 9)
            cv_.line([(x + 13, y - dh + 4.6), (x, y + dh - 4.6)], 0.5, sc(steel, 0.8), H + 9)
            x += 13
    if kind == 'viaduct':
        x = x0 + 20
        while x < x1 - 20:                                   # piers showing either side
            cv_.poly([(x, y - dh - 4), (x + 7, y - dh - 4), (x + 7, y + dh + 4), (x, y + dh + 4)], col(0.24), 3, 0)
            cv_.poly([(x - 2, y - dh), (x + 9, y - dh), (x + 9, y + dh), (x - 2, y + dh)], col(0.16), H, 0)
            x += 74
    for tx in towers:
        cv_.poly([(tx - 15, y - dh - 12), (tx + 15, y - dh - 12), (tx + 15, y + dh + 12), (tx - 15, y + dh + 12)], col(0.22), 2.5, 0)
        cv_.poly([(tx - 15, y - dh + 4.6), (tx + 15, y - dh + 4.6), (tx + 15, y + dh - 4.6), (tx - 15, y + dh - 4.6)], col(0.16), H, 0)
        for s in (-1, 1):
            e = y + s * (dh - 1)
            cv_.poly([(tx - 6, e - 6.5), (tx + 6, e - 6.5), (tx + 6, e + 6.5), (tx - 6, e + 6.5)], sc(steel, 1.35), 62, 0)
            cv_.poly([(tx - 3.5, e - 4), (tx + 3.5, e - 4), (tx + 3.5, e + 4), (tx - 3.5, e + 4)], sc(steel, 0.9), 63, 0)
        for dx in (-3.6, 3.6):
            cv_.line([(tx + dx, y - dh + 5), (tx + dx, y + dh - 5)], 1.2, sc(steel, 1.2), 60)
    if kind == 'suspension':
        for s in (-1, 1):
            cv_.line([(x0, y + s * (dh - 1))] + [(tx, y + s * (dh - 1)) for tx in towers] + [(x1, y + s * (dh - 1))], 0.9, sc(steel, 1.7), H + 2)


def draw_bridges(cv_, L):
    sl, sr, far = L['shore_l'], L['shore_r'], np.asarray(L['far'].exterior.coords)
    kinds_l, kinds_r = ('viaduct', 'truss', 'suspension'), ('truss', 'suspension', 'viaduct')
    for i, y in enumerate(ROWS):
        xl, xr = shore_x(sl, y), shore_x(sr, y)
        xf = min([x for x, yy in far if abs(yy - y) < 40 and x < WM - 10] or [WM + 80])
        tl = (xl - 150, xl - 420) if kinds_l[i] == 'suspension' else ()
        tr = (xr + 80, xf - 70) if kinds_r[i] == 'suspension' else ()
        bridge(cv_, y, -80, xl + 6, kinds_l[i], tl)
        bridge(cv_, y, xr - 6, xf + 8, kinds_r[i], tr)
        for (a, b, hh) in ((xl + 6, xl + 46, 8), (xl + 46, xl + 76, 4), (xr - 46, xr - 6, 8), (xr - 80, xr - 46, 4)):   # ramps over the shore roads
            cv_.poly([(a, y - AVE_HALF + 3.5), (b, y - AVE_HALF + 3.5), (b, y + AVE_HALF - 3.5), (a, y + AVE_HALF - 3.5)], col(0.16), hh, 0)
            for s in (-1, 1):
                cv_.line([(a, y + s * (AVE_HALF - 4.2)), (b, y + s * (AVE_HALF - 4.2))], 0.9, col(0.36), hh + 0.8)


def hall_block(sub, fr, cell, st, k):
    """Long pale hall with a glazed strip down the middle."""
    u0, v0, u1, v1 = cell
    loc = Loc(sub, fr.xy(u0, v0), (fr.ux, fr.uy), (fr.vx, fr.vy))
    w, d = u1 - u0, v1 - v0
    alb = (0.78, 0.8, 0.84)
    loc.rect(0, 0, w, d, col(0.24), 0)
    loc.rect(1.5, 1.5, w - 1.5, d - 1.5, sc(alb, 1), 15)
    loc.rect(4, 4, w - 4, d - 4, sc(alb, 0.82), 15.4)
    loc.rect(w * 0.36, d * 0.12, w * 0.64, d * 0.88, (40, 58, 78), 16)
    for i in range(1, int(d * 0.76 / 5)):
        loc.rect(w * 0.36, d * 0.12 + i * 5, w * 0.64, d * 0.12 + i * 5 + 0.7, sc(alb, 0.9), 16.2)


def depot_block(sub, fr, cell, st, k):
    """Yard full of long parallel sheds, one pale-roofed building along its lower side."""
    u0, v0, u1, v1 = cell
    loc = Loc(sub, fr.xy(u0, v0), (fr.ux, fr.uy), (fr.vx, fr.vy))
    w, d = u1 - u0, v1 - v0
    loc.rect(0, 0, w, d, col(0.2), 0)
    x = 4.0
    while x < w - 34:
        sw = U(9, 12)
        alb = sc1((0.3, 0.32, 0.35), U(0.8, 1.15))
        y0, y1 = U(3, 12), d - U(26, 34)
        loc.rect(x, y0, x + sw, y1, sc(alb, 1), 6)
        loc.rect(x + sw / 2 - 0.4, y0, x + sw / 2 + 0.4, y1, sc(alb, 1.35), 6.6)
        for _ in range(int((y1 - y0) / 16)):
            yy = U(y0 + 2, y1 - 3)
            loc.rect(x + 1, yy, x + sw - 1, yy + 1.2, sc(alb, U(0.6, 1.5)), 6.3)
        x += sw + U(5, 8)
    alb = (0.76, 0.79, 0.84)
    loc.rect(w * 0.3, d - 22, w - 4, d - 5, sc(alb, 1), 12)
    for i in range(int((w * 0.7 - 4) / 6)):
        loc.rect(w * 0.3 + 2 + i * 6, d - 19, w * 0.3 + 5.5 + i * 6, d - 8, sc(alb, 0.8), 12.3)
    loc.rect(w - 30, 4, w - 5, 22, sc((0.5, 0.52, 0.55), 1), 9)
    clutter(loc, w - 29, 5, w - 6, 21, (0.5, 0.52, 0.55), 9, 1, True)
    cars_grid(loc, 3, d - 16, w * 0.28, d - 3, 0.6)


def rotary_block(sub, fr, cell, st, k):
    """Traffic circle round a domed hall."""
    u0, v0, u1, v1 = cell
    c, r = fr.xy((u0 + u1) / 2, (v0 + v1) / 2), (u1 - u0) / 2
    sub.poly(fr.rect(u0, v0, u1, v1), ASPHALT, 0, 0)
    sub.disc(c[0], c[1], r - 2, SIDEWALK, 0, 0)
    sub.disc(c[0], c[1], r - 5, ASPHALT, 0, 0)
    sub.disc(c[0], c[1], r - 14, SIDEWALK, 0, 0)
    sub.disc(c[0], c[1], r - 16, GRASS, 0, 1)
    scatter_trees(sub, Point(c).buffer(r - 17).difference(Point(c).buffer(r - 24)), 5, 1.8, 3)
    dome = (0.4, 0.3, 0.25)
    for i, f in enumerate((1.0, 0.8, 0.6, 0.4, 0.2)):
        sub.disc(c[0], c[1], (r - 23) * f, sc(dome, 0.8 + 0.12 * i), 12 + 3 * i, 0)
    for a in range(0, 360, 30):
        car(sub, c[0] + math.cos(math.radians(a)) * (r - 9.5), c[1] + math.sin(math.radians(a)) * (r - 9.5),
            (-math.sin(math.radians(a)), math.cos(math.radians(a)))) if chance(0.5) else None


def arena_block(sub, fr, cell, st, k):
    """Round-ended hall with a ribbed roof."""
    u0, v0, u1, v1 = cell
    w, d = u1 - u0, v1 - v0
    sub.poly(fr.rect(u0, v0, u1, v1), col(0.22), 0, 0)
    alb = (0.52, 0.5, 0.47)
    r = d / 2 - 3
    for x in (u0 + r + 3, u1 - r - 3):
        sub.disc(*fr.xy(x, (v0 + v1) / 2), r, sc(alb, 1), 12, 0)
    sub.poly(fr.rect(u0 + r + 3, v0 + 3, u1 - r - 3, v1 - 3), sc(alb, 1), 12, 0)
    sub.poly(fr.rect(u0 + r + 3, v0 + 8, u1 - r - 3, v1 - 8), sc(alb, 1.25), 14, 0)
    for x in (u0 + r + 3, u1 - r - 3):
        sub.disc(*fr.xy(x, (v0 + v1) / 2), r - 5, sc(alb, 1.25), 14, 0)
    n = int((w - 2 * r - 6) / 4)
    for i in range(n + 1):
        x = u0 + r + 3 + i * 4
        sub.line([fr.xy(x, v0 + 8), fr.xy(x, v1 - 8)], 0.5, sc(alb, 0.95), 14.2)


SPECIALS = dict(park=park_block, linear=courts_block, complex=complex_block, hall=hall_block, depot=depot_block,
                rotary=rotary_block, arena=arena_block)


def draw_specials(cv_, L):
    for d in L['special']:
        p = d['poly']
        minx, miny, maxx, maxy = p.bounds
        sub = Canvas(int(maxx - minx) + 6, int(maxy - miny) + 6, int(minx) - 3, int(miny) - 3)
        sub.alb[:] = YARD
        SPECIALS[d['kind']](sub, d['frame'], d['cell'], BASE, 1.0)
        cv_.shape(p.buffer(2.2), SIDEWALK, 0, 0)
        cv_.blit(sub, p)


# ── Light, shadow and tone ─────────────────────────────────────────────────────────────────────
SUN_DX = 0.50                  # a shadow moves this far left for every pixel it falls down the image
TAN_E = 0.72                   # tangent of the sun's elevation
AMB, SUN = 0.26, 0.74
TONE_FLOOR, TONE_GAIN, TONE_GAMMA = 0.028, 0.322, 1.1
TINT = np.array([0.93, 1.0, 1.11], np.float32)
WATER_GRADE = np.array([0.68, 0.9, 0.87], np.float32)
LEAN = 0.2                     # roofs shift this many pixels per pixel of height (camera a little off vertical)
WALL_SUN = 1.3                 # a wall square to the sun gets this much more light than a flat roof


def noise(shape, sx, sy=None):
    n = nrng.standard_normal(shape, dtype=np.float32)
    if sx:
        n = cv2.GaussianBlur(n, (0, 0), sx, sigmaY=sy or sx)
        n /= n.std()
    return n


def lean(h, alb, light, shadow, veg):
    """The camera is not straight overhead: roofs shift towards the lower left and the walls facing the sun show."""
    Hn, Wn = h.shape
    n = math.hypot(1, SUN_DX)
    ux, uy = -SUN_DX / n, 1 / n
    best = np.zeros(h.shape, np.uint8)                       # how far the surface seen at each pixel has shifted
    offs = [(0, 0)]
    for s in range(1, int(math.ceil(float(h.max()) * LEAN)) + 1):
        ox, oy = int(round(ux * s)), int(round(uy * s))
        offs.append((ox, oy))
        best[oy:, :Wn + ox][h[:Hn - oy, -ox:] >= s / LEAN] = s
    ox, oy = np.array([o[0] for o in offs], np.int32), np.array([o[1] for o in offs], np.int32)
    idx = (np.arange(Hn, dtype=np.int32)[:, None] - oy[best]) * Wn + (np.arange(Wn, dtype=np.int32)[None, :] - ox[best])
    z = best.astype(np.float32) * (1 / LEAN)                 # height of the point seen
    wall = (h.ravel()[idx] - z >= 1 / LEAN) & ~veg.ravel()[idx]
    out = alb.reshape(-1, 3)[idx].astype(np.float32) * (1 / 255)
    lt = light.ravel()[idx]
    # walls: brick and stone, lit by how squarely they face the sun, dark where a neighbour shades them
    soft = cv2.GaussianBlur(h, (0, 0), 1.2 * SS)
    gx, gy = cv2.Sobel(soft, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(soft, cv2.CV_32F, 0, 1, ksize=3)
    norm = np.sqrt(gx * gx + gy * gy) + 1e-3
    facing = np.clip((-gx * (SUN_DX / n) + gy * (1 / n)) / norm, 0, 1).ravel()[idx]
    sunny = (z + 0.5 / LEAN > shadow.ravel()[idx])
    tone = np.clip(0.27 + 0.085 * noise(h.shape, 7 * SS), 0.1, 0.5)
    warm = np.clip(0.5 + 0.6 * noise(h.shape, 9 * SS), 0, 1)
    wl = (AMB * 0.8 + SUN * sunny * facing * WALL_SUN) * (1 + 0.22 * noise(h.shape, 0))
    wall_rgb = tone[..., None] * (warm[..., None] * np.array([1.0, 0.8, 0.68], np.float32) + (1 - warm[..., None]) * np.array([1.0, 0.98, 0.95], np.float32))
    out *= lt[..., None]
    out[wall] = (wall_rgb * wl[..., None])[wall]
    return out


def shade(cv_):
    """Sunlight from the upper right over the height map, then the dark night-time grade."""
    h = cv_.hgt * SS
    Hn, Wn = h.shape
    k, f = int(SUN_DX), SUN_DX - int(SUN_DX)
    drop = math.hypot(1, SUN_DX) * TAN_E
    ceil_ = np.full(Wn + k + 2, -1e6, np.float32)            # height of the shadow volume arriving at each column
    shadow = np.empty_like(h)                                # ... and the same for every pixel
    for y in range(Hn):
        inc = (1 - f) * ceil_[k:k + Wn] + f * ceil_[k + 1:k + 1 + Wn] - drop
        shadow[y] = inc
        np.maximum(inc, h[y], out=ceil_[:Wn])
    lit = 1 - np.clip((shadow - h) / (0.9 * SS) + 0.5, 0, 1)
    occ = np.clip((cv2.GaussianBlur(h, (0, 0), 6 * SS) - h) / (7 * SS), 0, 1)    # hemmed in by taller things
    light = AMB * (1 - 0.45 * occ) + SUN * lit
    del occ
    veg, water = cv_.veg == 1, cv_.veg == 2
    tex = 1 + 0.05 * noise(h.shape, 0) + 0.11 * noise(h.shape, 1.3 * SS) + 0.11 * noise(h.shape, 3.6 * SS)   # weathered roofs
    ground = h < 0.5
    tex[ground] = (1 + 0.04 * noise(h.shape, 0) + 0.07 * noise(h.shape, 1.0 * SS))[ground]
    tex[veg] = (1 + 0.34 * noise(h.shape, 1.1 * SS))[veg]
    light *= tex
    ripple = 1 + 0.10 * noise(h.shape, 5 * SS, 0.9 * SS) + 0.14 * noise(h.shape, 70 * SS) + 0.03 * noise(h.shape, 0)
    light[water] = (ripple * (0.62 + 0.38 * lit))[water]
    lum = lean(h, cv_.alb, light, shadow, veg)
    small = cv2.resize(lum, (WM, HM), interpolation=cv2.INTER_AREA)
    out = (TONE_FLOOR + TONE_GAIN * np.power(np.clip(small, 0, 1), TONE_GAMMA)) * TINT * 255
    wet = cv2.resize(water.astype(np.float32), (WM, HM), interpolation=cv2.INTER_AREA)[..., None]
    out *= 1 - wet * (1 - WATER_GRADE)                       # the river is darker and greener than anything on land
    out += nrng.normal(0, 0.45, out.shape[:2])[..., None] + nrng.uniform(-0.5, 0.5, out.shape)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def save_streets(L, path):
    """Street plan below the bottom track, one pixel per 4 x 4 map pixels, for the lines the game routes along it:
    0 = building, 100 = water, 160 and up = street, brightest along its middle."""
    top = round(ROWS[2])
    mask = np.zeros((HM, WM), np.uint8)

    def fill(geom, value):
        for pg in polys_of(geom):
            cv2.fillPoly(mask, [np.round(np.array(pg.exterior.coords)).astype(np.int32)], value)

    fill(L['land'], 1)
    fill(L['far'], 1)
    water = mask == 0
    for b in L['blocks'] + L['special']:
        fill(b['poly'], 0)
    street = ((mask == 1) & ~water).astype(np.uint8)
    middle = np.minimum(cv2.distanceTransform(street, cv2.DIST_L2, 5), 9)
    plan = np.where(water, 100, np.where(street == 1, 160 + middle * 10, 0))[top:]
    plan = plan.reshape(plan.shape[0] // 4, 4, WM // 4, 4).max(axis=(1, 3))
    Image.fromarray(plan.astype(np.uint8)).save(path, optimize=True)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else '.'
    t0 = time.time()
    L = build_layout()
    save_streets(L, out + '/timeline-streets.png')
    if '--preview' in sys.argv:
        preview_layout(L, out + '/layout.png')
        return
    cv_ = Canvas(WM, HM)
    cv_.alb[:] = WATER
    cv_.veg[:] = 2
    draw_ground(cv_, L)
    for b in L['blocks']:
        draw_block(cv_, b)
    draw_specials(cv_, L)
    street_furniture(cv_, L)
    riverside(cv_, L)
    draw_roads(cv_, L)
    draw_piers(cv_, L)
    draw_bridges(cv_, L)
    print('drawn', len(L['blocks']), 'blocks in', round(time.time() - t0, 1), 's')
    img = shade(cv_)
    Image.fromarray(img).save(out + '/timeline-map.png')
    Image.fromarray(img).save(out + '/timeline-map.webp', quality=90, method=6)
    print('done in', round(time.time() - t0, 1), 's')


if __name__ == '__main__':
    main()
