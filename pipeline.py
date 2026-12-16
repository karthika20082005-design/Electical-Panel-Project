"""Wiring-panel pipeline (ported from the notebook, no Kaggle paths)."""
import glob, math, os
import cv2
import numpy as np
import pandas as pd
import networkx as nx
from PIL import Image
from skimage.morphology import skeletonize

CLASSES = ["Active-Harmonic-Filters", "Air-Circuit-Breakers", "Bus-Bar", "Capacitors", "Contactors",
           "Fuses", "MCB", "Panel-Fans", "Phase-Reactor", "Power-Cable"]
DEFAULT_CONF = 0.15
CLASS_CONF = {"Power-Cable": 0.20, "Bus-Bar": 0.20, "Fuses": 0.20}
IOU_THR, CONTAIN_THR = 0.40, 0.80
EXCLUDE_CLASSES = {"Power-Cable"}          # Power-Cable = wire, wires are segmented separately

COLOR_RANGES = {
    "red":    [((0, 150, 70), (6, 255, 255)), ((172, 150, 70), (179, 255, 255))],
    "yellow": [((22, 150, 120), (33, 255, 255))],
    "blue":   [((100, 150, 70), (125, 255, 255))],
}
GREEN_RANGE = [((40, 100, 50), (85, 255, 255))]
MIN_AREA, MIN_LEN, MIN_ELONG = 120, 25, 2.2
MAX_GAP_ANGLE, MAX_DIR_ANGLE, MIN_WIRE_LEN = 35, 50, 30

COLMAP = {"red": (255, 40, 40), "yellow": (255, 200, 0), "blue": (40, 90, 255),
          "green": (30, 170, 60), "black": (200, 0, 200)}


# ----------------------------------------------------------------- models
def find_models(folder):
    return sorted(p for p in glob.glob(os.path.join(folder, "**", "*.pth"), recursive=True)
                  if "/.roboflow/" not in p.replace("\\", "/"))


def load_model(path):
    import torch
    from rfdetr import RFDETRBase
    res = 560
    try:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        a = ck.get("args")
        res = int((a.get("resolution") if isinstance(a, dict) else getattr(a, "resolution", None)) or 560)
        del ck
    except Exception:
        pass
    return RFDETRBase(resolution=res, pretrain_weights=path)


# ------------------------------------------------------- component detection
def _one_box_per_component(d, iou_thr, contain_thr):
    if len(d) == 0:
        return d
    b, conf = d.xyxy, d.confidence
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    keep = []
    for i in np.argsort(-conf):
        ok = True
        for j in keep:
            w = min(b[i, 2], b[j, 2]) - max(b[i, 0], b[j, 0])
            h = min(b[i, 3], b[j, 3]) - max(b[i, 1], b[j, 1])
            inter = max(w, 0) * max(h, 0)
            iou = inter / (area[i] + area[j] - inter + 1e-9)
            ios = inter / (min(area[i], area[j]) + 1e-9)
            if iou > iou_thr or ios > contain_thr:
                ok = False
                break
        if ok:
            keep.append(i)
    return d[np.array(keep, dtype=int)]


# ------------------------------------------------- ensemble (same as notebook cells 6 / 14)
ENSEMBLE_RAW_CONF = 0.01     # every model predicts at this low threshold (notebook CONF = 0.01)
ENSEMBLE_MIN_CONF = 0.30     # keep fused boxes above this (notebook cell 15 used 0.30). Lower = more boxes
ENSEMBLE_ONE_BOX  = True     # True = also drop overlapping boxes of different classes (one box per device)


def predict(model, img, conf=0.01):
    d = model.predict(img, threshold=conf)
    return d[d.class_id < len(CLASSES)]       # extra class slot irundha remove


def fuse(dets_per_model, size, iou_thr=0.55):
    """Weighted boxes fusion. Exactly the notebook's fuse() from cell 14."""
    import supervision as sv
    from ensemble_boxes import weighted_boxes_fusion
    W, H = size
    B, S, L = [], [], []
    for d in dets_per_model:
        if len(d) == 0:
            continue
        b = d.xyxy.astype(float).copy()
        b[:, [0, 2]] /= W; b[:, [1, 3]] /= H
        B.append(np.clip(b, 0, 1).tolist()); S.append(d.confidence.tolist()); L.append(d.class_id.tolist())
    if not B:
        return sv.Detections.empty()
    b, s, l = weighted_boxes_fusion(B, S, L, iou_thr=iou_thr, skip_box_thr=0.01)
    b = np.array(b); b[:, [0, 2]] *= W; b[:, [1, 3]] *= H
    return sv.Detections(xyxy=b.reshape(-1, 4), confidence=np.array(s), class_id=np.array(l).astype(int))


def ensemble_predict(models, img, conf=0.01, iou_thr=0.55):
    """Exactly the notebook's ensemble_predict() from cell 6."""
    import supervision as sv
    W, H = img.size
    B, S, L = [], [], []
    for m in models.values():
        d = predict(m, img, conf)
        if len(d) == 0:
            continue
        b = d.xyxy.astype(float).copy()
        b[:, [0, 2]] /= W; b[:, [1, 3]] /= H
        B.append(np.clip(b, 0, 1).tolist()); S.append(d.confidence.tolist()); L.append(d.class_id.tolist())
    if not B:
        return sv.Detections.empty()
    from ensemble_boxes import weighted_boxes_fusion
    b, s, l = weighted_boxes_fusion(B, S, L, iou_thr=iou_thr, skip_box_thr=0.01)
    b = np.array(b); b[:, [0, 2]] *= W; b[:, [1, 3]] *= H
    return sv.Detections(xyxy=b.reshape(-1, 4), confidence=np.array(s), class_id=np.array(l).astype(int))


def _to_components(det):
    comps = []
    for box, c, s in zip(det.xyxy, det.class_id, det.confidence):
        cname = CLASSES[int(c)]
        if cname in EXCLUDE_CLASSES:
            continue
        comps.append({"class": cname, "bbox": [float(v) for v in box], "conf": float(s)})
    comps.sort(key=lambda r: (r["class"], round(r["bbox"][1] / 50), r["bbox"][0]))
    cnt = {}
    for r in comps:
        cnt[r["class"]] = cnt.get(r["class"], 0) + 1
        r["id"] = f'{r["class"]}_{cnt[r["class"]]}'
    return comps


def detect_components(img, models, method="merge", wbf_iou=0.55, use_models=None):
    """Notebook cell 16 detect_components(), exactly. method/wbf_iou are ignored (kept so app.py works)."""
    import supervision as sv
    img = img.convert("RGB")
    sel = models if use_models is None else {k: models[k] for k in use_models}
    raw = []
    for n, m in sel.items():
        d = m.predict(img, threshold=0.10)
        d = d[d.class_id < len(CLASSES)]
        print(f"[detect] {n}: {len(d)} raw boxes")          # terminal-la theriyum
        raw.append(d)
    dets = [d for d in raw if len(d)]
    if not dets:
        return []
    merged = sv.Detections.merge(dets)
    thr = np.array([CLASS_CONF.get(CLASSES[int(c)], DEFAULT_CONF) for c in merged.class_id])
    merged = merged[merged.confidence >= thr]
    final = _one_box_per_component(merged, IOU_THR, CONTAIN_THR)
    print(f"[detect] raw {sum(len(d) for d in raw)} -> conf filter {len(merged)} -> final {len(final)} components")

    comps = []
    for box, c, s in zip(final.xyxy, final.class_id, final.confidence):
        cname = CLASSES[int(c)]
        if cname in EXCLUDE_CLASSES:
            continue
        comps.append({"class": cname, "bbox": [float(v) for v in box], "conf": float(s)})
    comps.sort(key=lambda r: (r["class"], round(r["bbox"][1] / 50), r["bbox"][0]))
    cnt = {}
    for r in comps:
        cnt[r["class"]] = cnt.get(r["class"], 0) + 1
        r["id"] = f'{r["class"]}_{cnt[r["class"]]}'
    return comps

# ---------------------------------------------------------- wire geometry
def _clean_mask(mask, close_k=5):
    m = (mask > 0).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return m
    big = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    return (lab == big).astype(np.uint8)


def _skeleton_graph(sk):
    ys, xs = np.nonzero(sk)
    idx = {(int(y), int(x)): i for i, (y, x) in enumerate(zip(ys, xs))}
    G = nx.Graph()
    G.add_nodes_from(range(len(ys)))
    for (y, x), i in idx.items():
        for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
            j = idx.get((y + dy, x + dx))
            if j is not None:
                G.add_edge(i, j, weight=1.0 if (dy == 0 or dx == 0) else 1.414)
    return G, ys, xs


def _longest_path(G):
    comp = max(nx.connected_components(G), key=len)
    H = G.subgraph(comp)
    s = next(iter(comp))
    d = nx.single_source_dijkstra_path_length(H, s)
    a = max(d, key=d.get)
    d2, paths = nx.single_source_dijkstra(H, a)
    b = max(d2, key=d2.get)
    return paths[b]


def _end_dir(path_xy, which, k=25):
    k = max(2, min(k, len(path_xy)))
    v = path_xy[0] - path_xy[k - 1] if which == 0 else path_xy[-1] - path_xy[-k]
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else np.zeros(2)


def analyze_wire(mask, conf=1.0, min_len=20, extend_tip=True):
    m = _clean_mask(mask)
    ys, xs = np.nonzero(m)
    if len(ys) == 0:
        return None
    pad = 5
    y0, y1, x0, x1 = max(ys.min() - pad, 0), ys.max() + pad + 1, max(xs.min() - pad, 0), xs.max() + pad + 1
    crop = m[y0:y1, x0:x1]
    sk = skeletonize(crop > 0).astype(np.uint8)
    if sk.sum() < 2:
        return None
    G, sy, sx = _skeleton_graph(sk)
    pth = _longest_path(G)
    if len(pth) < min_len:
        return None
    path = np.array([[sx[i] + x0, sy[i] + y0] for i in pth], dtype=float)
    dirs = [_end_dir(path, 0), _end_dir(path, 1)]
    ends = [path[0].copy(), path[-1].copy()]
    if extend_tip:
        dt = cv2.distanceTransform(crop, cv2.DIST_L2, 3)
        for e in (0, 1):
            px, py = int(path[0 if e == 0 else -1][0]) - x0, int(path[0 if e == 0 else -1][1]) - y0
            ends[e] = ends[e] + dirs[e] * float(dt[py, px])
    H, W = mask.shape[:2]
    for e in (0, 1):
        ends[e] = np.array([np.clip(ends[e][0], 0, W - 1), np.clip(ends[e][1], 0, H - 1)])
    return {"mask": m, "conf": conf, "path": path, "ends": ends, "dirs": dirs,
            "length": float(len(path)), "parts": 1}


def merge_fragments(wires, img_shape, max_gap_frac=0.02):
    H, W = img_shape[:2]
    max_gap = max_gap_frac * math.hypot(H, W)
    ca, cd = math.cos(math.radians(MAX_GAP_ANGLE)), math.cos(math.radians(MAX_DIR_ANGLE))
    n = len(wires)
    cands = []
    for i in range(n):
        for j in range(i + 1, n):
            for ei in (0, 1):
                for ej in (0, 1):
                    pi, pj = wires[i]["ends"][ei], wires[j]["ends"][ej]
                    di, dj = wires[i]["dirs"][ei], wires[j]["dirs"][ej]
                    g = pj - pi
                    dist = float(np.linalg.norm(g))
                    if dist > max_gap:
                        continue
                    if dist > 4:
                        u = g / dist
                        if di @ u < ca or dj @ (-u) < ca:
                            continue
                    if di @ dj > -cd:
                        continue
                    cands.append((dist / max_gap + (1.0 + di @ dj), i, ei, j, ej))
    cands.sort()
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    used, link = set(), {}
    for cost, i, ei, j, ej in cands:
        if (i, ei) in used or (j, ej) in used or find(i) == find(j):
            continue
        used.add((i, ei)); used.add((j, ej))
        link[(i, ei)] = (j, ej); link[(j, ej)] = (i, ei)
        parent[find(i)] = find(j)
    visited, merged = set(), []
    for s in range(n):
        if s in visited:
            continue
        comp, stack = {s}, [s]
        while stack:
            a = stack.pop()
            for e in (0, 1):
                if (a, e) in link:
                    b = link[(a, e)][0]
                    if b not in comp:
                        comp.add(b); stack.append(b)
        start = next((w for w in comp for e in (0, 1) if (w, e) not in link), s)
        e_in = 0 if (start, 0) not in link else 1
        order, paths, e_ins, w, e = [], [], [], start, e_in
        while True:
            order.append(w); e_ins.append(e); visited.add(w)
            paths.append(wires[w]["path"] if e == 0 else wires[w]["path"][::-1])
            if (w, 1 - e) in link:
                w, e = link[(w, 1 - e)]
            else:
                break
        first, last, e_last_in = order[0], order[-1], e_ins[-1]
        mask = np.zeros_like(wires[first]["mask"])
        for k in order:
            mask |= wires[k]["mask"]
        merged.append({"mask": mask, "conf": float(np.mean([wires[k]["conf"] for k in order])),
                       "path": np.vstack(paths),
                       "ends": [wires[first]["ends"][e_in], wires[last]["ends"][1 - e_last_in]],
                       "dirs": [wires[first]["dirs"][e_in], wires[last]["dirs"][1 - e_last_in]],
                       "length": float(sum(wires[k]["length"] for k in order)), "parts": len(order)})
    merged = [m_ for m_ in merged if m_["length"] >= MIN_WIRE_LEN]
    merged.sort(key=lambda m_: (m_["ends"][0][1] + m_["ends"][1][1]))
    return merged


# --------------------------------------------------------------- masks
def _elongated_components(m, min_len=MIN_LEN, min_elong=MIN_ELONG, min_t=0, max_t=1e9):
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    out = []
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < MIN_AREA:
            continue
        ys, xs = np.nonzero(lab == i)
        (_, _), (w, h), _ = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))
        L, T = max(w, h), max(min(w, h), 1)
        if L < min_len or L / T < min_elong or T < min_t or T > max_t:
            continue
        out.append((lab == i).astype(np.uint8))
    return out


def _range_mask(hsv, rngs):
    m = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in rngs:
        m |= cv2.inRange(hsv, np.array(lo), np.array(hi))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 9)))


def _centroid_in_any_box(m, comps):
    ys, xs = np.nonzero(m)
    cx, cy = xs.mean(), ys.mean()
    return any(c["bbox"][0] <= cx <= c["bbox"][2] and c["bbox"][1] <= cy <= c["bbox"][3] for c in comps)


def color_masks(img, ranges=COLOR_RANGES):
    hsv = cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2HSV)
    return {c: _elongated_components(_range_mask(hsv, r)) for c, r in ranges.items()}


def green_masks(img, comps):
    hsv = cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2HSV)
    ms = _elongated_components(_range_mask(hsv, GREEN_RANGE))
    return [m for m in ms if not _centroid_in_any_box(m, comps)]


def black_masks(img, comps, colour_masks_dict=None, vmax=80, smax=70, margin=0.08,
                min_len=14, max_len_frac=0.20, shadow_k=15, gap=3):
    arr = np.array(img.convert("RGB")); H, W = arr.shape[:2]
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
    dark = (hsv[..., 2] < vmax) & (hsv[..., 1] < smax)
    big = cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_OPEN,
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (shadow_k, shadow_k)))
    dark &= (cv2.dilate(big, np.ones((5, 5), np.uint8)) == 0)
    if colour_masks_dict:
        cmask = np.zeros((H, W), np.uint8)
        for ms in colour_masks_dict.values():
            for m in ms:
                cmask |= m
        dark &= (cv2.dilate(cmask, np.ones((7, 7), np.uint8)) == 0)
    boxes = [[int(v) for v in c["bbox"]] for c in comps]
    inbox = np.zeros((H, W), bool)
    for x1, y1, x2, y2 in boxes:
        inbox[max(y1, 0):y2, max(x1, 0):x2] = True
    dark &= ~inbox
    lo, hi = int(margin * W), int((1 - margin) * W)
    dark[:, :lo] = False; dark[:, hi:] = False
    max_len = int(max_len_frac * H)

    def trace(x, y, dy):
        pts, cx = [(x, y)], x
        for k in range(1, max_len + 1):
            yy = y + dy * k
            if yy < 0 or yy >= H:
                break
            cands = [c for c in (cx - 1, cx, cx + 1) if 0 <= c < W and dark[yy, c]]
            if not cands:
                break
            cx = min(cands, key=lambda c: abs(c - cx)); pts.append((cx, yy))
        if len(pts) > max_len:
            return None
        return pts if len(pts) >= min_len else None

    used = np.zeros((H, W), bool); out = []
    for x1, y1, x2, y2 in boxes:
        for dy, yy in ((1, y2 + gap), (-1, y1 - gap)):
            if not (0 <= yy < H):
                continue
            for x in range(max(x1, 0), min(x2, W)):
                if used[yy, x] or not dark[yy, x]:
                    continue
                p = trace(x, yy, dy)
                if p is None:
                    continue
                for px, py in p:
                    used[py, max(px - 2, 0):px + 3] = True
                m = np.zeros((H, W), np.uint8)
                cv2.polylines(m, [np.array(p, np.int32).reshape(-1, 1, 2)], False, 1, 3)
                out.append(m)
    return out


# ------------------------------------------------------------ association
def _dist_to_box(x, y, b):
    return math.hypot(max(b[0] - x, 0, x - b[2]), max(b[1] - y, 0, y - b[3]))


def assign_endpoint(pt, comps, max_dist):
    x, y = float(pt[0]), float(pt[1])
    cands = [(_dist_to_box(x, y, c["bbox"]),
              (c["bbox"][2] - c["bbox"][0]) * (c["bbox"][3] - c["bbox"][1]), c) for c in comps]
    inside = [t for t in cands if t[0] == 0]
    if inside:
        return min(inside, key=lambda t: t[1])[2]["id"]
    near = [t for t in cands if t[0] <= max_dist]
    return min(near, key=lambda t: t[0])[2]["id"] if near else None


def build_connectivity(comps, wires, img_shape, max_dist_frac=0.03):
    H, W = img_shape[:2]
    max_dist = max_dist_frac * math.hypot(H, W)
    rows = []
    for w in wires:
        e = sorted(w["ends"], key=lambda p: (p[1], p[0]))
        a, b = assign_endpoint(e[0], comps, max_dist), assign_endpoint(e[1], comps, max_dist)
        w["comp_a"], w["comp_b"], w["pt_a"], w["pt_b"] = a, b, e[0], e[1]
        if a and b and a != b:   status = "OK"
        elif a and b:            status = "same component"
        elif a or b:             status = "uncertain (1 end unassigned)"
        else:                    status = "uncertain (no component)"
        rows.append({"Component 1": a or "?", "Wire": w["id"], "Component 2": b or "?",
                     "Colour": w.get("color", "-"), "Status": status})
    return pd.DataFrame(rows, columns=["Component 1", "Wire", "Component 2", "Colour", "Status"])


# ------------------------------------------------------------------ drawing
def draw(img, comps, wires, show_boxes=True, show_wires=True):
    arr = np.array(img.convert("RGB")).copy()
    H, W = arr.shape[:2]
    s = max(H, W) / 1000.0
    t_box, t_wire = max(2, int(2 * s)), max(2, int(3 * s))
    fs, ft = 0.6 * max(s, 0.8), max(1, int(2 * s))
    if show_boxes:
        for c in comps:
            x1, y1, x2, y2 = [int(v) for v in c["bbox"]]
            cv2.rectangle(arr, (x1, y1), (x2, y2), (20, 110, 255), t_box)
            (tw, th), base = cv2.getTextSize(c["id"], cv2.FONT_HERSHEY_SIMPLEX, fs, ft)
            top = y1 - th - base - 4 if y1 - th - base - 4 >= 0 else y1 + 2
            cv2.rectangle(arr, (x1, top), (x1 + tw + 6, top + th + base + 4), (20, 110, 255), -1)
            cv2.putText(arr, c["id"], (x1 + 3, top + th + 1), cv2.FONT_HERSHEY_SIMPLEX, fs,
                        (255, 255, 255), ft, cv2.LINE_AA)
    if show_wires:
        for w in wires:
            col = COLMAP.get(w.get("color"), (200, 0, 200))
            cv2.polylines(arr, [w["path"].astype(np.int32).reshape(-1, 1, 2)], False, col, t_wire)
            for p, comp in ((w["pt_a"], w["comp_a"]), (w["pt_b"], w["comp_b"])):
                c_ = (0, 200, 0) if comp else (255, 0, 0)       # green = matched, red = no component
                cv2.circle(arr, (int(p[0]), int(p[1])), int(7 * s) + 1, c_, -1)
                cv2.circle(arr, (int(p[0]), int(p[1])), int(8 * s) + 2, (255, 255, 255), 1)
            mid = w["path"][len(w["path"]) // 2].astype(int)
            cv2.putText(arr, w["id"], (int(mid[0]) + 4, int(mid[1])), cv2.FONT_HERSHEY_SIMPLEX, fs * 0.9,
                        (0, 0, 0), ft + 2, cv2.LINE_AA)
            cv2.putText(arr, w["id"], (int(mid[0]) + 4, int(mid[1])), cv2.FONT_HERSHEY_SIMPLEX, fs * 0.9,
                        (255, 255, 255), ft, cv2.LINE_AA)
    return arr


# ------------------------------------------------------------- full pipeline
def run_wires(img, components, use_green=False, use_black=False, merge_gap=0.02, max_dist=0.03):
    img = img.convert("RGB")
    shape = np.array(img).shape
    cm = color_masks(img)
    if use_green:
        cm["green"] = green_masks(img, components)
    if use_black:
        cm["black"] = black_masks(img, components, colour_masks_dict=cm)
    wires = []
    for cname, masks_ in cm.items():
        ws = [w for w in (analyze_wire(m, 1.0) for m in masks_) if w is not None]
        mg = merge_fragments(ws, shape, max_gap_frac=merge_gap) if ws else []
        for w in mg:
            w["color"] = cname
        wires += mg
    for k, w in enumerate(wires, 1):
        w["id"] = f"W{k:02d}"
    df = build_connectivity(components, wires, shape, max_dist)
    return wires, df