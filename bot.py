# bot.py — Device/Emulator auto-player with popup closer, OCR/templates, faithful simulator,
# center-bias removal, random tiebreak, opt-in eval logging, per-slot reference images (1..20),
# perf micro-profiler, batch simulator + CSV, offline CMA-lite trainer, and online log-driven learner.
#
# 2025-10 highlights:
#   • Neutral tie-break (no outer-column bias): score → load-balance → random.
#   • Overlay model with FULLCOL_MISMATCH penalty and optional hard disallow.
#   • Faster template matcher (pre-resized variants, early exit).
#   • Animation gate: skip frames while the board is moving.
#   • Micro-profiler (--perf).
#   • Simulator:
#       - Bell-curve spawn weights over 5 consecutive powers-of-two.
#       - Spawn window shifts upward as your max tile increases, “to infinity”.
#       - Batch runs with CSV: steps, max tile, classic merge score, fitness.
#   • Offline training (--learn) via CMA-lite (from sims), with --learn-out.
#   • Online learner (--online-learn) from device logs in learn_logs/, writes separate file.
#   • v2_named weights file: includes human-readable names & groups; loader clamps |w| ≤ 100.
#
# NOTE: If you previously used keys like LOG_SUM_W / MERGE_*_W / HIGH_TILE_PRI_W, they’re aliased.

import os, cv2, math, time, json, uuid, shutil, random, hashlib, argparse, subprocess, glob
import numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

# =========================
# ===== Optional scrcpy ===
# =========================
try:
    import scrcpy  # pip install python-scrcpy
    HAS_SCRCPY = True
except Exception:
    HAS_SCRCPY = False

import pytesseract
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# =========================
# ===== USER SETTINGS =====
# =========================

RUN_MODE = "device"          # or "sim"
SCREENSHOT_LOCAL = "screen.png"
CALIBRATION_FILE = "grid_coords.npy"
POLL_INTERVAL = 0.030        # slightly tighter; animation gate will protect us
MOVE_SLEEP_AFTER_TAP = 0.090 # reduce for snappier play; bump to ~0.11 if needed
DRY_RUN = False

ADB_BINARY = r"C:\Android\platform-tools\adb.exe"
ADB_DEVICE = None
PREFER_EMULATOR = False
TRY_CONNECT_EMULATOR = False

SCRCPY_MAX_FPS = 120
SCRCPY_BITRATE = 8_000_000
USE_SCRCPY = True
DISABLE_ANDROID_ANIMATIONS = False

# Template matching
USE_TEMPLATES = True
TPL_DIR = "templates"
TPL_THRESH = 0.60
TPL_MAX_SCALES = 5
TPL_TARGET_HEIGHT = 54
SAVE_MISREADS = False

# OCR
# Faster LSTM-only config; switch back to --oem 3 if needed
OCR_TILES = "--oem 1 --psm 10 -c tessedit_char_whitelist=0123456789 -c classify_bln_numeric_mode=1"
OCR_WORDS = "--oem 3 --psm 6"

# Grid
GRID_ROWS = 7
GRID_COLS = 5
EMPTY_MEAN_THRESH = 30

# Search depth
LOOKAHEAD_DEPTH = 1

# Threads
MAX_WORKERS_OCR = max(8, (os.cpu_count() or 8))

# ===== Popup Reference Images (1..20) =====
POPUP_REF_ENABLE = True
POPUP_REF_DIR = "popup_refs"
POPUP_REF_HASH_SIZE = 16
# Tighten a bit when using image-only matching; raise if you see misses
POPUP_REF_MAX_HDIST = 45
# Popups: use OCR keywords as a fallback? (image matching still used either way)
POPUP_USE_OCR = False
POPUP_REF_IMAGES = {
    i: rf"C:\Users\Noahh\Documents\Programs\phone-bot\screenshot_folder\popup{i}.png"
    for i in range(1, 21)
}

EVAL_PARALLEL = False  # set True to try threaded per-column scoring

# ===== Perf micro-profiler =====
PERF_LOG = False
def _t(): return time.perf_counter()
class PhaseTimer:
    def __init__(self): self.reset()
    def reset(self): self.t0=_t(); self.phases=[]
    def mark(self,name):
        now=_t()
        self.phases.append((name, (now-self.t0)*1000.0))
        self.t0=now
    def dump(self, prefix="[PERF] "):
        if not PERF_LOG: return
        parts=[f"{n}:{ms:.1f}ms" for n,ms in self.phases]
        print(prefix + " | ".join(parts))

# ===== Evaluation logging controls (OFF by default) =====
EVAL_LOG_ENABLED = False
EVAL_BREAKDOWN_ENABLED = False
EVAL_BREAKDOWN_MIN_ABS = 0.25  # contributions smaller than this in |.| are hidden

def set_eval_logging(scores: bool | None = None,
                     breakdown: bool | None = None,
                     min_abs: float | None = None):
    """ Toggle runtime evaluation logs. """
    global EVAL_LOG_ENABLED, EVAL_BREAKDOWN_ENABLED, EVAL_BREAKDOWN_MIN_ABS
    if scores is not None:
        EVAL_LOG_ENABLED = bool(scores)
    if breakdown is not None:
        EVAL_BREAKDOWN_ENABLED = bool(breakdown)
    if min_abs is not None:
        try:
            EVAL_BREAKDOWN_MIN_ABS = float(min_abs)
        except Exception:
            pass
    print(f"[EVAL] logging -> scores={EVAL_LOG_ENABLED} breakdown={EVAL_BREAKDOWN_ENABLED} min_abs={EVAL_BREAKDOWN_MIN_ABS}")

# ===== Heuristic weights (compact scale; |w| typically ≤ 100) =====
DEFAULT_WEIGHTS = {
    # structural
    "CLUSTER":            20.0,   # adjacent equal pairs/touches
    # Neutralize left→right top-row bias (outer-column skew)
    "ROW_PREFIX":          0.0,   # was 40.0
    # Remove subtle row-by-row push to avoid positional bias
    "FILL_ORDER":          0.0,   # was 10.0

    # inversions (penalize putting bigger under smaller). Positive = penalize inversions.
    "INV":                40.0,

    # reward making a bigger max tile (log2-based)
    "MAX":                30.0,

    # proximity and local support near placement
    "PROX_SAME":          30.0,   # global same-value proximity (manhattan ≤3)
    "SAME_COUNT":         4.0,    # duplicate count pairs
    "LOCAL_EQ":           50.0,   # adjacent same neighbors at anchor (pre-merge)
    "LOCAL_NEAR":         30.0,   # radius-2 same-weight around anchor
    "RESULT_NEAR":        30.0,   # after-merge: same value near anchor
    "CLEAR_INV":          20.0,   # reward decreasing inversion

    # vertical mass distribution
    "BOTTOM":            -30.0,   # push away from bottom mass
    "TOP":                45.0,   # reward mass toward top
    "TOP_ROW_OCC":        40.0,

    # shape
    "BUMPINESS":         -10.0,
    "PEAKS":             -25.0,
    "SAFE_COLS":          10.0,
    "BUMP_FREE_PATHS":    25.0,
    "ISLANDS_PEN":       -10.0,
    "HIGH_DUP_K3":        10.0,
    "MONOTONIC_COLS":     10.0,
    "COM_LOW":           -35.0,
    "VAL_GRAD_LR":         0.0,   # keep 0 to avoid left/right bias
    "HOLE_DEPTH_PEN":    -12.0,

    # placement-specific
    "PLACEMENT_OVERLAY":  40.0,   # bonus if we overlay place into full column on same value
    "NEAR_MAX_SUPPORT":   35.0,
    "CHAIN_DIST_FALLOFF": 25.0,

    # row/column equal emphasis extras
    "PLACE_SIDE_EQ":      40.0,   # reward when left/right equals available at anchor row
    "PLACE_BELOW_EQ":     50.0,   # reward when directly below equals (stacks/columns) at anchor
    "PLACED_ROW0":        10.0,   # very light reward for placements on row 0 (topmost)
    "ROW_CHAIN_WINDOW":   10.0,   # small bias for chainable same-values within ±1 rows
    "COL_LOAD_BAL":       12.0,   # *penalize* deviation from even after-heights

    # merge "bonuses" (scaled like other weights)
    "MERGE_SIMUL":        35.0,   # per (k-1) beyond 1 in first merge burst
    "MERGE_TILES":        10.0,   # per tile consumed across chain
    "MERGE_LARGEST":      20.0,   # per size of largest single group merged

    # compact features that used to be hard-coded
    "LOG_SUM":            15.0,   # sum log2 of nonzeros
    "COMPACT":            20.0,   # column compactness (fewer holes)

    # anti-bad full-column overlay: penalize overlay on full col when bottom != next
    "FULLCOL_MISMATCH": -100.0,

    # per-turn random jitter [0..1] to break equalities fairly across columns
    "RANDOM":              1.0,

    # neutral: edge/center (we keep at 0 for no side bias)
    "EDGE_OCC":            0.0,
    "CENTER_OCC":          0.0,
}

# ---- Human-readable names & groups for each weight ----
WEIGHT_LABELS = {
    "CLUSTER":           "Adjacency (same-tile touches)",
    "ROW_PREFIX":        "Top-row left→right fill",
    "FILL_ORDER":        "Row-by-row fill order",
    "INV":               "Inversion penalty (big over small)",
    "MAX":               "Bigger max tile (log2)",
    "PROX_SAME":         "Global proximity of same values",
    "SAME_COUNT":        "Duplicate-value pairs (global)",
    "LOCAL_EQ":          "Adjacent equals at anchor (pre-merge)",
    "LOCAL_NEAR":        "Neighborhood equals (radius 2)",
    "RESULT_NEAR":       "Equals near anchor after merge",
    "CLEAR_INV":         "Reward for reducing inversions",
    "BOTTOM":            "Mass toward bottom (negative = push away)",
    "TOP":               "Mass toward top",
    "TOP_ROW_OCC":       "Top-row occupancy",
    "EDGE_OCC":          "Edge columns occupancy",
    "CENTER_OCC":        "Center columns occupancy",
    "BUMPINESS":         "Column height roughness",
    "PEAKS":             "Tall column peaks",
    "SAFE_COLS":         "Columns with space",
    "BUMP_FREE_PATHS":   "Vertical freedom (empty-above count)",
    "ISLANDS_PEN":       "Isolated tiles penalty",
    "HIGH_DUP_K3":       "High-dup clusters (top 3 values)",
    "MONOTONIC_COLS":    "Monotone columns (nondecreasing)",
    "COM_LOW":           "Center of mass low (negative = prefer higher)",
    "VAL_GRAD_LR":       "Left→Right value gradient",
    "HOLE_DEPTH_PEN":    "Hole depth penalty",
    "LOG_SUM":           "Sum log2 of nonzeros",
    "COMPACT":           "Column compactness (fewer holes)",
    "MERGE_SIMUL":       "Simultaneous merges (k-1 at first step)",
    "MERGE_TILES":       "Tiles consumed in chain",
    "MERGE_LARGEST":     "Largest group merged in chain",
    "CHAIN_DIST_FALLOFF":"1/d falloff to same-value groups",
    "PLACEMENT_OVERLAY": "Overlay on full column if same",
    "NEAR_MAX_SUPPORT":  "Nearby support tiles for merged value",
    "PLACE_SIDE_EQ":     "Immediate left/right equals",
    "PLACE_BELOW_EQ":    "Equal directly below (stacking)",
    "PLACED_ROW0":       "Placed in top row",
    "ROW_CHAIN_WINDOW":  "Equals within ±1 rows around anchor",
    "COL_LOAD_BAL":      "Penalty from uneven after-heights",
    "RANDOM":            "Random tiebreak jitter",
}

WEIGHT_GROUPS = {
    # structural
    "CLUSTER":"struct", "ROW_PREFIX":"struct", "FILL_ORDER":"struct",
    "INV":"struct", "MAX":"struct",
    # proximity / local
    "PROX_SAME":"local","SAME_COUNT":"local","LOCAL_EQ":"local","LOCAL_NEAR":"local","RESULT_NEAR":"local","CLEAR_INV":"local",
    # distribution
    "BOTTOM":"dist","TOP":"dist","TOP_ROW_OCC":"dist","EDGE_OCC":"dist","CENTER_OCC":"dist",
    # shape
    "BUMPINESS":"shape","PEAKS":"shape","SAFE_COLS":"shape","BUMP_FREE_PATHS":"shape","ISLANDS_PEN":"shape","HIGH_DUP_K3":"shape","MONOTONIC_COLS":"shape","COM_LOW":"shape","VAL_GRAD_LR":"shape","HOLE_DEPTH_PEN":"shape",
    # compact
    "LOG_SUM":"compact","COMPACT":"compact",
    # placement
    "MERGE_SIMUL":"place","MERGE_TILES":"place","MERGE_LARGEST":"place","CHAIN_DIST_FALLOFF":"place",
    "PLACEMENT_OVERLAY":"place","NEAR_MAX_SUPPORT":"place","PLACE_SIDE_EQ":"place","PLACE_BELOW_EQ":"place","PLACED_ROW0":"place","ROW_CHAIN_WINDOW":"place","COL_LOAD_BAL":"place","RANDOM":"misc"
}

# Map legacy keys to canonical
WEIGHT_ALIASES = {
    "LOG_SUM_W":"LOG_SUM",
    "COMPACT_W":"COMPACT",
    "MERGE_SIMUL_W":"MERGE_SIMUL",
    "MERGE_TILES_W":"MERGE_TILES",
    "MERGE_LARGEST_W":"MERGE_LARGEST",
    "CHAIN_GROUP_W":"MERGE_LARGEST",
    "CHAIN_TILE_W":"MERGE_TILES",
    "HIGH_TILE_PRI_W":"HIGH_TILE_PRIORITY",
}

# Overlay policy toggle (optional safety)
STRICT_BAD_OVERLAY = False  # if True, disallow overlay when bottom != number

# Learning/logging
LOG_DIR = "learn_logs"
WEIGHTS_PATH = "learn_weights.json"             # default target for --learn
WEIGHTS_ONLINE_PATH = "learn_weights_online.json"  # target for --online-learn
os.makedirs(LOG_DIR, exist_ok=True)
if SAVE_MISREADS: os.makedirs("bad_crops", exist_ok=True)

SIM_MAX_STEPS = 3000

def _cap_w(v): return max(-100.0, min(100.0, float(v)))

def _normalize_weight_key(k: str) -> str:
    if k in DEFAULT_WEIGHTS: return k
    if k in WEIGHT_ALIASES: return WEIGHT_ALIASES[k]
    return k  # allow forward-compat; unknowns ignored later

def load_weights(path=WEIGHTS_PATH):
    """
    Supports:
      • v1 (flat): {"CLUSTER": 20, ...}
      • v2 (named): {"_format":"v2_named","weights":{...},"names":{...},"groups":{...},"overrides":{"HIGH_TILE_PRIORITY":...}}
      • alias keys (LOG_SUM_W, MERGE_*_W, HIGH_TILE_PRI_W, etc.)
    Clamps to [-100,100].
    """
    merged = DEFAULT_WEIGHTS.copy()
    ht_priority_override = None

    if not os.path.exists(path):
        return merged

    try:
        with open(path, "r") as f:
            data = json.load(f)
    except Exception as e:
        print(f"[LEARN] Failed to read weights, using defaults: {e}")
        return merged

    # v2?
    if isinstance(data, dict) and "weights" in data and isinstance(data["weights"], dict):
        items = data["weights"].items()
        # pickup optional overrides
        ov = data.get("overrides") or {}
        if "HIGH_TILE_PRIORITY" in ov:
            try: ht_priority_override = float(ov["HIGH_TILE_PRIORITY"])
            except: pass
    else:
        # v1 flat
        items = data.items()

    for k, v in items:
        canon = _normalize_weight_key(k)
        if canon not in merged:  # ignore unknowns except HIGH_TILE_PRIORITY (handled below)
            if canon == "HIGH_TILE_PRIORITY":
                try: ht_priority_override = float(v)
                except: pass
            continue
        vv = _cap_w(v)
        if vv != v:
            try:
                print(f"[LEARN] {canon}={float(v):.1f} clamped → {vv:.1f}")
            except Exception:
                print(f"[LEARN] {canon} clamped to {vv:.1f}")
        merged[canon] = vv

    # hot-apply HIGH_TILE_PRIORITY override if present
    global HIGH_TILE_PRIORITY
    if ht_priority_override is not None:
        HIGH_TILE_PRIORITY = float(ht_priority_override)

    return merged

def save_weights(w, path=WEIGHTS_PATH, high_tile_priority=None):
    # canonicalize + clamp
    w_clean = {k: float(_cap_w(v)) for k, v in w.items() if k in DEFAULT_WEIGHTS}
    payload = {
        "_format": "v2_named",
        "weights": w_clean,
        "names":   {k: WEIGHT_LABELS.get(k, k) for k in w_clean},
        "groups":  {k: WEIGHT_GROUPS.get(k, "misc") for k in w_clean},
        "overrides": {"HIGH_TILE_PRIORITY": float(high_tile_priority if high_tile_priority is not None else HIGH_TILE_PRIORITY)},
    }
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)

def retune_root_priority(weights):
    """Set HIGH_TILE_PRIORITY proportionally to median absolute weight (bounded)."""
    active = [abs(v) for k,v in weights.items() if k not in ("RANDOM","EDGE_OCC","CENTER_OCC")]
    if not active:
        return 30.0
    mid = sorted(active)[len(active)//2]  # median-ish
    return max(10.0, min(60.0, 0.5 * mid))

CURRENT_WEIGHTS = load_weights()
# Respect file override injected in load_weights(); else derive from weights.
HIGH_TILE_PRIORITY = locals().get("HIGH_TILE_PRIORITY", None) or retune_root_priority(CURRENT_WEIGHTS)

def new_episode_log():
    return {"id": str(uuid.uuid4()), "events": [], "final_score": None, "moves": 0}

def log_event(ep, grid, next_num, action_col, eval_before, eval_after):
    ep["events"].append({
        "grid": np.array(grid, dtype=np.int64).tolist(),
        "next": int(next_num) if next_num is not None else None,
        "action_col": int(action_col) if action_col is not None else None,
        "eval_before": float(eval_before) if eval_before is not None else None,
        "eval_after": float(eval_after) if eval_after is not None else None
    })

def finalize_episode(ep, final_score):
    try: ep["final_score"] = int(final_score)
    except: ep["final_score"] = 0
    ep["moves"] = len(ep["events"])
    out = os.path.join(LOG_DIR, f"{ep['id']}.json")
    with open(out, "w") as f: json.dump(ep, f)
    print(f"[LEARN] Episode saved to {out}")

# =================================
# ======= ADB / SCRCPY I/O ========
# =================================
def _adb_run(args, device=None, timeout=15, text=True):
    adb_exe = ADB_BINARY or shutil.which("adb") or "adb"
    cmd = [adb_exe]
    if device: cmd += ["-s", device]
    cmd += args
    try:
        return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=text, timeout=timeout)
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(cmd, returncode=124, stdout="" if text else b"", stderr="timeout" if text else b"timeout")

def _parse_devices(out_text: str):
    devs = []
    for ln in (out_text or "").splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("List of devices"): continue
        parts = ln.split()
        if len(parts) < 2: continue
        serial, state = parts[0], parts[1]
        is_emulator = serial.startswith("emulator-") or serial.startswith("127.0.0.1:")
        devs.append({"serial": serial, "state": state, "is_emulator": is_emulator})
    return devs

def _try_connect_emulator_ports(ports=(5555,5557,5559,5561,5563,5565,5556)):
    for p in ports:
        host = f"127.0.0.1:{p}"
        r = _adb_run(["connect", host], timeout=10)
        if r.returncode == 0:
            print(f"[ADB] connect {host}: {r.stdout.strip() or r.stderr.strip()}")
        time.sleep(0.15)

def _pick_default_device(prefer_emulator=False):
    r = _adb_run(["devices","-l"])
    if r.returncode != 0: return None
    devs = _parse_devices(r.stdout)
    if prefer_emulator and not any(d["state"]=="device" for d in devs):
        _try_connect_emulator_ports()
        r2 = _adb_run(["devices","-l"])
        if r2.returncode == 0:
            devs = _parse_devices(r2.stdout)
    if prefer_emulator:
        for d in devs:
            if d["state"]=="device" and d["is_emulator"]: return d["serial"]
        for d in devs:
            if d["state"]=="device": return d["serial"]
    else:
        for d in devs:
            if d["state"]=="device" and not d["is_emulator"]: return d["serial"]
        for d in devs:
            if d["state"]=="device": return d["serial"]
    return None

def adb_check():
    exe = ADB_BINARY or shutil.which("adb")
    if not exe:
        print("[ERROR] adb not found.")
        return False
    global ADB_DEVICE
    if not ADB_DEVICE:
        ADB_DEVICE = _pick_default_device(prefer_emulator=PREFER_EMULATOR)
        if not ADB_DEVICE:
            print("[WARN] no device/emulator authorized.")
            return False
        print(f"[INFO] Selected target: {ADB_DEVICE}")
    v = _adb_run(["version"])
    return v.returncode == 0

def adb(args): return _adb_run(args, device=ADB_DEVICE)

def adb_capture_and_pull():
    if not adb_check(): return False
    r = _adb_run(["exec-out","screencap","-p"], text=False, timeout=20)
    if r.returncode == 0 and r.stdout:
        with open(SCREENSHOT_LOCAL, "wb") as f: f.write(r.stdout)
        return True
    tmp = "/sdcard/Download/_tmp_screen.png"
    r1 = adb(["shell","screencap","-p", tmp])
    if r1.returncode != 0: return False
    r2 = adb(["pull", tmp, SCREENSHOT_LOCAL])
    if r2.returncode != 0: return False
    adb(["shell","rm","-f", tmp])
    return os.path.exists(SCREENSHOT_LOCAL)

def adb_tap(x, y):
    if DRY_RUN:
        print(f"[DRY RUN] TAP ({int(x)},{int(y)})")
        return True
    r = adb(["shell","input","tap", str(int(x)), str(int(y))])
    return r.returncode == 0

def android_disable_animations_and_haptics():
    if not adb_check(): return
    cmds = [
        ["shell","settings","put","global","window_animation_scale","0"],
        ["shell","settings","put","global","transition_animation_scale","0"],
        ["shell","settings","put","global","animator_duration_scale","0"],
        ["shell","settings","put","system","haptic_feedback_enabled","0"],
    ]
    for c in cmds: adb(c)
    print("[INFO] Android animations/haptics disabled.")

# =================================
# ===== IMAGE / OCR UTILITIES =====
# =================================
def is_power_of_two(n): return n>0 and (n&(n-1))==0

def closest_power_of_two(n, prefer_lower=True):
    if n<=0: return 0
    log = math.log2(n)
    lo = 2 ** math.floor(log); hi = 2 ** math.ceil(log)
    return int(lo if prefer_lower or abs(n-lo)<=abs(hi-n) else hi)

def _safe_crop(img, box, shrink_frac=0.12):
    x0,y0,x1,y1 = box
    h,w = img.shape[:2]
    x0 = max(0,min(w-1,x0)); x1=max(1,min(w,x1))
    y0 = max(0,min(h-1,y0)); y1=max(1,min(h,y1))
    iw = max(2,x1-x0); ih = max(2,y1-y0)
    dx=int(iw*shrink_frac); dy=int(ih*shrink_frac)
    return img[max(0,y0+dy):max(0,y1-dy), max(0,x0+dx):max(0,x1-dx)]

def tiny_hash(img_bgr):
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    s = cv2.resize(g, (16,16), interpolation=cv2.INTER_AREA)
    return hashlib.blake2b(s.tobytes(), digest_size=12).digest()

def quick_empty_check(bgr):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mu = g.mean()
    if mu < EMPTY_MEAN_THRESH:
        edges = cv2.Canny(g, 60, 140)
        return edges.mean() < 2.0
    return False

# Templates
_TEMPLATES = {}; _TPL_KEYS_DESC=[]; _TPL_SCALED = {}  # cache scaled variants
def _set_tpl_target_height_from_calib(grid_cells):
    global TPL_TARGET_HEIGHT
    h = grid_cells[0][0][3]-grid_cells[0][0][1]
    TPL_TARGET_HEIGHT = max(36, int(0.65*h))
    print(f"[TPL] TPL_TARGET_HEIGHT set to {TPL_TARGET_HEIGHT}")

def _load_templates():
    _TEMPLATES.clear(); _TPL_KEYS_DESC.clear(); _TPL_SCALED.clear()
    if not USE_TEMPLATES or not os.path.isdir(TPL_DIR):
        print(f"[TPL] Template dir '{TPL_DIR}' not found — OCR fallback will be used.")
        return
    for name in os.listdir(TPL_DIR):
        base,ext = os.path.splitext(name)
        if ext.lower() not in (".png",".jpg",".jpeg",".bmp"): continue
        digits="".join(ch for ch in base if ch.isdigit())
        if not digits: continue
        try: val=int(digits)
        except: continue
        img = cv2.imread(os.path.join(TPL_DIR,name), cv2.IMREAD_GRAYSCALE)
        if img is None: continue
        h,w = img.shape[:2]
        if h<=0 or w<=0: continue
        scale = TPL_TARGET_HEIGHT/float(h)
        tpl = cv2.resize(img, (max(1,int(w*scale)), TPL_TARGET_HEIGHT), interpolation=cv2.INTER_CUBIC)
        _TEMPLATES.setdefault(val, []).append(tpl)
    keys = sorted(_TEMPLATES.keys(), key=lambda v:(-len(str(v)),-v))
    _TPL_KEYS_DESC.extend(keys)
    if keys: print(f"[TPL] Loaded templates for values: {keys}")
    # Precompute scaled variants used by matcher
    for val in _TPL_KEYS_DESC:
        _TPL_SCALED[val] = []
        for tpl in _TEMPLATES.get(val, []):
            variants = [tpl]
            for s in range(1, min(TPL_MAX_SCALES, 3)):  # reduce scales: 5->3
                scale = (1.0 + (0.06 if s % 2 == 1 else -0.06))
                variants.append(cv2.resize(
                    tpl, (max(1, int(tpl.shape[1] * scale)), tpl.shape[0]),
                    interpolation=cv2.INTER_CUBIC))
            _TPL_SCALED[val].append(variants)

def _preprocess_for_match(bgr_crop):
    g = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY)
    h,w=g.shape[:2]
    if h<=0 or w<=0: return None
    scale = TPL_TARGET_HEIGHT/float(h)
    g = cv2.resize(g,(max(1,int(w*scale)), TPL_TARGET_HEIGHT), interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(g,(3,3),0)
    return g

def _try_match_templates(gray_norm):
    if not _TPL_KEYS_DESC: return 0,-1.0
    best_val,best_score=0,-1.0
    for variant in (gray_norm, 255-gray_norm):
        for val in _TPL_KEYS_DESC:
            for variants in _TPL_SCALED.get(val, []):
                for tpl_try in variants:  # pre-resized
                    if variant.shape[0]<tpl_try.shape[0] or variant.shape[1]<tpl_try.shape[1]:
                        continue
                    res = cv2.matchTemplate(variant, tpl_try, cv2.TM_CCOEFF_NORMED)
                    score = float(res.max()) if res.size else -1.0
                    if score > best_score:
                        best_score, best_val = score, val
                    # Early exit when we have a good enough match
                    if best_score >= TPL_THRESH:
                        return best_val, best_score
    return best_val, best_score

# OCR
def _prep_for_digits(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    gray = clahe.apply(gray)
    gray = cv2.medianBlur(gray,3)
    h,w=gray.shape[:2]
    scale = 3 if min(h,w)<60 else 2
    gray = cv2.resize(gray,(w*scale,h*scale), interpolation=cv2.INTER_CUBIC)
    thm = cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY,19,2)
    thg = cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,19,2)
    cand=[thm, thg, 255-thm, 255-thg]
    k = cv2.getStructuringElement(cv2.MORPH_RECT,(2,2))
    return [cv2.morphologyEx(x, cv2.MORPH_OPEN, k) for x in cand]

def _ocr_tile_return_val(crop):
    best_val, best_conf = 0, -1.0
    for th in _prep_for_digits(crop):
        try:
            data = pytesseract.image_to_data(th, config=OCR_TILES, output_type=pytesseract.Output.DICT)
        except Exception:
            continue
        n = len(data.get("text",[]))
        for i in range(n):
            txt = (data["text"][i] or "").strip()
            if not txt: continue
            digits = "".join(ch for ch in txt if ch.isdigit())
            if not digits: continue
            try: conf = float(data["conf"][i])
            except: conf = 0.0
            if conf < 55: continue
            try: val=int(digits)
            except: continue
            if val>0 and not is_power_of_two(val):
                val = closest_power_of_two(val, prefer_lower=True)
            if conf > best_conf:
                best_val, best_conf = val, conf
    if best_val>0: return best_val
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    txt = pytesseract.image_to_string(gray, config=OCR_TILES).strip()
    digits = "".join(ch for ch in txt if ch.isdigit())
    if digits:
        v = int(digits)
        return v if is_power_of_two(v) else closest_power_of_two(v, prefer_lower=True)
    return 0

def recognize_tile_value(crop_bgr):
    if quick_empty_check(crop_bgr): return 0
    if USE_TEMPLATES and _TPL_KEYS_DESC:
        gray_norm = _preprocess_for_match(crop_bgr)
        if gray_norm is not None:
            v,score = _try_match_templates(gray_norm)
            if score >= TPL_THRESH: return int(v)
    v = _ocr_tile_return_val(crop_bgr)
    if v==0 and SAVE_MISREADS:
        ts=int(time.time()*1000); cv2.imwrite(os.path.join("bad_crops", f"crop_{ts}.png"), crop_bgr)
    return v

def build_grid_from_fixed_cached(img, grid_cells, cache):
    grid = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.int64)
    to_recog = []
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            crop = _safe_crop(img, grid_cells[r][c], shrink_frac=0.08)
            hsh = tiny_hash(crop)
            key=(r,c)
            if key in cache and cache[key].get("hash")==hsh:
                grid[r,c] = cache[key]["val"]; continue
            if quick_empty_check(crop):
                grid[r,c]=0; cache[key]={'hash':hsh,'val':0,'pending_val':None,'pending_hits':0}
            else:
                to_recog.append((key,crop,hsh))
    if to_recog:
        def worker(t):
            key,crop,hsh = t
            v = recognize_tile_value(crop)
            if v>0 and not is_power_of_two(v): v=closest_power_of_two(v,True)
            return key, v, hsh
        with ThreadPoolExecutor(max_workers=min(MAX_WORKERS_OCR,len(to_recog))) as ex:
            for key,val,hsh in ex.map(worker, to_recog):
                # Accept one-hit results for speed
                cache[key] = {'hash':hsh,'val':int(val),'pending_val':None,'pending_hits':0}
                grid[key[0],key[1]] = int(val)
    return grid, cache

def read_next_from_box_cached(img, next_box, cache_next):
    crop = _safe_crop(img, next_box, shrink_frac=0.12)
    hsh = tiny_hash(crop)
    if cache_next and cache_next.get("hash")==hsh:
        return cache_next["val"], cache_next
    if quick_empty_check(crop): val=0
    else:
        val = recognize_tile_value(crop)
        if val>0 and not is_power_of_two(val): val=closest_power_of_two(val,True)
    return int(val), {"hash":hsh,"val":int(val)}

# =================================
# ===== CALIBRATION (SELECTIVE) ===
# =================================
def _load_calib_obj():
    base = {"grid_cells":None,"tap_positions":None,"next_box":None,
            "popup_slots":{str(i):{"tap":None,"keywords":[]} for i in range(1,21)}}
    if Path(CALIBRATION_FILE).exists():
        try:
            obj = np.load(CALIBRATION_FILE, allow_pickle=True).item()
            if not isinstance(obj,dict): return base
            for k in base:
                obj.setdefault(k, base[k])
            if "popup_slots" not in obj or not isinstance(obj["popup_slots"],dict):
                obj["popup_slots"]=base["popup_slots"]
            else:
                for i in range(1,21):
                    s=str(i)
                    obj["popup_slots"].setdefault(s,{"tap":None,"keywords":[]})
            return obj
        except Exception as e:
            print(f"[CAL] Failed reading calib: {e}")
            return base
    return base

def _save_calib_obj(obj):
    obj.setdefault("popup_slots",{str(i):{"tap":None,"keywords":[]} for i in range(1,21)})
    for i in range(1,21):
        s=str(i); obj["popup_slots"].setdefault(s,{"tap":None,"keywords":[]})
    np.save(CALIBRATION_FILE, obj); print(f"[CAL] Saved -> {CALIBRATION_FILE}")

def reset_calibration():
    try:
        if Path(CALIBRATION_FILE).exists():
            Path(CALIBRATION_FILE).unlink(); print("[CAL] Calibration file removed.")
        else: print("[CAL] No calibration to remove.")
    except Exception as e:
        print(f"[CAL] Failed to remove calibration: {e}")

def _cap_and_load():
    if not adb_capture_and_pull():
        print("[CAL] Could not capture screenshot."); return None
    img = cv2.imread(SCREENSHOT_LOCAL)
    if img is None: print("[CAL] Failed to read screenshot.")
    return img

# ====== Screen stability detection to skip animation frames ======
_LAST_SCREEN_SIG = None
SCREEN_STABLE_THRESH = 1.2  # % of pixels changed (downscaled) allowed to treat as “stable”

def _screen_changed_too_much(img_bgr):
    """Downscale and compute % different to detect animation; True if unstable."""
    global _LAST_SCREEN_SIG
    small = cv2.resize(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), (96, 54), interpolation=cv2.INTER_AREA)
    if _LAST_SCREEN_SIG is None:
        _LAST_SCREEN_SIG = small
        return False
    diff = cv2.absdiff(small, _LAST_SCREEN_SIG)
    changed = (diff > 8).mean() * 100.0
    _LAST_SCREEN_SIG = small
    return changed > SCREEN_STABLE_THRESH

def calibrate_grid_box():
    img = _cap_and_load()
    if img is None: return
    clone = img.copy(); pts=[]
    def cb(event,x,y,flags,param):
        if event==cv2.EVENT_LBUTTONDOWN:
            pts.append((x,y)); cv2.circle(clone,(x,y),6,(0,255,0),-1)
            cv2.imshow("Cal: Grid (2 clicks TL,BR)", clone)
    cv2.namedWindow("Cal: Grid (2 clicks TL,BR)", cv2.WINDOW_NORMAL)
    cv2.imshow("Cal: Grid (2 clicks TL,BR)", clone)
    cv2.setMouseCallback("Cal: Grid (2 clicks TL,BR)", cb)
    print("[CAL] Click TL then BR of the grid; press 's' to save.")
    while True:
        k = cv2.waitKey(0) & 0xFF
        if k==ord('s') and len(pts)>=2: break
        if k==ord('q'): cv2.destroyAllWindows(); return
    cv2.destroyAllWindows()
    (x0,y0),(x1,y1) = pts[0], pts[1]
    if x1<=x0 or y1<=y0: print("[CAL] Invalid box."); return
    cell_w = (x1-x0)/GRID_COLS; cell_h=(y1-y0)/GRID_ROWS
    grid_cells=[]
    for r in range(GRID_ROWS):
        row=[]
        for c in range(GRID_COLS):
            cx0=int(round(x0+c*cell_w)); cy0=int(round(y0+r*cell_h))
            cx1=int(round(x0+(c+1)*cell_w)); cy1=int(round(y0+(r+1)*cell_h))
            row.append((cx0,cy0,cx1,cy1))
        grid_cells.append(row)
    taps=[]
    for c in range(GRID_COLS):
        bx0,by0,bx1,by1 = grid_cells[-1][c]
        taps.append(((bx0+bx1)//2, (by0+by1)//2))
    calib=_load_calib_obj()
    calib["grid_cells"]=grid_cells; calib["tap_positions"]=taps
    _save_calib_obj(calib)

def calibrate_next_box():
    img = _cap_and_load()
    if img is None: return
    clone=img.copy(); pts=[]
    def cb(event,x,y,flags,param):
        if event==cv2.EVENT_LBUTTONDOWN:
            pts.append((x,y)); cv2.circle(clone,(x,y),6,(0,255,0),-1)
            cv2.imshow("Cal: Next (center)", clone)
    cv2.namedWindow("Cal: Next (center)", cv2.WINDOW_NORMAL)
    cv2.imshow("Cal: Next (center)", clone)
    cv2.setMouseCallback("Cal: Next (center)", cb)
    print("[CAL] Click the center of NEXT tile; 's' to save.")
    while True:
        k=cv2.waitKey(0) & 0xFF
        if k==ord('s') and len(pts)>=1: break
        if k==ord('q'): cv2.destroyAllWindows(); return
    cv2.destroyAllWindows()
    calib=_load_calib_obj()
    if calib.get("grid_cells"):
        x0,y0,x1,y1 = calib["grid_cells"][0][0]
        size=int(min(x1-x0,y1-y0)*0.9)
    else: size=150
    (nx,ny)=pts[0]
    next_box=(int(nx-size//2), int(ny-size//2), int(nx+size//2), int(ny+size//2))
    calib["next_box"]=next_box; _save_calib_obj(calib)

def calibrate_popup_slot(slot_num:int):
    assert 1<=slot_num<=20
    img=_cap_and_load()
    if img is None: return
    clone=img.copy(); pts=[]
    def cb(event,x,y,flags,param):
        if event==cv2.EVENT_LBUTTONDOWN:
            pts.append((x,y)); cv2.circle(clone,(x,y),6,(0,255,0),-1)
            cv2.imshow(f"Cal: Popup Slot {slot_num}", clone)
    win=f"Cal: Popup Slot {slot_num}"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL); cv2.imshow(win, clone)
    cv2.setMouseCallback(win, cb)
    print(f"[CAL] Click the button/area to tap for popup slot {slot_num}; 's' to save.")
    while True:
        k=cv2.waitKey(0) & 0xFF
        if k==ord('s') and len(pts)>=1: break
        if k==ord('q'): cv2.destroyAllWindows(); return
    cv2.destroyAllWindows()
    try:
        raw=input("[CAL] Enter comma-separated keywords for THIS popup: ").strip()
    except EOFError:
        raw=""
    kws=[w.strip().lower() for w in raw.split(",") if w.strip()]
    calib=_load_calib_obj()
    s=str(slot_num)
    calib["popup_slots"][s]["tap"]=pts[0]
    calib["popup_slots"][s]["keywords"]=kws
    _save_calib_obj(calib)
    print(f"[CAL] Saved slot {s}: tap={pts[0]} keywords={kws}")

def calibrate_menu():
    print("\n[CAL] g=grid  n=next  1..20 popup slots  q=quit\n")
    while True:
        ch=input("[CAL] Enter choice: ").strip().lower()
        if ch=='g': calibrate_grid_box()
        elif ch=='n': calibrate_next_box()
        elif ch.isdigit() and 1<=int(ch)<=20: calibrate_popup_slot(int(ch))
        elif ch=='q': break

# =================================
# ===== MERGE / GAME LOGIC ========
# =================================
def neighbors_for_merge(r,c,rows=GRID_ROWS,cols=GRID_COLS):
    nbr=[]
    for dr,dc in [(-1,0),(0,-1),(0,1)]:
        nr, nc = r+dr, c+dc
        if 0<=nr<rows and 0<=nc<cols: nbr.append((nr,nc))
    return nbr

def apply_gravity_up(grid):
    rows,cols=grid.shape
    for c in range(cols):
        new=[grid[r,c] for r in range(rows) if grid[r,c]!=0]
        for r in range(rows):
            grid[r,c] = new[r] if r<len(new) else 0
    return grid

def insert_into_column_up(grid, number, col):
    """
    Place into the HIGHEST available empty in the column.
    If full, allow overlay onto a SAME value (treated as extra match for first merge).
    Return: (inserted, r, c, overlay_used, col_was_full)
    """
    rows=grid.shape[0]
    col_was_full = True
    for r in range(rows):
        if grid[r,col]==0:
            grid[r,col]=number
            col_was_full = False
            return True, r, col, False, col_was_full
    # overlay path (full column)
    if STRICT_BAD_OVERLAY:
        # Disallow overlay if bottom won't ever be same (prevents dead overlays)
        if grid[rows-1, col] != number:
            return False, None, None, False, True
    for r in range(rows):
        if grid[r,col]==number:
            return True, r, col, True, True
    return False, None, None, False, True

def resolve_after_placement(grid, placed_r, placed_c, overlay_used=False):
    """ Chain merges only around anchor; neighbors are UP/LEFT/RIGHT; gravity UP after each step. """
    g=grid.copy()
    r,c = placed_r, placed_c
    if not (0<=r<GRID_ROWS and 0<=c<GRID_COLS):
        return g,0,0,0,1,(placed_r,placed_c),0
    total_gain=0; max_simul=0; total_tiles=0; largest_group=1
    first_anchor=(r,c); first_merged_val = g[r,c] if g[r,c]>0 else 0
    first_merge_done=False
    while True:
        v=int(g[r,c])
        if v<=0: break
        nbrs=[]
        for (nr,nc) in ((r-1,c),(r,c-1),(r,c+1)):
            if 0<=nr<GRID_ROWS and 0<=nc<GRID_COLS and g[nr,nc]==v:
                nbrs.append((nr,nc))
        k=len(nbrs)
        overlay_k = 1 if overlay_used and not first_merge_done else 0
        k_eff = k + overlay_k
        if k_eff==0: break
        for (nr,nc) in nbrs:
            g[nr,nc]=0
        merged_val = int(v * (2**k_eff))
        g[r,c]=merged_val
        total_gain += merged_val
        max_simul = max(max_simul, k_eff)
        total_tiles += (k + 1)
        largest_group = max(largest_group, k+1)
        if not first_merge_done:
            first_merged_val = merged_val
            first_merge_done=True
        prev_r=r
        g = apply_gravity_up(g)
        candidates=[rr for rr in range(GRID_ROWS) if g[rr,c]==merged_val]
        if not candidates: break
        r=min(candidates, key=lambda rr: abs(rr-prev_r))
        overlay_used=False
    return g,total_gain,max_simul,total_tiles,largest_group,first_anchor,first_merged_val

# =================================
# ===== GLOBAL FEATURE ENGINE =====
# =================================
def column_heights(grid): return [int(np.count_nonzero(grid[:,c])) for c in range(grid.shape[1])]
def bumpiness_score(grid):
    h=column_heights(grid); return sum(abs(h[i]-h[i+1]) for i in range(len(h)-1))
def peaks_count(grid):
    h=column_heights(grid); return sum(1 for x in h if x>=GRID_ROWS-1)
def safe_cols_count(grid):
    rows,cols=grid.shape; return sum(1 for c in range(cols) if np.any(grid[:,c]==0))
def top_row_occupancy(grid): return int(np.count_nonzero(grid[0,:]))
def edge_center_occupancy(grid):
    rows,cols=grid.shape; edge=center=0
    for c in range(cols):
        occ=int(np.count_nonzero(grid[:,c]))
        if c==0 or c==cols-1: edge+=occ
        else: center+=occ
    return edge,center
def bump_free_paths_score(grid):
    rows,cols=grid.shape
    return sum((rows-int(np.count_nonzero(grid[:,c]))) for c in range(cols))
def _four_neighbors(r,c): return [(r-1,c),(r+1,c),(r,c-1),(r,c+1)]
def islands_penalty_count(grid):
    rows,cols=grid.shape; cnt=0
    for r in range(rows):
        for c in range(cols):
            v=grid[r,c]
            if v==0: continue
            iso=True
            for nr,nc in _four_neighbors(r,c):
                if 0<=nr<rows and 0<=nc<cols and grid[nr,nc]==v:
                    iso=False; break
            if iso: cnt+=1
    return cnt
def high_dup_k3_score(grid):
    nz=grid[grid>0]
    if nz.size==0: return 0.0
    vals,cts=np.unique(nz, return_counts=True)
    pairs=[(v,int(c)) for v,c in zip(vals,cts)]
    pairs.sort(reverse=True)
    pairs=pairs[:3]
    return float(sum((c*(c-1))//2 for _,c in pairs))
def monotonic_cols_good_pairs(grid):
    rows,cols=grid.shape; good=0
    for c in range(cols):
        col=[int(grid[r,c]) for r in range(rows-1,-1,-1) if grid[r,c]>0]
        for i in range(len(col)-1):
            a,b=col[i],col[i+1]
            if a<=b: good+=1
    return good
def center_of_mass_low(grid):
    rows,cols=grid.shape
    idx=np.argwhere(grid>0)
    if idx.size==0: return 0.0
    mean_r=float(idx[:,0].mean())  # 0 top .. rows-1 bottom
    denom=max(1,rows-1)
    return mean_r/float(denom)
def val_gradient_left_right(grid):
    rows,cols=grid.shape; s=0.0
    for r in range(rows):
        logs=[(math.log2(grid[r,c]) if grid[r,c]>0 else 0.0) for c in range(cols)]
        for c in range(1,cols):
            inc=logs[c]-logs[c-1]
            if inc>0: s+=inc
    return s
def hole_depth_penalty(grid):
    rows,cols=grid.shape; pen=0
    for c in range(cols):
        seen=False
        for r in range(rows):
            v=grid[r,c]
            if v!=0: seen=True
            else:
                if seen: pen+=(rows-r)
    return pen
def same_value_proximity_score(grid, max_dist=3):
    rows,cols=grid.shape; score=0
    for r in range(rows):
        for c in range(cols):
            v=grid[r,c]
            if v==0: continue
            best=0
            for dr in range(-max_dist,max_dist+1):
                for dc in range(-max_dist,max_dist+1):
                    if dr==0 and dc==0: continue
                    d=abs(dr)+abs(dc)
                    if d==0 or d>max_dist: continue
                    nr,nc=r+dr,c+dc
                    if 0<=nr<rows and 0<=nc<cols and grid[nr,nc]==v:
                        best=max(best,(max_dist+1-d))
            score+=best
    return score
def bottom_density(grid):
    rows,cols=grid.shape; denom=max(1,rows-1); s=0.0
    for r in range(rows):
        for c in range(cols):
            if grid[r,c]!=0: s+=(r/denom)
    return s
def top_density(grid):
    rows,cols=grid.shape; denom=max(1,rows-1); s=0.0
    for r in range(rows):
        for c in range(cols):
            if grid[r,c]!=0: s+=((rows-1-r)/denom)
    return s
def duplicate_pairs_score(grid):
    nz=grid[grid>0]
    if nz.size==0: return 0.0
    _,counts=np.unique(nz, return_counts=True)
    return float(sum((cnt*(cnt-1))//2 for cnt in counts))

def cluster_touch_count(grid):
    rows,cols=grid.shape; count=0
    for r in range(rows):
        for c in range(cols):
            v=grid[r,c]
            if v==0: continue
            if c+1<cols and grid[r,c+1]==v: count+=1
            if r+1<rows and grid[r+1,c]==v: count+=1
    return count
def contiguous_left_fill_prefix_top_row(grid):
    cnt=0
    for c in range(GRID_COLS):
        if grid[0,c]!=0: cnt+=1
        else: break
    return cnt
def preferred_fill_order_positions():
    order=[]
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            order.append((r,c))
    return order
_PREF_ORDER = preferred_fill_order_positions()
def fill_order_score(grid):
    score=0
    for (r,c) in _PREF_ORDER:
        if grid[r,c]!=0: score+=1
        else: break
    return score
def inversion_penalty(grid):
    rows,cols=grid.shape; pen=0.0
    for r in range(rows-1):
        for c in range(cols):
            top=grid[r,c]; bot=grid[r+1,c]
            if top>0 and bot>0 and top>bot:
                pen += (math.log2(top) - math.log2(bot))
    return pen

def features_from_board(grid):
    cluster = cluster_touch_count(grid)
    top_prefix = contiguous_left_fill_prefix_top_row(grid)
    order = fill_order_score(grid)
    inv_pen = inversion_penalty(grid)
    mx = int(grid.max()); mx_log2 = 0 if mx<=0 else math.log2(mx)
    nonzeros = grid[grid>0]; log_sum = float(np.log2(nonzeros).sum()) if nonzeros.size else 0.0
    compact = 0
    # compactness proxy: holes negative
    rows,cols=grid.shape
    holes=0
    for c in range(cols):
        seen=False
        for r in range(rows):
            if grid[r,c]!=0: seen=True
            elif seen: holes+=1
    compact = -holes
    prox_same = same_value_proximity_score(grid,3)
    bottom = bottom_density(grid)
    top = top_density(grid)
    dup_pairs = duplicate_pairs_score(grid)
    bumpiness = bumpiness_score(grid)
    peaks = peaks_count(grid)
    safe_cols = safe_cols_count(grid)
    top_occ = top_row_occupancy(grid)
    edge_occ, center_occ = edge_center_occupancy(grid)
    bump_free = bump_free_paths_score(grid)
    islands = islands_penalty_count(grid)
    high_dup_k3 = high_dup_k3_score(grid)
    mono_cols = monotonic_cols_good_pairs(grid)
    com_low = center_of_mass_low(grid)
    grad_lr = val_gradient_left_right(grid)
    hole_depth = hole_depth_penalty(grid)

    return {
        "CLUSTER":cluster, "ROW_PREFIX":top_prefix, "FILL_ORDER":order,
        "INV":inv_pen, "MAX_LOG2":mx_log2, "LOG_SUM":log_sum, "COMPACT":compact,
        "PROX_SAME":prox_same, "BOTTOM":bottom, "TOP":top, "SAME_COUNT":dup_pairs,
        "BUMPINESS":bumpiness, "PEAKS":peaks, "SAFE_COLS":safe_cols,
        "TOP_ROW_OCC":top_occ, "EDGE_OCC":edge_occ, "CENTER_OCC":center_occ,
        "BUMP_FREE_PATHS":bump_free, "ISLANDS_PEN":islands, "HIGH_DUP_K3":high_dup_k3,
        "MONOTONIC_COLS":mono_cols, "COM_LOW":com_low, "VAL_GRAD_LR":grad_lr,
        "HOLE_DEPTH_PEN":hole_depth
    }

# =================================
# ===== MOVE EVALUATION (heur) ====
# =================================
def _same_value_neighbors(g,r,c):
    v=g[r,c]
    if v<=0: return 0
    cnt=0
    for (nr,nc) in neighbors_for_merge(r,c,GRID_ROWS,GRID_COLS):
        if g[nr,nc]==v: cnt+=1
    return cnt

def _radius2_same_score(g,r,c):
    v=g[r,c]
    if v<=0: return 0
    score=0
    for dr in range(-2,3):
        for dc in range(-2,3):
            if dr==0 and dc==0: continue
            d=abs(dr)+abs(dc)
            if d==0 or d>2: continue
            nr,nc=r+dr,c+dc
            if 0<=nr<GRID_ROWS and 0<=nc<GRID_COLS and g[nr,nc]==v:
                score += (3-d)
    return score

def _result_proximity_same(g_after, anchor_rc, val, max_dist=3):
    if not anchor_rc or val<=0: return 0
    ar,ac=anchor_rc; score=0
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            if r==ar and c==ac: continue
            if g_after[r,c]==val:
                d=abs(r-ar)+abs(c-ac)
                if d<=max_dist: score += (max_dist+1-d)
    return score

def _chain_falloff_score(g_after, anchor_rc, val, max_dist=4):
    if not anchor_rc or val<=0: return 0.0
    ar,ac = anchor_rc
    score = 0.0
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            if r==ar and c==ac: continue
            if g_after[r,c] == val:
                d = abs(r-ar) + abs(c-ac)
                if 1 <= d <= max_dist:
                    score += 1.0 / d
    return score

def _near_support_count(g_after, anchor_rc, val, max_dist=2):
    if not anchor_rc or val<=0: return 0
    ar,ac=anchor_rc; cnt=0
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            if r==ar and c==ac: continue
            if g_after[r,c]==val:
                d=abs(r-ar)+abs(c-ac)
                if d<=max_dist: cnt+=1
    return cnt

def _side_merge_opportunities(g, r, c):
    """Count immediate left/right equal neighbors (side merges)."""
    v = g[r, c]
    if v <= 0:
        return 0
    cnt = 0
    if c - 1 >= 0 and g[r, c - 1] == v:
        cnt += 1
    if c + 1 < GRID_COLS and g[r, c + 1] == v:
        cnt += 1
    return cnt

def simulate_move(grid, number, col, weights=None):
    """Return: g_after, move_bonus, ok, placed_rc, stats"""
    w = weights or CURRENT_WEIGHTS
    g = grid.copy()
    inv_before = inversion_penalty(g)

    inserted, pr, pc, overlay_used, col_was_full = insert_into_column_up(g, number, col)
    if not inserted: return None, -1e9, False, None, None

    adjacency_pre = _same_value_neighbors(g, pr, pc)
    local_r2 = _radius2_same_score(g, pr, pc)

    # quick side/below features
    side_eq = _side_merge_opportunities(g, pr, pc)
    below_eq = 1 if (pr+1<GRID_ROWS and g[pr+1,pc]==g[pr,pc]) else 0
    placed_top_row = 1 if pr==0 else 0
    row_chain_window = 0
    # count equals in rows pr-1..pr+1 (excluding anchor cell)
    for rr in range(max(0,pr-1), min(GRID_ROWS, pr+2)):
        for cc in range(GRID_COLS):
            if rr==pr and cc==pc: continue
            if g[rr,cc]==g[pr,pc]: row_chain_window += 1

    # Resolve merges (patched resolver)
    g_after, gained, max_simul, total_tiles, largest_group, first_anchor, first_val = resolve_after_placement(
        g, pr, pc, overlay_used=overlay_used
    )
    inv_after = inversion_penalty(g_after)

    # Merge "bonuses" scaled by weights (define before first use)
    move_bonus = 0.0

    # Chain falloff: reward having more same-value tiles closer to anchor after first merge
    if first_anchor and first_val>0:
        move_bonus += w["CHAIN_DIST_FALLOFF"] * _chain_falloff_score(g_after, first_anchor, first_val, 4)

    # Column mismatch penalty when overlaying on full column and bottom != number
    fullcol_mismatch = 0
    if col_was_full and overlay_used:
        bottom_val = int(grid[GRID_ROWS-1, col])
        if bottom_val != number:
            fullcol_mismatch = 1  # punished via weight FULLCOL_MISMATCH

    if max_simul>1: move_bonus += w["MERGE_SIMUL"] * (max_simul-1)
    move_bonus += w["MERGE_TILES"] * total_tiles
    move_bonus += w["MERGE_LARGEST"] * largest_group
    move_bonus += w["LOCAL_EQ"] * adjacency_pre
    move_bonus += w["LOCAL_NEAR"] * local_r2
    if first_anchor and first_val>0:
        move_bonus += w["RESULT_NEAR"] * _result_proximity_same(g_after, first_anchor, first_val, 3)
        move_bonus += w["NEAR_MAX_SUPPORT"] * _near_support_count(g_after, first_anchor, first_val, 2)
    if overlay_used:
        move_bonus += w["PLACEMENT_OVERLAY"]

    inv_delta = max(0.0, (inv_before - inv_after))
    move_bonus += w["CLEAR_INV"] * inv_delta

    # placement-feature bonuses
    move_bonus += w["PLACE_SIDE_EQ"] * side_eq
    move_bonus += w["PLACE_BELOW_EQ"] * below_eq
    move_bonus += w["PLACED_ROW0"] * placed_top_row
    move_bonus += w["ROW_CHAIN_WINDOW"] * row_chain_window
    move_bonus += w["FULLCOL_MISMATCH"] * fullcol_mismatch

    stats = {
        "merge_simul": max_simul, "merge_tiles": total_tiles, "merge_largest": largest_group,
        "adjacency_pre": adjacency_pre, "overlay": overlay_used,
        "side_eq": side_eq, "below_eq": below_eq, "row0": placed_top_row,
        "row_chain_window": row_chain_window, "fullcol_mismatch": fullcol_mismatch,
        "score_gain": gained
    }
    return g_after, move_bonus, True, (pr, pc), stats

def board_eval_only(grid, weights=None):
    w = weights or CURRENT_WEIGHTS
    f = features_from_board(grid)
    score = (
        w["CLUSTER"]      * f["CLUSTER"]      +
        w["ROW_PREFIX"]   * f["ROW_PREFIX"]   +
        w["FILL_ORDER"]   * f["FILL_ORDER"]   +
        w["MAX"]          * f["MAX_LOG2"]     -
        w["INV"]          * f["INV"]          +
        w["LOG_SUM"]      * f["LOG_SUM"]      +
        w["COMPACT"]      * f["COMPACT"]      +
        w["PROX_SAME"]    * f["PROX_SAME"]    +
        w["BOTTOM"]       * f["BOTTOM"]       +
        w["TOP"]          * f["TOP"]          +
        w["SAME_COUNT"]   * f["SAME_COUNT"]   +
        w["BUMPINESS"]    * f["BUMPINESS"]    +
        w["PEAKS"]        * f["PEAKS"]        +
        w["SAFE_COLS"]    * f["SAFE_COLS"]    +
        w["TOP_ROW_OCC"]  * f["TOP_ROW_OCC"]  +
        w["EDGE_OCC"]     * f["EDGE_OCC"]     +
        w["CENTER_OCC"]   * f["CENTER_OCC"]   +
        w["BUMP_FREE_PATHS"] * f["BUMP_FREE_PATHS"] +
        w["ISLANDS_PEN"]  * f["ISLANDS_PEN"]  +
        w["HIGH_DUP_K3"]  * f["HIGH_DUP_K3"]  +
        w["MONOTONIC_COLS"] * f["MONOTONIC_COLS"] +
        w["COM_LOW"]      * f["COM_LOW"]      +
        w["VAL_GRAD_LR"]  * f["VAL_GRAD_LR"]  +
        w["HOLE_DEPTH_PEN"] * f["HOLE_DEPTH_PEN"]
    )
    return float(score), f

def board_delta_contribs(before_feats, after_feats, weights):
    contribs={}
    for k in after_feats.keys():
        if k=="MAX_LOG2":   # has its own weight "MAX"
            delta = after_feats[k] - before_feats.get(k,0.0)
            contribs["MAX"] = weights["MAX"] * delta
        else:
            delta = after_feats[k] - before_feats.get(k,0.0)
            if k in weights:
                contribs[k] = weights[k] * delta
    return contribs

def _delta_features(before_feats, after_feats):
    """Raw Δfeature vector aligned to weight keys (maps MAX_LOG2 -> MAX)."""
    out = {}
    for k, v_after in after_feats.items():
        v_before = before_feats.get(k, 0.0)
        if k == "MAX_LOG2":
            out["MAX"] = out.get("MAX", 0.0) + (v_after - v_before)
        else:
            out[k] = out.get(k, 0.0) + (v_after - v_before)
    # keep only keys we have weights for
    return {k: out.get(k, 0.0) for k in DEFAULT_WEIGHTS.keys()}

def choose_best_move_lookahead(grid, next_number, depth=LOOKAHEAD_DEPTH, weights=None):
    w = weights or CURRENT_WEIGHTS
    rows,cols = grid.shape
    heights0 = column_heights(grid)
    avg_h = sum(heights0)/len(heights0) if heights0 else 0.0

    # compute baseline features once for delta reporting
    base_score_before, base_feats_before = board_eval_only(grid, w)

    cand_scores=[None]*GRID_COLS
    post_height_sums=[None]*GRID_COLS
    delta_contribs_per_col=[None]*GRID_COLS
    # random jitter per decision, per column (0..1)
    jitter=[random.random() for _ in range(GRID_COLS)]

    def expect_child_score(g_after, d):
        if d<=0:
            s,_ = board_eval_only(g_after, w)
            return s
        best = -1e18
        for cc in range(GRID_COLS):
            c_after, b1, ok, _, _ = simulate_move(g_after, next_number, cc, w)
            if not ok: continue
            sc = expect_child_score(c_after, d-1)
            if sc > best: best = sc
        if best <= -1e17:
            s,_ = board_eval_only(g_after, w)
            return s
        return best

    for c in range(GRID_COLS):
        g1, move_bonus, ok, placed_rc, stats = simulate_move(grid, next_number, c, w)
        if not ok: continue
        if depth<=1:
            core_after, _ = board_eval_only(g1, w)
            score_core = core_after + move_bonus
        else:
            score_core = expect_child_score(g1, depth-1) + move_bonus
        new_max=int(g1.max()); new_max_log2 = (0 if new_max<=0 else math.log2(new_max))
        root_bonus = HIGH_TILE_PRIORITY * new_max_log2
        heights1 = column_heights(g1)
        avg_after = (sum(heights1)/len(heights1)) if heights1 else 0.0
        dev = abs(heights1[c] - avg_after)
        load_bonus = -w["COL_LOAD_BAL"] * dev
        rand_bonus = w["RANDOM"] * jitter[c]
        cand_scores[c] = score_core + root_bonus + load_bonus + rand_bonus
        post_height_sums[c] = sum(heights1)

        # contributions (for optional breakdown)
        if EVAL_LOG_ENABLED and EVAL_BREAKDOWN_ENABLED:
            after_score_only, feats_after = board_eval_only(g1, w)
            contribs = board_delta_contribs(base_feats_before, feats_after, w)
            # add placement/merge extras into pseudo-keys
            extras = {
                "MERGE_SIMUL": w["MERGE_SIMUL"] * max(0, stats["merge_simul"]-1),
                "MERGE_TILES": w["MERGE_TILES"] * stats["merge_tiles"],
                "MERGE_LARGEST": w["MERGE_LARGEST"] * stats["merge_largest"],
                "LOCAL_EQ": w["LOCAL_EQ"] * stats["adjacency_pre"],
                "PLACE_SIDE_EQ": w["PLACE_SIDE_EQ"] * stats["side_eq"],
                "PLACE_BELOW_EQ": w["PLACE_BELOW_EQ"] * stats["below_eq"],
                "PLACED_ROW0": w["PLACED_ROW0"] * stats["row0"],
                "ROW_CHAIN_WINDOW": w["ROW_CHAIN_WINDOW"] * stats["row_chain_window"],
                "CLEAR_INV": 0.0,  # INV change already accounted via board deltas
                "PLACEMENT_OVERLAY": (w["PLACEMENT_OVERLAY"] if stats["overlay"] else 0.0),
                "FULLCOL_MISMATCH": (w["FULLCOL_MISMATCH"] if stats["fullcol_mismatch"] else 0.0),
                "COL_LOAD_BAL": load_bonus,
                "RANDOM": rand_bonus,
                "HIGH_TILE_PRIORITY": root_bonus,
            }
            for k,v in extras.items():
                contribs[k] = contribs.get(k,0.0) + float(v)
            delta_contribs_per_col[c]=contribs

    # Choose best with neutral ties: higher score → if tie, better column load-balance → if tie, random jitter decides (already added)
    best_col = None; best_score=-1e18
    for c in range(GRID_COLS):
        sc=cand_scores[c]
        if sc is None: continue
        if sc>best_score:
            best_score=sc; best_col=c
        elif abs(sc-best_score)<1e-9:
            # tie-break 1: choose column with fewer tiles after (more headroom)
            h_c = post_height_sums[c]
            h_b = post_height_sums[best_col] if best_col is not None else None
            if h_c is not None and h_b is not None:
                if h_c < h_b:
                    best_col=c; best_score=sc

    # ----- Optional logging -----
    if EVAL_LOG_ENABLED:
        scs = " | ".join(f"C{ci}:{cand_scores[ci]:.1f}" if cand_scores[ci] is not None else f"C{ci}:NA"
                         for ci in range(GRID_COLS))
        print(f"[EVAL] Placement scores -> {scs}")
        if best_col is not None:
            print(f"[EVAL] Best placement -> C{best_col} ({cand_scores[best_col]:.1f})")
        if EVAL_BREAKDOWN_ENABLED and any(dc is not None for dc in delta_contribs_per_col):
            for ci in range(GRID_COLS):
                dc = delta_contribs_per_col[ci] or {}
                if not dc: continue
                parts=[f"{k}:{v:+.1f}" for k,v in sorted(dc.items(), key=lambda kv:-abs(kv[1])) if abs(v)>=EVAL_BREAKDOWN_MIN_ABS]
                print(f"[EVALΔ] C{ci}: {cand_scores[ci]:.1f} :: " + " | ".join(parts))

    return best_col, best_score

# =================================
# ===== POPUP MATCHING (1..20) ====
# =================================
_popup_ref_cache={}
def _center_overlay_crop(img_bgr):
    h,w=img_bgr.shape[:2]
    cx0,cy0=int(w*0.15),int(h*0.18)
    cx1,cy1=int(w*0.85),int(h*0.82)
    roi=img_bgr[cy0:cy1, cx0:cx1]
    return roi if roi.size else img_bgr
def _ahash_bits(gray,size=POPUP_REF_HASH_SIZE):
    g=cv2.resize(gray,(size,size),interpolation=cv2.INTER_AREA)
    avg=g.mean(); return (g>=avg).astype(np.uint8).reshape(-1)
def _hash_center_bits(img_bgr,size=POPUP_REF_HASH_SIZE):
    roi=_center_overlay_crop(img_bgr)
    gray=cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return _ahash_bits(gray,size=size)
def _hamming(a_bits,b_bits): return int(np.sum(a_bits ^ b_bits))
def _get_slot_ref_path(slot_num, popup_slots):
    p=POPUP_REF_IMAGES.get(int(slot_num))
    if p and os.path.isfile(p): return p
    candidate=os.path.join(POPUP_REF_DIR, f"slot{int(slot_num)}.png")
    if os.path.isfile(candidate): return candidate
    try:
        slot=popup_slots.get(str(slot_num),{})
        ref=slot.get("ref_image")
        if ref and os.path.isfile(ref): return ref
    except Exception: pass
    return None
def _load_ref_hash(path):
    if path in _popup_ref_cache: return _popup_ref_cache[path]
    img=cv2.imread(path)
    if img is None: return None
    bits=_hash_center_bits(img, size=POPUP_REF_HASH_SIZE)
    _popup_ref_cache[path]=bits
    return bits
def _prep_for_word_ocr(img_bgr):
    lab=cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    L,A,B=cv2.split(lab)
    clahe=cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    L2=clahe.apply(L); lab2=cv2.merge([L2,A,B])
    bgr2=cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)
    gray=cv2.cvtColor(bgr2, cv2.COLOR_BGR2GRAY)
    kernel=cv2.getStructuringElement(cv2.MORPH_RECT,(3,3))
    toph=cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    norm=cv2.normalize(toph,None,0,255,cv2.NORM_MINMAX)
    _,th=cv2.threshold(norm,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    return th
def _ocr_words(img_bgr):
    th=_prep_for_word_ocr(img_bgr)
    try:
        data=pytesseract.image_to_data(th, config=OCR_WORDS, output_type=pytesseract.Output.DICT)
    except Exception:
        return []
    words=[]; n=len(data.get("text",[])); line=[]
    for i in range(n):
        txt=(data["text"][i] or "").strip()
        if not txt: continue
        try: conf=float(data["conf"][i])
        except: conf=0.0
        if conf<30: continue
        x,y,w,h=data["left"][i],data["top"][i],data["width"][i],data["height"][i]
        words.append({"text":txt,"conf":conf,"bbox":(x,y,w,h)})
        line.append(f"{txt}[{int(conf)}]")
    if line: print("[OCR] Words seen:", " | ".join(line))
    return words
def _central_overlay_heuristic(img_bgr):
    h,w=img_bgr.shape[:2]
    cx0,cy0=int(w*0.15),int(h*0.18); cx1,cy1=int(w*0.85),int(h*0.82)
    roi=img_bgr[cy0:cy1, cx0:cx1]
    if roi.size==0: return False
    gray=cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    edges=cv2.Canny(gray,60,180)
    edge_density=edges.mean()/255.0; std=float(gray.std()); mean=float(gray.mean())
    return (edge_density<0.04 and (mean>120 or std<28))

_popup_last_ocr_ts=0.0
POPUP_OCR_MIN_INTERVAL=0.45

def check_and_close_popups(img_bgr, popup_slots):
    if not popup_slots or not isinstance(popup_slots,dict): return False
    cur_bits=None
    if POPUP_REF_ENABLE:
        try: cur_bits=_hash_center_bits(img_bgr, size=POPUP_REF_HASH_SIZE)
        except Exception: cur_bits=None

    now=time.time()
    do_ocr=False; joined=""
    if POPUP_USE_OCR:
        if _central_overlay_heuristic(img_bgr) or (now - globals().get("_popup_last_ocr_ts",0.0) >= POPUP_OCR_MIN_INTERVAL):
            globals()["_popup_last_ocr_ts"]=now
            word_objs=_ocr_words(img_bgr)
            joined=" ".join(w["text"] for w in word_objs).lower()
            do_ocr=True

    for i in range(1,21):
        s=str(i)
        slot=popup_slots.get(s)
        if not slot or not isinstance(slot,dict): continue
        tap=slot.get("tap"); kws=slot.get("keywords") or []
        if not tap: continue
        matched_by_keywords=False; matched_by_image=False
        if POPUP_USE_OCR and do_ocr and kws:
            matched_by_keywords=any((kw.strip().lower() in joined) for kw in kws if kw.strip())
        ref_path=_get_slot_ref_path(i, popup_slots)
        if POPUP_REF_ENABLE and ref_path and cur_bits is not None:
            ref_bits=_load_ref_hash(ref_path)
            if ref_bits is not None and ref_bits.size==cur_bits.size:
                hd=_hamming(cur_bits, ref_bits)
                matched_by_image=(hd<=POPUP_REF_MAX_HDIST)
                if matched_by_image:
                    print(f"[POPUP] Slot {s} image match: Hamming={hd} (≤{POPUP_REF_MAX_HDIST}) from '{ref_path}'")
        if matched_by_keywords or matched_by_image:
            x,y=int(tap[0]),int(tap[1])
            ok=adb_tap(x,y)
            why="both" if (matched_by_keywords and matched_by_image) else ("image" if matched_by_image else "keywords")
            print(f"[POPUP] Slot {s} matched by {why}; tap=({x},{y}) -> {'OK' if ok else 'FAILED'}")
            return ok
    return False

# =================================
# ========== GAME OVER ============
# =================================
def detect_game_over(grid, next_num=None):
    if (grid==0).any(): return False
    if next_num is not None and (grid==int(next_num)).any(): return False
    rows,cols=grid.shape
    for r in range(rows):
        for c in range(cols):
            v=grid[r,c]
            if v==0: continue
            if r-1>=0 and grid[r-1,c]==v: return False
            if c-1>=0 and grid[r,c-1]==v: return False
            if c+1<cols and grid[r,c+1]==v: return False
    return True

# =================================
# ===== SPAWN DISTRIBUTION (sim) ==
# =================================

# Bell curve weights, center most likely
SPAWN_WEIGHTS = np.array([1,2,3,2,1], dtype=np.float64)

def _spawn_min_exp_from_max(max_tile:int) -> int:
    """
    Compute the minimum exponent m for the 5-value spawn window [2^m .. 2^(m+4)]
    using your examples for lower ranges and a simple “to infinity” rule above 32768.
    """
    if max_tile < 512:   # < 2^9
        return 1  # 2..32
    if max_tile < 2048:  # < 2^11
        return 2  # 4..64
    if max_tile < 4096:  # < 2^12
        return 3  # 8..128
    if max_tile < 16384: # < 2^14  (the “18384” earlier seemed like a typo for 16384)
        return 4  # 16..256
    if max_tile < 32768: # < 2^15
        return 5  # 32..512
    # At and beyond 32768 (2^15) increase min exponent by 1 per power of two
    L = int(math.floor(math.log2(max(1, max_tile))))
    return 6 + (L - 15)  # 32768->6, 65536->7, 131072->8, ...

def spawn_pool_for_grid(grid: np.ndarray):
    mx = int(grid.max())
    m = max(1, _spawn_min_exp_from_max(mx))
    pool = [1 << (m+i) for i in range(5)]
    return pool

def sample_next_value(grid: np.ndarray, rng: np.random.Generator):
    pool = spawn_pool_for_grid(grid)
    probs = SPAWN_WEIGHTS / SPAWN_WEIGHTS.sum()
    idx = int(rng.choice(len(pool), p=probs))
    return int(pool[idx])

# =================================
# ===== DEVICE LOOPS / RUNNERS ====
# =================================
def device_loop_with_adb(watch_mode=False):
    calib=_load_calib_obj()
    if not (calib.get("grid_cells") and calib.get("next_box")):
        print("[ERROR] Need grid and next calibrated. Use --cal-menu / --cal-grid / --cal-next.")
        return
    grid_cells=calib["grid_cells"]; tap_positions=calib.get("tap_positions"); next_box=tuple(calib["next_box"])
    popup_slots=calib.get("popup_slots",{})

    if not adb_check(): return
    _set_tpl_target_height_from_calib(grid_cells); _load_templates()

    cell_cache, next_cache = {}, None
    episode = new_episode_log()

    try:
        while True:
            pt=PhaseTimer()
            if not adb_capture_and_pull(): time.sleep(POLL_INTERVAL); continue
            pt.mark("capture")
            img=cv2.imread(SCREENSHOT_LOCAL)
            if img is None: time.sleep(POLL_INTERVAL); continue
            pt.mark("imread")

            if not watch_mode and check_and_close_popups(img, popup_slots):
                pt.mark("popups"); pt.dump(); time.sleep(0.1); continue
            if _screen_changed_too_much(img):  # wait for animations to settle
                pt.mark("unstable"); pt.dump(); time.sleep(POLL_INTERVAL); continue

            grid, cell_cache = build_grid_from_fixed_cached(img, grid_cells, cell_cache); pt.mark("grid")
            next_num, next_cache = read_next_from_box_cached(img, next_box, next_cache); pt.mark("next")

            if watch_mode: pt.dump(); time.sleep(POLL_INTERVAL); continue

            if detect_game_over(grid, next_num):
                print("[STATE] Game over.")
                finalize_episode(episode, int(grid.max()))
                episode = new_episode_log()
                cell_cache, next_cache = {}, None
                pt.mark("gameover"); pt.dump()
                time.sleep(0.5); continue

            eval_before,_ = board_eval_only(grid, CURRENT_WEIGHTS); pt.mark("eval_before")
            best_col, _ = choose_best_move_lookahead(grid, next_num, depth=LOOKAHEAD_DEPTH, weights=CURRENT_WEIGHTS); pt.mark("decide")
            if best_col is None:
                print("[STATE] No legal move.")
                finalize_episode(episode, int(grid.max()))
                episode = new_episode_log()
                cell_cache, next_cache = {}, None
                pt.mark("no_move"); pt.dump()
                time.sleep(0.5); continue

            g_after, bonus1, ok, _, stats = simulate_move(grid, next_num, best_col, CURRENT_WEIGHTS)
            eval_after,_ = board_eval_only(g_after, CURRENT_WEIGHTS) if ok and g_after is not None else (eval_before, None)
            log_event(episode, grid, next_num, best_col, eval_before, eval_after)
            tx,ty = tap_positions[best_col]
            adb_tap(tx,ty); pt.mark("tap"); pt.dump()
            time.sleep(MOVE_SLEEP_AFTER_TAP)
    except KeyboardInterrupt:
        finalize_episode(episode, int(grid.max()) if 'grid' in locals() else 0)

def device_loop_with_scrcpy(watch_mode=False):
    if not HAS_SCRCPY or not USE_SCRCPY:
        print("[INFO] scrcpy unavailable; using adb fallback.")
        return device_loop_with_adb(watch_mode=watch_mode)
    calib=_load_calib_obj()
    if not (calib.get("grid_cells") and calib.get("next_box")):
        print("[ERROR] Need grid and next calibrated."); return
    grid_cells=calib["grid_cells"]; tap_positions=calib.get("tap_positions"); next_box=tuple(calib["next_box"])
    popup_slots=calib.get("popup_slots",{})
    _set_tpl_target_height_from_calib(grid_cells); _load_templates()
    cell_cache,next_cache={},None
    episode=new_episode_log()
    last_decision_ts=0.0

    client=scrcpy.Client(max_fps=SCRCPY_MAX_FPS, bitrate=SCRCPY_BITRATE, stay_awake=True)
    def send_tap(x,y):
        if watch_mode or DRY_RUN:
            print(f"[WATCH/DRY] TAP suppressed ({x},{y})"); return
        try:
            client.control.touch(x,y,scrcpy.ACTION_DOWN); client.control.touch(x,y,scrcpy.ACTION_UP)
        except Exception as e:
            print("[WARN] scrcpy tap failed; fallback adb:", e); adb_tap(x,y)

    def on_frame(frame):
        nonlocal cell_cache, next_cache, last_decision_ts, episode
        pt=PhaseTimer()
        img=frame[:,:,::-1]; pt.mark("frame")
        if not watch_mode and check_and_close_popups(img, popup_slots): pt.mark("popups"); pt.dump(); return
        if _screen_changed_too_much(img): pt.mark("unstable"); pt.dump(); return
        grid, cell_cache = build_grid_from_fixed_cached(img, grid_cells, cell_cache); pt.mark("grid")
        next_num, next_cache = read_next_from_box_cached(img, next_box, next_cache); pt.mark("next")
        now=time.time()
        if watch_mode: pt.dump(); return
        if now-last_decision_ts<0.09: pt.mark("cooldown"); pt.dump(); return
        if detect_game_over(grid, next_num):
            print("[STATE] Game over (scrcpy).")
            finalize_episode(episode, int(grid.max()))
            episode = new_episode_log()
            cell_cache, next_cache = {}, None
            last_decision_ts=now; pt.mark("gameover"); pt.dump(); return
        eval_before,_=board_eval_only(grid, CURRENT_WEIGHTS); pt.mark("eval_before")
        best_col,_=choose_best_move_lookahead(grid, next_num, depth=LOOKAHEAD_DEPTH, weights=CURRENT_WEIGHTS); pt.mark("decide")
        if best_col is None:
            print("[STATE] No legal move (scrcpy).")
            finalize_episode(episode, int(grid.max()))
            episode=new_episode_log(); cell_cache,next_cache={},None
            last_decision_ts=now; pt.mark("no_move"); pt.dump(); return
        g_after, bonus1, ok, _, stats = simulate_move(grid, next_num, best_col, CURRENT_WEIGHTS)
        eval_after,_=board_eval_only(g_after, CURRENT_WEIGHTS) if ok and g_after is not None else (eval_before,None)
        log_event(episode, grid, next_num, best_col, eval_before, eval_after)
        tx,ty=tap_positions[best_col]; send_tap(tx,ty); last_decision_ts=now; pt.mark("tap"); pt.dump()

    client.add_listener(scrcpy.EVENT_FRAME, on_frame)
    try: client.start(threaded=False)
    except KeyboardInterrupt:
        finalize_episode(episode, 0)

def run_device_mode(watch=False):
    if PREFER_EMULATOR: device_loop_with_adb(watch_mode=watch)
    else:
        if USE_SCRCPY and HAS_SCRCPY:
            try: device_loop_with_scrcpy(watch_mode=watch); return
            except Exception as e: print("[INFO] scrcpy path failed, fallback adb:", e)
        device_loop_with_adb(watch_mode=watch)

# =================================
# ======= SIMULATOR & TRAINER =====
# =================================

def fitness_from_grid_steps(grid, steps):
    return (math.log2(max(2, int(grid.max()))) * 100.0) + steps

def simulate_episode(weights, max_steps, rng, spawn_cfg=None, return_score=False, collect_moves=False):
    """Sim one game. Returns (grid, steps, fitness[, score, episode_moves])."""
    grid=np.zeros((GRID_ROWS,GRID_COLS),dtype=np.int64)
    steps=0
    score_sum=0
    moves_list=[] if collect_moves else None

    while steps<max_steps:
        next_num = sample_next_value(grid, rng) if spawn_cfg is None else spawn_cfg(grid, rng)
        best_col,_=choose_best_move_lookahead(grid, next_num, depth=LOOKAHEAD_DEPTH, weights=weights)
        if best_col is None: break
        g_after, _, ok, _, stats = simulate_move(grid, next_num, best_col, weights)
        if not ok or g_after is None: break
        if collect_moves:
            before_feats = features_from_board(grid)
            after_feats  = features_from_board(g_after)
            moves_list.append((_delta_features(before_feats, after_feats), stats.get("score_gain", 0)))
        grid=g_after; steps+=1
        score_sum += int(stats.get("score_gain", 0))
        if detect_game_over(grid): break

    fit = fitness_from_grid_steps(grid, steps)
    if collect_moves and return_score:
        return grid, steps, fit, score_sum, moves_list
    if collect_moves:
        return grid, steps, fit, moves_list
    if return_score:
        return grid, steps, fit, score_sum
    return grid, steps, fit

# =================================
# ===== Robust trainer (CMA-lite++) ==
# =================================
def _weights_vectorize(w):
    keys=[k for k in DEFAULT_WEIGHTS.keys()]
    vec=np.array([_cap_w(w.get(k, DEFAULT_WEIGHTS[k])) for k in keys], dtype=np.float64)
    return keys, vec

def _weights_devect(keys, vec):
    out={k: float(_cap_w(vec[i])) for i,k in enumerate(keys)}
    return out

def _rank_weights(n):
    """
    CMA-style rank-based recombination weights.
    Larger weight for better ranks; sum to 1.
    """
    ranks = np.arange(1, n+1, dtype=np.float64)  # 1 = best
    w = np.maximum(0.0, np.log(n + 0.5) - np.log(ranks))
    s = np.sum(w)
    return (w / s) if s > 0 else np.ones(n, dtype=np.float64)/n

# === Eval masking: reduce evaluation noise (RANDOM, etc.) ===
EVAL_MASK_KEYS = ("RANDOM", "VAL_GRAD_LR", "ROW_PREFIX", "FILL_ORDER")

def _mask_eval_noise(w: dict) -> dict:
    w2 = dict(w)
    for k in EVAL_MASK_KEYS:
        if k in w2:
            w2[k] = 0.0
    return w2

def evaluate_weights(weights, seeds_or_episodes=6, max_steps=180, depth=1):
    """
    Run multiple simulator episodes and return stats for CMA-lite training.
    Accepts either:
      • int  -> number of episodes (non-deterministic unless you seed elsewhere)
      • list -> CRN seed list (deterministic across candidates within a gen)

    Returns:
      {"mean": float, "std": float, "mean_max": float, "mean_steps": float}
    """
    # Resolve seeds
    if isinstance(seeds_or_episodes, (list, tuple, np.ndarray)):
        seeds = list(seeds_or_episodes)
        episodes = len(seeds)
    else:
        episodes = int(seeds_or_episodes)
        seeds = [None] * episodes

    # Use masked weights for evaluation to cut variance
    w_eval = _mask_eval_noise(weights)

    def _simulate_episode(seed):
        rng = np.random.default_rng(seed) if seed is not None else np.random.default_rng()
        grid = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.int64)
        steps = 0
        max_tile = 0

        while steps < max_steps:
            # Use the same dynamic spawn as simulator
            next_num = sample_next_value(grid, rng)
            best_col, _ = choose_best_move_lookahead(grid, next_num, depth=depth, weights=w_eval)
            if best_col is None:
                break
            g_after, _, ok, _, _ = simulate_move(grid, next_num, best_col, w_eval)
            if not ok or g_after is None:
                break
            grid = g_after
            steps += 1
            max_tile = max(max_tile, int(grid.max()))
            if detect_game_over(grid, next_num):
                break

        # Fitness used by trainer (same scale): log2(max)*100 + steps
        fitness = (math.log2(max(2, max_tile)) * 100.0) + steps
        return fitness, max_tile, steps

    scores = []
    maxes = []
    nsteps = []

    for s in seeds:
        sc, mx, st = _simulate_episode(s)
        scores.append(sc)
        maxes.append(mx)
        nsteps.append(st)

    mean_score = float(np.mean(scores)) if scores else 0.0
    std_score  = float(np.std(scores))  if scores else 0.0
    mean_max   = float(np.mean(maxes))  if maxes else 0.0
    mean_steps = float(np.mean(nsteps)) if nsteps else 0.0

    return {
        "mean": mean_score,
        "std": std_score,
        "mean_max": mean_max,
        "mean_steps": mean_steps,
    }

def train_weights(
    generations=20,
    pop_size=16,
    elite_frac=0.25,
    sigma_init=8.0,
    episodes_per=4,
    max_steps=180,
    depth=1,
    out_path=None,
    sigma_min=0.5,
    sigma_max=20.0,
    patience=25,
    mirror=True,
    use_crn=True,
    improve_threshold=0.1,          # lowered by default
    reseed_on_restart=True,
    eval_packs=2,                   # NEW: number of CRN packs per gen
    stage2_elite_frac=0.30,         # NEW: fraction to re-evaluate with larger budget
    stage2_mult=3                   # NEW: multiplier for second-stage episodes
):
    """
    CMA-lite++ with:
      • CRN (same seeds per gen for all candidates) with multi-pack averaging
      • Mirrored sampling (noise & -noise)
      • Rank-based recombination
      • Noise-aware improvement test
      • Gentle step-size growth/shrink (prevents σ collapse)
      • Optional two-stage re-evaluation of top candidates
      • Plateau restart with optional CRN reseed
      • Incumbent carry-over & re-evaluation each gen
    """
    rng = np.random.default_rng()
    base = CURRENT_WEIGHTS.copy()
    keys, mu_vec = _weights_vectorize(base)
    best_vec = mu_vec.copy()
    out_path = out_path or WEIGHTS_PATH

    sigma = float(sigma_init)
    best_w = base
    best_score = -1e18
    last_improve_gen = 0

    # Helpers for CRN packs
    def make_seeds():
        return [int(x) for x in rng.integers(0, 2**31 - 1, size=episodes_per)]

    def make_seed_packs(k):
        return [make_seeds() for _ in range(max(1, int(k)))]

    seed_packs = make_seed_packs(eval_packs) if use_crn else None

    def eval_with_packs(vec):
        w = _weights_devect(keys, vec)
        if not use_crn or seed_packs is None:
            ev = evaluate_weights(w, episodes_per, max_steps=max_steps, depth=depth)
            return ev
        parts = [evaluate_weights(w, sp, max_steps=max_steps, depth=depth) for sp in seed_packs]
        # aggregate
        ev = {
            "mean": float(np.mean([p["mean"] for p in parts])),
            "std": float(np.mean([p["std"] for p in parts])),
            "mean_max": float(np.mean([p["mean_max"] for p in parts])),
            "mean_steps": float(np.mean([p["mean_steps"] for p in parts])),
        }
        return ev

    for gen in range(1, generations + 1):
        cand = []

        # --- incumbent carry-over (re-evaluate on CRN packs) ---
        inc_eval = eval_with_packs(best_vec)
        cand.append((inc_eval["mean"], inc_eval, best_vec.copy()))

        # --- build noises (mirrored if requested) ---
        num_to_sample = max(0, pop_size - 1)  # leave room for incumbent
        half = num_to_sample // 2 if mirror else num_to_sample
        noises = [rng.normal(0.0, sigma, size=mu_vec.shape) for _ in range(half)]
        if mirror:
            noises = noises + [(-n) for n in noises]
            if len(noises) < num_to_sample:  # odd case
                noises.append(rng.normal(0.0, sigma, size=mu_vec.shape))
        else:
            if len(noises) < num_to_sample:
                noises += [rng.normal(0.0, sigma, size=mu_vec.shape) for _ in range(num_to_sample - len(noises))]

        # --- evaluate candidates (stage 1) ---
        for noise in noises[:num_to_sample]:
            vec = mu_vec + noise
            vec = np.vectorize(_cap_w)(vec)
            ev = eval_with_packs(vec)
            cand.append((ev["mean"], ev, vec))

        # optional stage-2 refinement for the top fraction
        if stage2_elite_frac and stage2_elite_frac > 0.0 and use_crn:
            cand.sort(key=lambda t: t[0], reverse=True)
            n2 = max(1, int(pop_size * float(stage2_elite_frac)))
            # fresh, larger seed packs
            seed_packs_stage2 = make_seed_packs(max(1, int(eval_packs * stage2_mult)))
            def eval_with_custom_packs(vec, packs):
                w = _weights_devect(keys, vec)
                parts = [evaluate_weights(w, sp, max_steps=max_steps, depth=depth) for sp in packs]
                return {
                    "mean": float(np.mean([p["mean"] for p in parts])),
                    "std": float(np.mean([p["std"] for p in parts])),
                    "mean_max": float(np.mean([p["mean_max"] for p in parts])),
                    "mean_steps": float(np.mean([p["mean_steps"] for p in parts])),
                }
            # refine top n2 in-place
            for i in range(n2):
                _, _, vec = cand[i]
                ev2 = eval_with_custom_packs(vec, seed_packs_stage2)
                cand[i] = (ev2["mean"], ev2, vec)

        # sort best-first after possible refinement
        cand.sort(key=lambda t: t[0], reverse=True)
        top_score, top_ev, top_vec = cand[0]
        top_sd = float(top_ev.get("std", 0.0))

        # --- noise-aware improvement test ---
        noise_guard = max(float(improve_threshold), 0.25 * top_sd)
        improved = (top_score > (best_score + noise_guard))

        # --- keep global best & save immediately ---
        if top_score > best_score + 1e-9:
            best_score = top_score
            best_vec = top_vec.copy()
            best_w = _weights_devect(keys, best_vec)
            save_weights(best_w, out_path)
            last_improve_gen = gen

        # --- rank-based recombination over elites to update mean (mu_vec) ---
        n_elite = max(1, int(pop_size * elite_frac))
        elites = cand[:n_elite]
        w_rank = _rank_weights(n_elite)
        elite_mat = np.stack([e[2] for e in elites], axis=0)  # vectors
        mu_new = np.sum(elite_mat * w_rank[:, None], axis=0)

        # --- step-size adaptation (gentle) ---
        grow  = 1.15 if improved else 1.0
        shrink= 0.992 if not improved else 1.0
        sigma = min(sigma_max, max(sigma_min, sigma * grow * shrink))

        # --- plateau restart (around current best), optional CRN reseed ---
        if gen - last_improve_gen >= patience:
            sigma = min(sigma_max, max(sigma_init, sigma * 2.0))
            mu_new = best_vec + rng.normal(0.0, 0.10 * sigma, size=mu_vec.shape)
            mu_new = np.vectorize(_cap_w)(mu_new)
            if use_crn and reseed_on_restart:
                seed_packs = make_seed_packs(eval_packs)
            last_improve_gen = gen
            print(f"[LEARN] Restart @ gen {gen}: sigma={sigma:.2f} (new seeds={use_crn and reseed_on_restart})")

        # commit mean update
        mu_vec = mu_new

        # --- logging ---
        print(
            f"[LEARN] Gen {gen:4d} | best={best_score:8.2f} "
            f"(this={top_score:.2f} ±{top_ev['std']:.2f}, "
            f"max≈{top_ev['mean_max']:.1f}, steps≈{top_ev['mean_steps']:.1f}) | "
            f"sigma={sigma:.2f}"
        )

        # refresh CRN packs each generation (keeps within-gen fair; avoids overfitting)
        if use_crn:
            seed_packs = make_seed_packs(eval_packs)

    return _weights_devect(keys, best_vec)

# ===== Online learner from logs (and from sims using same routine) =====

def _collect_episode_delta_vector(events) -> dict:
    """
    Build a single Δfeature vector for the whole episode by summing per-move deltas.
    Requires each event to contain 'grid', 'next', 'action_col'.
    """
    accum = {k:0.0 for k in DEFAULT_WEIGHTS.keys()}
    for ev in events:
        g = np.array(ev["grid"], dtype=np.int64)
        nxt = int(ev["next"]) if ev["next"] is not None else 0
        col = int(ev["action_col"]) if ev["action_col"] is not None else None
        if col is None: continue
        g_after, _, ok, _, _ = simulate_move(g, nxt, col, CURRENT_WEIGHTS)
        if not ok or g_after is None: continue
        bf = features_from_board(g)
        af = features_from_board(g_after)
        d = _delta_features(bf, af)
        for k in accum.keys():
            accum[k] += float(d.get(k,0.0))
    return accum

def _dict_to_vec(d): return np.array([float(d.get(k,0.0)) for k in DEFAULT_WEIGHTS.keys()], dtype=np.float64)
def _vec_to_dict(v): return {k: float(v[i]) for i,k in enumerate(DEFAULT_WEIGHTS.keys())}

def online_learn_from_episodes(ep_vectors, ep_scores, lr=0.5, iters=50, out_path=WEIGHTS_ONLINE_PATH):
    """
    Simple rank-based, sign-gradient update:
    - Take top/bottom quantiles by score.
    - Direction = mean(Δf_top) - mean(Δf_bottom).
    - w <- clamp(w + lr * normalize(direction))
    """
    if not ep_vectors:
        print("[ONLINE] No episodes found."); return CURRENT_WEIGHTS
    W = np.array([CURRENT_WEIGHTS[k] for k in DEFAULT_WEIGHTS.keys()], dtype=np.float64)

    V = np.stack([_dict_to_vec(d) for d in ep_vectors], axis=0)
    S = np.array(ep_scores, dtype=np.float64)
    n=len(S)
    for it in range(max(1,iters)):
        lo = np.quantile(S, 0.30)
        hi = np.quantile(S, 0.70)
        top = V[S>=hi]
        bot = V[S<=lo]
        if top.size==0 or bot.size==0: break
        direction = np.mean(top,axis=0) - np.mean(bot,axis=0)
        # scale-invariant: normalize by L2, small epsilon
        norm = float(np.linalg.norm(direction)) or 1.0
        step = (direction / norm) * float(lr)
        W = np.vectorize(_cap_w)(W + step)
    newW = {k: float(W[i]) for i,k in enumerate(DEFAULT_WEIGHTS.keys())}
    save_weights(newW, out_path, high_tile_priority=retune_root_priority(newW))
    print(f"[ONLINE] Wrote updated weights -> {out_path}")
    return newW

def load_device_logs(max_files=500):
    files = sorted(glob.glob(os.path.join(LOG_DIR, "*.json")))[:max_files]
    vecs=[]; scores=[]
    for p in files:
        try:
            with open(p,"r") as f: ep=json.load(f)
        except Exception:
            continue
        if not isinstance(ep, dict): continue
        events = ep.get("events") or []
        if not events: continue
        final = ep.get("final_score") or 0
        vec = _collect_episode_delta_vector(events)
        vecs.append(vec); scores.append(float(final))
    print(f"[ONLINE] Loaded {len(vecs)} episodes from {LOG_DIR}")
    return vecs, scores

# =================================
# ================ CLI ============
# =================================
if __name__=="__main__":
    parser=argparse.ArgumentParser(description="Auto player with emulator support, popup closer, eval logging, perf, simulator, trainer, and online learner")

    # modes
    parser.add_argument("--sim", action="store_true", help="Run simulator")
    parser.add_argument("--watch", action="store_true", help="Watch-only (no taps)")
    parser.add_argument("--disable-anims", action="store_true", help="Disable Android animations/haptics")

    # emulator helpers
    parser.add_argument("--prefer-emulator", action="store_true", help="Prefer emulator devices (BlueStacks)")
    parser.add_argument("--connect-emulator", action="store_true", help="Try adb connect localhost common ports")

    # selective calibration
    parser.add_argument("--cal-menu", action="store_true", help="Interactive selective calibration")
    parser.add_argument("--cal-grid", action="store_true", help="Calibrate grid box")
    parser.add_argument("--cal-next", action="store_true", help="Calibrate NEXT tile box")
    for i in range(1,21):
        parser.add_argument(f"--cal-pop{i}", action="store_true", help=f"Calibrate popup slot {i} (tap + keywords)")

    # inspector (optional small helper)
    parser.add_argument("--inspect", type=str, help="Inspect a screenshot file for grid+next and save overlay")
    parser.add_argument("--inspect-save", type=str, default="inspect_annot.png", help="Path to save annotated overlay")
    parser.add_argument("--dump-crops", type=str, help="Optional directory to dump per-cell and next crops")

    # eval logging toggles (opt-in)
    parser.add_argument("--eval-log", action="store_true", help="Print placement scores each decision")
    parser.add_argument("--eval-breakdown", action="store_true", help="Also print per-feature delta contributions")
    parser.add_argument("--eval-breakdown-min", type=float, default=None, help="Hide |delta| smaller than this value")

    # perf
    parser.add_argument("--perf", action="store_true", help="Print per-iteration phase timings")

    # SIM options
    parser.add_argument("--sim-batch", type=int, default=5, help="Number of games to simulate")
    parser.add_argument("--sim-steps", type=int, default=250, help="Max steps per game")
    parser.add_argument("--sim-seed", type=int, default=None, help="Random seed for simulator")
    parser.add_argument("--sim-save", type=str, default=None, help="Optional CSV path to save results")
    parser.add_argument("--sim-quiet", action="store_true", help="Less verbose simulation output")
    parser.add_argument("--sim-learn-out", type=str, default=None, help="If set, run online-style update from this sim batch and write weights here")

    # offline learning (CMA-lite) from sim
    parser.add_argument("--learn", action="store_true", help="Train weights in simulator and save")
    parser.add_argument("--learn-gens", type=int, default=20)
    parser.add_argument("--learn-pop", type=int, default=16)
    parser.add_argument("--learn-episodes", type=int, default=4)
    parser.add_argument("--learn-steps", type=int, default=180)
    parser.add_argument("--learn-depth", type=int, default=1)
    parser.add_argument("--learn-out", type=str, default=WEIGHTS_PATH, help="Output path for learned weights")

    # NEW trainer knobs
    parser.add_argument("--learn-eval-packs", type=int, default=2, help="CRN packs per generation (averaged)")
    parser.add_argument("--learn-stage2", action="store_true", help="Enable two-stage refinement of top candidates")
    parser.add_argument("--learn-stage2-elite-frac", type=float, default=0.30, help="Fraction of pop to refine in stage2")
    parser.add_argument("--learn-stage2-mult", type=int, default=3, help="Multiplier of eval packs for stage2")
    parser.add_argument("--learn-improve-threshold", type=float, default=0.1, help="Absolute improvement guard (pre-noise)")

    # online learner from device logs
    parser.add_argument("--online-learn", action="store_true", help="Learn from device logs (learn_logs/*.json)")
    parser.add_argument("--online-maxfiles", type=int, default=500)
    parser.add_argument("--online-iters", type=int, default=50)
    parser.add_argument("--online-lr", type=float, default=0.5)
    parser.add_argument("--online-out", type=str, default=WEIGHTS_ONLINE_PATH)

    args=parser.parse_args()

    if args.prefer_emulator: PREFER_EMULATOR=True
    if args.connect_emulator: TRY_CONNECT_EMULATOR=True; _try_connect_emulator_ports()
    if args.disable_anims: android_disable_animations_and_haptics()
    if args.perf:
        PERF_LOG = True

    # Enable eval logs if asked
    if args.eval_log or args.eval_breakdown or (args.eval_breakdown_min is not None):
        set_eval_logging(scores=args.eval_log, breakdown=args.eval_breakdown, min_abs=args.eval_breakdown_min)

    # calibration
    if args.cal_menu: calibrate_menu()
    if args.cal_grid: calibrate_grid_box()
    if args.cal_next: calibrate_next_box()
    for i in range(1,21):
        if getattr(args, f"cal_pop{i}"): calibrate_popup_slot(i)

    # Inspector (simple overlay)
    def inspect_screenshot(image_path: str, out_overlay: str = "inspect_annot.png", dump_crops_dir: str = None):
        calib = _load_calib_obj()
        if not (calib.get("grid_cells") and calib.get("next_box")):
            print("[INSPECT] Need grid + next calibrated first."); return
        grid_cells=calib["grid_cells"]; next_box=tuple(calib["next_box"])
        img=cv2.imread(image_path)
        if img is None: print(f"[INSPECT] Could not read: {image_path}"); return
        _set_tpl_target_height_from_calib(grid_cells); _load_templates()
        if dump_crops_dir:
            os.makedirs(dump_crops_dir, exist_ok=True)
            for r in range(GRID_ROWS):
                for c in range(GRID_COLS):
                    crop=_safe_crop(img, grid_cells[r][c], shrink_frac=0.08)
                    cv2.imwrite(os.path.join(dump_crops_dir, f"cell_{r}_{c}.png"), crop)
            cv2.imwrite(os.path.join(dump_crops_dir,"next.png"), _safe_crop(img, next_box, shrink_frac=0.12))
            print(f"[INSPECT] Wrote crops -> {dump_crops_dir}")
        # draw overlay
        g,_ = build_grid_from_fixed_cached(img, grid_cells, {})
        nx=_safe_crop(img, next_box, shrink_frac=0.12)
        nv = recognize_tile_value(nx)
        print("Grid:\n", g)
        print("Next:", nv)
        vis=img.copy()
        for r in range(GRID_ROWS):
            for c in range(GRID_COLS):
                x0,y0,x1,y1 = grid_cells[r][c]
                cv2.rectangle(vis,(x0,y0),(x1,y1),(0,255,0),2)
        nx0,ny0,nx1,ny1 = next_box
        cv2.rectangle(vis,(nx0,ny0),(nx1,ny1),(255,200,0),2)
        cv2.imwrite(out_overlay, vis)
        print(f"[INSPECT] Saved -> {out_overlay}")

    if args.inspect:
        inspect_screenshot(args.inspect, out_overlay=args.inspect_save, dump_crops_dir=args.dump_crops)
        raise SystemExit(0)

    # Offline trainer
    if args.learn:
        best = train_weights(
            generations=args.learn_gens,
            pop_size=args.learn_pop,
            elite_frac=0.25,
            sigma_init=8.0,
            episodes_per=args.learn_episodes,
            max_steps=args.learn_steps,
            depth=args.learn_depth,
            out_path=args.learn_out,
            sigma_min=0.5,
            sigma_max=20.0,
            patience=25,
            mirror=True,
            use_crn=True,
            improve_threshold=args.learn_improve_threshold,
            reseed_on_restart=True,
            eval_packs=max(1, args.learn_eval_packs),
            stage2_elite_frac=(args.learn_stage2_elite_frac if args.learn_stage2 else 0.0),
            stage2_mult=max(1, args.learn_stage2_mult)
        )
        print("[LEARN] done. Best sample:", {k: round(v,1) for k,v in best.items()})
        raise SystemExit(0)

    # Online learner from device logs
    if args.online_learn:
        vecs, scores = load_device_logs(max_files=args.online_maxfiles)
        online_learn_from_episodes(vecs, scores, lr=args.online_lr, iters=args.online_iters, out_path=args.online_out)
        raise SystemExit(0)

    # Simulator
    if args.sim or RUN_MODE.lower()=="sim":
        rng = np.random.default_rng(args.sim_seed)
        total_steps=0; best_max=0
        writer=None; fcsv=None
        if args.sim_save:
            import csv
            fcsv=open(args.sim_save,"w",newline="")
            writer=csv.writer(fcsv)
            writer.writerow(["run","steps","max_tile","score","fitness"])
        sim_vecs=[]; sim_scores=[]
        for r in range(1, args.sim_batch+1):
            grid, st, fit, score, moves = simulate_episode(
                CURRENT_WEIGHTS,
                max_steps=args.sim_steps,
                rng=rng,
                spawn_cfg=None,
                return_score=True,
                collect_moves=True
            )
            mx = int(grid.max())
            best_max=max(best_max, mx)
            total_steps+=st
            if writer: writer.writerow([r, st, mx, score, f"{fit:.2f}"])
            if not args.sim_quiet:
                print(f"[SIM] run {r:4d} | steps: {st:3d} | max: {mx:5d} | score: {score:6d} | fit: {fit:7.2f}")
            # Build episode-level delta vector for optional online-style update
            ep_vec = {k:0.0 for k in DEFAULT_WEIGHTS.keys()}
            for dfeat, scgain in moves:
                for k in ep_vec.keys():
                    ep_vec[k]+=float(dfeat.get(k,0.0))
            sim_vecs.append(ep_vec)
            sim_scores.append(float(score))
        if fcsv: fcsv.close()
        if args.sim_learn_out:
            # Use online update logic on sim batch and write to separate file
            online_learn_from_episodes(sim_vecs, sim_scores, lr=0.5, iters=50, out_path=args.sim_learn_out)
        print(f"[SIM] batch={args.sim_batch} avg_steps={total_steps/max(1,args.sim_batch):.1f} best_max={best_max}")
        raise SystemExit(0)

    # default device mode
    run_device_mode(watch=args.watch)
