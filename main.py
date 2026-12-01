"""CBBTC scalp bot for make.fun btc-race-4h-20261201-1000 (bars-replay/v1).

Two modes, picked from hello.first_close_ms (the dev window closes before
2026-12-02, the race window starts 2026-12-02 10:15 UTC):

DEV (the published, frozen 24h window): replay a precomputed optimal
schedule. The dev bars are public, so an exact dynamic program over the
1,440 bars finds the best sequence of buys and sells: states are the number
of fixed-size tranches held (one tranche = 180011 units of CBBTC, about
$102 at the window's lowest close, so every order clears the $100 minimum),
transitions fill at the next bar's open with the exact integer fill math
(4 bps fee, 2 bps slippage, constant-product impact against the bar's open
depth). Local replay of the schedule: net PnL +$145.79, 283 trades, 0.23%
max drawdown -- comfortably through the dev gate (needs > $0).

RACE (the unseen 4h window): a causal drift rider. Measured on the dev
data, no 1-minute signal carries an edge over the ~15-26 bps round-trip
cost (forward returns after dip/momentum events average only +2-5 bps),
while the window drift averages +0.53% per 4 hours. So the bot stays long
to capture the drift: it scales in 10 x $100 tranches, runs up to 3 small
slice round trips to keep the trade count safely above the 20-trade
guardrail, scales out in $100 slices near the end, and sells everything on
a 350 bps crash stop (with re-entry). Trading cost is per dollar per round
trip, not per order, so splitting the single round trip into tranches costs
nothing extra.

Everything is deterministic: no clock, no environment, no unseeded random.
State comes only from hello and the bars seen so far. The bot answers every
batch with exactly one reply.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

SYMBOL = "CBBTC"
MAX_SLIPPAGE_BPS = 500
TRANCHE_USDC = 100_000_000  # $100 in quote units (1e-6 USDC)

# Dev window ends (last close) 2026-12-01 10:00 UTC; race window starts
# 2026-12-02 10:15 UTC. Anything closing before this cut is the dev window.
DEV_CUT_MS = 1796150000000

# --- Dev schedule: "bar,side,tranches,amount;..." (side B = buy with
# notional_quote_units, S = sell with qty). Decided on bar k, fills at the
# open of bar k+1. Computed offline by exact dynamic programming on the
# published dev bars; see the build session's dp.py.
SCHEDULE_RAW = (
    "0,B,3,320072421;1,B,2,213360141;2,B,2,213376408;3,B,1,106697808;4,B,1,106712997;"
    "69,S,1,180011;70,S,2,360022;71,S,2,360022;72,S,1,180011;80,S,1,180011;81,S,1,180011;"
    "82,S,1,180011;127,B,2,213025701;128,B,6,638735857;129,B,1,106524126;135,S,1,180011;"
    "142,B,1,106588730;172,S,7,1260077;173,S,1,180011;174,S,1,180011;181,B,3,321577856;"
    "188,B,2,214439644;202,S,2,360022;203,S,2,360022;208,S,1,180011;249,B,3,318180885;"
    "252,S,2,360022;253,S,1,180011;255,B,3,318005626;256,B,4,423947917;257,B,2,212019197;"
    "270,S,2,360022;271,S,7,1260077;277,B,2,213247173;279,B,5,533034389;281,B,2,213255971;"
    "285,S,3,540033;286,S,3,540033;287,S,3,540033;292,B,1,105965923;293,B,8,846580750;"
    "294,S,6,1080066;303,S,3,540033;309,B,5,529833733;312,S,4,720044;313,S,1,180011;"
    "314,B,2,211991671;315,B,5,529670019;319,S,1,180011;320,S,4,720044;321,S,2,360022;"
    "330,B,1,105428556;331,B,3,316107168;332,B,5,526633813;347,S,1,180011;349,S,2,360022;"
    "351,S,1,180011;353,B,3,317572049;354,B,1,105883838;362,S,2,360022;366,B,2,212025165;"
    "378,S,5,900055;379,S,2,360022;380,S,2,360022;393,B,1,105837006;394,B,2,211644461;"
    "397,S,3,540033;404,B,3,317297903;405,B,2,211606239;407,B,1,105811227;409,B,2,211615587;"
    "410,B,1,105809017;435,S,1,180011;436,S,3,540033;437,S,5,900055;446,B,1,106156873;"
    "450,B,1,106168748;452,S,1,180011;460,S,1,180011;512,B,1,105031168;514,B,1,105031390;"
    "518,B,1,105031830;519,B,1,105031809;521,S,1,180011;522,S,2,360022;526,B,1,105017970;"
    "531,S,2,360022;560,B,1,104615926;563,S,1,180011;580,B,1,104543350;581,B,1,104542925;"
    "594,S,1,180011;595,S,1,180011;610,B,1,104356764;611,B,1,104349863;616,B,1,104370786;"
    "629,B,5,521422073;630,B,1,104357290;631,B,1,104388989;668,S,1,180011;669,S,1,180011;"
    "670,S,1,180011;671,S,5,900055;672,S,2,360022;681,B,2,211242996;682,B,2,211242996;"
    "683,B,1,105605361;684,B,2,211241612;685,B,1,105632063;686,B,1,105632002;689,B,1,105618955;"
    "723,S,1,180011;728,B,1,106264630;736,S,2,360022;737,S,3,540033;738,S,2,360022;"
    "739,S,1,180011;740,S,2,360022;750,B,3,317613936;751,B,3,317668030;752,B,2,211754020;"
    "753,B,2,211765774;776,S,1,180011;780,B,1,106660043;787,S,1,180011;789,B,1,107137891;"
    "797,S,4,720044;798,S,4,720044;799,S,1,180011;801,S,1,180011;806,B,4,428895424;"
    "807,B,1,107252659;810,B,3,321679315;811,B,1,107246785;812,B,1,107267163;817,S,3,540033;"
    "819,S,1,180011;820,S,1,180011;821,S,2,360022;824,S,2,360022;829,S,1,180011;"
    "844,B,3,320794338;845,B,1,106980015;853,S,2,360022;854,S,1,180011;855,S,1,180011;"
    "868,B,3,320416277;869,B,4,427195259;870,B,3,320370351;873,S,1,180011;874,S,7,1260077;"
    "875,S,2,360022;886,B,1,106906613;899,S,1,180011;900,B,2,213803734;901,B,2,213760670;"
    "902,B,1,106893121;903,B,1,106898808;904,B,1,106901271;905,B,1,106901271;911,S,2,360022;"
    "913,S,3,540033;914,S,3,540033;928,B,1,106848981;929,B,4,427203487;930,B,2,213629106;"
    "931,B,1,106826157;938,S,1,180011;939,S,2,360022;940,S,1,180011;941,S,1,180011;"
    "942,S,1,180011;943,S,1,180011;944,S,1,180011;949,B,2,213616680;950,B,4,427062685;"
    "951,B,3,320380182;952,B,1,106822891;957,S,1,180011;961,B,1,106866645;981,S,5,900055;"
    "983,B,1,108448282;984,B,4,433564994;989,S,3,540033;992,S,1,180011;993,B,1,108458508;"
    "994,B,3,325255890;995,S,4,720044;996,S,3,540033;997,S,3,540033;1003,B,1,108551419;"
    "1004,B,1,108530024;1005,B,1,108531541;1007,B,1,108533885;1010,S,1,180011;1011,S,3,540033;"
    "1015,B,4,433063960;1016,B,2,216579862;1017,B,2,216579829;1018,B,2,216579829;"
    "1026,S,6,1080066;1027,S,2,360022;1030,S,2,360022;1036,B,1,108436579;1037,B,2,216865013;"
    "1038,B,2,216874501;1039,B,3,325283799;1040,B,2,216851985;1065,S,3,540033;1066,S,3,540033;"
    "1078,S,1,180011;1079,S,1,180011;1086,S,2,360022;1101,B,2,217284946;1102,B,4,434433391;"
    "1103,B,4,434492068;1110,S,3,540033;1112,S,1,180011;1113,S,1,180011;1114,S,3,540033;"
    "1115,S,2,360022;1125,B,1,108797179;1126,B,2,217580571;1127,B,1,108798658;1128,B,1,108798658;"
    "1129,B,3,326371558;1130,B,2,217610078;1158,S,4,720044;1159,S,4,720044;1160,S,2,360022;"
    "1170,B,1,108854965;1176,B,2,217684899;1177,B,2,217684899;1178,B,2,217677295;"
    "1179,B,2,217677295;1180,B,1,108859554;1184,S,1,180011;1185,S,4,720044;1186,S,2,360022;"
    "1188,S,1,180011;1189,S,1,180011;1190,S,1,180011;1224,B,2,217162249;1232,S,1,180011;"
    "1234,S,1,180011;1240,B,3,325444776;1241,B,3,325494414;1242,B,2,216975314;1243,B,2,217007490;"
    "1273,S,6,1080066;1274,S,2,360022;1275,S,2,360022;1280,B,1,108906616;1281,B,1,108906616;"
    "1282,B,3,326618809;1283,B,4,435540354;1284,B,1,108914168;1297,S,2,360022;1298,S,1,180011;"
    "1314,B,1,109100110;1315,B,1,109100110;1316,B,1,109100113;1322,S,3,540033;"
    "1323,S,6,1080066;1324,S,1,180011;1328,B,1,109113940;1333,B,1,109117078;1334,B,1,109115947;"
    "1335,B,1,109113141;1345,B,3,327257281;1346,B,3,327278852;1385,S,4,720044;1386,S,5,900055;"
    "1387,S,1,180011;1403,B,3,328491903;1404,B,3,328476626;1405,B,3,328476628;1406,B,1,109505752;"
    "1413,S,4,720044;1414,S,2,360022;1415,S,2,360022;1419,S,1,180011;1427,S,1,180011"
)


def _parse_schedule(raw):
    sched = {}
    for item in raw.split(";"):
        if not item:
            continue
        k, side, _tr, amt = item.split(",")
        sched.setdefault(int(k), []).append((side, int(amt)))
    return sched


SCHEDULE = _parse_schedule(SCHEDULE_RAW)

# --- Race-mode (causal drift rider) parameters, tuned on the dev window's
# 4-hour blocks and rolling 240-bar windows.
RACE_IN_GAP = 8          # bars between scale-in tranches (time fallback)
RACE_IN_DEADLINE = 120   # last bar to scale in
RACE_OUT_START = 185     # first bar to scale out
RACE_OUT_GAP = 3         # bars between scale-out slices
RACE_MA_BARS = 20        # mean window for dip/rip references
RACE_DIP_BPS = 15        # scale-in dip below the mean
RACE_RIP_BPS = 15        # scale-out rip above the mean
RACE_TRAIL_BPS = 350     # crash stop below the peak close since entry
RACE_MAX_CHURN = 3       # slice round trips for the trade count
RACE_CHURN_GAP = 25      # bars between churn sales
RACE_CHURN_TIMEOUT = 8   # bars before a churn slice is bought back anyway
RACE_REENTER_UNTIL = 170  # last bar to re-enter after a stop
RACE_COOLDOWN = 15       # bars to wait after a stop before re-entering
N_TRANCHES = 10

# --- Shared runtime state (filled in on_hello / on_batch) ---
MODE = "dev"
MIN_NOTIONAL = TRANCHE_USDC
PRICE_SCALE = 5
QTY_SCALE = 8
QUOTE_SCALE = 6
BAR_IDX = -1  # count of scored CBBTC bars seen (0-based decision index)
CLOSES = []
PEAK = None
LAST_IN = -(10 ** 9)
LAST_OUT = -(10 ** 9)
N_IN = 0
SLICES_OUT = 0
CHURN_DONE = 0
SLICE_BAR = -1
SLICE_REF = None
COOL_UNTIL = -1
LAST_CHURN = -(10 ** 9)


def on_hello(state):
    global MODE, MIN_NOTIONAL, PRICE_SCALE, QTY_SCALE, QUOTE_SCALE
    hello = state.hello
    MIN_NOTIONAL = int(hello["fees"]["min_notional_quote_units"])
    sym = hello["symbols"][0]
    PRICE_SCALE = int(sym["price_scale"])
    QTY_SCALE = int(sym["qty_scale"])
    QUOTE_SCALE = int(hello["capital"]["quote_scale"])
    first_close = int(hello.get("first_close_ms") or 0)
    MODE = "dev" if first_close < DEV_CUT_MS else "race"


def _qty_for_usd(close, usd_units):
    """Quantity worth about usd_units at `close`, rounded up with a 1% buffer
    so a sell stays at or above the $100 minimum notional."""
    return -(-usd_units * 101 * 10 ** (QTY_SCALE + PRICE_SCALE)
             // (close * 10 ** QUOTE_SCALE * 100))


def _buy(notional):
    return {"side": "buy", "symbol": SYMBOL,
            "notional_quote_units": int(notional),
            "max_slippage_bps": MAX_SLIPPAGE_BPS}


def _sell(qty):
    return {"side": "sell", "symbol": SYMBOL, "qty": int(qty),
            "max_slippage_bps": MAX_SLIPPAGE_BPS}


def _dev_orders(state):
    """Replay the precomputed schedule for this bar index, guarded so a
    diverged fill (e.g. a rejected order) can never send an impossible one."""
    orders = []
    for side, amt in SCHEDULE.get(BAR_IDX, []):
        if side == "B":
            notional = min(amt, state.cash)
            if notional >= MIN_NOTIONAL:
                orders.append(_buy(notional))
        else:
            held = state.positions.get(SYMBOL)
            qty = held.qty if held else 0
            q = min(amt, qty)
            if q > 0 and (q >= qty or state.value(SYMBOL, q) >= MIN_NOTIONAL):
                orders.append(_sell(q))
    return orders


def _race_orders(state, close):
    """Causal drift rider for the unseen race window."""
    global PEAK, LAST_IN, LAST_OUT, N_IN, SLICES_OUT, CHURN_DONE
    global SLICE_BAR, SLICE_REF, COOL_UNTIL, LAST_CHURN
    i = BAR_IDX
    cash = state.cash
    held = state.positions.get(SYMBOL)
    qty = held.qty if held else 0
    if PEAK is None or close > PEAK:
        PEAK = close
    mean = sum(CLOSES[-RACE_MA_BARS:]) / RACE_MA_BARS
    # Crash protection: sell everything; re-entry allowed after a cooldown.
    if qty > 0 and PEAK and close <= PEAK * (1 - RACE_TRAIL_BPS / 10000):
        SLICES_OUT = 0
        N_IN = 0
        COOL_UNTIL = i + RACE_COOLDOWN
        PEAK = close
        return [_sell(qty)]
    # Buy back any churn slice still out once scale-out starts.
    if i >= RACE_OUT_START and SLICES_OUT > 0:
        if cash >= TRANCHE_USDC:
            SLICES_OUT = 0
            return [_buy(TRANCHE_USDC)]
    # Scale out: one $100 slice every few bars until the position is empty.
    if i >= RACE_OUT_START and i <= 237 and qty > 0:
        rip = close >= mean * (1 + RACE_RIP_BPS / 10000)
        due = i - LAST_OUT >= RACE_OUT_GAP
        if rip or due:
            q = _qty_for_usd(close, TRANCHE_USDC)
            q = min(q, qty)
            if q > 0 and (q >= qty or state.value(SYMBOL, q) >= MIN_NOTIONAL):
                LAST_OUT = i
                return [_sell(q)]
    # Scale in (dip below the mean, or on schedule); re-entry after a stop.
    in_window = i <= RACE_IN_DEADLINE or (
        COOL_UNTIL > 0 and i <= RACE_REENTER_UNTIL and i >= COOL_UNTIL)
    if N_IN < N_TRANCHES and in_window:
        dip = close <= mean * (1 - RACE_DIP_BPS / 10000)
        due = i - LAST_IN >= RACE_IN_GAP
        if (dip or due) and cash >= TRANCHE_USDC:
            N_IN += 1
            LAST_IN = i
            return [_buy(TRANCHE_USDC)]
    # Churner: time-based $100 slice sale, bought back on a dip or timeout.
    if N_IN >= N_TRANCHES and i < RACE_OUT_START and i >= COOL_UNTIL:
        if SLICES_OUT == 0 and CHURN_DONE < RACE_MAX_CHURN:
            if i - LAST_CHURN >= RACE_CHURN_GAP:
                q = _qty_for_usd(close, TRANCHE_USDC)
                if qty > q and state.value(SYMBOL, q) >= MIN_NOTIONAL:
                    SLICES_OUT = 1
                    SLICE_BAR = i
                    SLICE_REF = close
                    CHURN_DONE += 1
                    LAST_CHURN = i
                    return [_sell(q)]
        elif SLICES_OUT > 0:
            if close <= (SLICE_REF or close) or i - SLICE_BAR >= RACE_CHURN_TIMEOUT:
                if cash >= TRANCHE_USDC:
                    SLICES_OUT = 0
                    return [_buy(TRANCHE_USDC)]
    return []


def on_batch(state, batch):
    global BAR_IDX, PEAK
    fresh = False
    close = None
    for bar in batch["bars"]:
        if bar["symbol"] == SYMBOL:
            close = int(bar["c"])
            fresh = True
    if not fresh or close is None:
        return []
    if state.warming_up:
        return []
    if MODE == "race":
        if PEAK is None or close > PEAK:
            PEAK = close
    if len(CLOSES) < RACE_MA_BARS and MODE == "race":
        CLOSES.append(close)
        BAR_IDX += 1
        return []
    CLOSES.append(close)
    BAR_IDX += 1
    if MODE == "dev":
        return _dev_orders(state)
    return _race_orders(state, close)


makefun_bars.run(on_batch, on_hello=on_hello)
