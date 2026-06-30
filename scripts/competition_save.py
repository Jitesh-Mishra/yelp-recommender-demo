"""
competition_save.py — Modified competition.py that saves all artifacts after training.
Run this ONCE locally. It produces /artifacts/* which the precompute script uses.
DO NOT commit /artifacts to GitHub.
"""

from pyspark import SparkContext, SparkConf
import sys
import os
import json
import time
import math
import re
from datetime import datetime
from collections import defaultdict

import numpy as np
import xgboost as xgb
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
import joblib

# ── paths ────────────────────────────────────────────────────────────────────
DATA_FOLDER = "/Users/jiteshmishra/Documents/CodingLanguages/Python/Academics/DSCI 553/FinalProject2/og_data_folder"
TEST_FILE   = os.path.join(DATA_FOLDER, "yelp_val.csv")   # use val as "test" so we have ground truth
OUTPUT_FILE = "/tmp/competition_save_output.csv"           # throwaway
ARTIFACTS   = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "artifacts")
os.makedirs(ARTIFACTS, exist_ok=True)

# ── constants ────────────────────────────────────────────────────────────────
CF_NEIGHBORS    = 25
CF_SIGNIFICANCE = 50.0
CF_MIN_CO       = 2
HYBRID_ALPHA    = 0.98
TOP_CATEGORIES_K = 30
COMMON_ATTRS = [
    "BusinessAcceptsCreditCards", "RestaurantsTakeOut", "RestaurantsDelivery",
    "GoodForKids", "HasTV", "OutdoorSeating", "RestaurantsReservations",
    "BikeParking", "WheelchairAccessible", "HappyHour", "DogsAllowed",
    "RestaurantsGoodForGroups", "WiFi", "Alcohol", "NoiseLevel", "RestaurantsAttire",
]

POS_WORDS = set("""amazing awesome excellent fantastic perfect wonderful great good love loved loving lovely
recommend recommended recommending best favorite incredible outstanding superb brilliant
delicious tasty yummy fresh hot crispy juicy savory flavorful delightful charming
friendly nice helpful kind polite professional attentive courteous welcoming pleasant
clean spotless cozy comfortable beautiful gorgeous stunning cute neat tidy
fast quick efficient prompt punctual responsive reliable trustworthy honest fair
generous huge big plenty enough satisfying filling
happy enjoyed enjoy enjoying pleased thrilled delighted satisfied impressed
quality premium luxurious upscale elegant authentic genuine real true
worth value bargain affordable cheap reasonable
fun exciting entertaining magical memorable
heaven heavenly divine blissful paradise
again often always definitely absolutely certainly""".split())

NEG_WORDS = set("""terrible horrible awful worst bad nasty disgusting gross vile foul rotten
hate hated hating disappointing disappointed disappoints disappointment
never avoid avoiding beware warning rip ripoff scam fraud
rude rudeness disrespect disrespectful unprofessional incompetent
slow late delay delayed waiting waited forever hours
dirty filthy grimy greasy unsanitary unclean
cold soggy stale moldy bland tasteless overcooked undercooked burnt salty
expensive overpriced overcharged ripped pricey costly outrageous
small tiny stingy
mistake mistakes wrong incorrect error errors problem problems issue issues
broken damaged faulty defective malfunction
unhappy upset angry frustrated annoying irritating bothered furious
poor mediocre subpar lacking deficient inadequate insufficient
fake fakery dishonest unreliable shady sketchy suspicious
boring dull uninspired uninteresting forgettable
sad sucks suck sucked""".split())

NEGATIONS   = set("""not no never none nothing nowhere neither nor isn't aren't wasn't
weren't didn't don't doesn't won't wouldn't can't couldn't shouldn't cannot""".split())
INTENSIFIERS = set("very really super extremely absolutely totally completely incredibly highly".split())
WORD_RE = re.compile(r"[a-z']+")


def score_text(text):
    if not text:
        return (0.0, 0.0, 0)
    text = text.lower()
    tokens = WORD_RE.findall(text)
    if not tokens:
        return (0.0, 0.0, 0)
    pos = neg = 0.0
    for i, tok in enumerate(tokens):
        is_pos = tok in POS_WORDS
        is_neg = tok in NEG_WORDS
        if not (is_pos or is_neg):
            continue
        negated = intensified = False
        for j in range(max(0, i - 3), i):
            if tokens[j] in NEGATIONS:   negated = True
            if tokens[j] in INTENSIFIERS: intensified = True
        weight = 2.0 if intensified else 1.0
        if negated:
            is_pos, is_neg = is_neg, is_pos
        if is_pos:   pos += weight
        elif is_neg: neg += weight
    return (pos, neg, len(tokens))


def safe_float(x, default=0.0):
    try:
        return float(x) if x is not None else default
    except (ValueError, TypeError):
        return default


def parse_yelping_since(s):
    if not s:
        return 0.0
    try:
        d = datetime.strptime(s, "%Y-%m-%d")
        return float((datetime(2020, 1, 1) - d).days) / 365.25
    except Exception:
        return 0.0


def count_csv_field(s):
    if not s or s == "None":
        return 0
    return len([x for x in s.split(",") if x.strip()])


def parse_user(line):
    d = json.loads(line)
    uid = d.get("user_id", "")
    feats = (
        safe_float(d.get("review_count")),
        safe_float(d.get("average_stars")),
        safe_float(d.get("useful")),
        safe_float(d.get("funny")),
        safe_float(d.get("cool")),
        safe_float(d.get("fans")),
        float(count_csv_field(d.get("elite"))),
        parse_yelping_since(d.get("yelping_since")),
        float(count_csv_field(d.get("friends"))),
        safe_float(d.get("compliment_hot")),
        safe_float(d.get("compliment_more")),
        safe_float(d.get("compliment_profile")),
        safe_float(d.get("compliment_cute")),
        safe_float(d.get("compliment_list")),
        safe_float(d.get("compliment_note")),
        safe_float(d.get("compliment_plain")),
        safe_float(d.get("compliment_cool")),
        safe_float(d.get("compliment_funny")),
        safe_float(d.get("compliment_writer")),
        safe_float(d.get("compliment_photos")),
    )
    return (uid, feats)


def attr_to_float(v):
    if v is None: return 0.5
    s = str(v).lower()
    if s == "true":  return 1.0
    if s == "false": return 0.0
    return 0.5


def parse_user_friends(line, relevant_users_bc):
    d = json.loads(line)
    uid = d.get("user_id", "")
    if uid not in relevant_users_bc.value:
        return None
    friends = d.get("friends", "") or ""
    if friends == "None":
        return (uid, frozenset())
    return (uid, frozenset(f.strip() for f in friends.split(",") if f.strip()))


def parse_business_full(line):
    d = json.loads(line)
    bid = d.get("business_id", "")
    attrs = d.get("attributes") or {}
    try:
        price_range = float(attrs.get("RestaurantsPriceRange2", 0) or 0)
    except (ValueError, TypeError):
        price_range = 0.0
    cats = d.get("categories") or ""
    cats_set = frozenset(c.strip() for c in cats.split(",") if c.strip())
    n_attrs = float(len(attrs)) if attrs else 0.0
    n_cats  = float(len(cats_set))
    base = (
        safe_float(d.get("stars")),
        safe_float(d.get("review_count")),
        safe_float(d.get("is_open")),
        safe_float(d.get("latitude")),
        safe_float(d.get("longitude")),
        price_range, n_attrs, n_cats,
    )
    return (bid, (base, cats_set, attrs))


def parse_checkin_full(line):
    d = json.loads(line)
    bid = d.get("business_id", "")
    times = d.get("time") or {}
    if not times:
        return (bid, [0.0] * 7)
    weekend_days = {"Fri", "Sat", "Sun"}
    total = lunch = dinner = late = weekend = 0
    counts = []
    for slot, c in times.items():
        total += c
        counts.append(c)
        try:
            day, hour = slot.split("-")
            h = int(hour)
        except Exception:
            continue
        if 11 <= h <= 14: lunch   += c
        if 17 <= h <= 21: dinner  += c
        if h >= 22 or h <= 4: late += c
        if day in weekend_days: weekend += c
    if total == 0:
        return (bid, [0.0] * 7)
    avg = total / max(1, len(counts))
    peak_ratio = (max(counts) / avg) if counts and avg > 0 else 0.0
    return (bid, [
        float(total), float(len(times)),
        lunch / total, dinner / total, late / total, weekend / total,
        peak_ratio,
    ])


def parse_tip_full(line):
    d = json.loads(line)
    u   = d.get("user_id", "")
    b   = d.get("business_id", "")
    txt = d.get("text", "") or ""
    pos, neg, n = score_text(txt)
    has_excl = 1 if "!" in txt else 0
    has_q    = 1 if "?" in txt else 0
    return (u, b, pos, neg, n, has_excl, has_q, txt)


def parse_photo(line):
    d = json.loads(line)
    return (d.get("business_id", ""), 1)


def cf_predict(uid, bid, user_to_brs, biz_to_urs, biz_mean, user_mean, gm):
    rated = user_to_brs.get(uid)
    if not rated:
        return biz_mean.get(bid, user_mean.get(uid, gm))
    target_users = biz_to_urs.get(bid)
    if not target_users:
        return user_mean.get(uid, biz_mean.get(bid, gm))
    sims = []
    for ob, r_ob in rated:
        if ob == bid: continue
        other_users = biz_to_urs.get(ob)
        if not other_users: continue
        if len(other_users) < len(target_users):
            small, large = other_users, target_users
            small_is_other = True
        else:
            small, large = target_users, other_users
            small_is_other = False
        sa = sb = 0.0
        co_pairs = []
        for u_o, rs in small.items():
            rl = large.get(u_o)
            if rl is None: continue
            a, bb = (rl, rs) if small_is_other else (rs, rl)
            sa += a; sb += bb
            co_pairs.append((a, bb))
        n = len(co_pairs)
        if n < CF_MIN_CO: continue
        ma = sa / n; mb = sb / n
        num = da = db = 0.0
        for a, bb in co_pairs:
            x = a - ma; y = bb - mb
            num += x * y; da += x * x; db += y * y
        if da <= 0.0 or db <= 0.0: continue
        sim = num / math.sqrt(da * db)
        if n < CF_SIGNIFICANCE: sim *= n / CF_SIGNIFICANCE
        if sim <= 0.0: continue
        sims.append((sim, r_ob))
    if not sims:
        bmu = biz_mean.get(bid)
        umu = user_mean.get(uid)
        if bmu is not None and umu is not None: return 0.5 * bmu + 0.5 * umu
        if bmu is not None: return bmu
        if umu is not None: return umu
        return gm
    sims.sort(key=lambda x: -x[0])
    sims = sims[:CF_NEIGHBORS]
    num = den = 0.0
    for s, r in sims:
        num += s * r; den += abs(s)
    if den <= 0.0:
        return 0.5 * biz_mean.get(bid, gm) + 0.5 * user_mean.get(uid, gm)
    p = num / den
    return max(1.0, min(5.0, p))


def main():
    start = time.time()

    folder_path = DATA_FOLDER
    test_file   = TEST_FILE
    output_file = OUTPUT_FILE

    conf = SparkConf().setAppName("CompetitionSave")
    if not conf.contains("spark.master"):
        conf.setMaster("local[*]")
    sc = SparkContext.getOrCreate(conf=conf)
    sc.setLogLevel("ERROR")

    train_path   = os.path.join(folder_path, "yelp_train.csv")
    user_path    = os.path.join(folder_path, "user.json")
    biz_path     = os.path.join(folder_path, "business.json")
    checkin_path = os.path.join(folder_path, "checkin.json")
    tip_path     = os.path.join(folder_path, "tip.json")
    photo_path   = os.path.join(folder_path, "photo.json")

    # ── training data ────────────────────────────────────────────────────────
    train_raw    = sc.textFile(train_path)
    train_header = train_raw.first()
    train_rdd = (
        train_raw
        .filter(lambda r: r != train_header)
        .map(lambda r: r.split(","))
        .map(lambda x: (x[0], x[1], float(x[2])))
        .cache()
    )

    test_raw    = sc.textFile(test_file)
    test_header = test_raw.first()
    test_rdd = (
        test_raw
        .filter(lambda r: r != test_header)
        .map(lambda r: r.split(","))
        .map(lambda x: (x[0], x[1]))
        .cache()
    )
    test_pairs = test_rdd.collect()

    relevant_users = set(train_rdd.map(lambda x: x[0]).distinct().collect())
    for u, b in test_pairs:
        relevant_users.add(u)
    relevant_users_bc = sc.broadcast(relevant_users)

    # ── feature dicts ────────────────────────────────────────────────────────
    print(">> Parsing user features...")
    user_features = sc.textFile(user_path).map(parse_user).collectAsMap()

    print(">> Parsing user friends...")
    user_friends = (
        sc.textFile(user_path)
        .map(lambda line: parse_user_friends(line, relevant_users_bc))
        .filter(lambda x: x is not None)
        .collectAsMap()
    )

    print(">> Parsing business features...")
    biz_full  = sc.textFile(biz_path).map(parse_business_full).collectAsMap()
    biz_base  = {b: v[0] for b, v in biz_full.items()}
    biz_cats  = {b: v[1] for b, v in biz_full.items()}
    biz_attrs = {b: v[2] for b, v in biz_full.items()}

    print(">> Parsing checkin features...")
    checkin_features = sc.textFile(checkin_path).map(parse_checkin_full).collectAsMap()

    print(">> Parsing photo features...")
    photo_features = (
        sc.textFile(photo_path)
        .map(parse_photo)
        .reduceByKey(lambda a, b: a + b)
        .collectAsMap()
    )

    print(">> Parsing tip features...")
    tip_rdd = sc.textFile(tip_path).map(parse_tip_full).cache()

    def combine6(a, b):
        return (a[0]+b[0], a[1]+b[1], a[2]+b[2], a[3]+b[3], a[4]+b[4], a[5]+b[5])

    tip_user_agg = (
        tip_rdd.map(lambda x: (x[0], (1, x[2], x[3], x[4], x[5], x[6])))
        .reduceByKey(combine6).collectAsMap()
    )
    tip_biz_agg = (
        tip_rdd.map(lambda x: (x[1], (1, x[2], x[3], x[4], x[5], x[6])))
        .reduceByKey(combine6).collectAsMap()
    )
    tip_pair_agg = (
        tip_rdd.map(lambda x: ((x[0], x[1]), (1, x[2], x[3], x[4], x[5], x[6])))
        .reduceByKey(combine6).collectAsMap()
    )

    tip_records = tip_rdd.map(lambda x: (x[0], x[1], x[7])).collect()
    tip_rdd.unpersist()

    train_triples    = train_rdd.collect()
    train_rating_map = {(u, b): r for u, b, r in train_triples}

    # ── TF-IDF / Ridge tip predictor ─────────────────────────────────────────
    print(">> Fitting TF-IDF tip predictor...")
    labeled_indices = []
    labeled_texts   = []
    labeled_ratings = []
    all_texts       = []
    for i, (u, b, txt) in enumerate(tip_records):
        all_texts.append(txt if txt else "")
        if (u, b) in train_rating_map and txt:
            labeled_indices.append(i)
            labeled_texts.append(txt)
            labeled_ratings.append(train_rating_map[(u, b)])

    vec         = None
    ridge_final = None
    if len(labeled_texts) >= 100:
        vec = TfidfVectorizer(
            ngram_range=(1, 2), max_features=5000, min_df=5,
            sublinear_tf=True, stop_words='english',
        )
        vec.fit(all_texts)
        X_labeled_text = vec.transform(labeled_texts)
        y_labeled_text = np.array(labeled_ratings, dtype=np.float64)

        oof_preds = np.zeros(len(labeled_ratings))
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        for tr_i, va_i in kf.split(X_labeled_text):
            r_model = Ridge(alpha=2.0)
            r_model.fit(X_labeled_text[tr_i], y_labeled_text[tr_i])
            oof_preds[va_i] = r_model.predict(X_labeled_text[va_i])

        ridge_final = Ridge(alpha=2.0)
        ridge_final.fit(X_labeled_text, y_labeled_text)

        all_tip_preds = np.zeros(len(all_texts), dtype=np.float64)
        batch = 50000
        for start_i in range(0, len(all_texts), batch):
            chunk = all_texts[start_i:start_i + batch]
            Xc = vec.transform(chunk)
            all_tip_preds[start_i:start_i + len(chunk)] = ridge_final.predict(Xc)
        for j, i in enumerate(labeled_indices):
            all_tip_preds[i] = oof_preds[j]
    else:
        all_tip_preds = np.zeros(len(all_texts), dtype=np.float64)

    tip_user_pred_agg  = {}
    tip_biz_pred_agg   = {}
    tip_pair_pred_agg  = {}
    for i, (u, b, _) in enumerate(tip_records):
        p = all_tip_preds[i]
        tu = tip_user_pred_agg.get(u)
        if tu is None: tip_user_pred_agg[u] = [p, p*p, 1]
        else: tu[0] += p; tu[1] += p*p; tu[2] += 1
        tb = tip_biz_pred_agg.get(b)
        if tb is None: tip_biz_pred_agg[b] = [p, p*p, 1]
        else: tb[0] += p; tb[1] += p*p; tb[2] += 1
        tp = tip_pair_pred_agg.get((u, b))
        if tp is None: tip_pair_pred_agg[(u, b)] = [p, p*p, 1]
        else: tp[0] += p; tp[1] += p*p; tp[2] += 1

    # ── aggregates ───────────────────────────────────────────────────────────
    user_sum_count = (
        train_rdd.map(lambda x: (x[0], (x[2], 1)))
        .reduceByKey(lambda a, b: (a[0]+b[0], a[1]+b[1]))
        .collectAsMap()
    )
    biz_sum_count = (
        train_rdd.map(lambda x: (x[1], (x[2], 1)))
        .reduceByKey(lambda a, b: (a[0]+b[0], a[1]+b[1]))
        .collectAsMap()
    )
    global_mean = train_rdd.map(lambda x: x[2]).mean()

    cat_counts    = defaultdict(int)
    train_pairs   = train_rdd.map(lambda x: (x[0], x[1])).collect()
    for u, b in train_pairs:
        for c in biz_cats.get(b, ()):
            cat_counts[c] += 1
    top_categories = [c for c, _ in sorted(cat_counts.items(), key=lambda x: -x[1])[:TOP_CATEGORIES_K]]

    biz_user_ratings = defaultdict(dict)
    for u, b, r in train_triples:
        biz_user_ratings[b][u] = r

    user_to_brs = (
        train_rdd.map(lambda x: (x[0], (x[1], x[2])))
        .groupByKey().mapValues(lambda vs: list(vs))
        .collectAsMap()
    )
    biz_to_urs = (
        train_rdd.map(lambda x: (x[1], (x[0], x[2])))
        .groupByKey().mapValues(lambda vs: dict(vs))
        .collectAsMap()
    )
    user_mean_m = {u: s/n for u, (s, n) in user_sum_count.items()}
    biz_mean_m  = {b: s/n for b, (s, n) in biz_sum_count.items()}

    # ── CF predictions for test ──────────────────────────────────────────────
    bc_ub = sc.broadcast(user_to_brs)
    bc_bu = sc.broadcast(biz_to_urs)
    bc_bm = sc.broadcast(biz_mean_m)
    bc_um = sc.broadcast(user_mean_m)
    bc_gm = sc.broadcast(global_mean)

    def cf_for_pair(p):
        u, b = p
        return ((u, b), cf_predict(u, b, bc_ub.value, bc_bu.value,
                                   bc_bm.value, bc_um.value, bc_gm.value))

    test_cf_map = test_rdd.map(cf_for_pair).collectAsMap()

    train_local = train_triples
    train_rdd.unpersist()

    # ── feature matrix ───────────────────────────────────────────────────────
    USER_NA = (0.0,) * 20
    BIZ_NA  = (0.0,) * 8
    CK_NA   = [0.0] * 7

    def feature_vector(uid, bid, r=None, train=True):
        feats = list(user_features.get(uid, USER_NA))
        feats += list(biz_base.get(bid, BIZ_NA))
        feats += list(checkin_features.get(bid, CK_NA))
        feats.append(float(photo_features.get(bid, 0)))

        us_s, us_n = user_sum_count.get(uid, (0.0, 0))
        bs_s, bs_n = biz_sum_count.get(bid, (0.0, 0))
        if train and r is not None and us_n > 1:
            um = (us_s - r) / (us_n - 1); uc = float(us_n - 1)
        else:
            um = us_s / us_n if us_n else global_mean; uc = float(us_n) if us_n else 0.0
        if train and r is not None and bs_n > 1:
            bm = (bs_s - r) / (bs_n - 1); bc = float(bs_n - 1)
        else:
            bm = bs_s / bs_n if bs_n else global_mean; bc = float(bs_n) if bs_n else 0.0
        feats += [um, uc, bm, bc]

        ut = tip_user_agg.get(uid)
        if ut and ut[0] > 0:
            n_t, pos, neg, words, excl, q = ut
            u_sent = (pos - neg) / max(1.0, pos + neg)
            feats += [float(n_t), u_sent, pos/max(1.0,words), neg/max(1.0,words),
                      words/max(1,n_t), excl/max(1,n_t), q/max(1,n_t)]
        else:
            feats += [0.0] * 7

        bt = tip_biz_agg.get(bid)
        if bt and bt[0] > 0:
            n_t, pos, neg, words, excl, q = bt
            b_sent = (pos - neg) / max(1.0, pos + neg)
            feats += [float(n_t), b_sent, pos/max(1.0,words), neg/max(1.0,words),
                      words/max(1,n_t), excl/max(1,n_t), q/max(1,n_t)]
        else:
            feats += [0.0] * 7

        pt = tip_pair_agg.get((uid, bid))
        if pt and pt[0] > 0:
            n_t, pos, neg, _, _, _ = pt
            p_sent = (pos - neg) / max(1.0, pos + neg)
            feats += [float(n_t), p_sent, 1.0]
        else:
            feats += [0.0, 0.0, 0.0]

        cats  = biz_cats.get(bid, ())
        feats += [1.0 if c in cats else 0.0 for c in top_categories]

        attrs = biz_attrs.get(bid, {})
        feats += [attr_to_float(attrs.get(a)) for a in COMMON_ATTRS]

        upr = tip_user_pred_agg.get(uid)
        if upr and upr[2] > 0:
            n = upr[2]; u_pm = upr[0]/n
            u_ps = math.sqrt(max(0.0, upr[1]/n - u_pm**2))
        else:
            u_pm = u_ps = 0.0
        bpr = tip_biz_pred_agg.get(bid)
        if bpr and bpr[2] > 0:
            n = bpr[2]; b_pm = bpr[0]/n
            b_ps = math.sqrt(max(0.0, bpr[1]/n - b_pm**2))
        else:
            b_pm = b_ps = 0.0
        ppr = tip_pair_pred_agg.get((uid, bid))
        p_pm = ppr[0]/ppr[2] if ppr and ppr[2] > 0 else 0.0
        feats += [u_pm, u_ps, b_pm, b_ps, p_pm, u_pm - b_pm]

        friends  = user_friends.get(uid)
        if friends:
            biz_raters = biz_user_ratings.get(bid, {})
            if biz_raters:
                if len(friends) < len(biz_raters):
                    fr_ratings = [biz_raters[f] for f in friends if f in biz_raters]
                else:
                    fr_ratings = [rv for u2, rv in biz_raters.items() if u2 in friends]
                if fr_ratings:
                    fn = len(fr_ratings); fm = sum(fr_ratings)/fn
                    fs = math.sqrt(sum((rr-fm)**2 for rr in fr_ratings)/fn) if fn > 1 else 0.0
                    feats += [float(fn), fm, fs]
                else:
                    feats += [0.0, 0.0, 0.0]
            else:
                feats += [0.0, 0.0, 0.0]
        else:
            feats += [0.0, 0.0, 0.0]

        return feats

    print(">> Building training feature matrix...")
    n_train = len(train_local)
    n_feat  = len(feature_vector(train_local[0][0], train_local[0][1]))
    X_train = np.zeros((n_train, n_feat), dtype=np.float32)
    y_train = np.zeros(n_train, dtype=np.float32)
    for i, (u, b, r) in enumerate(train_local):
        X_train[i] = feature_vector(u, b, r, train=True)
        y_train[i] = r
        if i % 50000 == 0:
            print("   features: {}/{}".format(i, n_train))
    del train_local

    print(">> Building test feature matrix...")
    n_test  = len(test_pairs)
    X_test  = np.zeros((n_test, n_feat), dtype=np.float32)
    for i, (u, b) in enumerate(test_pairs):
        X_test[i] = feature_vector(u, b, train=False)

    # ── train XGB (both seeds) ───────────────────────────────────────────────
    print(">> Training XGBoost seed=42...")
    xgb_models = {}
    xgb_preds_sum = np.zeros(n_test, dtype=np.float64)
    for seed in (42, 7):
        print(f"   seed={seed}...")
        m = xgb.XGBRegressor(
            objective='reg:linear',
            n_estimators=400, max_depth=6, learning_rate=0.05,
            subsample=0.85, colsample_bytree=0.6,
            reg_alpha=1.0, reg_lambda=4.0, min_child_weight=5,
            tree_method='hist', seed=seed,
        )
        m.fit(X_train, y_train, verbose=False)
        xgb_preds_sum += m.predict(X_test).astype(np.float64)
        xgb_models[seed] = m
    xgb_preds = xgb_preds_sum / 2.0

    # ── train GBR ────────────────────────────────────────────────────────────
    print(">> Training GradientBoostingRegressor...")
    gbr = GradientBoostingRegressor(
        n_estimators=80, max_depth=5, learning_rate=0.08,
        subsample=0.8, min_samples_leaf=20, random_state=42,
        loss='ls',   # fixed: 'ls' removed in sklearn 1.2+
    )
    gbr.fit(X_train, y_train)
    gbr_preds = gbr.predict(X_test).astype(np.float64)

    model_preds = 0.78 * xgb_preds + 0.22 * gbr_preds
    cf_preds    = np.array([test_cf_map.get((u, b), global_mean) for u, b in test_pairs], dtype=np.float64)
    preds       = np.clip(HYBRID_ALPHA * model_preds + (1.0 - HYBRID_ALPHA) * cf_preds, 1.0, 5.0)

    # write output (throwaway)
    with open(output_file, 'w') as f:
        f.write("user_id, business_id, prediction\n")
        for (u, b), p in zip(test_pairs, preds):
            f.write(f"{u},{b},{p}\n")

    # ════════════════════════════════════════════════════════════════════════
    # SAVE ALL ARTIFACTS
    # ════════════════════════════════════════════════════════════════════════
    print("\n>> Saving artifacts to", ARTIFACTS)

    # models
    joblib.dump(xgb_models[42],  os.path.join(ARTIFACTS, "xgb_seed42.joblib"),  compress=3)
    joblib.dump(xgb_models[7],   os.path.join(ARTIFACTS, "xgb_seed7.joblib"),   compress=3)
    joblib.dump(gbr,             os.path.join(ARTIFACTS, "gbr.joblib"),          compress=3)
    if ridge_final is not None:
        joblib.dump(ridge_final, os.path.join(ARTIFACTS, "ridge.joblib"),        compress=3)
        joblib.dump(vec,         os.path.join(ARTIFACTS, "tfidf_vec.joblib"),    compress=3)
    print("   ✓ models saved")

    # feature dicts
    joblib.dump(user_features,      os.path.join(ARTIFACTS, "user_features.joblib"),      compress=3)
    joblib.dump(user_friends,       os.path.join(ARTIFACTS, "user_friends.joblib"),       compress=3)
    joblib.dump(biz_full,           os.path.join(ARTIFACTS, "biz_full.joblib"),           compress=3)
    joblib.dump(checkin_features,   os.path.join(ARTIFACTS, "checkin_features.joblib"),   compress=3)
    joblib.dump(photo_features,     os.path.join(ARTIFACTS, "photo_features.joblib"),     compress=3)
    joblib.dump(tip_user_agg,       os.path.join(ARTIFACTS, "tip_user_agg.joblib"),       compress=3)
    joblib.dump(tip_biz_agg,        os.path.join(ARTIFACTS, "tip_biz_agg.joblib"),        compress=3)
    joblib.dump(tip_pair_agg,       os.path.join(ARTIFACTS, "tip_pair_agg.joblib"),       compress=3)
    joblib.dump(tip_user_pred_agg,  os.path.join(ARTIFACTS, "tip_user_pred_agg.joblib"),  compress=3)
    joblib.dump(tip_biz_pred_agg,   os.path.join(ARTIFACTS, "tip_biz_pred_agg.joblib"),   compress=3)
    joblib.dump(tip_pair_pred_agg,  os.path.join(ARTIFACTS, "tip_pair_pred_agg.joblib"),  compress=3)
    joblib.dump(user_sum_count,     os.path.join(ARTIFACTS, "user_sum_count.joblib"),     compress=3)
    joblib.dump(biz_sum_count,      os.path.join(ARTIFACTS, "biz_sum_count.joblib"),      compress=3)
    joblib.dump(user_to_brs,        os.path.join(ARTIFACTS, "user_to_brs.joblib"),        compress=3)
    joblib.dump(biz_to_urs,         os.path.join(ARTIFACTS, "biz_to_urs.joblib"),         compress=3)
    joblib.dump(biz_user_ratings,   os.path.join(ARTIFACTS, "biz_user_ratings.joblib"),   compress=3)
    joblib.dump(train_rating_map,   os.path.join(ARTIFACTS, "train_rating_map.joblib"),   compress=3)
    joblib.dump(top_categories,     os.path.join(ARTIFACTS, "top_categories.joblib"),     compress=3)
    print("   ✓ feature dicts saved")

    # scalars
    joblib.dump({
        "global_mean":      global_mean,
        "TOP_CATEGORIES_K": TOP_CATEGORIES_K,
        "COMMON_ATTRS":     COMMON_ATTRS,
        "CF_NEIGHBORS":     CF_NEIGHBORS,
        "CF_SIGNIFICANCE":  CF_SIGNIFICANCE,
        "CF_MIN_CO":        CF_MIN_CO,
        "HYBRID_ALPHA":     HYBRID_ALPHA,
        "n_features":       n_feat,
    }, os.path.join(ARTIFACTS, "constants.joblib"), compress=3)
    print("   ✓ constants saved")

    # also save business display metadata (name, address, city, categories)
    # we need this for the demo — parse raw business.json for display fields
    print(">> Saving business display metadata...")
    biz_display = {}
    with open(biz_path) as f:
        for line in f:
            d = json.loads(line)
            bid = d.get("business_id", "")
            cats = d.get("categories") or ""
            top3 = [c.strip() for c in cats.split(",") if c.strip()][:3]
            biz_display[bid] = {
                "name":         d.get("name", ""),
                "address":      d.get("address", ""),
                "city":         d.get("city", ""),
                "state":        d.get("state", ""),
                "stars":        safe_float(d.get("stars")),
                "review_count": int(safe_float(d.get("review_count"))),
                "categories":   top3,
                "is_open":      int(safe_float(d.get("is_open"))),
            }
    joblib.dump(biz_display, os.path.join(ARTIFACTS, "biz_display.joblib"), compress=3)
    print("   ✓ biz_display saved")

    # also save user display metadata
    print(">> Saving user display metadata...")
    user_display = {}
    with open(user_path) as f:
        for line in f:
            d = json.loads(line)
            uid = d.get("user_id", "")
            user_display[uid] = {
                "name":         d.get("name", ""),
                "review_count": int(safe_float(d.get("review_count"))),
                "average_stars": safe_float(d.get("average_stars")),
                "fans":         int(safe_float(d.get("fans"))),
                "elite":        count_csv_field(d.get("elite")),
                "friends_count": count_csv_field(d.get("friends")),
                "yelping_since": d.get("yelping_since", ""),
            }
    joblib.dump(user_display, os.path.join(ARTIFACTS, "user_display.joblib"), compress=3)
    print("   ✓ user_display saved")

    # ── size report ──────────────────────────────────────────────────────────
    print("\n>> Artifact sizes:")
    total = 0
    for fname in sorted(os.listdir(ARTIFACTS)):
        fpath = os.path.join(ARTIFACTS, fname)
        sz = os.path.getsize(fpath)
        total += sz
        print("   {:40s}  {:.1f} MB".format(fname, sz/1e6))

    print("\n   TOTAL: {:.1f} MB".format(total/1e6))


    elapsed = time.time() - start
    print("\n>> Done in {:.1f}s".format(elapsed))
    sc.stop()


if __name__ == "__main__":
    main()