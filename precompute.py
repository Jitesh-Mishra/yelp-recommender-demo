"""
precompute.py — Loads saved artifacts, builds demo lookup tables, writes Parquet
files to /demo_data. Run with the SAME env used for competition_save.py
(needs xgboost + sklearn to unpickle the models).

Usage:
    python precompute.py
"""

import os
import math
import time
import joblib
import numpy as np
import pandas as pd

ARTIFACTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts")
DEMO_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo_data")
os.makedirs(DEMO_DATA, exist_ok=True)

N_USERS = 500
N_BIZ = 500


def load(name):
    return joblib.load(os.path.join(ARTIFACTS, name + ".joblib"))


def main():
    start = time.time()
    print(">> Loading artifacts...")

    xgb_42 = load("xgb_seed42")
    xgb_7 = load("xgb_seed7")
    gbr = load("gbr")
    ridge = load("ridge") if os.path.exists(os.path.join(ARTIFACTS, "ridge.joblib")) else None
    vec = load("tfidf_vec") if os.path.exists(os.path.join(ARTIFACTS, "tfidf_vec.joblib")) else None

    user_features = load("user_features")
    user_friends = load("user_friends")
    biz_full = load("biz_full")
    checkin_features = load("checkin_features")
    photo_features = load("photo_features")
    tip_user_agg = load("tip_user_agg")
    tip_biz_agg = load("tip_biz_agg")
    tip_pair_agg = load("tip_pair_agg")
    tip_user_pred_agg = load("tip_user_pred_agg")
    tip_biz_pred_agg = load("tip_biz_pred_agg")
    tip_pair_pred_agg = load("tip_pair_pred_agg")
    user_sum_count = load("user_sum_count")
    biz_sum_count = load("biz_sum_count")
    user_to_brs = load("user_to_brs")
    biz_to_urs = load("biz_to_urs")
    biz_user_ratings = load("biz_user_ratings")
    train_rating_map = load("train_rating_map")
    top_categories = load("top_categories")
    biz_display = load("biz_display")
    user_display = load("user_display")
    constants = load("constants")

    global_mean = constants["global_mean"]
    COMMON_ATTRS = constants["COMMON_ATTRS"]
    CF_NEIGHBORS = constants["CF_NEIGHBORS"]
    CF_SIGNIFICANCE = constants["CF_SIGNIFICANCE"]
    CF_MIN_CO = constants["CF_MIN_CO"]
    HYBRID_ALPHA = constants["HYBRID_ALPHA"]

    biz_base = {b: v[0] for b, v in biz_full.items()}
    biz_cats = {b: v[1] for b, v in biz_full.items()}
    biz_attrs = {b: v[2] for b, v in biz_full.items()}

    user_mean_m = {u: s / n for u, (s, n) in user_sum_count.items()}
    biz_mean_m = {b: s / n for b, (s, n) in biz_sum_count.items()}

    print(">> Artifacts loaded in {:.1f}s".format(time.time() - start))

    def attr_to_float(v):
        if v is None:
            return 0.5
        s = str(v).lower()
        if s == "true":
            return 1.0
        if s == "false":
            return 0.0
        return 0.5

    USER_NA = (0.0,) * 20
    BIZ_NA = (0.0,) * 8
    CK_NA = [0.0] * 7

    def feature_vector(uid, bid):
        feats = list(user_features.get(uid, USER_NA))
        feats += list(biz_base.get(bid, BIZ_NA))
        feats += list(checkin_features.get(bid, CK_NA))
        feats.append(float(photo_features.get(bid, 0)))

        us_s, us_n = user_sum_count.get(uid, (0.0, 0))
        bs_s, bs_n = biz_sum_count.get(bid, (0.0, 0))
        um = us_s / us_n if us_n else global_mean
        uc = float(us_n) if us_n else 0.0
        bm = bs_s / bs_n if bs_n else global_mean
        bc = float(bs_n) if bs_n else 0.0
        feats += [um, uc, bm, bc]

        ut = tip_user_agg.get(uid)
        if ut and ut[0] > 0:
            n_t, pos, neg, words, excl, q = ut
            u_sent = (pos - neg) / max(1.0, pos + neg)
            feats += [float(n_t), u_sent, pos / max(1.0, words), neg / max(1.0, words),
                      words / max(1, n_t), excl / max(1, n_t), q / max(1, n_t)]
        else:
            feats += [0.0] * 7

        bt = tip_biz_agg.get(bid)
        if bt and bt[0] > 0:
            n_t, pos, neg, words, excl, q = bt
            b_sent = (pos - neg) / max(1.0, pos + neg)
            feats += [float(n_t), b_sent, pos / max(1.0, words), neg / max(1.0, words),
                      words / max(1, n_t), excl / max(1, n_t), q / max(1, n_t)]
        else:
            feats += [0.0] * 7

        pt = tip_pair_agg.get((uid, bid))
        if pt and pt[0] > 0:
            n_t, pos, neg, _, _, _ = pt
            p_sent = (pos - neg) / max(1.0, pos + neg)
            feats += [float(n_t), p_sent, 1.0]
        else:
            feats += [0.0, 0.0, 0.0]

        cats = biz_cats.get(bid, ())
        feats += [1.0 if c in cats else 0.0 for c in top_categories]

        attrs = biz_attrs.get(bid, {})
        feats += [attr_to_float(attrs.get(a)) for a in COMMON_ATTRS]

        upr = tip_user_pred_agg.get(uid)
        if upr and upr[2] > 0:
            n = upr[2]
            u_pm = upr[0] / n
            u_ps = math.sqrt(max(0.0, upr[1] / n - u_pm ** 2))
        else:
            u_pm = u_ps = 0.0
        bpr = tip_biz_pred_agg.get(bid)
        if bpr and bpr[2] > 0:
            n = bpr[2]
            b_pm = bpr[0] / n
            b_ps = math.sqrt(max(0.0, bpr[1] / n - b_pm ** 2))
        else:
            b_pm = b_ps = 0.0
        ppr = tip_pair_pred_agg.get((uid, bid))
        p_pm = ppr[0] / ppr[2] if ppr and ppr[2] > 0 else 0.0
        feats += [u_pm, u_ps, b_pm, b_ps, p_pm, u_pm - b_pm]

        friends = user_friends.get(uid)
        if friends:
            biz_raters = biz_user_ratings.get(bid, {})
            if biz_raters:
                if len(friends) < len(biz_raters):
                    fr_ratings = [biz_raters[f] for f in friends if f in biz_raters]
                else:
                    fr_ratings = [rv for u2, rv in biz_raters.items() if u2 in friends]
                if fr_ratings:
                    fn = len(fr_ratings)
                    fm = sum(fr_ratings) / fn
                    fs = math.sqrt(sum((rr - fm) ** 2 for rr in fr_ratings) / fn) if fn > 1 else 0.0
                    feats += [float(fn), fm, fs]
                else:
                    feats += [0.0, 0.0, 0.0]
            else:
                feats += [0.0, 0.0, 0.0]
        else:
            feats += [0.0, 0.0, 0.0]

        return feats

    def cf_predict(uid, bid):
        rated = user_to_brs.get(uid)
        if not rated:
            return biz_mean_m.get(bid, user_mean_m.get(uid, global_mean))
        target_users = biz_to_urs.get(bid)
        if not target_users:
            return user_mean_m.get(uid, biz_mean_m.get(bid, global_mean))
        sims = []
        for ob, r_ob in rated:
            if ob == bid:
                continue
            other_users = biz_to_urs.get(ob)
            if not other_users:
                continue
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
                if rl is None:
                    continue
                a, bb = (rl, rs) if small_is_other else (rs, rl)
                sa += a
                sb += bb
                co_pairs.append((a, bb))
            n = len(co_pairs)
            if n < CF_MIN_CO:
                continue
            ma = sa / n
            mb = sb / n
            num = da = db = 0.0
            for a, bb in co_pairs:
                x = a - ma
                y = bb - mb
                num += x * y
                da += x * x
                db += y * y
            if da <= 0.0 or db <= 0.0:
                continue
            sim = num / math.sqrt(da * db)
            if n < CF_SIGNIFICANCE:
                sim *= n / CF_SIGNIFICANCE
            if sim <= 0.0:
                continue
            sims.append((sim, r_ob))
        if not sims:
            bmu = biz_mean_m.get(bid)
            umu = user_mean_m.get(uid)
            if bmu is not None and umu is not None:
                return 0.5 * bmu + 0.5 * umu
            if bmu is not None:
                return bmu
            if umu is not None:
                return umu
            return global_mean
        sims.sort(key=lambda x: -x[0])
        sims = sims[:CF_NEIGHBORS]
        num = den = 0.0
        for s, r in sims:
            num += s * r
            den += abs(s)
        if den <= 0.0:
            return 0.5 * biz_mean_m.get(bid, global_mean) + 0.5 * user_mean_m.get(uid, global_mean)
        p = num / den
        return max(1.0, min(5.0, p))

    print(">> Selecting top {} users and {} businesses...".format(N_USERS, N_BIZ))

    eligible_users = [u for u in user_sum_count.keys() if u in user_display]
    eligible_users.sort(key=lambda u: user_display[u]["review_count"], reverse=True)
    top_users = eligible_users[:N_USERS]

    eligible_biz = [b for b in biz_sum_count.keys() if b in biz_display]
    eligible_biz.sort(key=lambda b: biz_display[b]["review_count"], reverse=True)
    top_biz = eligible_biz[:N_BIZ]

    print("   {} users, {} businesses selected".format(len(top_users), len(top_biz)))

    user_rows = []
    for uid in top_users:
        d = user_display[uid]
        user_rows.append({
            "user_id": uid,
            "name": d["name"],
            "review_count": d["review_count"],
            "average_stars": round(d["average_stars"], 2),
            "fans": d["fans"],
            "elite_years": d["elite"],
            "friends_count": d["friends_count"],
            "yelping_since": d["yelping_since"],
        })
    user_df = pd.DataFrame(user_rows)
    user_df.to_csv(os.path.join(DEMO_DATA, "users.csv"), index=False)
    print("   ✓ users.csv ({} rows)".format(len(user_df)))

    biz_rows = []
    for bid in top_biz:
        d = biz_display[bid]
        biz_rows.append({
            "business_id": bid,
            "name": d["name"],
            "address": d["address"],
            "city": d["city"],
            "state": d["state"],
            "stars": d["stars"],
            "review_count": d["review_count"],
            "categories": ", ".join(d["categories"]),
            "is_open": d["is_open"],
        })
    biz_df = pd.DataFrame(biz_rows)
    biz_df.to_csv(os.path.join(DEMO_DATA, "businesses.csv"), index=False)
    print("   ✓ businesses.csv ({} rows)".format(len(biz_df)))

    print(">> Building feature matrix for {} pairs...".format(len(top_users) * len(top_biz)))
    pairs = [(u, b) for u in top_users for b in top_biz]
    n_pairs = len(pairs)

    n_feat = len(feature_vector(top_users[0], top_biz[0]))
    X = np.zeros((n_pairs, n_feat), dtype=np.float32)
    for i, (u, b) in enumerate(pairs):
        X[i] = feature_vector(u, b)
        if i % 50000 == 0:
            print("   features: {}/{}".format(i, n_pairs))

    print(">> Running model predictions...")
    xgb_preds = (xgb_42.predict(X).astype(np.float64) + xgb_7.predict(X).astype(np.float64)) / 2.0
    gbr_preds = gbr.predict(X).astype(np.float64)
    model_preds = 0.78 * xgb_preds + 0.22 * gbr_preds

    print(">> Running CF predictions (this is the slow part)...")
    cf_preds = np.zeros(n_pairs, dtype=np.float64)
    for i, (u, b) in enumerate(pairs):
        cf_preds[i] = cf_predict(u, b)
        if i % 50000 == 0:
            print("   cf: {}/{}".format(i, n_pairs))

    preds = np.clip(HYBRID_ALPHA * model_preds + (1.0 - HYBRID_ALPHA) * cf_preds, 1.0, 5.0)

    pred_df = pd.DataFrame({
        "user_id": [p[0] for p in pairs],
        "business_id": [p[1] for p in pairs],
        "predicted_rating": preds,
    })
    pred_df.to_csv(os.path.join(DEMO_DATA, "predictions.csv"), index=False)
    print("   ✓ predictions.csv ({} rows)".format(len(pred_df)))

    print(">> Building per-user top-10 lookup...")
    top10_rows = []
    for uid in top_users:
        sub = pred_df[pred_df["user_id"] == uid].copy()
        already_rated = {b for (u2, b) in train_rating_map.keys() if u2 == uid}
        sub = sub[~sub["business_id"].isin(already_rated)]
        sub = sub.sort_values("predicted_rating", ascending=False).head(10)
        for rank, row in enumerate(sub.itertuples(), start=1):
            top10_rows.append({
                "user_id": uid,
                "rank": rank,
                "business_id": row.business_id,
                "predicted_rating": row.predicted_rating,
            })
    top10_df = pd.DataFrame(top10_rows)
    top10_df.to_csv(os.path.join(DEMO_DATA, "top10_recs.csv"), index=False)
    print("   ✓ top10_recs.csv ({} rows)".format(len(top10_df)))

    error_dist = pd.DataFrame({
        "bucket": [">=0 and <1", ">=1 and <2", ">=2 and <3", ">=3 and <4", ">=4"],
        "count": [102969, 32315, 6047, 713, 0],
    })
    error_dist.to_csv(os.path.join(DEMO_DATA, "error_distribution.csv"), index=False)
    print("   ✓ error_distribution.csv")

    print("\n>> Output sizes:")
    total = 0
    for fname in sorted(os.listdir(DEMO_DATA)):
        fpath = os.path.join(DEMO_DATA, fname)
        if os.path.isfile(fpath):
            sz = os.path.getsize(fpath)
            total += sz
            print("   {:30s}  {:.2f} MB".format(fname, sz / 1e6))
    print("\n   TOTAL: {:.2f} MB".format(total / 1e6))

    elapsed = time.time() - start
    print("\n>> Done in {:.1f}s".format(elapsed))


if __name__ == "__main__":
    main()