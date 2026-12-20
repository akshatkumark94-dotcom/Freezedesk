"""Demo mode: run the whole FreezeDesk pipeline on invented accounts.

No download and no real customer data. One command builds a small bank whose
files have the same layout as the RBIH NFPC dataset, trains the models on it and
opens the officer console:

    python -m freezedesk.demo                  # build (about 2-4 min) and open the console
    python -m freezedesk.demo --no-launch      # build only
    python -m freezedesk.demo --launch-only    # open the console again later

Everything is written under data/demo/raw, data/processed/*_demo* and models/bundle_demo,
so it never touches files from a real run.

The invented bank has ordinary customers (salary, shopping, bills, transfers to friends)
and mule accounts that are recruited into rings: a quiet account gets a new mobile
number, then many strangers send it money, which leaves again within hours towards a
few collector accounts shared by the ring. Some mules are careful and some honest
customers look odd, so the model has to work for its score.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("data/demo/raw")
FEATS = Path("data/processed/features_demo.parquet")
TAG = "demo"
ORG = "DEMO: invented accounts"
START, END = pd.Timestamp("2025-01-01"), pd.Timestamp("2026-12-15")

ACC0, CP0 = 100_000, 200_000          # account ids ACCT_100000..., counterparty ids CP_200000...
N_MERCHANTS, N_EMPLOYERS, N_PEOPLE = 400, 250, 12_000
MERCHANT_MCC = [5411, 5812, 5541, 5732, 4900, 4814, 5999, 5311, 5651, 5912, 7011, 4121]
SCHEMES = ["REGULAR"] * 8 + ["PMJDY", "PMSBY", "SSA"]


def _ts(rng, lo, hi, n, night=0.05):
    """n random timestamps between lo and hi; a share `night` falls between 00:00 and 06:00."""
    lo_s, hi_s = lo.value // 10**9, max(hi.value // 10**9, lo.value // 10**9 + 86_400)
    t = pd.to_datetime(rng.integers(lo_s, hi_s, n), unit="s").normalize()
    hour = np.where(rng.random(n) < night, rng.integers(0, 6, n), rng.integers(7, 23, n))
    return t + pd.to_timedelta(hour * 3600 + rng.integers(0, 3600, n), unit="s")


def _round_amount(rng, n):
    return rng.choice([2000, 5000, 9000, 10000, 15000, 20000, 25000, 49000, 49500, 30000], n).astype(float)


class Bank:
    def __init__(self, n_accounts, mule_rate, seed):
        self.rng = np.random.default_rng(seed)
        self.n = n_accounts
        self.mule_rate = mule_rate
        self.rows = []                     # transaction blocks
        self.next_cp = CP0 + N_MERCHANTS + N_EMPLOYERS + N_PEOPLE
        self.merchants = np.arange(CP0, CP0 + N_MERCHANTS)
        self.merchant_mcc = self.rng.choice(MERCHANT_MCC, N_MERCHANTS)
        self.employers = np.arange(CP0 + N_MERCHANTS, CP0 + N_MERCHANTS + N_EMPLOYERS)
        self.people = np.arange(CP0 + N_MERCHANTS + N_EMPLOYERS, self.next_cp)

    def new_cps(self, k):
        ids = np.arange(self.next_cp, self.next_cp + k)
        self.next_cp += k
        return ids

    def add(self, aid, ts, amount, credit, cp, channel, mcc):
        n = len(ts)
        self.rows.append(pd.DataFrame({
            "aid": aid, "ts": ts, "amount": np.round(np.asarray(amount, float), 2),
            "credit": np.broadcast_to(credit, n), "cp": np.broadcast_to(cp, n),
            "channel": np.broadcast_to(channel, n), "mcc": np.broadcast_to(mcc, n)}))

    # ---------- ordinary customers ----------
    def normal(self, aid, opened, odd=False, until=END, scale=1.0):
        r = self.rng
        lo = max(opened, START)
        END = until  # noqa: N806  (an ordinary life that may stop early)
        months = pd.date_range(lo.to_period("M").to_timestamp() + pd.offsets.MonthBegin(1), END, freq="MS")
        salaried = r.random() < 0.7 * min(1.0, scale + 0.3)
        income = r.lognormal(10.4, 0.5)                      # ~ Rs 33k a month
        if salaried and len(months):
            emp = r.choice(self.employers)
            ts = months + pd.to_timedelta(r.integers(0, 3) * 86400 + r.integers(9, 12) * 3600, unit="s")
            self.add(aid, ts, income * r.normal(1, 0.03, len(ts)), True, emp, "NTD", 0)
        else:
            k = max(4, int(len(months) * r.uniform(1, 3)))
            payers = r.choice(self.people, r.integers(3, 12))
            self.add(aid, _ts(r, lo, END, k), r.lognormal(9.4, 0.8, k), True, r.choice(payers, k), "UPC", 0)
        # spending at merchants
        k = int(len(months) * r.uniform(4, 14) * scale) + 3
        m = r.choice(len(self.merchants), r.integers(5, 25))
        pick = r.choice(m, k)
        self.add(aid, _ts(r, lo, END, k, 0.02), r.lognormal(6.8, 1.0, k), False,
                 self.merchants[pick], r.choice(["UPD", "MCR", "IPM", "MAC"], k, p=[.6, .2, .1, .1]),
                 self.merchant_mcc[pick])
        # transfers to and from friends and family
        nf = int(r.integers(2, 14))
        friends = np.where(r.random(nf) < 0.5, r.choice(self.people, nf), self.new_cps(nf))  # family is often unique
        k = int(len(months) * r.uniform(0.5, 3) * scale) + 1
        self.add(aid, _ts(r, lo, END, k), r.lognormal(8.0, 0.9, k), r.random(k) < 0.35,
                 r.choice(friends, k), r.choice(["UPC", "UPD", "P2A", "FTD", "ATW"], k, p=[.4, .25, .1, .1, .15]), 0)
        if odd:
            # honest but unusual: a small trader paid by many one-off customers, or a one-off big sale
            k = int(r.integers(10, 80))
            buyers = np.where(r.random(k) < 0.5, r.choice(self.people, k), self.new_cps(k))
            self.add(aid, _ts(r, END - pd.Timedelta(days=int(r.integers(30, 200))), END, k, 0.08),
                     _round_amount(r, k) * r.uniform(0.1, 0.6), True, buyers, "UPC", 0)
            j = int(r.integers(3, 10))
            self.add(aid, _ts(r, END - pd.Timedelta(days=60), END, j), r.lognormal(10, 0.6, j), False,
                     r.choice(self.people, j), "NTD", 0)

    # ---------- mules ----------
    def mule(self, aid, opened, ring, careful):
        r = self.rng
        lo = max(opened, START)
        flag = END - pd.Timedelta(days=int(r.integers(5, 400)))
        if flag <= lo + pd.Timedelta(days=60):
            flag = min(END, lo + pd.Timedelta(days=int(r.integers(70, 160))))
        burst_days = int(r.integers(12, 45) if not careful else r.integers(40, 120))
        b0 = flag - pd.Timedelta(days=burst_days)
        # an ordinary but thinner life, which stops once the account is caught and frozen
        # (about half are frozen when caught; the rest stay open while the case is worked)
        self.normal(aid, opened, until=flag if r.random() < 0.5 else END,
                    scale=r.uniform(0.15, 0.6) if not careful else r.uniform(0.5, 1.0))
        # the burst: many strangers send money in
        n_in = int(r.integers(12, 80) if not careful else r.integers(4, 20))
        victims = np.where(r.random(n_in) < 0.6, r.choice(self.people, n_in), self.new_cps(n_in))
        senders = np.where(r.random(n_in) < (0.35 if not careful else 0.15), r.choice(ring["feeders"], n_in), victims)
        ts_in = _ts(r, b0, flag, n_in, 0.25 if not careful else 0.1)
        amt_in = np.where(r.random(n_in) < 0.6, _round_amount(r, n_in), r.lognormal(9.5, 0.7, n_in))
        if careful:
            amt_in = amt_in * r.uniform(0.3, 0.8)
        self.add(aid, ts_in, amt_in, True, senders, r.choice(["UPC", "IPM", "NTD"], n_in, p=[.7, .2, .1]), 0)
        # ...and leaves within hours towards the ring's collectors
        keep = r.uniform(0.02, 0.15) if not careful else r.uniform(0.15, 0.4)
        lag = pd.to_timedelta(r.integers(10, 60 * (8 if not careful else 72), n_in), unit="m")
        out_to = np.where(r.random(n_in) < 0.85, r.choice(ring["collectors"], n_in), r.choice(self.people, n_in))
        self.add(aid, ts_in + lag, amt_in * (1 - keep) * r.uniform(0.9, 1.0, n_in), False, out_to,
                 r.choice(["UPD", "NTD", "IPM", "ATW"], n_in, p=[.45, .25, .2, .1]), 0)
        return flag, b0

    def build(self):
        r = self.rng
        n = self.n
        ids = np.arange(ACC0, ACC0 + n)
        is_mule = r.random(n) < self.mule_rate
        odd = (~is_mule) & (r.random(n) < 0.10)
        careful = is_mule & (r.random(n) < 0.4)
        age_days = np.where(is_mule, r.gamma(1.6, 420, n), r.gamma(2.2, 1300, n)).astype(int) + 30
        opened = END - pd.to_timedelta(age_days, unit="D")
        branch = r.integers(1000, 1100, n)
        # mules are recruited in rings of 4-14 accounts that share feeders and collectors
        rings, ring_of = [], np.full(n, -1)
        mule_idx = np.flatnonzero(is_mule)
        r.shuffle(mule_idx)
        i = 0
        while i < len(mule_idx):
            size = int(r.integers(4, 15))
            members = mule_idx[i:i + size]
            rings.append({"feeders": self.new_cps(int(r.integers(2, 6))),
                          "collectors": self.new_cps(int(r.integers(2, 5)))})
            ring_of[members] = len(rings) - 1
            if r.random() < 0.6:                          # rings tend to recruit at one or two branches
                branch[members] = r.integers(1000, 1100, 2)[r.integers(0, 2, len(members))]
            i += size
        flag_date = pd.Series(pd.NaT, index=range(n))
        mobile_date = pd.Series(pd.NaT, index=range(n))
        for j in range(n):
            if is_mule[j]:
                f, b0 = self.mule(ids[j], opened[j], rings[ring_of[j]], careful[j])
                flag_date[j] = f
                if r.random() < (0.75 if not careful[j] else 0.35):
                    mobile_date[j] = b0 - pd.Timedelta(days=int(r.integers(1, 25)))
            else:
                # some customers stop using the account (moved banks, dormant)
                until = END - pd.Timedelta(days=int(r.integers(30, 500))) if r.random() < 0.25 else END
                self.normal(ids[j], opened[j], odd[j], until=until)
                if r.random() < 0.15:
                    mobile_date[j] = END - pd.Timedelta(days=int(r.integers(1, 900)))
            if r.random() < 0.02:                         # a few honest customers paid a ring by mistake
                if rings and not is_mule[j]:
                    g = rings[r.integers(len(rings))]
                    self.add(ids[j], _ts(r, START, END, 1), [r.lognormal(8, 0.5)], False,
                             r.choice(g["collectors"]), "UPD", 0)
        tx = pd.concat(self.rows, ignore_index=True)
        tx = tx[(tx.ts >= START) & (tx.ts <= END)].sort_values("ts", kind="stable").reset_index(drop=True)
        return dict(ids=ids, is_mule=is_mule, opened=opened, branch=branch, flag_date=flag_date,
                    mobile_date=mobile_date, tx=tx)


def _d(s):
    return pd.Series(s).dt.strftime("%Y-%m-%d").where(pd.Series(s).notna(), None)


def write(bank, raw, label_share, seed):
    rng = np.random.default_rng(seed + 1)
    raw.mkdir(parents=True, exist_ok=True)
    n = len(bank["ids"])
    acct = [f"ACCT_{i:06d}" for i in bank["ids"]]
    cust = [f"CUST_{i:06d}" for i in bank["ids"]]
    tx = bank["tx"]
    is_mule = bank["is_mule"]

    # balances that loosely follow the money left in the account
    net = tx.assign(s=np.where(tx.credit, tx.amount, -tx.amount)).groupby("aid").s.sum()
    bal = np.clip(pd.Series(bank["ids"]).map(net).fillna(0).to_numpy() * rng.uniform(0.05, 0.3, n)
                  + rng.lognormal(9, 1, n), 0, None)
    bal = np.where(is_mule, bal * rng.uniform(0.2, 1.0, n), bal)
    frozen = is_mule & (rng.random(n) < 0.7)
    kyc = bank["opened"] + pd.to_timedelta(rng.integers(0, 2000, n), unit="D")
    kyc = pd.Series(kyc).clip(upper=pd.Timestamp("2026-12-01"))
    pd.DataFrame({
        "account_id": acct, "account_status": np.where(frozen, "frozen", "active"),
        "product_code": rng.choice([101, 123, 226, 305], n), "currency_code": 1,
        "account_opening_date": _d(bank["opened"]), "branch_code": bank["branch"],
        "branch_pin": (100_000 + bank["branch"] % 97).astype(float), "avg_balance": bal,
        "product_family": rng.choice(["K", "S", "C"], n, p=[.5, .4, .1]),
        "nomination_flag": rng.choice(["Y", "N"], n), "cheque_allowed": rng.choice(["Y", "N"], n, p=[.7, .3]),
        "cheque_availed": rng.choice(["Y", "N"], n), "num_chequebooks": rng.integers(0, 4, n),
        "last_mobile_update_date": _d(bank["mobile_date"]),
        "kyc_compliant": np.where(rng.random(n) < np.where(is_mule, 0.8, 0.93), "Y", "N"),
        "last_kyc_date": _d(kyc), "rural_branch": np.where(bank["branch"] % 4 == 0, "Y", "N"),
        "monthly_avg_balance": bal * rng.uniform(0.8, 1.2, n), "quarterly_avg_balance": bal * rng.uniform(0.8, 1.2, n),
        "daily_avg_balance": bal * rng.uniform(0.6, 1.4, n),
        "freeze_date": _d(pd.Series(bank["flag_date"]).where(frozen)), "unfreeze_date": None,
    }).to_parquet(raw / "accounts.parquet", index=False)
    pd.DataFrame({"account_id": acct,
                  "scheme_code": rng.choice(SCHEMES, n)}).to_parquet(raw / "accounts-additional.parquet", index=False)
    pd.DataFrame({"branch_code": np.arange(1000, 1100)}).to_parquet(raw / "branch.parquet", index=False)
    pd.DataFrame({"customer_id": cust, "account_id": acct}).to_parquet(
        raw / "customer_account_linkage.parquet", index=False)
    yn = lambda p: np.where(rng.random(n) < p, "Y", "N")  # noqa: E731
    dob = pd.Timestamp("2026-01-01") - pd.to_timedelta(
        np.where(is_mule, rng.integers(19, 40, n), rng.integers(19, 75, n)) * 365, unit="D")
    rel = pd.Series(bank["opened"] - pd.to_timedelta(rng.integers(0, 3000, n), unit="D"))  # always before opening
    pd.DataFrame({
        "customer_id": cust, "date_of_birth": _d(dob), "relationship_start_date": _d(rel),
        "pan_available": yn(0.8), "aadhaar_available": yn(0.95), "passport_available": yn(0.15),
        "mobile_banking_flag": yn(0.7), "internet_banking_flag": yn(0.5), "atm_card_flag": yn(0.85),
        "demat_flag": np.where(is_mule, yn(0.05), yn(0.2)), "credit_card_flag": np.where(is_mule, yn(0.05), yn(0.25)),
        "fastag_flag": yn(0.2), "customer_pin": 100_000 + bank["branch"] % 97, "permanent_pin": rng.integers(100_000, 100_200, n),
    }).to_parquet(raw / "customers.parquet", index=False)
    pd.DataFrame({
        "customer_id": cust, "name": "x", "gender": rng.choice(["M", "F"], n, p=[.6, .4]),
        "address_last_update_date": _d(pd.Series(END - pd.to_timedelta(rng.integers(0, 3000, n), unit="D"))),
        "address": "x", "phone_number": "x", "passbook_last_update_date": None,
        "joint_account_flag": yn(0.08), "nri_flag": yn(0.02),
    }).to_parquet(raw / "demographics.parquet", index=False)
    pd.DataFrame({"customer_id": cust,
                  **{f"{p}_sum": rng.lognormal(8, 1, n) * (rng.random(n) < q) for p, q in
                     [("loan", .3), ("cc", .2), ("od", .1), ("ka", .5), ("sa", .9)]},
                  **{f"{p}_count": rng.integers(0, 3, n) for p in ["loan", "cc", "od", "ka", "sa"]}},
                 ).to_parquet(raw / "product_details.parquet", index=False)

    # labels: a share of accounts is labelled (train), the rest are new cases (test)
    labelled = rng.random(n) < label_share
    reasons = np.array(["NCRP complaint", "Branch alert", "Rapid in-out pattern", "LEA request"])
    lab = pd.DataFrame({
        "account_id": acct, "is_mule": is_mule.astype(int),
        "mule_flag_date": _d(pd.Series(bank["flag_date"]).where(is_mule)),
        "alert_reason": np.where(is_mule, rng.choice(reasons, n), None),
        "flagged_by_branch": np.where(is_mule, bank["branch"], np.nan)})
    lab[labelled].to_parquet(raw / "train_labels.parquet", index=False)
    lab.loc[~labelled, ["account_id"]].to_parquet(raw / "test_accounts.parquet", index=False)

    # transactions, in the same layout as the real files (two batches)
    tdir = raw / "transactions"
    out = pd.DataFrame({
        "transaction_id": [f"TXN_{i:010d}" for i in range(len(tx))],
        "account_id": "ACCT_" + tx.aid.astype(str).str.zfill(6),
        "transaction_timestamp": tx.ts.dt.strftime("%Y-%m-%dT%H:%M:%S"),
        "mcc_code": tx.mcc.astype("int64"), "channel": tx.channel, "amount": tx.amount,
        "txn_type": np.where(tx.credit, "C", "D"), "counterparty_id": "CP_" + tx.cp.astype(str)})
    half = len(out) // 2
    for b, part in [(1, out.iloc[:half]), (2, out.iloc[half:])]:
        (tdir / f"batch-{b}").mkdir(parents=True, exist_ok=True)
        part.to_parquet(tdir / f"batch-{b}" / "part_0000.parquet", index=False)
    return len(out), int(is_mule.sum()), int(labelled.sum())


def step(title, *args):
    print(f"\n== {title}", flush=True)
    subprocess.run([sys.executable, "-m", *args], check=True)


def launch():
    try:
        step("Opening the officer console (Ctrl+C to stop)", "freezedesk.dashboard", "--tag", TAG,
             "--raw", RAW.as_posix(), "--org", ORG)
    except KeyboardInterrupt:
        print("\nConsole stopped. Open it again with:  python -m freezedesk.demo --launch-only")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--accounts", type=int, default=5000)
    ap.add_argument("--mule-rate", type=float, default=0.04)
    ap.add_argument("--labelled", type=float, default=0.6, help="share of accounts with a known label")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--no-launch", action="store_true", help="build everything but do not open the console")
    ap.add_argument("--launch-only", action="store_true", help="open the console on an earlier demo build")
    a = ap.parse_args()
    if a.launch_only:
        return launch()

    print(f"== Inventing a bank with {a.accounts:,} accounts in {RAW}", flush=True)
    n_tx, n_mule, n_lab = write(Bank(a.accounts, a.mule_rate, a.seed).build(), RAW, a.labelled, a.seed)
    print(f"   {n_tx:,} transactions, {n_mule} mules, {n_lab:,} labelled accounts")
    step("Building features", "freezedesk.build_features", RAW.as_posix(), "--out", FEATS.as_posix(), "--buckets", "4")
    step("Training and checking the models", "freezedesk.train", RAW.as_posix(), "--features", FEATS.as_posix(), "--tag", TAG)
    step("Packaging the model for the Scoring API", "freezedesk.export", RAW.as_posix(), "--tag", TAG)
    step("Preparing the console", "freezedesk.dashboard.prepare", "--tag", TAG, "--raw", RAW.as_posix())
    print("\nDemo ready. Scoring API:  python -m freezedesk.api --tag demo")
    if not a.no_launch:
        launch()


if __name__ == "__main__":
    main()
