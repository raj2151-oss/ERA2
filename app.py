import sys, types, json
import streamlit as st, pandas as pd, numpy as np, plotly.graph_objects as go

# ---- Bundled engine (kept inside this file so the app deploys from just app.py + requirements.txt) ----
_ENGINE = r'''"""EIIS engine: 16-metric framework + ratio library. Pure Python, no UI."""
import math

def dv(a, b): return a / b if b else float("nan")
def ok(x): return isinstance(x, (int, float)) and math.isfinite(x)
def cl(x, g, b): return None if not ok(x) else max(0, min(100, (x - b) / (g - b) * 100))
def avg(a):
    a = [x for x in a if ok(x)]
    return sum(a) / len(a) if a else None
def sd(a):
    m = sum(a) / len(a); return math.sqrt(sum((x - m) ** 2 for x in a) / len(a))
def fx(x, n=2): return f"{x:.{n}f}" if ok(x) else "–"
def pc(x): return f"{x*100:.1f}%" if ok(x) else "–"

PW = {"Earnings quality": .2, "Forensic integrity": .25, "Value creation": .2,
      "Valuation reality": .15, "Survival & funding": .1, "Governance": .1}
DOC = {"adg": "Cash flow statement and working-capital notes", "fcl": "Cash flow statement (CFO bridge)",
 "css": "Notes on other income and exceptional items", "sl": "Cash flow statement and balance sheet",
 "bm": "Receivables, margin and asset notes", "pf": "Five-year financial summary", "esi": "Five-year financial summary",
 "rem": "Peer financials for regression", "rpls": "Notes to accounts: related-party transactions",
 "cdf": "Statement of changes in equity and borrowings note", "rrs": "Receivables ageing and revenue concentration notes",
 "mad": "Source statements (digit test)", "gqr": "Segment note, capex and capital-employed note",
 "caq": "Cash flow statement, dividend and capex notes", "pgg": "Latest investor presentation and guidance",
 "prs": "Peer comparison sheet", "dci": "Borrowings note and debt maturity profile",
 "dps": "Dividend history and cash flow statement", "gri": "Auditor's report, CARO, governance report, shareholding (pledge)"}

def noa(y): return y["ta"] - y["cash"] - y["tl"] + y["ltd"]
def ic(y): return y["eq"] + y["ltd"] - y["cash"]

def altman(y):
    wc = y["ca"] - y["cl"]
    return 6.56*dv(wc, y["ta"]) + 3.26*dv(y["re"], y["ta"]) + 6.72*dv(y["ebit"], y["ta"]) + 1.05*dv(y["eq"], y["tl"])

def beneish(c, p):
    R = dv
    d = dict(DSRI=R(R(c["rec"], c["rev"]), R(p["rec"], p["rev"])),
      GMI=R(R(p["rev"]-p["cogs"], p["rev"]), R(c["rev"]-c["cogs"], c["rev"])),
      AQI=R(1-R(c["ca"]+c["ppe"], c["ta"]), 1-R(p["ca"]+p["ppe"], p["ta"])), SGI=R(c["rev"], p["rev"]),
      DEPI=R(R(p["dep"], p["dep"]+p["ppe"]), R(c["dep"], c["dep"]+c["ppe"])),
      SGAI=R(R(c["sga"], c["rev"]), R(p["sga"], p["rev"])),
      LVGI=R(R(c["cl"]+c["ltd"], c["ta"]), R(p["cl"]+p["ltd"], p["ta"])), TATA=(c["ni"]-c["cfo"])/c["ta"])
    m = (-4.84 + .92*d["DSRI"] + .528*d["GMI"] + .404*d["AQI"] + .892*d["SGI"] + .115*d["DEPI"]
         - .172*d["SGAI"] + 4.679*d["TATA"] - .327*d["LVGI"])
    return m, d

def vec(co):
    c = co["years"][-1]
    return dict(roce=dv(c["ebit"], c["ta"]-c["cl"]), npm=dv(c["ni"], c["rev"]), cfo=dv(c["cfo"], c["ni"]), de=-dv(c["ltd"], c["eq"]))

def reverse_dcf(co, A):
    c = co["years"][-1]; mp = co.get("price") or 0
    fp = c["cfo"] - c["capex"]; b0 = max(fp, .5*c["ni"])
    def dcf(g):
        v, x = 0, b0
        for i in range(1, 6):
            x *= 1 + g; v += x / (1 + A["ke"]) ** i
        return (v + x*(1+A["gt"])/max(A["ke"]-A["gt"], .01)/(1+A["ke"])**5) / c["sh"]
    implied = None
    if mp and b0 > 0:
        lo, hi = -.2, .6
        for _ in range(40):
            q = (lo+hi)/2
            if dcf(q) < mp: lo = q
            else: hi = q
        implied = (lo+hi)/2
    return dcf, implied, b0

def calc(co, m, A, peer_vecs=None):
    Y = co["years"]; c, p = Y[-1], Y[-2]; mp = co.get("price") or 0
    out, kill = [], []
    def add(i, pil, name, val, score, note):
        out.append(dict(id=i, pil=pil, name=name, val=val, score=None if not ok(score) else round(score), note=note))
    EQ, FI, VC, VR, SF, GV = PW
    nop = lambda y: y["ebit"] * (1 - A["tx"])
    an = (noa(c)+noa(p))/2; bsa = (noa(c)-noa(p))/an
    cfi = c.get("cfi") if c.get("cfi") is not None else -c["capex"]; cfa = (c["ni"]-c["cfo"]-cfi)/an
    add("adg", EQ, "Accrual Divergence Gap", f"Balance-sheet accrual {pc(bsa)} vs cash-flow accrual {pc(cfa)}",
        0 if (bsa > .1 and cfa > .1) else 55 if (bsa > .1 or cfa > .1) else 100,
        "(ΔNOA/avg NOA) − ((NI−CFO−CFI)/avg NOA). Both high = manipulation zone." + ("" if c.get("cfi") is not None else " CFI approximated as −capex."))
    ffo = lambda y: y["ni"] + y["dep"]; f1, f0 = dv(c["cfo"], ffo(c)), dv(p["cfo"], ffo(p))
    fr = lambda a, b: fx(a/b) if b > 0 else "n/m"
    add("fcl", EQ, "Funds-to-Cash Leakage", f"CFO/FFO {fx(f1)} (prior {fx(f0)}), FCF/PAT {fr(c['cfo']-c['capex'], c['ni'])}",
        0 if ffo(c) <= 0 else cl(min(f1, f0 if ok(f0) else f1), .9, .5), "1 − CFO/FFO. Flag if CFO/FFO < 0.6 for two years.")
    dE = (dv(c["ebit"], c["rev"]) - dv(p["ebit"], p["rev"]))*1e4; dN = (dv(c["ni"], c["rev"]) - dv(p["ni"], p["rev"]))*1e4
    os_ = c["oi"]/c["pbt"] if c.get("oi") is not None and (c.get("pbt") or 0) > 0 else float("nan")
    add("css", EQ, "Classification Shift Signal", f"Core margin {dE:+.0f} bps, net margin {dN:+.0f} bps" + (f", other income {pc(os_)} of PBT" if ok(os_) else ""),
        max(0, 100 - (100 if dE > 150 and dN <= 0 else 0) - (60 if ok(os_) and os_ > .2 else 0)),
        "Flag if core margin rises >150 bps while net margin is flat/down, or other income >20% of PBT.")
    M, _ = beneish(c, p); sl = (c["ni"]-c["cfo"])/((c["ta"]+p["ta"])/2)
    add("sl", EQ, "Sloan accrual ratio", pc(sl), cl(sl, 0, .1), "(PAT − CFO)/average assets. Above 10% is risky.")
    add("bm", EQ, "Beneish M-score", fx(M), cl(M, -2.8, -1.78), "Eight-variable model; flag above −1.78.")
    roa = lambda y: dv(y["ni"], y["ta"])
    T = [c["ni"] > 0, c["cfo"] > 0, roa(c) > roa(p), c["cfo"] > c["ni"], dv(c["ltd"], c["ta"]) < dv(p["ltd"], p["ta"]),
         dv(c["ca"], c["cl"]) > dv(p["ca"], p["cl"]), c["sh"] <= p["sh"],
         dv(c["rev"]-c["cogs"], c["rev"]) > dv(p["rev"]-p["cogs"], p["rev"]), dv(c["rev"], c["ta"]) > dv(p["rev"], p["ta"])]
    P = sum(T); add("pf", EQ, "Piotroski F-score", f"{P} / 9", P/9*100, "Nine pass/fail tests of year-on-year improvement.")
    if len(Y) >= 3:
        mg = [dv(y["ebit"], y["rev"]) for y in Y]; cc = [dv(y["cfo"], y["ni"]) for y in Y]
        v = avg([sd(mg)/abs(sum(mg)/len(mg)), sd(cc)/abs(sum(cc)/len(cc))])
        add("esi", EQ, "Earnings Stability Index", f"CV {fx(v)} over {len(Y)} years", cl(v, .1, .5), "Coefficient of variation of operating margin and CFO/PAT.")
    else: add("esi", EQ, "Earnings Stability Index", "needs 3+ years", None, "CV of operating margin and CFO/PAT.")
    add("rem", FI, "Real Earnings Management", "needs 10+ peers", None, "Abnormal CFO, production cost, discretionary expenses via peer regressions.")
    rpa, rpl = m.get("rpa"), m.get("rpl")
    if rpa is not None and rpa > 50: kill.append("Related-party advances above 50% of revenue")
    has = rpa is not None or rpl is not None
    add("rpls", FI, "Related-Party Leakage Score", (f"Advances/revenue {rpa if rpa is not None else '–'}%, loans/net worth {rpl if rpl is not None else '–'}%" if has else "enter from notes to accounts"),
        None if not has else 0 if (rpa or 0) > 50 else min(cl(rpa, 10, 50) if rpa is not None else 100, cl(rpl, 5, 25) if rpl is not None else 100),
        "Class benchmark: normal 2–10%, above 50% is a major flag.")
    gp = ((c["eq"]-p["eq"]) - (c["ni"]-c["div"]+c.get("eqr", 0)))/p["eq"]
    dl = dv(c["ltd"], c["eq"]) < .5*dv(p["ltd"], p["eq"]) and dv(c["ebit"], p["ebit"]) < 1.05; cr = dl and abs(gp) > .1
    if cr: kill.append("Cosmetic deleveraging flag is critical")
    add("cdf", FI, "Cosmetic Deleveraging Flag", f"Unexplained equity change {pc(gp)}" + ("; D/E more than halved with flat EBIT" if dl else ""),
        0 if cr else cl(abs(gp), .03, .25), "Δ net worth − (PAT − dividends + fresh equity).")
    rg, cg, rcg = dv(c["rev"], p["rev"])-1, dv(c["cfo"], p["cfo"])-1, dv(c["rec"], p["rec"])-1
    add("rrs", FI, "Revenue Reality Score", f"Revenue {pc(rg)} vs CFO {pc(cg)}; receivables {pc(rcg)}",
        avg([cl(rg-cg, 0, .3) if p["cfo"] > 0 else None, cl(rcg/rg, 1, 2.5) if rg > .01 else cl(rcg, 0, .15)]),
        "Revenue growth − CFO growth; receivables growth / revenue growth.")
    V = [int(f"{abs(v):e}"[0]) for y in Y for k, v in y.items() if isinstance(v, (int, float)) and k not in ("sh",) and abs(v) >= 1]
    if len(V) >= 30:
        o = [0]*10
        for d in V: o[d] += 1
        cu = ce = ks = mad = 0
        for d in range(1, 10):
            e = math.log10(1+1/d); q = o[d]/len(V); mad += abs(q-e)/9; cu += q; ce += e; ks = max(ks, abs(cu-ce))
        cut = 1.36/math.sqrt(len(V))
        sc = (85 if ks <= cut else 50 if ks <= cut*1.5 else 15) if len(V) < 1000 else max(0, (100 if mad <= .006 else 70 if mad <= .012 else 40 if mad <= .015 else 10) - (20 if ks > cut else 0))
        add("mad", FI, "Digit Conformity (MAD)", f"MAD {mad:.3f}, KS {ks:.3f} vs cut-off {cut:.3f}, n={len(V)}", sc, "First-digit test. Below 1,000 values the KS test decides; low power on small n.")
    else: add("mad", FI, "Digit Conformity (MAD)", "needs 30+ values", None, "First-digit Benford test.")
    E = mp*c["sh"]; D = c["ltd"]; wacc = (E/(E+D)*A["ke"] + D/(E+D)*A["kd"]*(1-A["tx"])) if mp else A["ke"]
    roic = nop(c)/((ic(c)+ic(p))/2); dI = ic(c)-ic(p); roiic = (nop(c)-nop(p))/dI if dI > 0 else float("nan"); sp = roic - wacc
    add("gqr", VC, "Growth Quality Ratio", f"ROIC {pc(roic)} vs WACC {pc(wacc)}; ROIIC {pc(roiic)}",
        avg([cl(sp, .05, -.02), cl(roiic/roic, 1, 0) if ok(roiic) and roic > 0 else None]), "ROIIC/ROIC and ROIC − WACC spread.")
    fp = c["cfo"]-c["capex"]
    s2 = cl(fp/c["ni"], .8, .3) if c["ni"] > 0 else 0; s3 = cl(dv(nop(c)-nop(p), c["capex"]), .15, 0)
    s4 = (cl(c["div"]/fp, .6, 1.1) if fp > 0 else 0) if c["div"] > 0 else 100
    add("caq", VC, "Capital Allocation Quality", f"Spread {pc(sp)}; FCF/PAT {fr(fp, c['ni'])}; payout/FCF {fx(c['div']/fp) if fp > 0 else 'FCF negative'}",
        max(0, avg([cl(sp, .05, -.02), s2, s3, s4]) - (20 if (rpa or 0) > 10 else 0)), "ROIC−WACC, FCF quality, reinvestment yield, payout discipline.")
    dcf, imp, b0 = reverse_dcf(co, A); sg = dv(c["ni"], c["eq"])*(1-dv(c["div"], c["ni"])) if c["ni"] > 0 else float("nan")
    if imp is not None and ok(sg):
        add("pgg", VR, "Priced-in Growth Gap", f"Implied growth {pc(imp)} vs sustainable {pc(sg)}, gap {pc(imp-sg)}", cl(imp-sg, 0, .08), "Reverse-DCF growth minus ROE × retention.")
    else: add("pgg", VR, "Priced-in Growth Gap", "n/a (needs price, positive earnings and cash flow)", None, "Reverse-DCF growth minus sustainable growth.")
    if peer_vecs and len(peer_vecs) >= 3:
        me = vec(co); z = []
        for k in me:
            a = [v[k] for v in peer_vecs if ok(v[k])]; mu = sum(a)/len(a); s = sd(a) or 1; z.append((me[k]-mu)/s)
        za = sum(z)/len(z); add("prs", VR, "Peer-Relative Score", f"Average z {fx(za)} across {len(peer_vecs)} companies", cl(za, 1, -1), "Z-scores of ROCE, net margin, CFO/PAT, leverage vs peers.")
    else: add("prs", VR, "Peer-Relative Score", "needs 3+ companies", None, "Z-scores against the peer set.")
    R = dv; wc = c["ca"]-c["cl"]; Z = altman(c)
    S = 1.03*R(wc, c["ta"]) + 3.07*R(c["ebit"], c["ta"]) + .66*R(c["ebit"]-c["int"], c["cl"]) + .4*R(c["rev"], c["ta"])
    X = -4.336 - 4.513*R(c["ni"], c["ta"]) + 5.679*R(c["tl"], c["ta"]) + .004*R(c["ca"], c["cl"])
    nf = sum([Z < 1.1, S < .862, X > 0])
    add("dci", SF, "Distress Consensus Index", f"{nf} of 3 models in danger (Altman Z″ {fx(Z)}, Springate {fx(S)}, Zmijewski {fx(X)})", 100*(1-nf/3),
        "Altman Z″ <1.1, Springate <0.862, Zmijewski >0.")
    add("dps", SF, "Dividend and Payout Safety", f"Dividend/FCF {fx(c['div']/fp) if fp > 0 else 'FCF negative'}; CFO/debt {fx(dv(c['cfo'], c['ltd']))}",
        10 if (c["div"] > 0 and fp <= 0) else avg([cl(c["div"]/fp, .6, 1.1) if c["div"] > 0 else 100, cl(dv(c["cfo"], c["ltd"]), .5, .1) if c["ltd"] > 0 else 100]),
        "FCF payout and debt cover.")
    aud = m.get("aud", "Clean")
    cnt = (aud != "Clean") + sum(bool(m.get(k)) for k in ("ad", "ceo", "pen", "pp")) + ((m.get("pl") or 0) > 20) + ((m.get("ct") or 0) > 10)
    if aud in ("Adverse", "Disclaimer"): kill.append(f"Audit opinion is {aud.lower()}")
    add("gri", GV, "Governance Red-Flag Index", f"{cnt} of 7 flags" if m.get("rv") else "tick 'Governance reviewed' after reading the report",
        max(0, 100-25*cnt) if m.get("rv") else None, "Opinion, auditor change, CEO duality, director penalty, pledge >20%, contingent liabilities >10% of NW, promoter-loan pledges.")
    return out, kill

def eiis(out, kill):
    ps = [(k, w, avg([o["score"] for o in out if o["pil"] == k])) for k, w in PW.items()]
    av = [x for x in ps if x[2] is not None]
    S = round(sum(w*s for _, w, s in av)/sum(w for _, w, _ in av)) if av else None
    cov = sum(o["score"] is not None for o in out)/len(out)
    rk = 3 if (S or 0) >= 70 else 2 if (S or 0) >= 55 else 1 if (S or 0) >= 40 else 0; why = []
    if kill and rk > 1: rk = 1; why.append("capped by kill-switch")
    if cov < .5 and rk > 1: rk = 1; why.append("capped: under half the framework has data")
    if rk > 2 and any(o["id"] in ("gri", "rpls") and o["score"] is None for o in out):
        rk = 2; why.append("capped at Hold until governance and related-party inputs are entered")
    return dict(ps=ps, S=S, cov=cov, rk=rk, why=why, verdict=["Avoid", "Investigate", "Hold", "Accumulate"][rk])

# ---------- ratio library ----------
def ratio_library(c, p, mp, A):
    R = dv; ebitda = lambda y: y["ebit"]+y["dep"]; eps = R(c["ni"], c["sh"]); mc = mp*c["sh"]
    ev = mc + c["ltd"] - c["cash"]; g = lambda a, b: (R(a, b)-1)*100
    L = [("Profitability", "Gross margin %", lambda y, q: R(y["rev"]-y["cogs"], y["rev"])*100, 1, 35, 20),
     ("Profitability", "EBITDA margin %", lambda y, q: R(ebitda(y), y["rev"])*100, 1, 20, 10),
     ("Profitability", "EBIT margin %", lambda y, q: R(y["ebit"], y["rev"])*100, 1, 15, 8),
     ("Profitability", "Net margin %", lambda y, q: R(y["ni"], y["rev"])*100, 1, 12, 5),
     ("Returns", "ROE %", lambda y, q: R(y["ni"], y["eq"])*100, 1, 15, 10), ("Returns", "ROA %", lambda y, q: R(y["ni"], y["ta"])*100, 1, 8, 4),
     ("Returns", "ROCE %", lambda y, q: R(y["ebit"], y["ta"]-y["cl"])*100, 1, 18, 12),
     ("Growth", "Revenue growth %", lambda y, q: g(y["rev"], q["rev"]), 1, 12, 6), ("Growth", "EBIT growth %", lambda y, q: g(y["ebit"], q["ebit"]), 1, 12, 5),
     ("Growth", "Profit growth %", lambda y, q: g(y["ni"], q["ni"]), 1, 12, 5), ("Growth", "CFO growth %", lambda y, q: g(y["cfo"], q["cfo"]), 1, 10, 3),
     ("Liquidity", "Current ratio", lambda y, q: R(y["ca"], y["cl"]), 1, 1.5, 1), ("Liquidity", "Quick ratio", lambda y, q: R(y["ca"]-y["inv"], y["cl"]), 1, 1, .7),
     ("Liquidity", "Cash ratio", lambda y, q: R(y["cash"], y["cl"]), 1, .5, .2),
     ("Leverage", "Debt to equity", lambda y, q: R(y["ltd"], y["eq"]), 0, .5, 1), ("Leverage", "Liabilities to equity", lambda y, q: R(y["tl"], y["eq"]), 0, 1, 2),
     ("Leverage", "Interest cover", lambda y, q: R(y["ebit"], y["int"]) if y["int"] > 0 else 99, 1, 4, 2),
     ("Leverage", "Net debt / EBITDA", lambda y, q: R(y["ltd"]-y["cash"], ebitda(y)), 0, 1, 3),
     ("Efficiency", "Asset turnover", lambda y, q: R(y["rev"], y["ta"]), 1, .8, .4), ("Efficiency", "Receivable days", lambda y, q: R(y["rec"], y["rev"])*365, 0, 45, 75),
     ("Efficiency", "Inventory days", lambda y, q: R(y["inv"], y["cogs"])*365, 0, 60, 120),
     ("Efficiency", "Cash conversion cycle (days)", lambda y, q: (R(y["rec"], y["rev"])*365 + R(y["inv"], y["cogs"])*365 - R(y["pay"], y["cogs"])*365), 0, 60, 100),
     ("Cash flow", "CFO / PAT", lambda y, q: R(y["cfo"], y["ni"]), 1, .9, .7), ("Cash flow", "FCF margin %", lambda y, q: R(y["cfo"]-y["capex"], y["rev"])*100, 1, 10, 4),
     ("Cash flow", "Capex / revenue %", lambda y, q: R(y["capex"], y["rev"])*100, 0, 6, 10),
     ("Valuation", "P/E", lambda y, q: R(mp, eps) if mp and eps > 0 else float("nan"), 0, 20, 30), ("Valuation", "P/B", lambda y, q: R(mc, y["eq"]) if mp else float("nan"), 0, 3, 6),
     ("Valuation", "EV/EBITDA", lambda y, q: R(ev, ebitda(y)) if mp and ebitda(y) > 0 else float("nan"), 0, 12, 18),
     ("Valuation", "FCF yield %", lambda y, q: R(y["cfo"]-y["capex"], mc)*100 if mp else float("nan"), 1, 5, 2),
     ("Valuation", "Dividend yield %", lambda y, q: R(y["div"], mc)*100 if mp else float("nan"), 1, 2, 1)]
    rows = []
    for cat, name, f, hi, gd, wn in L:
        try: v = f(c, p)
        except Exception: v = float("nan")
        try: pv = f(p, None) if cat not in ("Growth", "Valuation") else float("nan")
        except Exception: pv = float("nan")
        s = "n/a" if not ok(v) else ("Clear" if (v >= gd if hi else v <= gd) else "Watch" if (v >= wn if hi else v <= wn) else "Flag")
        rows.append(dict(Category=cat, Metric=name, Current=v, Prior=pv, Signal=s, Healthy=("≥ " if hi else "≤ ") + str(gd)))
    return rows

def year_series(Y):
    rows = []
    for i, y in enumerate(Y):
        r = dict(fy=y["fy"], rev=y["rev"], ebit=y["ebit"], ni=y["ni"], cfo=y["cfo"], fcf=y["cfo"]-y["capex"],
                 ebitm=dv(y["ebit"], y["rev"])*100, npm=dv(y["ni"], y["rev"])*100, roce=dv(y["ebit"], y["ta"]-y["cl"])*100,
                 roe=dv(y["ni"], y["eq"])*100, de=dv(y["ltd"], y["eq"]), cfopat=dv(y["cfo"], y["ni"]), z=altman(y),
                 cr=dv(y["ca"], y["cl"]), m=float("nan"))
        if i > 0: r["m"] = beneish(y, Y[i-1])[0]
        rows.append(r)
    return rows
'''
_DATA = r'''"""Data sources: Yahoo Finance (live) and the curated filings file."""
import json, pathlib, datetime
CR = 1e7
MAP = {"rev": ("is", ["Total Revenue", "Operating Revenue"]), "cogs": ("is", ["Cost Of Revenue", "Reconciled Cost Of Revenue"]),
 "sga": ("is", ["Selling General And Administration", "Selling General And Administrative"]),
 "dep": ("is", ["Reconciled Depreciation", "Depreciation And Amortization In Income Statement"]),
 "ebit": ("is", ["EBIT", "Operating Income"]), "ni": ("is", ["Net Income", "Net Income Common Stockholders"]),
 "int": ("is", ["Interest Expense", "Interest Expense Non Operating"]), "pbt": ("is", ["Pretax Income"]),
 "cfo": ("cf", ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"]), "capex": ("cf", ["Capital Expenditure"]),
 "div": ("cf", ["Cash Dividends Paid", "Common Stock Dividend Paid"]), "cfi": ("cf", ["Investing Cash Flow"]),
 "rec": ("bs", ["Accounts Receivable", "Receivables", "Gross Accounts Receivable"]), "inv": ("bs", ["Inventory"]),
 "ca": ("bs", ["Current Assets"]), "cl": ("bs", ["Current Liabilities"]), "ppe": ("bs", ["Net PPE"]), "ta": ("bs", ["Total Assets"]),
 "tl": ("bs", ["Total Liabilities Net Minority Interest"]), "ltd": ("bs", ["Total Debt", "Long Term Debt"]),
 "pay": ("bs", ["Accounts Payable", "Payables"]), "re": ("bs", ["Retained Earnings"]),
 "eq": ("bs", ["Stockholders Equity", "Common Stock Equity"]), "cash": ("bs", ["Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents"]),
 "sh": ("bs", ["Ordinary Shares Number", "Share Issued"])}
ABS = {"capex", "div", "int"}
REQUIRED = [k for k in MAP if k not in ("pbt", "cfi", "sga", "inv", "pay", "div", "int", "re")]

def _pick(df, names, col):
    for n in names:
        if n in df.index:
            v = df.at[n, col]
            if v == v: return float(v)
    return None

def load_yahoo(ticker):
    import yfinance as yf
    t = yf.Ticker(ticker); fr = {"is": t.financials, "bs": t.balance_sheet, "cf": t.cashflow}
    for k, d in fr.items():
        if d is None or d.empty: raise ValueError(f"No {k} data for {ticker}. Use .NS for NSE or .BO for BSE.")
    cols = sorted(set(fr["is"].columns) & set(fr["bs"].columns) & set(fr["cf"].columns))[-4:]
    if len(cols) < 2: raise ValueError("Yahoo returned fewer than two overlapping annual periods.")
    warn, years = [], []
    for col in cols:
        row = {"fy": "FY" + str(col.year)[-2:]}
        for k, (st, names) in MAP.items():
            v = _pick(fr[st], names, col)
            if v is None:
                v = 0.0
                if k in REQUIRED: warn.append(f"{row['fy']}: '{k}' not found, set to 0")
            row[k] = round((abs(v) if k in ABS else v) / (1 if k == "sh" else 1) / CR, 4)
        years.append(row)
    try: info = t.info
    except Exception: info = {}
    price = None
    try: price = t.fast_info.get("last_price")
    except Exception: pass
    price = price or info.get("currentPrice") or 0
    return {"name": info.get("longName", ticker), "sector": info.get("sector", "n/a"), "price": round(float(price), 2),
            "asof": datetime.date.today().isoformat(), "source": "Yahoo Finance (yfinance), annual statements in crore of reporting currency",
            "years": years, "warnings": sorted(set(warn))}

def load_curated():
    p = pathlib.Path(__file__).parent.parent / "data" / "companies.json"
    return json.loads(p.read_text())["companies"]

def load_history(ticker, period="2y"):
    import yfinance as yf
    return yf.Ticker(ticker).history(period=period)
'''
_EXTRA = r'''"""Extra decision metrics: advanced ratios, market risk, return simulation, profile scorecards."""
import math
import numpy as np, pandas as pd
from .engine import dv, ok, cl, avg, fx, pc, noa, ic, reverse_dcf

def _sig(v, good, warn, hi):
    if not ok(v): return "n/a"
    return "Clear" if (v >= good if hi else v <= good) else "Watch" if (v >= warn if hi else v <= warn) else "Flag"

def advanced(co, A, rf):
    Y = co["years"]; c, p = Y[-1], Y[-2]; mp = co.get("price") or 0; mc = mp * c["sh"]
    rows = []
    def add(cat, name, v, fmt, sig, note): rows.append(dict(Category=cat, Metric=name, Value=v, Display=fmt, Signal=sig, Note=note))
    ebt = c["ebit"] - c["int"]; tb, ib, em, at, lev = dv(c["ni"], ebt), dv(ebt, c["ebit"]), dv(c["ebit"], c["rev"]), dv(c["rev"], c["ta"]), dv(c["ta"], c["eq"])
    for n, v, f, note in [("Tax and other burden (PAT / EBT)", tb, fx(tb), "Falls when tax or non-operating items rise"), ("Interest burden (EBT / EBIT)", ib, fx(ib), "Share of operating profit left after interest"),
                          ("EBIT margin %", em*100, fx(em*100, 1), "Operating profitability"), ("Asset turnover", at, fx(at), "Revenue per rupee of assets"), ("Equity multiplier", lev, fx(lev), "Leverage effect on ROE")]:
        add("DuPont (5-step)", n, v, f, "Info", note)
    add("DuPont (5-step)", "ROE rebuilt from the five parts %", tb*ib*em*at*lev*100, fx(tb*ib*em*at*lev*100, 1), "Info", "Equals reported ROE when EBT proxy is exact")
    nopat = lambda y: y["ebit"] * (1 - A["tx"]); icA = (ic(c) + ic(p)) / 2; roic = nopat(c) / icA
    E_, D_ = mc, c["ltd"]; wacc = (E_/(E_+D_)*A["ke"] + D_/(E_+D_)*A["kd"]*(1-A["tx"])) if mp else A["ke"]
    eva = (roic - wacc) * icA
    add("Value creation", "Economic value added (crore)", eva, f"{eva:,.0f}", _sig(eva, 0, -1e-9, 1), "(ROIC − WACC) × capital employed. Positive = value created")
    bv = dv(c["eq"], c["sh"]); eps = dv(c["ni"], c["sh"]); gn = math.sqrt(22.5*eps*bv) if eps > 0 and bv > 0 else float("nan")
    add("Valuation", "Graham number (per share)", gn, fx(gn, 0), _sig(dv(gn - mp, gn) if mp else float("nan"), .0, -.3, 1), "√(22.5 × EPS × book value). Price below it = margin of safety")
    fp = c["cfo"] - c["capex"]
    add("Valuation", "EV / FCF", dv(mc + c["ltd"] - c["cash"], fp) if mp and fp > 0 else float("nan"), fx(dv(mc + c["ltd"] - c["cash"], fp) if mp and fp > 0 else float("nan"), 1), _sig(dv(mc + c["ltd"] - c["cash"], fp) if mp and fp > 0 else float("nan"), 20, 30, 0), "Enterprise value per rupee of free cash flow")
    add("Valuation", "Price / operating cash flow", dv(mc, c["cfo"]) if mp and c["cfo"] > 0 else float("nan"), fx(dv(mc, c["cfo"]) if mp and c["cfo"] > 0 else float("nan"), 1), _sig(dv(mc, c["cfo"]) if mp and c["cfo"] > 0 else float("nan"), 15, 25, 0), "Market value per rupee of operating cash")
    oe = dv(c["ni"] + c["dep"] - c["capex"], mc) * 100 if mp else float("nan")
    add("Valuation", "Owner-earnings yield %", oe, fx(oe, 1), _sig(oe, rf*100, rf*50, 1), "(PAT + depreciation − capex) / market cap; compare with the risk-free rate")
    ey = dv(c["ni"], mc) * 100 - rf * 100 if mp else float("nan")
    add("Valuation", "Earnings yield minus risk-free %", ey, fx(ey, 1), _sig(ey, 0, -3, 1), "Positive means earnings yield beats government bonds")
    dE, dR = dv(c["ebit"], p["ebit"]) - 1, dv(c["rev"], p["rev"]) - 1
    dol = dv(dE, dR) if abs(dR) > .005 else float("nan"); dfl = dv(c["ebit"], c["ebit"] - c["int"])
    add("Operating risk", "Degree of operating leverage", dol, fx(dol), _sig(abs(dol) if ok(dol) else dol, 2, 4, 0), "%Δ EBIT / %Δ revenue; high = profits swing with sales")
    add("Operating risk", "Degree of financial leverage", dfl, fx(dfl), _sig(dfl, 1.3, 2, 0), "EBIT / (EBIT − interest)")
    im = dv(c["ebit"] - p["ebit"], c["rev"] - p["rev"]) * 100
    add("Operating risk", "Incremental EBIT margin %", im, fx(im, 1), "Info", "Profit earned on each extra rupee of revenue")
    nwc = lambda y: y["rec"] + y["inv"] - y["pay"]
    add("Operating risk", "Working capital / revenue %", dv(nwc(c), c["rev"])*100, fx(dv(nwc(c), c["rev"])*100, 1), _sig(dv(nwc(c), c["rev"])*100, 20, 35, 0), "(Receivables + inventory − payables) / revenue")
    add("Capital intensity", "Capex / depreciation", dv(c["capex"], c["dep"]), fx(dv(c["capex"], c["dep"])), "Info", "Above 1 = expanding the asset base")
    rr = dv(c["capex"] - c["dep"] + nwc(c) - nwc(p), nopat(c))
    add("Capital intensity", "Reinvestment rate", rr, pc(rr), "Info", "(Net capex + change in working capital) / NOPAT")
    ag = dv(c["ta"], p["ta"]) - dv(c["rev"], p["rev"])
    add("Capital intensity", "Asset growth minus revenue growth", ag*100, fx(ag*100, 1) + " pp", _sig(ag*100, 5, 10, 0), "Assets outgrowing sales often precede weak returns")
    add("Liquidity", "Net debt / FCF (years)", dv(c["ltd"] - c["cash"], fp) if fp > 0 else float("nan"), fx(dv(c["ltd"] - c["cash"], fp) if fp > 0 else float("nan"), 1), _sig(dv(c["ltd"] - c["cash"], fp) if fp > 0 else float("nan"), 2, 5, 0), "Years of free cash flow to clear net debt")
    di = dv(c["cash"] + c["rec"], dv(c["cogs"] + c["sga"], 365))
    add("Liquidity", "Defensive interval (days)", di, fx(di, 0), _sig(di, 120, 60, 1), "Days the company can fund operations from cash and receivables")
    t = [dv(c["rec"], c["rev"]) > dv(p["rec"], p["rev"]), dv(c["inv"], c["cogs"]) > dv(p["inv"], p["cogs"]),
         dv(c["ca"]-c["rec"]-c["inv"]-c["cash"], c["rev"]) > dv(p["ca"]-p["rec"]-p["inv"]-p["cash"], p["rev"]),
         dv(c["dep"], c["ppe"]) < dv(p["dep"], p["ppe"]), dv(c["rev"], c["ta"]) < dv(p["rev"], p["ta"]), c["cfo"] < c["ni"]]
    add("Forensic", "Montier C-score (0 to 6)", sum(t), f"{sum(t)} / 6", _sig(sum(t), 2, 3, 0), "Six red flags; 4 or more is suspicious")
    return rows

def _clean(df):
    d = df.copy()
    if getattr(d.index, "tz", None) is not None: d.index = d.index.tz_localize(None)
    d.index = d.index.normalize(); return d

def risk_metrics(h, b, rf):
    h = _clean(h); s = h["Close"].dropna(); r = s.pct_change().dropna()
    ann = (1 + r).prod() ** (252 / len(r)) - 1; vol = r.std() * math.sqrt(252); dn = r[r < 0].std() * math.sqrt(252)
    dd = (1 + r).cumprod() / (1 + r).cumprod().cummax() - 1; beta = float("nan")
    if b is not None and len(b) > 60:
        j = pd.concat([r, _clean(b)["Close"].pct_change()], axis=1, join="inner").dropna()
        if len(j) > 60: beta = j.iloc[:, 0].cov(j.iloc[:, 1]) / j.iloc[:, 1].var()
    last = s.iloc[-1]; w = s.iloc[-252:]; sharpe = (ann - rf) / vol if vol else float("nan")
    d = dict(vol=vol, beta=beta, mdd=dd.min(), sharpe=sharpe, sortino=(ann - rf) / dn if dn else float("nan"), var95=-np.percentile(r, 5),
             ret6=last / s.iloc[-126] - 1 if len(s) > 126 else float("nan"), ret12=last / s.iloc[-252] - 1 if len(s) > 252 else float("nan"),
             pos52=(last - w.min()) / (w.max() - w.min()) if w.max() > w.min() else float("nan"), dma=last / s.rolling(200).mean().iloc[-1] - 1 if len(s) >= 200 else float("nan"),
             ann=ann, dd=dd, r=r, close=s, roll=r.rolling(60).std() * math.sqrt(252))
    d["score"] = avg([cl(vol, .2, .5), cl(d["mdd"], -.15, -.5), cl(beta, .8, 1.5) if ok(beta) else None, cl(sharpe, 1, 0)])
    return d

def hist_growth_sd(Y):
    g = [dv(Y[i]["ni"], Y[i-1]["ni"]) - 1 for i in range(1, len(Y)) if Y[i-1]["ni"] > 0]
    return min(.25, max(.05, float(np.std(g)))) if len(g) >= 2 else .10

def cagr_for(co, years, g, pe_exit):
    c = co["years"][-1]; mp = co["price"]; eps = c["ni"] / c["sh"]; dps = c["div"] / c["sh"]
    px = eps * (1 + g) ** years * pe_exit; dv_ = sum(dps * (1 + g) ** (t - 1) for t in range(1, years + 1))
    tot = (px + dv_) / mp
    return np.where(np.asarray(tot) > 0, np.abs(tot) ** (1 / years), 0) - 1

def monte_carlo(co, years, g, sd_g, pe_exit, sd_pe, n=20000, seed=7):
    rng = np.random.default_rng(seed)
    gs = rng.normal(g, sd_g, n); pe = np.exp(rng.normal(math.log(pe_exit), sd_pe, n))
    return cagr_for(co, years, gs, pe)

def required(co, years, target, g, pe_exit):
    c = co["years"][-1]; mp = co["price"]; eps = c["ni"] / c["sh"]; dps = c["div"] / c["sh"]
    divs = sum(dps * (1 + g) ** (t - 1) for t in range(1, years + 1)); need = mp * (1 + target) ** years - divs
    pe_req = need / (eps * (1 + g) ** years)
    lo, hi = -.5, 1.0
    for _ in range(50):
        q = (lo + hi) / 2
        if float(cagr_for(co, years, q, pe_exit)) < target: lo = q
        else: hi = q
    return pe_req, (lo + hi) / 2

def sensitivity(co, A, kes, gs):
    mp = co["price"]; z = []
    for ke in kes:
        dcf, _, b0 = reverse_dcf(co, {**A, "ke": ke}); z.append([(dcf(g) - mp) / dcf(g) * 100 if b0 > 0 and dcf(g) > 0 else float("nan") for g in gs])
    return z

PROFILES = {"Long-term compounder": dict(Quality=.25, Value=.30, Safety=.10, Valuation=.20, Risk=.15),
            "Value investor": dict(Quality=.20, Value=.15, Safety=.15, Valuation=.40, Risk=.10),
            "Income / defensive": dict(Quality=.20, Value=.10, Safety=.35, Valuation=.15, Risk=.20)}

def lenses(R, mos, risk):
    ps = {k: s for k, _, s in R["ps"]}
    return dict(Quality=avg([ps["Earnings quality"], ps["Forensic integrity"]]), Value=ps["Value creation"], Safety=ps["Survival & funding"],
                Valuation=avg([ps["Valuation reality"], cl(mos, .3, -.2) if ok(mos) else None]), Risk=risk)

def profile_score(L, w):
    av = {k: v for k, v in L.items() if v is not None}
    if not av: return None, 0
    return sum(w[k] * v for k, v in av.items()) / sum(w[k] for k in av), sum(w[k] for k in av)

def action(s): return "Accumulate" if s >= 70 else "Hold" if s >= 55 else "Investigate" if s >= 40 else "Avoid"
'''
CURATED = json.loads(r'''{"updated":"2026-12-04","companies":{"TCS":{"name":"Tata Consultancy Services","sector":"IT services","locked":true,"price":2572.5,"asof":"2026-11-27","source":"TCS audited consolidated Ind AS results FY26 (tcs.com); NSE close 27 Nov 2026","years":[{"fy":"FY25","rev":255324,"cogs":157436,"sga":30481,"dep":5242,"ebit":62165,"ni":48797,"cfo":48908,"rec":59175,"ca":123011,"cl":53001,"ppe":12524,"ta":159629,"tl":63858,"ltd":7838,"re":88777,"eq":95771,"sh":361.81,"inv":21,"pay":13909,"int":796,"capex":3861,"div":44864,"cash":46152},{"fy":"FY26","rev":267021,"cogs":159393,"sga":35230,"dep":5560,"ebit":66838,"ni":49454,"cfo":52094,"rec":67927,"ca":135705,"cl":60914,"ppe":13697,"ta":182372,"tl":73894,"ltd":9579,"re":99883,"eq":108478,"sh":361.81,"inv":29,"pay":14808,"int":1227,"capex":4037,"div":39437,"cash":46678,"oi":4402,"pbt":70013}]},"TMPV":{"name":"Tata Motors Passenger Vehicles (incl. JLR)","sector":"Automobiles","locked":true,"price":295.0,"asof":"2026-11-09","source":"TMPVL audited consolidated results FY26 (cars.tatamotors.com); price from 5paisa, 9 Nov 2026","years":[{"fy":"FY25","rev":366094,"cogs":221432,"sga":85205,"dep":21102,"ebit":28943,"ni":19394,"cfo":63102,"rec":13248,"ca":159811,"cl":166684,"ppe":90160,"ta":378642,"tl":255888,"ltd":74004,"re":115408,"eq":122754,"sh":368.0,"inv":47269,"pay":97368,"int":3901,"capex":38042,"div":2303,"cash":68033,"cfi":-47594,"oi":5437,"pbt":28650},{"fy":"FY26","rev":335582,"cogs":214082,"sga":87888,"dep":19784,"ebit":3829,"ni":-1377,"cfo":13041,"rec":12619,"ca":137857,"cl":164305,"ppe":91667,"ta":381922,"tl":263080,"ltd":81395,"re":111331,"eq":118842,"sh":368.5,"inv":50126,"pay":92780,"int":2827,"capex":36282,"div":2203,"cash":48269,"cfi":-24810,"oi":5787,"pbt":2519}]}}}''')
_pkg = types.ModuleType("eiis"); _pkg.__path__ = []; sys.modules["eiis"] = _pkg
for _n, _s in (("engine", _ENGINE), ("data", _DATA), ("extra", _EXTRA)):
    _m = types.ModuleType("eiis." + _n); _m.__package__ = "eiis"; sys.modules["eiis." + _n] = _m; setattr(_pkg, _n, _m)
    exec(compile(_s, "eiis/" + _n + ".py", "exec"), _m.__dict__)
E, D, X = _pkg.engine, _pkg.data, _pkg.extra
D.load_curated = lambda: CURATED["companies"]

def agent_summary(co, R, out, kill, RK, mos):
    sc = [o for o in out if o["score"] is not None]; best = sorted(sc, key=lambda o: -o["score"])[:3]
    low = [o for o in sorted(sc, key=lambda o: o["score"])[:3] if o["score"] < 70]
    s = f"{co['name']} scores {R['S']}/100 on the Earnings Integrity & Investability framework, which maps to **{R['verdict']}**. "
    s += "Strongest areas: " + "; ".join(f"{o['name']} ({o['score']})" for o in best) + ". "
    s += ("Main concerns: " + "; ".join(f"{o['name']} ({o['val']})" for o in low) + ". ") if low else "No metric falls below the Clear band. "
    if kill: s += "Kill-switch active: " + "; ".join(kill) + ". "
    if E.ok(mos): s += f"At the current price the base-case DCF margin of safety is {mos*100:.0f}%. "
    if RK: s += f"Market risk: volatility {E.pc(RK['vol'])}, maximum drawdown {E.pc(RK['mdd'])}. "
    return s + "Next step: read the documents listed above before committing capital."

AGENT_SYSTEM = ("You are the Equity Research Agent, an assistant for an equity research analyst. Answer only from the DATA block. "
 "Cite metric names when you use them. If something is not in the data, say so and name the document to check. Be concise and specific. "
 "Never present output as personalised investment advice.")

import html as _h, copy, datetime
st.set_page_config(page_title="Equity Research Agent", page_icon="📈", layout="wide", initial_sidebar_state="collapsed")
st.markdown("""<style>
.block-container{max-width:1180px;padding-top:1.2rem}
.hero h1{font-size:2.1rem;margin:0 0 .2rem 0}.hero p{opacity:.7;margin:0 0 .8rem 0}
.card{border:1px solid rgba(127,127,127,.28);background:rgba(127,127,127,.07);border-radius:14px;padding:16px 18px;height:100%}
.big{font-size:3rem;font-weight:700;line-height:1}.mu{opacity:.65;font-size:.85rem}
.pill{display:inline-block;font-size:.72rem;font-weight:700;padding:2px 10px;border-radius:99px;margin-left:6px;vertical-align:middle}
.bar{height:7px;background:rgba(127,127,127,.25);border-radius:5px;overflow:hidden;margin:8px 0 6px}.bar i{display:block;height:100%}
.pc{border:1px solid rgba(127,127,127,.28);border-radius:12px;padding:12px 14px;background:rgba(127,127,127,.05);height:100%}
.pc b{font-size:.82rem}.pc .n{font-size:1.7rem;font-weight:700}
.mc{border:1px solid rgba(127,127,127,.25);border-radius:12px;padding:12px 16px;margin:8px 0}
.mt{font-weight:650}.mr{opacity:.85;margin:2px 0 4px 0;font-size:.92rem}.mx{font-size:.9rem}
.ph{margin:22px 0 4px 0;font-size:1.05rem}
.kv{font-size:.9rem;margin:2px 0}
details summary{cursor:pointer;opacity:.6;font-size:.8rem}
</style>""", unsafe_allow_html=True)
GREEN, AMBER, RED, GREY = "#16a34a", "#d97706", "#dc2626", "#8b95a3"
esc = _h.escape
def sc_style(s): return ("n/a", GREY) if s is None else ("Clear", GREEN) if s >= 70 else ("Watch", AMBER) if s >= 40 else ("Flag", RED)
def pill(s):
    l, c_ = sc_style(s); return f"<span class='pill' style='background:{c_}22;color:{c_}'>{l}{'' if s is None else ' ' + str(s)}</span>"

NIFTY = [("Reliance Industries", "RELIANCE", "Energy"), ("Tata Consultancy Services", "TCS", "IT"), ("HDFC Bank", "HDFCBANK", "Banks"), ("Infosys", "INFY", "IT"),
 ("ICICI Bank", "ICICIBANK", "Banks"), ("Hindustan Unilever", "HINDUNILVR", "FMCG"), ("ITC", "ITC", "FMCG"), ("State Bank of India", "SBIN", "Banks"),
 ("Bharti Airtel", "BHARTIARTL", "Telecom"), ("Kotak Mahindra Bank", "KOTAKBANK", "Banks"), ("Larsen & Toubro", "LT", "Infra"), ("Axis Bank", "AXISBANK", "Banks"),
 ("Asian Paints", "ASIANPAINT", "Consumer"), ("Maruti Suzuki", "MARUTI", "Auto"), ("Sun Pharmaceutical", "SUNPHARMA", "Pharma"), ("Titan Company", "TITAN", "Consumer"),
 ("Bajaj Finance", "BAJFINANCE", "NBFC"), ("HCL Technologies", "HCLTECH", "IT"), ("Wipro", "WIPRO", "IT"), ("NTPC", "NTPC", "Power"), ("Power Grid", "POWERGRID", "Power"),
 ("UltraTech Cement", "ULTRACEMCO", "Cement"), ("Nestle India", "NESTLEIND", "FMCG"), ("Tata Steel", "TATASTEEL", "Metals"), ("Mahindra & Mahindra", "M&M", "Auto"),
 ("Adani Enterprises", "ADANIENT", "Infra"), ("Adani Ports", "ADANIPORTS", "Infra"), ("ONGC", "ONGC", "Energy"), ("Coal India", "COALINDIA", "Metals"), ("JSW Steel", "JSWSTEEL", "Metals"),
 ("Tech Mahindra", "TECHM", "IT"), ("Grasim Industries", "GRASIM", "Cement"), ("Hindalco", "HINDALCO", "Metals"), ("Dr Reddys Laboratories", "DRREDDY", "Pharma"), ("Cipla", "CIPLA", "Pharma"),
 ("Eicher Motors", "EICHERMOT", "Auto"), ("BPCL", "BPCL", "Energy"), ("Britannia Industries", "BRITANNIA", "FMCG"), ("Divis Laboratories", "DIVISLAB", "Pharma"),
 ("Hero MotoCorp", "HEROMOTOCO", "Auto"), ("Apollo Hospitals", "APOLLOHOSP", "Health"), ("Tata Consumer Products", "TATACONSUM", "FMCG"), ("IndusInd Bank", "INDUSINDBK", "Banks"),
 ("Bajaj Auto", "BAJAJ-AUTO", "Auto"), ("LTIMindtree", "LTIM", "IT"), ("Tata Motors Passenger Vehicles (TMPV)", "TMPV", "Auto"), ("Trent", "TRENT", "Consumer"), ("Shriram Finance", "SHRIRAMFIN", "NBFC")]
SECT = {s + ".NS": t for _, s, t in NIFTY}; POP = [(s + ".NS", n, "NSE") for n, s, _ in NIFTY]
VERIFIED = {"TCS.NS": "TCS", "TCS.BO": "TCS", "TMPV.NS": "TMPV"}

@st.cache_data(ttl=3600, show_spinner=False)
def yahoo_search(q):
    out_ = []
    try:
        import yfinance as yf; qs = yf.Search(q, max_results=15).quotes
    except Exception:
        try:
            import requests; qs = requests.get("https://query2.finance.yahoo.com/v1/finance/search", params={"q": q, "quotesCount": 15, "newsCount": 0}, headers={"User-Agent": "Mozilla/5.0"}, timeout=8).json().get("quotes", [])
        except Exception: qs = []
    for r in qs:
        s = r.get("symbol", "")
        if s.endswith((".NS", ".BO")): out_.append((s, r.get("shortname") or r.get("longname") or s, "NSE" if s.endswith(".NS") else "BSE"))
    return out_
def find(q):
    ql = q.strip().lower(); res = [o for o in POP if ql in o[1].lower() or ql in o[0].lower()]
    for o in yahoo_search(q.strip()):
        if o[0] not in [r[0] for r in res]: res.append(o)
    qu = q.strip().upper()
    if qu.endswith((".NS", ".BO")) and qu not in [r[0] for r in res]: res.insert(0, (qu, "Use ticker " + qu, "NSE" if qu.endswith(".NS") else "BSE"))
    elif not res and " " not in ql and ql.replace("-", "").replace("&", "").isalnum():
        for suf, ex in ((".NS", "NSE"), (".BO", "BSE")): res.append((qu + suf, "Try ticker " + qu + suf, ex))
    return res

@st.cache_data(ttl=3600, show_spinner=False)
def yahoo(t):
    import time
    for i in range(3):
        try: return D.load_yahoo(t)
        except Exception as e:
            if i == 2 or not any(k in str(e) for k in ("Too Many", "429", "Rate", "rate")): raise
            time.sleep(2 * (i + 1))
@st.cache_data(ttl=3600, show_spinner=False)
def hist(t): return D.load_history(t)

EXP = {"adg": ("compares how fast operating assets grew with how much profit was not backed by cash", "assets and accruals are rising together, which is where earnings manipulation tends to hide"),
 "fcl": ("shows how much of reported profit turns into operating cash", "profit is not converting to cash, so earnings may be flattered by accounting"),
 "css": ("checks whether core margins rise while net profit does not, or whether other income carries profit", "profit may be shifted between core and non-core lines or propped up by other income"),
 "sl": ("is profit that was not backed by cash, as a share of assets (Sloan ratio)", "high accruals tend to reverse and predict weaker future earnings"),
 "bm": ("combines eight accounting signals into one manipulation score (Beneish M)", "the pattern resembles past manipulators, so test the profits before trusting them"),
 "pf": ("counts nine pass/fail tests of year-on-year improvement (Piotroski)", "fundamentals weakened on several fronts"),
 "esi": ("measures how stable operating margin and cash conversion have been", "earnings are erratic and deserve a lower valuation"),
 "rem": ("detects earnings managed through real activity, using peer regressions", "real activity looks managed"),
 "rpls": ("tracks money flowing to related parties, a classic leakage route", "cash may be leaking to related parties; read the notes closely"),
 "cdf": ("checks whether net worth changes match profit, dividends and new equity, and whether debt fell without earnings support", "debt reduction may be cosmetic or equity changes unexplained"),
 "rrs": ("tests whether revenue growth is backed by cash rather than receivables", "revenue may be booked faster than it is collected"),
 "mad": ("runs a Benford first-digit test on statement numbers", "the digit pattern is unusual (low power on small data)"),
 "gqr": ("asks whether new investment earns more than the cost of capital", "growth is not earning its cost of capital"),
 "caq": ("scores return spread, free-cash quality, reinvestment yield and payout discipline", "capital is not being allocated well"),
 "pgg": ("compares growth implied by the share price with growth the company can fund itself", "the price assumes growth the business may not sustain"),
 "prs": ("compares the company with peers on returns, margins, cash conversion and leverage", "it trails its peers"),
 "dci": ("counts how many distress models (Altman, Springate, Zmijewski) signal danger", "several models agree the balance sheet is stressed"),
 "dps": ("checks whether dividends are covered by free cash flow and debt is serviceable", "dividends are not comfortably covered"),
 "gri": ("counts governance red flags such as audit opinion, pledges and penalties", "governance concerns exist")}
def explain(o):
    m, w = EXP[o["id"]]; s = o["score"]
    t = "Not scored yet: " + o["val"] + "." if s is None else "No concern: this reads healthy." if s >= 70 else ("Worth a closer look: " if s >= 40 else "Concern: ") + w + "."
    return f"<b>What it is:</b> this {m}. <b>Reading:</b> {t}"
def mcard(o):
    return (f"<div class='mc'><div class='mt'>{esc(o['name'])}{pill(o['score'])}</div><div class='mr'>{esc(str(o['val']))}</div><div class='mx'>{explain(o)}</div>"
            f"<details><summary>Formula</summary><div class='mx'>{esc(o['note'])}</div></details></div>")

LAY = dict(height=330, margin=dict(t=45, b=10, l=10, r=10), legend=dict(orientation="h", y=-.15))

def top_section(co, ticker, price, R, kill, out, summary, docs, note=None):
    Y = co["years"]; c = Y[-1]; mcap = price * (c.get("sh") or 0); vcol = [RED, AMBER, AMBER, GREEN][R["rk"]]
    h1, h2, h3 = st.columns([1.5, 1, 1.5])
    h1.markdown(f"<div class='card'><div class='mu'>{esc(str(co.get('sector','')))} · {esc(ticker)}</div><div style='font-size:1.5rem;font-weight:700'>{esc(co['name'])}</div>"
                f"<div class='kv'>Price <b>{price:,.2f}</b> · Market cap <b>{mcap:,.0f} Cr</b></div><div class='mu'>Statements {esc(Y[0]['fy'])}–{esc(Y[-1]['fy'])} · as of {esc(str(co['asof']))}</div></div>", unsafe_allow_html=True)
    h2.markdown(f"<div class='card'><div class='mu'>Overall score</div><div class='big' style='color:{vcol}'>{R['S'] if R['S'] is not None else '–'}</div><div class='bar'><i style='width:{R['S'] or 0}%;background:{vcol}'></i></div><div class='mu'>{R['cov']*100:.0f}% of metrics had data</div></div>", unsafe_allow_html=True)
    h3.markdown(f"<div class='card'><div class='mu'>Verdict</div><div style='font-size:2rem;font-weight:700;color:{vcol}'>{R['verdict']}</div><div class='mu'>{esc('; '.join(kill) if kill else '; '.join(R['why']) or 'Based on the six pillars below')}</div></div>", unsafe_allow_html=True)
    if note: st.info(note)
    for w_ in co.get("warnings", []): st.caption("⚠ " + w_)
    sc = sorted([o for o in out if o["score"] is not None], key=lambda o: o["score"]); low = [o for o in sc if o["score"] < 70][:3]; high = sc[::-1][:3]
    st.markdown("#### In plain English"); st.info(summary)
    g1, g2, g3 = st.columns(3)
    g1.markdown("**What looks good**")
    for o in high: g1.markdown(f"- {o['name']}: {o['val']}")
    g2.markdown("**What to watch**")
    for o in low: g2.markdown(f"- {o['name']}: {o['val']}")
    if not low: g2.markdown("- Nothing below the Clear band")
    g3.markdown("**Check these documents first**")
    for d_ in docs: g3.markdown(f"- {d_}")
    if not docs: g3.markdown("- Move on to valuation work")
    for col_, (pn, w_, s_) in zip(st.columns(len(R["ps"])), R["ps"]):
        ps_ = [o for o in out if o["pil"] == pn and o["score"] is not None]; wk = min(ps_, key=lambda o: o["score"])["name"] if ps_ else "no data yet"; c_ = sc_style(None if s_ is None else round(s_))[1]
        col_.markdown(f"<div class='pc'><b>{esc(pn)}</b><div class='n' style='color:{c_}'>{'–' if s_ is None else round(s_)}</div><div class='bar'><i style='width:{s_ or 0}%;background:{c_}'></i></div><div class='mu'>Weakest: {esc(wk)}</div></div>", unsafe_allow_html=True)

def risk_tab(RK, B):
    if RK is None: st.info("Market-risk metrics need price history from Yahoo Finance, which was not available for this company.")
    else:
        k = st.columns(5); k[0].metric("Volatility", E.pc(RK["vol"])); k[1].metric("Beta", E.fx(RK["beta"])); k[2].metric("Worst fall", E.pc(RK["mdd"])); k[3].metric("12-month return", E.pc(RK["ret12"])); k[4].metric("In 52-week range", E.pc(RK["pos52"]))
        r1, r2 = st.columns(2)
        f = go.Figure(go.Scatter(x=RK["dd"].index, y=RK["dd"] * 100, fill="tozeroy", line_color=RED)); f.update_layout(title="Fall from peak %", **LAY); r1.plotly_chart(f, width="stretch")
        n1 = RK["close"] / RK["close"].iloc[0] * 100; f = go.Figure(go.Scatter(x=n1.index, y=n1, name="Stock"))
        if B is not None:
            bb = X._clean(B)["Close"].dropna(); bb = bb[bb.index >= n1.index[0]]; f.add_trace(go.Scatter(x=bb.index, y=bb / bb.iloc[0] * 100, name="Benchmark"))
        f.update_layout(title="Stock vs benchmark (start = 100)", **LAY); r2.plotly_chart(f, width="stretch")
        st.caption(f"Sharpe {E.fx(RK['sharpe'])} · Sortino {E.fx(RK['sortino'])} · one-day 95% VaR {E.pc(RK['var95'])} · 6-month return {E.pc(RK['ret6'])} · vs 200-day average {E.pc(RK['dma'])} · market-risk score {RK['score']:.0f}/100")

def agent_tab(ctx, ticker):
    try: akey = st.secrets.get("ANTHROPIC_API_KEY", "")
    except Exception: akey = ""
    if not akey:
        st.info("To chat with the agent, add an Anthropic API key in Manage app > Settings > Secrets: ANTHROPIC_API_KEY = \"your-key\". Without a key, copy the prompt below into any AI assistant together with the annual report.")
        st.code(ctx + "\n\nRead the notes to accounts, auditor's report and CARO. Quote the note and page for each flag, build a thesis, flag contradictions, and rank the alerts.", language=None)
    else:
        import anthropic
        hk = "chat_" + ticker; hs = st.session_state.setdefault(hk, [])
        for mg in hs: st.chat_message(mg["role"]).write(mg["content"])
        qq = st.chat_input("Ask about this company, for example: what should I check first?")
        if qq:
            hs.append({"role": "user", "content": qq}); st.chat_message("user").write(qq)
            try:
                resp = anthropic.Anthropic(api_key=akey).messages.create(model=st.secrets.get("ANTHROPIC_MODEL", "claude-sonnet-5-5"), max_tokens=1200, system=AGENT_SYSTEM + "\n\nDATA:\n" + ctx, messages=hs)
                ans = "".join(b.text for b in resp.content if getattr(b, "type", "text") == "text")
            except Exception as e: ans = f"Agent error: {e}"
            hs.append({"role": "assistant", "content": ans}); st.chat_message("assistant").write(ans)

# ------------------------------------------------ banks, NBFCs and other financial companies
@st.cache_data(ttl=3600, show_spinner=False)
def meta(t):
    try:
        import yfinance as yf; i = yf.Ticker(t).info or {}
    except Exception: i = {}
    return {"summary": i.get("longBusinessSummary", ""), "sector": i.get("sector", "") or "", "industry": i.get("industry", "") or "", "name": i.get("longName") or i.get("shortName") or t}
def about(t): return meta(t)["summary"]
def is_fin(t): return SECT.get(t) in ("Banks", "NBFC") or "financial" in meta(t)["sector"].lower()
FMAP = {"rev": ("is", ["Total Revenue", "Operating Revenue"]), "nii": ("is", ["Net Interest Income"]), "ii": ("is", ["Interest Income"]), "ie": ("is", ["Interest Expense"]),
 "nonii": ("is", ["Non Interest Income", "Total Non Interest Income"]), "opex": ("is", ["Non Interest Expense", "Operating Expense", "Total Operating Expenses"]),
 "prov": ("is", ["Provision For Credit Losses", "Credit Losses Provision", "Provision For Loan Lease And Other Losses"]), "pbt": ("is", ["Pretax Income"]),
 "ni": ("is", ["Net Income", "Net Income Common Stockholders"]), "ta": ("bs", ["Total Assets"]), "tl": ("bs", ["Total Liabilities Net Minority Interest"]),
 "eq": ("bs", ["Stockholders Equity", "Common Stock Equity"]), "loans": ("bs", ["Net Loan", "Gross Loan", "Loans", "Net Loans"]), "dep": ("bs", ["Total Deposits", "Deposits", "Customer Deposits"]),
 "sh": ("bs", ["Ordinary Shares Number", "Share Issued"]), "div": ("cf", ["Cash Dividends Paid", "Common Stock Dividend Paid"])}
FNAMES = {"nii": "net interest income", "opex": "operating expenses", "prov": "provisions", "loans": "loans", "dep": "deposits", "div": "dividends", "pbt": "pre-tax profit"}
@st.cache_data(ttl=3600, show_spinner=False)
def yahoo_fin(t):
    import yfinance as yf
    tk = yf.Ticker(t); fr = {"is": tk.financials, "bs": tk.balance_sheet, "cf": tk.cashflow}
    for k in ("is", "bs"):
        if fr[k] is None or fr[k].empty: raise ValueError(f"No {k} statement returned for {t}. Yahoo may be rate-limiting; retry in a minute.")
    cols = sorted(set(fr["is"].columns) & set(fr["bs"].columns))[-4:]
    if len(cols) < 2: raise ValueError("Fewer than two annual periods returned.")
    years = []
    for col in cols:
        row = {"fy": "FY" + str(col.year)[-2:]}
        for k, (s_, names) in FMAP.items():
            d_ = fr[s_]; v = D._pick(d_, names, col) if d_ is not None and not d_.empty and col in d_.columns else None
            row[k] = None if v is None else round((abs(v) if k in ("ie", "div") else v) / D.CR, 4)
        if row["nii"] is None and row["ii"] is not None and row["ie"] is not None: row["nii"] = round(row["ii"] - row["ie"], 4)
        years.append(row)
    mt = meta(t); price = None
    try: price = tk.fast_info.get("last_price")
    except Exception: pass
    c = years[-1]; miss = [FNAMES[k] for k in FNAMES if c.get(k) is None]
    return {"name": mt["name"], "sector": (mt["industry"] or mt["sector"] or "Financial Services"), "price": round(float(price or 0), 2), "asof": datetime.date.today().isoformat(),
            "source": "Yahoo Finance (yfinance), annual statements in crore", "years": years,
            "warnings": ["Not available from Yahoo for this company: " + ", ".join(miss) + ". Related metrics show n/a."] if miss else []}

FPW = {"Asset quality": .25, "Capital & liquidity": .15, "Profitability": .25, "Growth": .10, "Valuation": .15, "Stability & market risk": .10}
FDOC = {"gnpa": "Annual report: asset quality and NPA disclosures", "nnpa": "Annual report: asset quality and NPA disclosures", "pcr": "Investor presentation: provision coverage", "cc": "Annual report: provisions and credit cost",
 "pbur": "Profit and loss account: provisions", "ea": "Balance sheet and capital adequacy note", "car": "Basel III capital adequacy disclosure", "cd": "Balance sheet: loans and deposits", "casa": "Investor presentation: deposit mix",
 "roa": "Five-year financial summary", "roe": "Five-year financial summary", "nim": "Investor presentation: margin trends", "c2i": "Profit and loss account: operating expenses", "lg": "Segment and loan-book note", "dg": "Deposit note",
 "nig": "Net interest income note", "pg": "Profit and loss account", "sgb": "Dividend and capital note", "jpb": "Latest investor presentation and guidance", "pe": "Latest investor presentation", "dy": "Dividend history",
 "exr": "Five-year financial summary", "cv": "Five-year financial summary", "mrisk": "Price history"}
EXP.update({"gnpa": ("is the share of loans that borrowers have stopped repaying", "bad loans are high, which will force future provisions"), "nnpa": ("is bad loans after provisions already set aside", "unprovided bad loans can eat into capital"),
 "pcr": ("is the share of bad loans already covered by provisions", "coverage is thin, so new losses would hit profit directly"), "cc": ("is the yearly cost of bad loans relative to the loan book", "credit losses are heavy"),
 "pbur": ("is the share of pre-provision profit consumed by provisions", "provisions are eating a large share of operating profit"), "ea": ("is equity as a share of assets, a simple leverage cushion", "the equity cushion is thin for the size of the balance sheet"),
 "car": ("is regulatory capital relative to risk-weighted assets", "capital is close to regulatory minimums"), "cd": ("is loans as a share of deposits", "lending is stretched against the deposit base"),
 "casa": ("is the share of cheap current and savings deposits", "funding is costly, which squeezes margins"), "roa": ("is profit per rupee of assets", "returns on assets are weak"), "roe": ("is profit per rupee of equity", "returns on equity are below what investors need"),
 "nim": ("is net interest income relative to assets, a margin proxy", "lending margins are thin"), "c2i": ("is operating cost as a share of income", "the cost base is heavy"), "lg": ("is the growth of the loan book", "loan growth is slow"),
 "dg": ("is the growth of deposits", "deposit growth is slow, which can limit lending"), "nig": ("is the growth of net interest income", "core income growth is weak"), "pg": ("is profit growth", "profit growth has stalled"),
 "sgb": ("is the growth the bank can fund from retained profit", "internal growth capacity is low"), "jpb": ("compares the actual price-to-book with the level justified by ROE, growth and cost of equity", "the price is above what returns justify"),
 "pe": ("is the price paid for each rupee of earnings", "the stock is expensive on earnings"), "dy": ("is the cash dividend as a share of price", "the income yield is low"), "exr": ("is ROE minus the cost of equity, the value created for shareholders", "returns do not cover the cost of equity"),
 "cv": ("measures how stable ROA has been across years", "earnings have been volatile"), "mrisk": ("summarises volatility, drawdown, beta and Sharpe from price history", "the share price has been risky")})
def fin_calc(co, m, A, RK):
    Y = co["years"]; c = Y[-1]; p = Y[-2]; mp = co.get("price") or 0; nan = float("nan"); out = []; ok_ = E.ok
    v = lambda y, k: nan if y.get(k) is None else y[k]
    d = lambda a, b: a / b if ok_(a) and ok_(b) and b else nan
    av = lambda k: (v(c, k) + v(p, k)) / 2 if ok_(v(c, k)) and ok_(v(p, k)) else v(c, k)
    def add(i, pil, name, val, score, note): out.append(dict(id=i, pil=pil, name=name, val=val, score=None if not ok_(score) else round(score), note=note))
    AQ, CL, PR, GR, VA, ST_ = list(FPW); manual = lambda k: m.get(k); need = "enter from the annual report (Settings)"
    for k, nm, g, b, u, nt in [("gnpa", "Gross NPA ratio", 2, 5, "%", "Bad loans / gross loans"), ("nnpa", "Net NPA ratio", .6, 2, "%", "Bad loans after provisions"), ("pcr", "Provision coverage", 75, 55, "%", "Provisions / gross NPAs")]:
        x = manual(k); add(k, AQ, nm, f"{x}{u}" if x is not None else need, E.cl(x, g, b) if x is not None else None, nt)
    cc = manual("cc") / 100 if manual("cc") is not None else (d(v(c, "prov"), av("loans")) if ok_(v(c, "prov")) and ok_(av("loans")) else d(v(c, "prov"), av("ta")))
    add("cc", AQ, "Credit cost", E.pc(cc) if ok_(cc) else "n/a (no provision data)", E.cl(cc, .005, .02), "Provisions / average loans (or assets if loans missing), or your input")
    ppop = v(c, "pbt") + v(c, "prov") if ok_(v(c, "pbt")) and ok_(v(c, "prov")) else nan; pb_ = d(v(c, "prov"), ppop)
    add("pbur", AQ, "Provisions share of pre-provision profit", E.pc(pb_) if ok_(pb_) else "n/a", E.cl(pb_, .2, .5), "Provisions / (pre-tax profit + provisions)")
    ea = d(v(c, "eq"), v(c, "ta")); add("ea", CL, "Equity to assets", E.pc(ea), E.cl(ea, .10, .06), "Equity / total assets")
    x = manual("car"); add("car", CL, "Capital adequacy ratio", f"{x}%" if x is not None else need, E.cl(x, 17, 12) if x is not None else None, "Regulatory capital / risk-weighted assets")
    cd = d(v(c, "loans"), v(c, "dep")); add("cd", CL, "Credit-deposit ratio", E.pc(cd) if ok_(cd) else "n/a (no loans or deposits data)", E.cl(cd, .85, 1.0), "Loans / deposits")
    x = manual("casa"); add("casa", CL, "CASA ratio", f"{x}%" if x is not None else need, E.cl(x, 40, 25) if x is not None else None, "Current and savings deposits / total deposits")
    roa = d(v(c, "ni"), av("ta")); roe = d(v(c, "ni"), av("eq"))
    add("roa", PR, "Return on assets", E.pc(roa), E.cl(roa, .012, .004), "Net profit / average assets"); add("roe", PR, "Return on equity", E.pc(roe), E.cl(roe, .15, .08), "Net profit / average equity")
    nim = manual("nim") / 100 if manual("nim") is not None else d(v(c, "nii"), av("ta"))
    add("nim", PR, "Net interest margin" + ("" if manual("nim") is not None else " (proxy)"), E.pc(nim) if ok_(nim) else "n/a", E.cl(nim, .03, .015), "Net interest income / average assets, or your input")
    c2i = manual("cti") / 100 if manual("cti") is not None else (d(v(c, "opex"), v(c, "nii") + v(c, "nonii")) if ok_(v(c, "nii")) and ok_(v(c, "nonii")) else nan)
    add("c2i", PR, "Cost-to-income ratio", E.pc(c2i) if ok_(c2i) else "n/a", E.cl(c2i, .45, .65), "Operating expenses / (net interest income + other income), or your input")
    gr = lambda k: d(v(c, k), v(p, k)) - 1
    for i, nm, k, g, b in [("lg", "Loan growth", "loans", .15, .05), ("dg", "Deposit growth", "dep", .12, .04), ("nig", "Net interest income growth", "nii", .12, .03), ("pg", "Profit growth", "ni", .15, 0)]:
        x = gr(k); add(i, GR, nm, E.pc(x) if ok_(x) else "n/a", E.cl(x, g, b), "Latest year vs prior year")
    pay = d(v(c, "div"), v(c, "ni")); sgb = roe * (1 - pay) if ok_(roe) and ok_(pay) else (roe if ok_(roe) else nan)
    add("sgb", GR, "Sustainable growth", E.pc(sgb), E.cl(sgb, .10, .04), "ROE × retention")
    bv = d(v(c, "eq"), v(c, "sh")); eps = d(v(c, "ni"), v(c, "sh")); pbv = d(mp, bv) if mp else nan; pe = d(mp, eps) if mp and ok_(eps) and eps > 0 else nan
    g_ = min(sgb, .10) if ok_(sgb) and sgb > 0 else nan; jpb = (roe - g_) / (A["ke"] - g_) if ok_(roe) and ok_(g_) and A["ke"] > g_ + .005 else nan; mos = (jpb - pbv) / jpb if ok_(jpb) and ok_(pbv) and jpb > 0 else nan
    add("jpb", VA, "P/B vs justified P/B", f"P/B {E.fx(pbv)} vs justified {E.fx(jpb)}" if ok_(jpb) and ok_(pbv) else "n/a (needs price and positive ROE)", E.cl(mos, .2, -.3), "Justified P/B = (ROE − g) / (cost of equity − g), with g capped at 10%")
    add("pe", VA, "P/E", E.fx(pe, 1) if ok_(pe) else "n/a", E.cl(pe, 12, 25), "Price / EPS")
    dy = d(v(c, "div"), mp * v(c, "sh")) if mp else nan; add("dy", VA, "Dividend yield", E.pc(dy) if ok_(dy) else "n/a", E.cl(dy, .02, 0), "Dividends / market cap")
    ex = roe - A["ke"] if ok_(roe) else nan; add("exr", VA, "ROE minus cost of equity", E.pc(ex), E.cl(ex, .04, -.02), "Value created over your required return")
    if len(Y) >= 3:
        r_ = [d(v(y, "ni"), v(y, "ta")) for y in Y]; cv = E.sd(r_) / abs(sum(r_) / len(r_)) if all(ok_(x) for x in r_) else nan; add("cv", ST_, "ROA stability", f"CV {E.fx(cv)} over {len(Y)} years", E.cl(cv, .15, .5), "Variation of ROA across years")
    else: add("cv", ST_, "ROA stability", "needs 3+ years", None, "Variation of ROA across years")
    add("mrisk", ST_, "Market-risk score", f"{RK['score']:.0f}/100 (volatility {E.pc(RK['vol'])}, worst fall {E.pc(RK['mdd'])})" if RK else "no price history", RK["score"] if RK else None, "Volatility, drawdown, beta and Sharpe (higher is safer)")
    kill = ([f"Gross NPA of {m['gnpa']}% is above 6%"] if (m.get("gnpa") or 0) > 6 else []) + ([f"Capital adequacy of {m['car']}% is near the regulatory minimum"] if m.get("car") is not None and m["car"] < 11.5 else [])
    return out, kill, dict(roe=roe, roa=roa, pbv=pbv, jpb=jpb, g=g_, pe=pe, bv=bv)
def fin_eiis(out, kill):
    ps = [(k, w, E.avg([o["score"] for o in out if o["pil"] == k])) for k, w in FPW.items()]; av_ = [x for x in ps if x[2] is not None]
    S = round(sum(w * s for _, w, s in av_) / sum(w for _, w, _ in av_)) if av_ else None; cov = sum(o["score"] is not None for o in out) / len(out)
    rk = 3 if (S or 0) >= 70 else 2 if (S or 0) >= 55 else 1 if (S or 0) >= 40 else 0; why = []
    if kill and rk > 1: rk = 1; why.append("capped by a regulatory red flag")
    if cov < .5 and rk > 1: rk = 1; why.append("capped: under half the metrics have data")
    if rk > 2 and any(o["id"] in ("gnpa", "nnpa") and o["score"] is None for o in out): rk = 2; why.append("capped at Hold until gross and net NPA figures are entered")
    return dict(ps=ps, S=S, cov=cov, rk=rk, why=why, verdict=["Avoid", "Investigate", "Hold", "Accumulate"][rk])

def run_bank(ticker, A, rf, bench, bm):
    try:
        with st.spinner("Fetching bank and NBFC statements from open sources..."): co = yahoo_fin(ticker)
    except Exception as e:
        st.error(f"Could not load data for {ticker}: {e}"); st.info("Try again in a minute, or try the .BO or .NS version of the ticker."); st.stop()
    price = st.number_input("Share price (edit to test a different price)", 0.0, 1e7, float(co["price"]), key="px:" + ticker); co = {**co, "price": price}; RK = B = None
    try:
        H = hist(ticker)
        try: B = hist(bench)
        except Exception: pass
        if len(H) > 120: RK = X.risk_metrics(H, B, rf)
    except Exception: pass
    try: out, kill, kp = fin_calc(co, bm, A, RK); R = fin_eiis(out, kill)
    except Exception as e: st.error(f"The statements returned for {ticker} are incomplete ({type(e).__name__}: {e})."); st.dataframe(pd.DataFrame(co["years"]).set_index("fy").T); st.stop()
    sc = sorted([o for o in out if o["score"] is not None], key=lambda o: o["score"]); low = [o for o in sc if o["score"] < 70][:3]; high = sc[::-1][:3]
    s = f"{co['name']} scores {R['S']}/100 on the bank and NBFC framework, which maps to **{R['verdict']}**. Strongest areas: " + "; ".join(f"{o['name']} ({o['score']})" for o in high) + ". "
    s += ("Main concerns: " + "; ".join(f"{o['name']} ({o['val']})" for o in low) + ". ") if low else "No metric falls below the Clear band. "
    if kill: s += "Red flag: " + "; ".join(kill) + ". "
    if E.ok(kp["jpb"]) and E.ok(kp["pbv"]): s += f"The stock trades at {E.fx(kp['pbv'])} times book against a justified {E.fx(kp['jpb'])}. "
    docs = list(dict.fromkeys([FDOC.get(o["id"], "Annual report") for o in low]))[:4] or ["Annual report asset-quality section"]
    top_section(co, ticker, price, R, kill, out, s + "Next step: read the documents listed here before committing capital.", docs,
                note="Bank, NBFC and financial-company mode. Banks earn from lending, so margins, current ratio and the manipulation and distress models used for other companies do not apply. NPAs, capital adequacy, CASA and coverage are not in Yahoo data: enter them in Settings (above) to complete the asset-quality and capital scores.")
    tb = st.tabs(["Metrics explained", "Financial trends", "Valuation", "Market risk", "Ask the agent", "Data"]); Y = co["years"]; x = [y["fy"] for y in Y]
    with tb[0]:
        for pn, w_, s_ in R["ps"]:
            st.markdown(f"<div class='ph'><b>{esc(pn)}</b> <span class='mu'>weight {int(w_*100)}%</span>{pill(None if s_ is None else round(s_))}</div>", unsafe_allow_html=True)
            for o in [o for o in out if o["pil"] == pn]: st.markdown(mcard(o), unsafe_allow_html=True)
    with tb[1]:
        t1, t2 = st.columns(2); ppops = [(y["pbt"] + y["prov"]) if y.get("pbt") is not None and y.get("prov") is not None else None for y in Y]
        f = go.Figure([go.Bar(x=x, y=[y.get("nii") for y in Y], name="Net interest income"), go.Bar(x=x, y=ppops, name="Pre-provision profit"), go.Bar(x=x, y=[y.get("ni") for y in Y], name="Net profit")]); f.update_layout(barmode="group", title="Income and profit (crore)", **LAY); t1.plotly_chart(f, width="stretch")
        f = go.Figure([go.Scatter(x=x, y=[E.dv(y["ni"], y["ta"]) * 100 if y.get("ni") is not None and y.get("ta") else None for y in Y], name="ROA %", mode="lines+markers"), go.Scatter(x=x, y=[E.dv(y["ni"], y["eq"]) * 100 if y.get("ni") is not None and y.get("eq") else None for y in Y], name="ROE %", mode="lines+markers", yaxis="y2")]); f.update_layout(title="ROA (left) and ROE (right)", yaxis2=dict(overlaying="y", side="right"), **LAY); t2.plotly_chart(f, width="stretch")
        if any(y.get("loans") is not None for y in Y):
            f = go.Figure([go.Bar(x=x, y=[y.get("loans") for y in Y], name="Loans"), go.Bar(x=x, y=[y.get("dep") for y in Y], name="Deposits")]); f.update_layout(barmode="group", title="Loans and deposits (crore)", **LAY); t1.plotly_chart(f, width="stretch")
        f = go.Figure(go.Scatter(x=x, y=[E.dv(y["eq"], y["ta"]) * 100 if y.get("eq") is not None and y.get("ta") else None for y in Y], mode="lines+markers", name="Equity / assets %")); f.update_layout(title="Equity cushion: equity as % of assets", **LAY); t2.plotly_chart(f, width="stretch")
    with tb[2]:
        roe, g0 = kp["roe"], kp["g"]
        if E.ok(roe):
            kes = [.10, .11, .12, .13, .14, .15, .16]; gs = [.04, .05, .06, .07, .08, .09, .10]
            z = [[(roe - g) / (k - g) if k > g + .005 else float("nan") for g in gs] for k in kes]
            f = go.Figure(go.Heatmap(z=z, x=[f"{g*100:.0f}%" for g in gs], y=[f"{k*100:.0f}%" for k in kes], colorscale="RdYlGn", text=[[f"{v:.1f}" for v in r] for r in z], texttemplate="%{text}")); f.update_layout(title=f"Justified P/B at ROE of {roe*100:.1f}%: cost of equity (rows) vs growth (columns)", **LAY); st.plotly_chart(f, width="stretch")
            if E.ok(kp["pbv"]) and kp["pbv"] != 1:
                ig = (kp["pbv"] * A["ke"] - roe) / (kp["pbv"] - 1); st.write(f"At a P/B of **{kp['pbv']:.2f}** the market is pricing long-run growth of about **{ig*100:.1f}%**, against sustainable growth of {E.pc(kp['g'])}.")
        else: st.info("Valuation needs a positive return on equity and a share price.")
    with tb[3]: risk_tab(RK, B)
    with tb[4]:
        ctx = f"Company: {co['name']} ({ticker}), bank/NBFC mode. Score {R['S']}/100, verdict {R['verdict']}.\n" + "\n".join(f"- {o['name']}: {o['val']}" + (f" (score {o['score']})" if o["score"] is not None else "") for o in out) + f"\nSource: {co['source']}. Warnings: {co.get('warnings', [])}"
        agent_tab(ctx, ticker)
    with tb[5]:
        ab = about(ticker)
        if ab: st.markdown("**About the business**"); st.write(ab)
        st.dataframe(pd.DataFrame(Y).set_index("fy").T, width="stretch")
        st.download_button("Download company JSON", json.dumps({"name": co["name"], "sector": co.get("sector"), "price": price, "asof": co["asof"], "source": co["source"], "years": Y}, indent=1), f"{ticker}.json")
        st.caption(f"Source: {co['source']}. Verify key lines against NSE/BSE filings and the annual report. This is a screening aid, not investment advice.")
    st.stop()

# ------------------------------------------------ search
st.markdown("<div class='hero'><h1>Equity Research Agent</h1><p>Search any NSE or BSE company. We fetch the data, score it on 19 integrity, value and risk metrics, and explain each result in plain English.</p></div>", unsafe_allow_html=True)
s1, s2 = st.columns(2)
q = s1.text_input("Search by company name or ticker", placeholder="e.g. Infosys, HDFC Bank, Reliance, Tata Motors, 500325")
opts = find(q) if len(q.strip()) >= 2 else POP
qp = st.query_params.get("t") or "TCS.NS"; idx = next((i for i, o in enumerate(opts) if o[0] == qp), 0)
if not opts: st.warning("No match found. Try the full ticker, for example INFY.NS (NSE) or 500325.BO (BSE)."); st.stop()
pick = s2.selectbox("Choose the company to analyse", opts, index=idx, format_func=lambda o: f"{o[1]}  ·  {o[0]}  ·  {o[2]}")
ticker = pick[0]; st.query_params["t"] = ticker

with st.expander("Settings: assumptions, analyst inputs, data options"):
    a1, a2, a3, a4, a5 = st.columns(5)
    A = dict(ke=a1.number_input("Cost of equity %", 5.0, 25.0, 12.0)/100, kd=a2.number_input("Cost of debt %", 3.0, 20.0, 8.0)/100, tx=a3.number_input("Tax rate %", 0.0, 40.0, 25.0)/100, gt=a4.number_input("Terminal growth %", 0.0, 8.0, 5.0)/100)
    rf = a5.number_input("Risk-free rate %", 0.0, 15.0, 7.0)/100; bench = st.text_input("Benchmark index", "^NSEI")
    use_ver = st.checkbox("Use verified filing data when available (TCS, TMPV)", True); up = st.file_uploader("Or upload a company JSON (overrides everything)", type="json")
    st.markdown("**Analyst inputs from the annual report** (scores stay n/a until entered)")
    b1, b2, b3, b4, b5 = st.columns(5)
    m = {"rpa": b1.number_input("Related-party advances / revenue %", 0.0, 500.0, None), "rpl": b2.number_input("Related-party loans / net worth %", 0.0, 500.0, None), "aud": b3.selectbox("Audit opinion", ["Clean", "Qualified", "Adverse", "Disclaimer"]),
         "pl": b4.number_input("Promoter pledge %", 0.0, 100.0, 0.0), "ct": b5.number_input("Contingent liabilities / net worth %", 0.0, 500.0, 0.0)}
    c1_, c2_, c3_, c4_, c5_ = st.columns(5)
    m.update(ad=c1_.checkbox("Auditor change"), ceo=c2_.checkbox("CEO duality"), pen=c3_.checkbox("Director penalty"), pp=c4_.checkbox("Promoter-loan pledges"), rv=c5_.checkbox("Governance reviewed"))
    st.markdown("**Bank and NBFC inputs** (used only for banks and financial companies; not available from Yahoo)")
    f1, f2, f3, f4 = st.columns(4); f5, f6, f7, f8 = st.columns(4)
    bm = {"gnpa": f1.number_input("Gross NPA %", 0.0, 100.0, None), "nnpa": f2.number_input("Net NPA %", 0.0, 100.0, None), "pcr": f3.number_input("Provision coverage %", 0.0, 200.0, None), "car": f4.number_input("Capital adequacy %", 0.0, 100.0, None),
          "casa": f5.number_input("CASA %", 0.0, 100.0, None), "nim": f6.number_input("Net interest margin %", 0.0, 20.0, None), "cc": f7.number_input("Credit cost %", 0.0, 20.0, None), "cti": f8.number_input("Cost-to-income %", 0.0, 200.0, None)}
    extra_peers = st.text_input("Extra peer tickers (comma separated)", "")

if not up and ticker not in VERIFIED and is_fin(ticker): run_bank(ticker, A, rf, bench, bm)

# ------------------------------------------------ load
try:
    with st.spinner("Fetching data from open sources and running the analysis..."):
        if up: j = json.load(up); co = j if "years" in j else {"name": j.get("company", "Uploaded"), "sector": "n/a", "price": j.get("price", 0), "asof": j.get("asof", "n/a"), "source": "upload", "years": [dict(fy="prior", **j["p"]), dict(fy="current", **j["c"])]}
        elif ticker in VERIFIED and use_ver:
            co = copy.deepcopy(D.load_curated()[VERIFIED[ticker]])
            try:
                import yfinance as yf; lp = yf.Ticker(ticker).fast_info.get("last_price")
                if lp: co["price"], co["asof"], co["source"] = round(float(lp), 2), datetime.date.today().isoformat(), co["source"] + "; live price from Yahoo Finance"
            except Exception: pass
        else: co = yahoo(ticker)
except Exception as e:
    st.error(f"Could not load data for {ticker}: {e}"); st.info("Yahoo may be rate-limiting this server, or the company has no statements. Wait a minute and retry, try the .BO or .NS version, or upload a JSON in Settings. TCS and TMPV always work because their verified data is bundled."); st.stop()
price = co.get("price") or 0
if st.query_params.get("p") is None: pass
price = st.number_input("Share price (edit to test a different price)", 0.0, 1e7, float(price), key="px:" + ticker); co = {**co, "price": price}
Y = co["years"]; c = Y[-1]; mcap = price * c["sh"]; ys = pd.DataFrame(E.year_series(Y))
RK = None; B = None
try:
    H = hist(ticker)
    try: B = hist(bench)
    except Exception: pass
    if len(H) > 120: RK = X.risk_metrics(H, B, rf)
except Exception: pass
try:
    adv = X.advanced(co, A, rf); dcf0, imp0, b00 = E.reverse_dcf(co, A); eps0 = E.dv(c["ni"], c["sh"]); pe0 = E.dv(price, eps0) if price and eps0 > 0 else float("nan")
    mos0 = (dcf0(.08) - price) / dcf0(.08) if b00 > 0 and price else float("nan")
    peers = []
    if st.session_state.get("peers_on") == ticker or extra_peers.strip():
        tl = [t.strip().upper() for t in extra_peers.split(",") if t.strip()] or [s for s, t in SECT.items() if t == SECT.get(ticker) and s != ticker][:4]
        for t in tl:
            try: peers.append((t, yahoo(t) if t not in VERIFIED else D.load_curated()[VERIFIED[t]]))
            except Exception: pass
    peer_vecs = [E.vec(p_) for _, p_ in peers] + [E.vec(co)] if len(peers) >= 2 else None
    out, kill = E.calc(co, m, A, peer_vecs); R = E.eiis(out, kill)
    vcol = [RED, AMBER, AMBER, GREEN][R["rk"]]
except Exception as e:
    st.error(f"The statements returned for {ticker} are incomplete ({type(e).__name__}: {e}). This usually happens with insurers, brand-new listings, or data gaps at Yahoo.")
    st.dataframe(pd.DataFrame(Y).set_index("fy").T, width="stretch"); st.stop()

# ------------------------------------------------ header
low_ = [o for o in sorted([o for o in out if o["score"] is not None], key=lambda o: o["score"]) if o["score"] < 70][:3]
docs = list(dict.fromkeys([E.DOC[o["id"]] for o in low_] + ([E.DOC["gri"]] if not m["rv"] else []) + ([E.DOC["rpls"]] if m["rpa"] is None and m["rpl"] is None else [])))[:4]
about_txt = about(ticker) if not up else ""
top_section(co, ticker, price, R, kill, out, agent_summary(co, R, out, kill, RK, mos0), docs)

tabs = st.tabs(["Metrics explained", "Financial trends", "Valuation & decision", "Market risk", "Peers", "Ask the agent", "Data"])
LAY = dict(height=330, margin=dict(t=45, b=10, l=10, r=10), legend=dict(orientation="h", y=-.15))
with tabs[0]:
    st.caption("Each metric shows its reading, what it means, and whether it is a concern for this company.")
    for pn, w_, s_ in R["ps"]:
        st.markdown(f"<div class='ph'><b>{esc(pn)}</b> <span class='mu'>weight {int(w_*100)}%</span>{pill(None if s_ is None else round(s_))}</div>", unsafe_allow_html=True)
        for o in [o for o in out if o["pil"] == pn]: st.markdown(mcard(o), unsafe_allow_html=True)
    st.markdown("<div class='ph'><b>Ratio health by category</b></div>", unsafe_allow_html=True)
    lib = pd.DataFrame(E.ratio_library(Y[-1], Y[-2], price, A)); ad = pd.DataFrame(adv)
    allr = pd.concat([lib[["Category", "Metric", "Signal", "Current", "Healthy"]], ad[ad.Signal != "Info"].assign(Current=ad.Value, Healthy="")[["Category", "Metric", "Signal", "Current", "Healthy"]]])
    for cat_, g_ in allr.groupby("Category", sort=False):
        n = g_.Signal.value_counts(); bad = g_[g_.Signal.isin(["Watch", "Flag"])].head(3)
        txt = f"{n.get('Clear', 0)} clear · {n.get('Watch', 0)} watch · {n.get('Flag', 0)} flag" + (": " + "; ".join(f"{r.Metric} ({r.Signal.lower()})" for r in bad.itertuples()) if len(bad) else "")
        st.markdown(f"<div class='kv'><b>{esc(cat_)}</b>: {esc(txt)}</div>", unsafe_allow_html=True)
with tabs[1]:
    x = ys.fy; t1, t2 = st.columns(2)
    f = go.Figure([go.Bar(x=x, y=ys.rev, name="Revenue"), go.Bar(x=x, y=ys.ebit, name="EBIT"), go.Bar(x=x, y=ys.ni, name="Profit")]); f.update_layout(barmode="group", title="Revenue, EBIT and profit (crore)", **LAY); t1.plotly_chart(f, width="stretch")
    f = go.Figure([go.Bar(x=x, y=ys.cfo, name="Operating cash"), go.Bar(x=x, y=ys.ni, name="Profit"), go.Scatter(x=x, y=ys.fcf, name="Free cash flow", mode="lines+markers")]); f.update_layout(title="Is profit turning into cash? (crore)", **LAY); t2.plotly_chart(f, width="stretch")
    f = go.Figure([go.Scatter(x=x, y=ys[k], name=n, mode="lines+markers") for k, n in [("ebitm", "EBIT margin %"), ("npm", "Net margin %"), ("roce", "ROCE %"), ("roe", "ROE %")]]); f.update_layout(title="Margins and returns", **LAY); t1.plotly_chart(f, width="stretch")
    f = go.Figure([go.Scatter(x=x, y=ys.z, name="Altman Z″", mode="lines+markers"), go.Scatter(x=x, y=ys.m, name="Beneish M", mode="lines+markers", yaxis="y2")]); f.add_hline(y=1.1, line_dash="dot", annotation_text="Distress below 1.1"); f.update_layout(title="Safety scores (Beneish flag above −1.78)", yaxis2=dict(overlaying="y", side="right"), **LAY); t2.plotly_chart(f, width="stretch")
with tabs[2]:
    v1, v2 = st.columns(2)
    if b00 > 0 and price:
        g5 = st.slider("Base 5-year growth %", 0, 30, 8) / 100; sc3 = [("Bear", g5 * .4), ("Base", g5), ("Bull", g5 * 1.5)]; iv = [dcf0(g) for _, g in sc3]
        f = go.Figure(go.Bar(x=[n for n, _ in sc3], y=iv, marker_color=[RED, AMBER, GREEN], text=[f"{v:,.0f}" for v in iv])); f.add_hline(y=price, line_dash="dash", annotation_text=f"Price {price:,.0f}"); f.update_layout(title="Fair value per share vs price", **LAY); v1.plotly_chart(f, width="stretch")
        z = X.sensitivity(co, A, [.09, .10, .11, .12, .13, .14, .15], [.02, .04, .06, .08, .10, .12, .14, .16])
        f = go.Figure(go.Heatmap(z=z, x=[f"{g*100:.0f}%" for g in [.02, .04, .06, .08, .10, .12, .14, .16]], y=[f"{k*100:.0f}%" for k in [.09, .10, .11, .12, .13, .14, .15]], colorscale="RdYlGn", zmid=0, text=[[f"{v:.0f}" for v in r] for r in z], texttemplate="%{text}")); f.update_layout(title="Margin of safety %: discount rate vs growth", **LAY); v2.plotly_chart(f, width="stretch")
        st.write(f"The current price implies about **{imp0*100:.1f}%** yearly cash-flow growth for five years.")
    else: st.info("Valuation needs a share price and positive cash flow or earnings.")
    if price and eps0 > 0:
        i1, i2, i3, i4 = st.columns(4); yrs = int(i1.number_input("Horizon (years)", 1, 10, 3)); tgt = i2.number_input("Target return % a year", 0.0, 50.0, 10.0) / 100
        gb = i3.number_input("Base EPS growth %", -10.0, 40.0, 8.0) / 100; pex = i4.number_input("Exit P/E", 1.0, 100.0, float(round(pe0, 1)))
        mc = X.monte_carlo(co, yrs, gb, X.hist_growth_sd(Y), pex, .2); pe_req, g_req = X.required(co, yrs, tgt, gb, pex)
        k = st.columns(4); k[0].metric("Chance of hitting target", f"{(mc >= tgt).mean()*100:.0f}%"); k[1].metric("Median yearly return", E.pc(float(np.median(mc)))); k[2].metric("Exit P/E needed", E.fx(pe_req, 1), f"today {E.fx(pe0, 1)}", delta_color="off"); k[3].metric("EPS growth needed", E.pc(g_req), f"assumed {E.pc(gb)}", delta_color="off")
        f = go.Figure(go.Histogram(x=mc * 100, nbinsx=60, marker_color="#2563eb")); f.add_vline(x=tgt * 100, line_dash="dash", line_color=GREEN, annotation_text="Target"); f.add_vline(x=0, line_color=RED); f.update_layout(title=f"Simulated yearly return over {yrs} years (%)", **LAY); st.plotly_chart(f, width="stretch")
    L = X.lenses(R, mos0, RK["score"] if RK else None); rows = []
    for n_, w_ in X.PROFILES.items():
        s_, cv_ = X.profile_score(L, w_)
        if s_ is not None: rows.append({"Investor type": n_, "Score": round(s_), "Action": X.action(s_)})
    st.markdown("**Same company, three investor types**"); st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
with tabs[3]:
    risk_tab(RK, B)
with tabs[4]:
    if len(peers) < 1:
        st.write("Compare this company with its sector peers. This fetches data for up to four more companies, so it takes a little longer.")
        if st.button("Compare with sector peers"): st.session_state["peers_on"] = ticker; st.rerun()
    else:
        rows = []
        for t, pc_ in [(ticker, co)] + peers:
            o2, k2 = E.calc(pc_, m if t == ticker else {}, A, peer_vecs); e2 = E.eiis(o2, k2); v = E.vec(pc_)
            rows.append({"Ticker": t, "Company": pc_["name"], "EIIS": e2["S"], "Verdict": e2["verdict"], "ROCE %": round(v["roce"] * 100, 1), "Net margin %": round(v["npm"] * 100, 1), "CFO/PAT": round(v["cfo"], 2)})
        df = pd.DataFrame(rows); st.dataframe(df, hide_index=True, width="stretch")
        f = go.Figure(go.Bar(x=df.Ticker, y=df.EIIS, marker_color=[sc_style(v)[1] for v in df.EIIS])); f.update_layout(title="Overall score across the peer group", **LAY); st.plotly_chart(f, width="stretch")
with tabs[5]:
    brief = f"Company: {co['name']} ({ticker}). EIIS {R['S']}/100, verdict {R['verdict']}.\n" + "\n".join(f"- {o['name']}: {o['val']}" + (f" (score {o['score']})" if o["score"] is not None else "") for o in out)
    ctx = brief + "\n\nAdvanced ratios:\n" + "\n".join(f"- {r['Metric']}: {r['Display']} ({r['Signal']})" for r in adv)
    if RK: ctx += f"\n\nMarket risk: volatility {E.pc(RK['vol'])}, beta {E.fx(RK['beta'])}, max drawdown {E.pc(RK['mdd'])}, 12-month return {E.pc(RK['ret12'])}."
    ctx += f"\nAssumptions: cost of equity {A['ke']*100:.0f}%, tax {A['tx']*100:.0f}%. Source: {co['source']}. Warnings: {co.get('warnings', [])}"
    agent_tab(ctx, ticker)
with tabs[6]:
    if about_txt: st.markdown("**About the business**"); st.write(about_txt)
    st.markdown("**Statements used (crore)**"); st.dataframe(pd.DataFrame(Y).set_index("fy").T, width="stretch")
    with st.expander("Full ratio tables"):
        st.dataframe(lib.style.format({"Current": "{:.2f}", "Prior": "{:.2f}"}), hide_index=True, width="stretch"); st.dataframe(ad[["Category", "Metric", "Display", "Signal", "Note"]], hide_index=True, width="stretch")
    st.download_button("Download company JSON", json.dumps({"name": co["name"], "sector": co.get("sector"), "price": price, "asof": co["asof"], "source": co["source"], "years": Y}, indent=1), f"{ticker}.json")
    st.caption(f"Source: {co['source']}. Yahoo is an aggregator, so verify key lines against NSE/BSE filings. This is a screening aid, not investment advice.")
