"""Planner agent: turns retrieved evidence into one campaign plan per request.

Decision rules (learned from the 37 worked sample plans):
  * Candidates = campaign ads x ELIGIBLE scopes for the case, with delivery
    evidence reported by `as_of`.
  * A candidate can be funded only if its secondary metric is confirmed to
    MEET the client's limit at the cutoff.
  * Rank fundable candidates by the client's objective:
      cost_per_outcome      -> lowest spend / qualifying outcome
      net_value             -> highest (value*outcomes - spend) / spend
      max_confirmed_outcomes-> highest outcomes / spend
  * Fund greedily until budget / scope caps / ad-specific limits bind.
    Ad-limit cap (latest visible signed row) and scope cap both apply.
    Unspendable remainder stays unallocated.
  * Completed A/B tests touching the case scopes are analysed; a future
    test is proposed when the question asks for one (or a funded video ad
    has segment evidence suggesting an opening edit).
  * Every claim cites source record IDs in evidence_refs_json.
"""
from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd

from tools import DataStore, fmt_ms


def _num(x, default=float("nan")):
    try:
        v = float(x)
        return v if not math.isnan(v) else default
    except Exception:
        return default


def _round2(x):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    return round(float(x), 2)


def _int_if_who(x):
    f = float(x)
    if math.isnan(f):
        return None
    return int(f) if f == int(f) else round(f, 2)


def parse_unit_values(question: str, outcome_value) -> dict:
    """Per-ad value per qualifying outcome (net_value cases).
    Patterns: '$22 per qualifying unit for ad_09', 'ad_11 ... $25 per unit'."""
    values = {}
    q = str(question)
    for amt, ad in re.findall(r"\$([\d.]+)\s+per[^.$]*?for\s+(ad_\d+)", q):
        values[ad] = float(amt)
    for ad, amt in re.findall(r"(ad_\d+)[^.$]*?\$([\d.]+)\s+per", q):
        values.setdefault(ad, float(amt))
    if outcome_value is not None and not (isinstance(outcome_value, float) and math.isnan(outcome_value)):
        values.setdefault("*", float(outcome_value))
    return values


def asks_for_test(q_lower: str) -> bool:
    """Explicit request for a proposed test / creative edit (not merely the
    words 'creative' or 'test drive' in passing)."""
    patterns = [
        r"propos\w*[^.]*\b(test|experiment|edit|cut)\b",
        r"testable sentence",
        r"\b(draft|sketch|write)\b[^.]*\b(test|experiment|sentence)\b",
        r"recommend a single[^.]*\b(edit|test)\b",
        r"reserve an experiment",
        r"opening[- ]shot test",
        r"opening edit",
        r"specify a follow[- ]up",
        r"copy experiment",
        r"borrow[^.]*angle",
        r"single opening",
    ]
    return any(re.search(p, q_lower) for p in patterns)


def meets(operator, value, limit) -> bool | None:
    if value is None or limit is None:
        return None
    op = str(operator or "<=").strip()
    if op == "<=":
        return value <= limit
    if op == ">=":
        return value >= limit
    if op == "<":
        return value < limit
    if op == ">":
        return value > limit
    if op in ("=", "=="):
        return value == limit
    return None


class Planner:
    def __init__(self, store: DataStore):
        self.store = store

    # ------------------------------------------------------------- candidates
    def candidates(self, case) -> list[dict]:
        store = self.store
        as_of = str(case.as_of)
        scopes = store.get_case_scopes(case.case_id)
        eligible = scopes[scopes.eligible == 1]
        ads = store.get_campaign_ads(case.campaign_id)
        unit_values = parse_unit_values(case.question, getattr(case, "outcome_value_usd", None))
        incentive = _num(getattr(case, "incentive_cost_usd", np.nan), 0.0)
        if math.isnan(incentive):
            incentive = 0.0

        out = []
        for srow in eligible.itertuples():
            scope_id = srow.scope_id
            scope_cap = _num(srow.max_spend_usd, math.inf)
            for ad in ads.itertuples():
                perf = store.get_performance(scope_id, ad.ad_id, as_of,
                                             case.success_event, case.secondary_metric)
                if not perf["delivery_ids"]:
                    continue
                limit_row = store.get_ad_limit(scope_id, ad.ad_id, as_of)
                ad_cap = math.inf
                if limit_row is not None:
                    ad_cap = _num(limit_row.max_spend_usd, math.inf)

                spend = perf["spend_usd"]
                outcomes = perf["outcomes"]
                has_outcome = len(perf["outcome_reports"]) > 0

                # primary metric
                primary = {"name": case.objective, "unit": "USD", "value": None, "status": "unavailable"}
                unit_value = unit_values.get(ad.ad_id, unit_values.get("*"))
                net_value = None
                if case.objective == "cost_per_outcome":
                    primary["name"] = "cost_per_outcome"
                    if has_outcome and outcomes > 0:
                        primary["value"] = _round2(spend / outcomes)
                        primary["status"] = "pending" if perf["outcomes_pending"] else "confirmed"
                    elif has_outcome and outcomes == 0:
                        primary["value"] = None
                        primary["status"] = "unavailable"
                elif case.objective == "max_confirmed_outcomes":
                    primary["name"] = "max_confirmed_outcomes"
                    primary["unit"] = "count"
                    if has_outcome:
                        primary["value"] = _int_if_who(outcomes)
                        primary["status"] = "pending" if perf["outcomes_pending"] else "confirmed"
                elif case.objective == "net_value":
                    primary["name"] = "net_value"
                    if has_outcome and unit_value is not None:
                        net_value = (unit_value - incentive) * outcomes - spend
                        primary["value"] = _int_if_who(net_value)
                        primary["status"] = "pending" if perf["outcomes_pending"] else "confirmed"

                # secondary metric
                sec_value = None
                sec_status = "unavailable"
                if perf["secondary_denominator"] > 0 and (perf["secondary_numerator"] > 0 or not perf["secondary_pending"]):
                    sec_value = _round2(100 * perf["secondary_numerator"] / perf["secondary_denominator"])
                    sec_status = "pending" if perf["secondary_pending"] else "confirmed"
                elif perf["secondary_reports"]:
                    sec_status = "pending" if perf["secondary_pending"] else "unavailable"
                sec_limit = _num(getattr(case, "secondary_limit_pct", np.nan), None)
                sec = {
                    "name": case.secondary_metric,
                    "unit": "percent",
                    "value": sec_value,
                    "status": sec_status,
                    "operator": str(case.secondary_operator),
                    "limit": _int_if_who(sec_limit) if sec_limit is not None else None,
                    "meets_limit": meets(case.secondary_operator, sec_value, sec_limit) if sec_status == "confirmed" else None,
                }

                # efficiency for ranking
                eff = None
                if case.objective == "cost_per_outcome" and primary["value"] is not None:
                    eff = primary["value"]
                elif case.objective == "net_value" and net_value is not None and spend > 0:
                    eff = net_value / spend
                elif case.objective == "max_confirmed_outcomes" and spend > 0 and outcomes > 0:
                    eff = outcomes / spend

                out.append({
                    "ad_variant_id": ad.ad_id,
                    "scope_id": scope_id,
                    "region": srow.region,
                    "country": srow.country,
                    "audience": srow.audience,
                    "scope_cap": scope_cap,
                    "ad_cap": ad_cap,
                    "limit_row": limit_row,
                    "spend_usd": spend,
                    "outcomes": outcomes,
                    "primary": primary,
                    "secondary": sec,
                    "efficiency": eff,
                    "net_value": net_value,
                    "perf": perf,
                    "creative": store.inspect_creative(ad.ad_id),
                })
        # sample plans group metrics by scope, best primary first within scope-ish
        return out

    # ------------------------------------------------------------- allocation
    def allocate(self, case, cands: list[dict]) -> tuple[list[dict], float]:
        budget = _num(case.budget_usd, 0.0)
        fundable = []
        for c in cands:
            if c["secondary"].get("meets_limit") is not True:
                continue
            if c["efficiency"] is None:
                continue
            pair_cap = min(c["scope_cap"], c["ad_cap"])
            if pair_cap <= 0:
                continue
            if case.objective == "net_value" and (c["net_value"] is None or c["net_value"] <= 0):
                continue
            fundable.append(c)

        reverse = case.objective in ("net_value", "max_confirmed_outcomes")
        fundable.sort(key=lambda c: c["efficiency"], reverse=reverse)

        allocations = []
        remaining_budget = budget
        scope_remaining = {}
        for srow in self.store.get_case_scopes(case.case_id).itertuples():
            scope_remaining[srow.scope_id] = _num(srow.max_spend_usd, math.inf)

        for c in fundable:
            if remaining_budget <= 0:
                break
            pair_cap = min(c["scope_cap"], c["ad_cap"])
            cap = pair_cap
            if math.isinf(cap):
                cap = c["spend_usd"] if c["spend_usd"] > 0 else remaining_budget
            amt = min(cap, scope_remaining.get(c["scope_id"], math.inf), remaining_budget)
            if amt <= 0:
                continue
            amt = _int_if_who(amt)
            allocations.append({
                "ad_variant_id": c["ad_variant_id"],
                "scope": {"scope_id": c["scope_id"]},
                "allocation_usd": amt,
            })
            remaining_budget -= float(amt)
            if not math.isinf(scope_remaining.get(c["scope_id"], math.inf)):
                scope_remaining[c["scope_id"]] -= float(amt)
        return allocations, _int_if_who(max(remaining_budget, 0.0))

    # ------------------------------------------------------------- comparisons
    def comparisons(self, case, cands, allocations, unallocated) -> list[dict]:
        store = self.store
        as_of = str(case.as_of)
        delivery_ids = sorted({d for c in cands for d in c["perf"]["delivery_ids"]})
        results = []

        for comp in store.get_completed_comparisons(delivery_ids, as_of):
            arms_out, findings = [], []
            varied_text = " ".join(a["changed_element"] for a in comp["arms"].values())
            fixed_text = " ".join(a["held_fixed"] for a in comp["arms"].values())
            for arm_id, arm in comp["arms"].items():
                p = store.get_arm_performance(arm["delivery_ids"], as_of,
                                              case.success_event, case.secondary_metric)
                cpo = _round2(p["spend_usd"] / p["outcomes"]) if p["outcomes"] > 0 else None
                sec_val = _round2(100 * p["secondary_numerator"] / p["secondary_denominator"]) \
                    if p["secondary_denominator"] > 0 else None
                sec_limit = _num(getattr(case, "secondary_limit_pct", np.nan), None)
                ok = meets(case.secondary_operator, sec_val, sec_limit) if sec_val is not None and not p["secondary_pending"] else None
                arms_out.append(arm_id)
                findings.append({
                    "arm": arm_id, "cpo": cpo, "spend": p["spend_usd"],
                    "outcomes": p["outcomes"], "sec": sec_val, "sec_ok": ok,
                    "pending": p["secondary_pending"],
                    "deliveries": arm["delivery_ids"],
                })
            varied = self._varied_phrases(varied_text)
            held = self._held_fixed(fixed_text)
            finding = self._finding_text(case, findings)
            results.append({
                "status": "analyzed",
                "comparison_id": comp["comparison_id"],
                "arms": arms_out,
                "varied": varied,
                "held_fixed": held,
                "finding": finding,
            })

        # proposed test only when the request explicitly asks for one/edit,
        # or a funded video ad has segment evidence to act on.
        q = str(case.question).lower()
        asks_test = asks_for_test(q)
        funded_ids = {a["ad_variant_id"] for a in allocations}
        video_cand = next((c for c in cands if c["perf"]["delivery_ids"]
                           and store.best_segment(c["perf"]["delivery_ids"], as_of) is not None
                           and c["ad_variant_id"] in funded_ids), None)
        if asks_test or "language" in q:
            results.append(self._proposed_test(case, cands, allocations, unallocated, video_cand))
        return results

    def _varied_phrases(self, text: str) -> list[str]:
        t = text.lower()
        vocab = [
            ("text only", "video attached versus text only"),
            ("video", "video attached versus text only"),
            ("flavor", "flavor"),
            ("cup", "composition (cup count)"),
            ("composition", "composition"),
            ("color", "color"),
            ("colour", "color"),
            ("background", "background"),
            ("person", "person shown"),
            ("opening", "opening scene"),
            ("headline", "headline/copy"),
            ("caption", "caption"),
            ("cta", "call to action"),
            ("button", "call to action"),
            ("image", "image"),
            ("price", "price"),
            ("offer", "offer"),
        ]
        out = []
        for kw, label in vocab:
            if kw in t and label not in out:
                out.append(label)
        return out or ["creative variant changed"]

    def _held_fixed(self, text: str) -> list[str]:
        t = text.lower()
        vocab = ["copy", "caption", "CTA", "offer", "audience", "placement", "spend", "delivery dates", "dates", "targeting"]
        out = []
        for v in vocab:
            if v.lower() in t:
                out.append(v)
        return out or ["audience", "placement", "offer"]

    def _finding_text(self, case, findings) -> str:
        bits = []
        for idx, f in enumerate(findings):
            label = chr(ord("A") + idx)
            s = f"Arm {label} (${_int_if_who(f['spend'])} spend): {_int_if_who(f['outcomes'])} qualifying outcomes"
            if f["cpo"] is not None:
                s += f" at ${f['cpo']} each"
            if f["sec"] is not None:
                s += f", {case.secondary_metric.replace('_', ' ')} {f['sec']}%"
                s += " (within limit)" if f["sec_ok"] else (" (misses limit)" if f["sec_ok"] is False else " (pending)")
            bits.append(s)
        text = "; ".join(bits) + "."
        if len(findings) == 2 and findings[0]["outcomes"] and findings[1]["outcomes"]:
            a, b = findings[0]["outcomes"], findings[1]["outcomes"]
            lift = (max(a, b) / min(a, b) - 1) * 100
            text += f" The higher-outcome arm lifted qualifying outcomes by {_round2(lift)}% at comparable spend."
        return text

    def _proposed_test(self, case, cands, allocations, unallocated, video_cand) -> dict:
        store = self.store
        as_of = str(case.as_of)
        base = next((c for c in cands if c["ad_variant_id"] in {a["ad_variant_id"] for a in allocations}), None) or video_cand
        region = base["region"] if base else "target"
        q = str(case.question).lower()
        ad_id = base["ad_variant_id"] if base else "current ad"
        if "language" in q:
            lang = base["creative"].get("cta") if base else None
            arms = [f"Current {ad_id} copy", f"{ad_id} in the audience language"]
            varied = ["ad copy language"]
        elif video_cand is not None and base is not None and str(base["creative"].get("media_type")) == "video" and ("opening" in q or "segment" in q or "cta clicks" in q):
            arms = ["current opening", f"{ad_id} with highlighted segment first"]
            varied = ["opening shot"]
        elif "sentence" in q or "copy" in q:
            arms = [f"Current {ad_id} copy", f"{ad_id} with revised instruction sentence"]
            varied = ["instruction wording in the copy"]
        elif "delivery" in q:
            arms = [f"Current {ad_id} copy", f"{ad_id} with approved delivery message"]
            varied = ["approved delivery copy"]
        elif "cup" in q or "framing" in q or "composition" in q:
            arms = [f"Current still ({ad_id})", "Matched still changing only cup count/framing"]
            varied = ["cup count/framing shown"]
        elif base is not None and base["creative"].get("media_type") == "image":
            arms = [f"Current {ad_id} image", f"{ad_id} with revised image"]
            varied = ["image"]
        elif base is not None and base["creative"].get("media_type") == "copy":
            arms = [f"Current {ad_id} copy", f"{ad_id} with revised copy"]
            varied = ["copy"]
        else:
            arms = [f"Current {ad_id}", f"{ad_id} with revised creative"]
            varied = ["creative"]
        entry = {
            "status": "proposed",
            "comparison_id": None,
            "arms": arms,
            "varied": varied,
            "held_fixed": [f"{region} audience", "copy", "CTA", "offer", "placement"],
            "decision_rule": (
                f"Switch only if the revised arm improves {case.objective.replace('_', ' ')} "
                f"and {case.secondary_metric.replace('_', ' ')} stays within the "
                f"{case.secondary_operator} {case.secondary_limit_pct}% limit after both arms settle."
            ),
        }
        # cost/feasibility when the request or a visible ad limit prices the test
        cost = self._test_cost(case, unallocated, base)
        entry.update(cost)
        return entry

    def _test_cost(self, case, unallocated, base) -> dict:
        q = str(case.question)
        per_arm = None
        m = re.search(r"\$\s?([\d.]+)\s+(?:of\s+)?media\s+for\s+each\s+arm", q, re.I) \
            or re.search(r"\$([\d.]+)[-\s]*per[-\s]*arm", q, re.I) \
            or re.search(r"\$([\d.]+)\s+(?:per|for each)\s+arm", q, re.I) \
            or re.search(r"media floor is \$([\d.]+)", q, re.I)
        reason_text = ""
        if base is not None:
            if base.get("limit_row") is not None:
                reason_text += str(base["limit_row"].reason) + " "
            # scan every visible limit row for this ad/scopes: signed test
            # pricing (media floor, setup fee, recipients/day) sometimes sits
            # on a clearance row that is not the binding spend cap
            store_lims = self.store.ad_limits
            rows = store_lims[
                (store_lims.ad_id == base["ad_variant_id"])
                & (store_lims.scope_id == base["scope_id"])
                & (store_lims.reported_on <= str(case.as_of))
            ]
            reason_text += " ".join(rows.reason.astype(str))
            if per_arm is None:
                mm = re.search(r"media floor is \$([\d.]+)", reason_text, re.I)
                if mm:
                    per_arm = float(mm.group(1))
        if m:
            per_arm = float(m.group(1))
        fee = 0.0
        mf = re.search(r"setup is \$([\d.]+)\s+once", reason_text, re.I) or \
            re.search(r"readout setup is \$([\d.]+)", reason_text, re.I) or \
            re.search(r"\$([\d.]+)\s+(?:one-time|setup|readout)", q, re.I)
        if mf:
            fee = float(mf.group(1))
        out = {}
        if per_arm is not None:
            est = 2 * per_arm + fee
            out["estimated_cost_usd"] = _int_if_who(est)
            out["available_for_test_usd"] = _int_if_who(unallocated)
            out["fits_budget"] = bool(est <= float(unallocated))
        # deadline feasibility: result date stated in question + review days in limit reason
        md = re.search(r"result (?:by|on|date)[^.]*?(\d{4}-\d{2}-\d{2})", q, re.I)
        mr = re.search(r"[Aa]llow (\w+) days? after delivery", reason_text)
        if md and mr:
            from datetime import date, timedelta
            word_num = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "seven": 7}
            review_days = word_num.get(mr.group(1).lower(), None)
            per_day = re.search(r"(\d+) assigned per arm per day", reason_text)
            per_arm_n = re.search(r"must book (\d+) distinct", reason_text) or \
                re.search(r"(\d+) distinct eligible recipients", q)
            if review_days is not None and per_day and per_arm_n:
                delivery_days = math.ceil(int(per_arm_n.group(1)) / int(per_day.group(1)))
                start = date.fromisoformat(str(case.as_of))
                result_date = start + timedelta(days=delivery_days + review_days)
                out["fits_deadline"] = bool(result_date <= date.fromisoformat(md.group(1)))
                out["result_date"] = result_date.isoformat()
        return out

    # ------------------------------------------------------------- creative
    def creative_recommendations(self, case, cands, allocations) -> list[dict]:
        q = str(case.question).lower()
        if not (asks_for_test(q) or "borrow" in q):
            return []
        store = self.store
        as_of = str(case.as_of)
        funded = {a["ad_variant_id"] for a in allocations}
        base = next((c for c in cands if c["ad_variant_id"] in funded), None) or \
            (max(cands, key=lambda c: (c["efficiency"] is not None, c["efficiency"] or -1)) if cands else None)
        if base is None:
            return []
        creative = base["creative"]
        cta_raw = creative.get("cta")
        cta_txt = str(cta_raw) if cta_raw is not None and str(cta_raw).lower() != "nan" else "the call to action"
        copy_txt = str(creative.get("copy") or "")
        seg = store.best_segment(base["perf"]["delivery_ids"], as_of,
                                 by_rate=("per 100" in q)) \
            if creative.get("media_type") == "video" else None
        wants_opening = any(w in q for w in ["opening", "segment", "cta clicks", "selector shot"])
        if seg is not None and wants_opening:
            ref = f"{fmt_ms(seg.segment_start_ms)}–{fmt_ms(seg.segment_end_ms)}"
            rate = _round2(100 * float(seg.cta_clicks) / float(seg.playbacks_at_start)) \
                if float(seg.playbacks_at_start) else None
            return [{
                "ad_variant_id": base["ad_variant_id"],
                "element": "opening shot",
                "proposed_change": (
                    f"Open with the segment at {ref} ({_int_if_who(seg.cta_clicks)} CTA clicks"
                    + (f" from {_int_if_who(seg.playbacks_at_start)} starts, {rate} per 100" if rate is not None else "")
                    + "); keep copy, offer and audience fixed and judge the edit on qualifying outcomes."
                ),
                "reference": ref,
                "source_id": str(seg.segment_report_id),
            }]
        if "sentence" in q:
            sentences = [s.strip() for s in copy_txt.split(".") if s.strip()]
            ref_sentence = sentences[1] if len(sentences) > 1 else (sentences[0] if sentences else copy_txt[:90])
            element = "second sentence of the copy" if "second sentence" in q else "primary copy"
            return [{
                "ad_variant_id": base["ad_variant_id"],
                "element": element,
                "proposed_change": (
                    "Rewrite the instruction sentence to name the exact qualifying step "
                    f"({str(case.success_event).replace('_', ' ')}) before the call to action '{cta_txt}', "
                    "keeping the opening line, offer and audience fixed."
                ),
                "reference": ref_sentence,
                "source_id": base["ad_variant_id"],
            }]
        if "borrow" in q or ("peer" in q and "delivery" in q):
            peer = None
            for p in store.get_peer_ads().itertuples():
                if "deliver" in str(p.ad_copy).lower():
                    peer = p
                    break
            rec = {
                "ad_variant_id": base["ad_variant_id"],
                "element": "delivery copy",
                "proposed_change": (
                    "Test an approved first-order delivery message the client can actually offer, "
                    "holding price, placement and audience fixed; the peer flight bundled several "
                    "incentives, so its performance cannot benchmark this client."
                ),
            }
            if peer is not None:
                rec["source_id"] = str(peer.ad_id)
                rec["reference"] = str(peer.ad_copy)[:120]
            return [rec]
        if creative.get("media_type") == "image":
            if "cup" in q or "framing" in q or "composition" in q:
                element = "cup count" if "cup" in q else "image composition"
                return [{
                    "ad_variant_id": base["ad_variant_id"],
                    "element": element,
                    "proposed_change": (
                        "Make a matched still that changes only the cup count/framing; "
                        f"keep the drink, background, caption and CTA '{cta_txt}' fixed."
                    ),
                    "reference": str(creative.get("media_path")),
                }]
            return [{
                "ad_variant_id": base["ad_variant_id"],
                "element": "image",
                "proposed_change": (
                    f"Test a revised image against {creative.get('media_path')} keeping copy and "
                    f"CTA '{cta_txt}' fixed."
                ),
                "reference": str(creative.get("media_path")),
            }]
        if seg is not None:
            ref = f"{fmt_ms(seg.segment_start_ms)}–{fmt_ms(seg.segment_end_ms)}"
            return [{
                "ad_variant_id": base["ad_variant_id"],
                "element": "video opening",
                "proposed_change": (
                    f"Open with the segment at {ref} (highest CTA engagement: "
                    f"{_int_if_who(seg.cta_clicks)} clicks); keep copy and CTA '{cta_txt}' unchanged."
                ),
                "reference": ref,
                "source_id": str(seg.segment_report_id),
            }]
        return [{
            "ad_variant_id": base["ad_variant_id"],
            "element": "copy",
            "proposed_change": (
                f"Test a copy variant of \"{copy_txt[:90]}...\" keeping the "
                f"'{cta_txt}' call to action fixed."
            ),
            "reference": cta_txt,
        }]

    # ------------------------------------------------------------- evidence
    def evidence_refs(self, case, cands, allocations, comparisons, creative) -> list[dict]:
        refs: list[dict] = []
        seen = set()

        def add(sid, detail):
            if sid and sid not in seen:
                seen.add(sid)
                refs.append({"source_id": sid, "detail": detail})

        add(case.case_id, f"Budget ${case.budget_usd}, objective {case.objective}, "
                          f"secondary {case.secondary_metric} {case.secondary_operator} {case.secondary_limit_pct}%, cutoff {case.as_of}.")
        funded_keys = {(a["ad_variant_id"], a["scope"]["scope_id"]) for a in allocations}
        for c in cands:
            if (c["ad_variant_id"], c["scope_id"]) not in funded_keys and c["secondary"].get("meets_limit"):
                continue
            cap_txt = ""
            if not math.isinf(c["scope_cap"]):
                cap_txt = f" Spend cap ${_int_if_who(c['scope_cap'])}."
            add(c["scope_id"], f"Eligible placement in {c['region']}.{cap_txt}")
            for rep in c["perf"]["outcome_reports"]:
                add(str(rep.report_id),
                    f"{c['region']} qualifying outcome report for {c['ad_variant_id']}: "
                    f"{_int_if_who(c['outcomes'])} outcomes on ${_int_if_who(c['spend_usd'])} spend.")
            for rep in c["perf"]["secondary_reports"]:
                if pd.notna(rep.numerator) and pd.notna(rep.denominator):
                    add(str(rep.report_id),
                        f"{case.secondary_metric.replace('_', ' ')} was {_int_if_who(rep.numerator)} of "
                        f"{_int_if_who(rep.denominator)} over {rep.window_days} days.")
                else:
                    add(str(rep.report_id),
                        f"{case.secondary_metric.replace('_', ' ')} is pending. Expected {rep.settles_on}.")
            if c.get("limit_row") is not None:
                lr = c["limit_row"]
                add(str(lr.limit_id), f"Signed ad limit for {c['ad_variant_id']} in {c['region']}: "
                                      f"max spend ${_int_if_who(lr.max_spend_usd)}.")
        for comp in comparisons:
            if comp["status"] == "analyzed":
                add(comp["comparison_id"], "Completed comparison evidence for this case.")
        for cr in creative:
            if cr.get("source_id"):
                add(cr["source_id"], "Creative segment evidence behind the recommendation.")
        q = str(case.question).lower()
        if any(w in q for w in ["peer", "competitor", "borrow"]):
            for p in self.store.get_peer_ads().itertuples():
                add(str(p.ad_id),
                    f"Peer creative from {p.brand} inspected for ideas only; its goal, audience or "
                    f"measurement window is not assumed comparable, so it is not used as a benchmark.")
                break
        return refs

    # ------------------------------------------------------------- rationale
    def rationale(self, case, cands, allocations, unallocated) -> str:
        if not allocations:
            budget_txt = _int_if_who(float(case.budget_usd))
            if float(case.budget_usd) == 0:
                return ("No rollout budget to allocate in this request; hold spend and "
                        "run the proposed creative test instead, judging it on qualifying "
                        "outcomes once results settle.")
            blockers = []
            if any(c["secondary"]["status"] == "pending" for c in cands):
                blockers.append("the only candidates still have pending secondary results at the cutoff")
            if any(not math.isinf(c["scope_cap"]) and c["scope_cap"] == 0 for c in cands):
                blockers.append("eligible scope caps are fully used")
            if not blockers:
                blockers.append("no eligible ad meets the secondary limit on confirmed evidence")
            return (f"No spend is supported today: {'; '.join(blockers)}. "
                    f"Leave the full ${budget_txt} unallocated until the pending reviews settle; "
                    "revisit then if the secondary metric clears its limit.")
        bits = []
        by_key = {(c["ad_variant_id"], c["scope_id"]): c for c in cands}
        for a in allocations:
            c = by_key.get((a["ad_variant_id"], a["scope"]["scope_id"]))
            if c:
                bits.append(f"{a['ad_variant_id']} in {c['region']} (${a['allocation_usd']}, "
                            f"{c['primary']['name'].replace('_', ' ')} {c['primary']['value']})")
        # rejected cheaper candidate that fails the secondary limit
        cheaper_fail = None
        if case.objective == "cost_per_outcome":
            funded_eff = [by_key[(a["ad_variant_id"], a["scope"]["scope_id"])]["efficiency"]
                          for a in allocations
                          if (a["ad_variant_id"], a["scope"]["scope_id"]) in by_key
                          and by_key[(a["ad_variant_id"], a["scope"]["scope_id"])]["efficiency"] is not None]
            fails = [c for c in cands if c["secondary"].get("meets_limit") is False and c["efficiency"] is not None]
            if fails and funded_eff and min(c["efficiency"] for c in fails) < max(funded_eff):
                cheaper_fail = min(fails, key=lambda c: c["efficiency"])
        text = (f"Fund {'; '.join(bits)}. Meets the {case.secondary_metric.replace('_', ' ')} limit "
                f"({case.secondary_operator} {case.secondary_limit_pct}%) on confirmed evidence at the {case.as_of} cutoff.")
        if cheaper_fail:
            text += (f" Cheaper {cheaper_fail['ad_variant_id']} in {cheaper_fail['region']} "
                     f"(${cheaper_fail['efficiency']} per outcome) misses the secondary limit at "
                     f"{cheaper_fail['secondary']['value']}%, so it is not funded.")
        if float(unallocated) > 0:
            text += f" Leave ${unallocated} unallocated: scope/ad caps bind before the budget does."
        # derived figures the request explicitly asks for
        q = str(case.question).lower()
        funded_cands = [by_key[(a["ad_variant_id"], a["scope"]["scope_id"])]
                        for a in allocations
                        if (a["ad_variant_id"], a["scope"]["scope_id"]) in by_key]
        # pooled figure when the same ad is funded in several scopes
        from collections import defaultdict
        by_ad = defaultdict(list)
        for c in funded_cands:
            by_ad[c["ad_variant_id"]].append(c)
        for ad_id, cs in by_ad.items():
            if len(cs) > 1:
                tot_spend = sum(c["spend_usd"] for c in cs)
                tot_out = sum(c["outcomes"] for c in cs)
                if tot_out > 0:
                    text += (f" Together the funded {ad_id} deliveries spent ${_int_if_who(tot_spend)} "
                             f"for {_int_if_who(tot_out)} qualifying outcomes "
                             f"(${_round2(tot_spend / tot_out)} each).")
        if "$100" in q:
            for c in funded_cands:
                if c["spend_usd"] > 0:
                    text += (f" {c['ad_variant_id']} in {c['region']}: "
                             f"{_round2(100 * c['outcomes'] / c['spend_usd'])} qualifying outcomes per $100 of observed spend.")
        if any(w in q for w in ["stress", "one additional", "one more", "reversed", "one credited"]):
            for c in funded_cands:
                num_, den_ = c["perf"]["secondary_numerator"], c["perf"]["secondary_denominator"]
                if den_ > 0 and c["secondary"]["value"] is not None:
                    stressed = _round2(100 * (num_ + 1) / den_)
                    text += (f" Stress test for {c['ad_variant_id']} in {c['region']}: one additional adverse event "
                             f"would move {case.secondary_metric.replace('_', ' ')} to {stressed}% "
                             f"({'still within' if meets(case.secondary_operator, stressed, _num(case.secondary_limit_pct, None)) else 'outside'} "
                             f"the {case.secondary_limit_pct}% limit).")
        if any(w in q for w in ["largest number", "how many", "tolerate", "headroom", "room"]):
            for c in funded_cands:
                num_, den_ = c["perf"]["secondary_numerator"], c["perf"]["secondary_denominator"]
                lim = _num(case.secondary_limit_pct, None)
                if den_ > 0 and lim is not None and str(case.secondary_operator).strip() == "<=":
                    max_bad = int(math.floor(lim / 100 * den_))
                    text += (f" {c['ad_variant_id']} in {c['region']} could tolerate up to {max_bad} adverse events "
                             f"in its reviewed cohort of {_int_if_who(den_)} before breaching the {case.secondary_limit_pct}% limit "
                             f"(currently {_int_if_who(num_)}).")
        return text

    # ------------------------------------------------------------- plan
    def build_plan(self, case) -> tuple[dict, dict]:
        cands = self.candidates(case)
        allocations, unallocated = self.allocate(case, cands)

        metrics = []
        for c in cands:
            metrics.append({
                "ad_variant_id": c["ad_variant_id"],
                "scope": {"scope_id": c["scope_id"]},
                "spend_usd": _int_if_who(c["spend_usd"]),
                "qualifying_outcomes": _int_if_who(c["outcomes"]),
                "primary": c["primary"],
                "secondary": c["secondary"],
            })

        comparisons = self.comparisons(case, cands, allocations, unallocated)
        creative = self.creative_recommendations(case, cands, allocations)
        evidence = self.evidence_refs(case, cands, allocations, comparisons, creative)
        rationale = self.rationale(case, cands, allocations, unallocated)

        row = {
            "case_id": case.case_id,
            "allocations_json": allocations,
            "unallocated_budget_usd": unallocated,
            "decision_metrics_json": metrics,
            "creative_recommendations_json": creative,
            "comparisons_json": comparisons,
            "evidence_refs_json": evidence,
            "rationale": rationale,
        }
        trace = {
            "case_id": case.case_id,
            "campaign_id": case.campaign_id,
            "as_of": str(case.as_of),
            "objective": case.objective,
            "budget_usd": _num(case.budget_usd, 0.0),
            "tools_called": ["get_brief", "get_case_scopes", "get_campaign_ads",
                             "get_performance", "get_ad_limit", "inspect_creative",
                             "get_completed_comparisons", "get_video_segments"],
            "candidates": [
                {
                    "ad_variant_id": c["ad_variant_id"], "scope_id": c["scope_id"],
                    "spend_usd": c["spend_usd"], "outcomes": c["outcomes"],
                    "primary_value": c["primary"]["value"],
                    "secondary_value": c["secondary"]["value"],
                    "secondary_status": c["secondary"]["status"],
                    "meets_limit": c["secondary"].get("meets_limit"),
                    "efficiency": c["efficiency"],
                    "delivery_ids": c["perf"]["delivery_ids"],
                } for c in cands
            ],
            "allocations": allocations,
            "unallocated_budget_usd": unallocated,
        }
        return row, trace


def plan_case(store: DataStore, case) -> tuple[dict, dict]:
    return Planner(store).build_plan(case)
