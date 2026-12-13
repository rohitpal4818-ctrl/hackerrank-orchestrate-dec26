"""Data-access tools for the Orchestrate campaign agent.

Every fact the planner uses comes through these tools so the run is
traceable: brief retrieval, scope eligibility, performance evidence
(delivery -> outcome -> secondary) at the `as_of` cutoff, ad/scope
spend limits, completed A/B comparisons, video segment engagement,
and creative catalog inspection (copy / CTA / media asset).
"""
from __future__ import annotations

import pathlib
import re
import sqlite3

import pandas as pd

SQLITE_FILES = {
    "scopes": "case_scopes.sqlite",
    "ads": "ads.sqlite",
    "delivery": "delivery_report.sqlite",
    "outcomes": "outcome_reports.sqlite",
    "secondary": "secondary_reports.sqlite",
    "ad_limits": "ad_limits.sqlite",
    "ab_tests": "ab_tests.sqlite",
    "segments": "video_segment_metrics.sqlite",
}


def _load(db_path: pathlib.Path, table: str) -> pd.DataFrame:
    con = sqlite3.connect(db_path)
    try:
        return pd.read_sql(f"SELECT * FROM {table}", con)
    finally:
        con.close()


class DataStore:
    def __init__(self, dataset_dir: str | pathlib.Path):
        self.dir = pathlib.Path(dataset_dir)
        self.scopes = _load(self.dir / SQLITE_FILES["scopes"], "case_scopes")
        self.ads = _load(self.dir / SQLITE_FILES["ads"], "ads")
        self.delivery = _load(self.dir / SQLITE_FILES["delivery"], "delivery_report")
        self.outcomes = _load(self.dir / SQLITE_FILES["outcomes"], "outcome_reports")
        self.secondary = _load(self.dir / SQLITE_FILES["secondary"], "secondary_reports")
        self.ad_limits = _load(self.dir / SQLITE_FILES["ad_limits"], "ad_limits")
        self.ab_tests = _load(self.dir / SQLITE_FILES["ab_tests"], "ab_tests")
        self.segments = _load(self.dir / SQLITE_FILES["segments"], "video_segment_metrics")
        self.briefs = self._load_briefs()
        self.ads_by_id = {r.ad_id: r for r in self.ads.itertuples()}
        self._known_ids = self._collect_source_ids()

    # ------------------------------------------------------------------ briefs
    def _load_briefs(self) -> dict:
        briefs = {}
        folder = self.dir / "campaign_briefs"
        for f in sorted(folder.glob("*.md")):
            text = f.read_text(encoding="utf-8", errors="replace")
            m = re.search(r"`(campaign_\d+)`", text)
            if m:
                briefs[m.group(1)] = {"file": f.name, "text": text}
        return briefs

    def get_brief(self, campaign_id: str) -> dict | None:
        return self.briefs.get(campaign_id)

    # ------------------------------------------------------------------ scopes
    def get_case_scopes(self, case_id: str) -> pd.DataFrame:
        return self.scopes[self.scopes.case_id == case_id].copy()

    # ------------------------------------------------------------------ ads
    def get_campaign_ads(self, campaign_id: str) -> pd.DataFrame:
        return self.ads[(self.ads.campaign_id == campaign_id) & (self.ads.ad_source == "campaign")]

    def get_peer_ads(self) -> pd.DataFrame:
        return self.ads[self.ads.ad_source == "peer"]

    def inspect_creative(self, ad_id: str) -> dict:
        """Creative details that could change a decision: copy, CTA, media asset."""
        ad = self.ads_by_id.get(ad_id)
        if ad is None:
            return {}
        media = str(ad.media_path) if pd.notna(ad.media_path) else None
        media_type = None
        if media:
            if media.lower().endswith(".mp4"):
                media_type = "video"
            elif media.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                media_type = "image"
        return {
            "ad_id": ad_id,
            "brand": ad.brand,
            "copy": ad.ad_copy,
            "cta": ad.cta,
            "media_path": media,
            "media_type": media_type,
            "ad_source": ad.ad_source,
        }

    # ------------------------------------------------------------------ limits
    def get_ad_limit(self, scope_id: str, ad_id: str, as_of: str):
        """Latest visible limit row for (scope, ad): reported_on <= as_of and
        effective_on <= as_of; latest effective/reported wins (signed
        revisions supersede preliminary clearances)."""
        rows = self.ad_limits[
            (self.ad_limits.scope_id == scope_id)
            & (self.ad_limits.ad_id == ad_id)
            & (self.ad_limits.reported_on <= as_of)
            & (self.ad_limits.effective_on <= as_of)
        ]
        if rows.empty:
            # fall back to reported-only visibility
            rows = self.ad_limits[
                (self.ad_limits.scope_id == scope_id)
                & (self.ad_limits.ad_id == ad_id)
                & (self.ad_limits.reported_on <= as_of)
            ]
            if rows.empty:
                return None
        rows = rows.sort_values(["effective_on", "reported_on", "limit_id"])
        return rows.iloc[-1]

    # --------------------------------------------------------------- performance
    def get_deliveries(self, scope_id: str, ad_id: str, as_of: str) -> pd.DataFrame:
        d = self.delivery[
            (self.delivery.scope_id == scope_id)
            & (self.delivery.ad_id == ad_id)
            & (self.delivery.delivery_date <= as_of)
        ]
        return d.sort_values("delivery_date")

    def _outcome_for_delivery(self, delivery_id: str, event: str, as_of: str):
        rows = self.outcomes[
            (self.outcomes.delivery_id == delivery_id)
            & (self.outcomes.event == event)
            & (self.outcomes.stage == "outcome")
            & (self.outcomes.reported_on <= as_of)
        ]
        if rows.empty:
            return None
        rows = rows.sort_values(["reported_on", "report_id"])
        return rows.iloc[-1]

    def _secondary_metric_name(self, delivery_ids, wanted: str) -> str | None:
        names = self.secondary.loc[
            self.secondary.delivery_id.isin(delivery_ids), "metric"
        ].unique()
        if wanted in names:
            return wanted
        # fuzzy fallback: token overlap (e.g. failed_guide_delivery_rate)
        def tokens(s):
            return set(s.split("_"))
        wt = tokens(wanted)
        best, best_score = None, 0.0
        for n in names:
            t = tokens(n)
            score = len(wt & t) / max(len(wt | t), 1)
            if score > best_score:
                best, best_score = n, score
        return best if best_score >= 0.5 else None

    def _secondary_for_delivery(self, delivery_id: str, metric: str, as_of: str):
        rows = self.secondary[
            (self.secondary.delivery_id == delivery_id)
            & (self.secondary.metric == metric)
            & (self.secondary.reported_on <= as_of)
        ]
        if rows.empty:
            return None
        rows = rows.sort_values(["reported_on", "report_id"])
        return rows.iloc[-1]

    def get_performance(self, scope_id: str, ad_id: str, as_of: str,
                        success_event: str, secondary_metric: str) -> dict:
        """Pooled spend / qualifying outcomes / secondary rate for one
        (ad, scope) pair, using only evidence reported by `as_of`."""
        deliveries = self.get_deliveries(scope_id, ad_id, as_of)
        spend = float(deliveries.spend_usd.sum()) if not deliveries.empty else 0.0
        outcome_reports, outcomes, pending_outcomes = [], 0.0, False
        for did in deliveries.delivery_id:
            rep = self._outcome_for_delivery(did, success_event, as_of)
            if rep is None:
                pending_outcomes = True
                continue
            outcome_reports.append(rep)
            settles_late = pd.notna(rep.settles_on) and str(rep.settles_on) > as_of
            if pd.isna(rep["count"]):
                pending_outcomes = True
            elif settles_late:
                pending_outcomes = True
                outcomes += float(rep["count"])
            else:
                outcomes += float(rep["count"])

        sec_metric = None
        sec_reports, num, den, sec_pending = [], 0.0, 0.0, False
        if not deliveries.empty:
            sec_metric = self._secondary_metric_name(list(deliveries.delivery_id), secondary_metric)
        if sec_metric:
            for did in deliveries.delivery_id:
                rep = self._secondary_for_delivery(did, sec_metric, as_of)
                if rep is None:
                    sec_pending = True
                    continue
                sec_reports.append(rep)
                settles_late = pd.notna(rep.settles_on) and str(rep.settles_on) > as_of
                if pd.isna(rep.numerator) or settles_late:
                    sec_pending = True
                    if pd.notna(rep.numerator) and pd.notna(rep.denominator):
                        num += float(rep.numerator)
                        den += float(rep.denominator)
                else:
                    num += float(rep.numerator)
                    den += float(rep.denominator)

        return {
            "delivery_ids": list(deliveries.delivery_id),
            "spend_usd": spend,
            "outcomes": outcomes,
            "outcomes_pending": pending_outcomes,
            "outcome_reports": outcome_reports,
            "secondary_metric_actual": sec_metric,
            "secondary_numerator": num,
            "secondary_denominator": den,
            "secondary_pending": sec_pending,
            "secondary_reports": sec_reports,
        }

    # ------------------------------------------------------------------ A/B tests
    def get_completed_comparisons(self, delivery_ids, as_of: str) -> list[dict]:
        rows = self.ab_tests[
            self.ab_tests.delivery_id.isin(delivery_ids)
            & (self.ab_tests.reported_on <= as_of)
        ]
        out = []
        for comp_id, grp in rows.groupby("comparison_id"):
            arms = {}
            for arm_id, a in grp.groupby("arm_id"):
                arms[arm_id] = {
                    "delivery_ids": list(a.delivery_id),
                    "changed_element": " ".join(a.changed_element.astype(str)),
                    "held_fixed": " ".join(a.held_fixed.astype(str)),
                    "reported_on": sorted(a.reported_on.astype(str))[0],
                    "assignment_method": " ".join(a.assignment_method.astype(str)),
                }
            if len(arms) >= 2:
                out.append({"comparison_id": comp_id, "arms": arms})
        return out

    def get_arm_performance(self, delivery_ids, as_of, success_event, secondary_metric):
        spend, outcomes = 0.0, 0.0
        for did in delivery_ids:
            d = self.delivery[self.delivery.delivery_id == did]
            if not d.empty and d.iloc[0].delivery_date <= as_of:
                spend += float(d.iloc[0].spend_usd)
            rep = self._outcome_for_delivery(did, success_event, as_of)
            if rep is not None and pd.notna(rep["count"]):
                outcomes += float(rep["count"])
        sec_metric = self._secondary_metric_name(delivery_ids, secondary_metric)
        num = den = 0.0
        pending = False
        if sec_metric:
            for did in delivery_ids:
                rep = self._secondary_for_delivery(did, sec_metric, as_of)
                if rep is None or pd.isna(rep.numerator):
                    pending = True
                    continue
                num += float(rep.numerator)
                den += float(rep.denominator)
        return {
            "spend_usd": spend,
            "outcomes": outcomes,
            "secondary_numerator": num,
            "secondary_denominator": den,
            "secondary_pending": pending,
        }

    # ------------------------------------------------------------------ video
    def get_video_segments(self, delivery_ids, as_of: str) -> pd.DataFrame:
        seg = self.segments[
            self.segments.delivery_id.isin(delivery_ids)
            & (self.segments.reported_on <= as_of)
        ]
        return seg.sort_values(["delivery_id", "segment_start_ms"])

    def best_segment(self, delivery_ids, as_of: str, by_rate: bool = False):
        seg = self.get_video_segments(delivery_ids, as_of)
        if seg.empty:
            return None
        seg = seg.assign(
            cta_rate=seg.cta_clicks / seg.playbacks_at_start.replace(0, pd.NA)
        )
        if by_rate:
            return seg.sort_values(["cta_rate", "cta_clicks"], ascending=[False, False]).iloc[0]
        return seg.sort_values(["cta_clicks", "segment_start_ms"], ascending=[False, True]).iloc[0]

    # ------------------------------------------------------------------ ids
    def _collect_source_ids(self) -> set:
        ids = set()
        for col, df in [
            ("report_id", self.outcomes), ("report_id", self.secondary),
            ("limit_id", self.ad_limits), ("comparison_id", self.ab_tests),
            ("segment_report_id", self.segments), ("delivery_id", self.delivery),
            ("scope_id", self.scopes), ("ad_id", self.ads),
        ]:
            ids.update(df[col].dropna().astype(str).tolist())
        return ids

    def source_id_exists(self, source_id: str) -> bool:
        return source_id in self._known_ids


def fmt_ms(ms) -> str:
    total_s = int(ms) // 1000
    rem = int(ms) % 1000
    base = f"{total_s // 60:02d}:{total_s % 60:02d}"
    if rem:
        tenth = rem // 100
        return f"{base}.{tenth}"
    return base
