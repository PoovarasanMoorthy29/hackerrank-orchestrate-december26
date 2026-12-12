"""Phase 5: Selective, cached image/carousel/video inspection grounded in video_segment_metrics."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Literal, Optional, Protocol

from pydantic import Field

from .data_store import DataStore
from .models import Ad, MarketingRequest, StrictModel, VideoSegmentMetric
from .rule_extractor import CreativeRestriction, ExtractedRules
from .temporal import TemporalCaseSnapshot, build_temporal_case_snapshot

_MEDIA_RELEVANCE_RE = re.compile(
    r"\b(video|opener|opening|timestamp|segment|playback|image|photo|still|carousel|"
    r"artwork|render|copy|headline|cta|creative|peer|finish|color|colour|crop|cropped|"
    r"selector|shot|frame)\b",
    re.IGNORECASE,
)


def format_timestamp_range(start_ms: int, end_ms: int) -> str:
    """Format millisecond bounds into MM:SS–MM:SS (with tenths when non-whole seconds)."""

    def _fmt(ms: int) -> str:
        total_tenths = round(ms / 100)
        mins = total_tenths // 600
        rem_tenths = total_tenths % 600
        secs = rem_tenths // 10
        tenths = rem_tenths % 10
        if tenths:
            return f"{mins:02d}:{secs:02d}.{tenths}"
        return f"{mins:02d}:{secs:02d}"

    return f"{_fmt(start_ms)}–{_fmt(end_ms)}"


class SegmentMetricSummary(StrictModel):
    """Computed retention and CTA click rate for one video_segment_metrics row."""

    segment_report_id: str
    delivery_id: str
    segment_start_ms: int
    segment_end_ms: int
    timestamp_label: str
    playbacks_at_start: int
    playbacks_at_end: int
    retention_pct: float
    drop_off_pct: float
    cta_clicks: Optional[int] = None
    cta_rate_per_100: Optional[float] = None


class VideoSegmentAnalysis(StrictModel):
    """Strongest and weakest video segments for a delivery_id."""

    delivery_id: str
    ad_id: str
    segments: tuple[SegmentMetricSummary, ...]
    strongest_cta_segment: Optional[SegmentMetricSummary] = None
    weakest_cta_segment: Optional[SegmentMetricSummary] = None
    steepest_dropoff_segment: Optional[SegmentMetricSummary] = None


class CreativeFinding(StrictModel):
    """Grounded creative mismatch or improvement opportunity with evidence IDs."""

    ad_id: str
    kind: Literal["mismatch", "improvement", "visual_check", "unavailable"]
    element: str
    detail: str
    reference: Optional[str] = None
    evidence_refs: tuple[str, ...] = ()


class VisionInspectionOutput(StrictModel):
    """Structured response returned by an optional multimodal vision backend."""

    visual_summary: str
    detected_elements: tuple[str, ...] = ()
    compliance_matches: dict[str, bool] = Field(default_factory=dict)
    suggested_improvements: tuple[str, ...] = ()


class VisionBackend(Protocol):
    """Protocol for an optional multimodal backend inspecting images or video frames."""

    def inspect_images(
        self,
        ad: Ad,
        image_paths: list[Path],
        prompt_context: str,
    ) -> VisionInspectionOutput:
        ...


class AdMediaInspection(StrictModel):
    """Inspection result for one Ad across its media assets, copy, and video segments."""

    ad_id: str
    media_type: Literal["text_only", "image", "carousel", "video", "mixed", "missing"]
    media_paths: tuple[str, ...] = ()
    missing_files: tuple[str, ...] = ()
    unreadable_files: tuple[str, ...] = ()
    video_duration_sec: Optional[float] = None
    extracted_frame_timestamps_sec: tuple[float, ...] = ()
    visual_inspection_performed: bool = False
    from_cache: bool = False
    visual_summary: Optional[str] = None
    detected_elements: tuple[str, ...] = ()
    compliance_matches: dict[str, bool] = Field(default_factory=dict)
    video_analyses: tuple[VideoSegmentAnalysis, ...] = ()
    findings: tuple[CreativeFinding, ...] = ()
    status: Literal["inspected", "segments_only", "unavailable"] = "inspected"


class MediaInspectionReport(StrictModel):
    """Case-level creative & media inspection summary."""

    case_id: str
    inspection_triggered: bool
    trigger_reasons: tuple[str, ...] = ()
    ads_inspected: tuple[AdMediaInspection, ...] = ()
    findings: tuple[CreativeFinding, ...] = ()
    evidence_refs: tuple[str, ...] = ()


def should_inspect_media(
    request: MarketingRequest,
    extracted_rules: Optional[ExtractedRules] = None,
    snapshot: Optional[TemporalCaseSnapshot] = None,
) -> tuple[bool, tuple[str, ...]]:
    """Determine whether creative/media inspection is relevant to the request or constraints."""
    reasons: list[str] = []
    if _MEDIA_RELEVANCE_RE.search(request.question):
        reasons.append("question_mentions_creative_or_media")
    if extracted_rules and extracted_rules.creative_restrictions:
        reasons.append("active_creative_restrictions")
    if snapshot and snapshot.ab_tests:
        reasons.append("visible_ab_comparison")
    if (
        snapshot
        and snapshot.video_segments_by_delivery_id
        and re.search(r"\b(video|opener|opening|timestamp|segment|playback)\b", request.question, re.IGNORECASE)
    ):
        reasons.append("video_segment_question")
    return bool(reasons), tuple(reasons)


def analyze_video_segments(
    delivery_id: str,
    ad_id: str,
    segments: tuple[VideoSegmentMetric, ...] | list[VideoSegmentMetric],
) -> VideoSegmentAnalysis:
    """Compute per-segment retention, drop-off, and CTA rates per 100 start playbacks."""
    summaries: list[SegmentMetricSummary] = []
    for seg in sorted(segments, key=lambda s: s.segment_start_ms):
        if seg.playbacks_at_start > 0:
            retention = round(100.0 * seg.playbacks_at_end / seg.playbacks_at_start, 2)
            drop_off = round(100.0 - retention, 2)
            cta_rate = (
                round(100.0 * seg.cta_clicks / seg.playbacks_at_start, 2)
                if seg.cta_clicks is not None
                else None
            )
        else:
            retention = 0.0
            drop_off = 0.0
            cta_rate = None

        summaries.append(
            SegmentMetricSummary(
                segment_report_id=seg.segment_report_id,
                delivery_id=delivery_id,
                segment_start_ms=seg.segment_start_ms,
                segment_end_ms=seg.segment_end_ms,
                timestamp_label=format_timestamp_range(
                    seg.segment_start_ms, seg.segment_end_ms
                ),
                playbacks_at_start=seg.playbacks_at_start,
                playbacks_at_end=seg.playbacks_at_end,
                retention_pct=retention,
                drop_off_pct=drop_off,
                cta_clicks=seg.cta_clicks,
                cta_rate_per_100=cta_rate,
            )
        )

    with_cta = [s for s in summaries if s.cta_rate_per_100 is not None]
    strongest_cta = (
        max(with_cta, key=lambda s: (s.cta_rate_per_100 or 0.0, s.cta_clicks or 0))
        if with_cta
        else None
    )
    weakest_cta = (
        min(with_cta, key=lambda s: (s.cta_rate_per_100 or 0.0, -(s.cta_clicks or 0)))
        if with_cta
        else None
    )
    steepest_drop = (
        max(summaries, key=lambda s: s.drop_off_pct) if summaries else None
    )

    return VideoSegmentAnalysis(
        delivery_id=delivery_id,
        ad_id=ad_id,
        segments=tuple(summaries),
        strongest_cta_segment=strongest_cta,
        weakest_cta_segment=weakest_cta,
        steepest_dropoff_segment=steepest_drop,
    )


def probe_video_duration_sec(video_path: Path) -> Optional[float]:
    """Read video duration in seconds via ffprobe, returning None if unreadable."""
    if not video_path.is_file():
        return None
    try:
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        return float(proc.stdout.strip())
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def extract_video_frames(
    video_path: Path,
    timestamps_sec: list[float],
    output_dir: Path,
) -> tuple[list[Path], list[float]]:
    """Extract JPEG keyframes at specified timestamps using ffmpeg."""
    extracted_paths: list[Path] = []
    extracted_ts: list[float] = []
    if not video_path.is_file():
        return extracted_paths, extracted_ts

    for idx, ts in enumerate(timestamps_sec):
        out_file = output_dir / f"frame_{idx}_{int(round(ts * 1000))}ms.jpg"
        try:
            proc = subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-ss",
                    f"{max(0.0, ts):.3f}",
                    "-i",
                    str(video_path),
                    "-frames:v",
                    "1",
                    "-q:v",
                    "3",
                    str(out_file),
                ],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            if proc.returncode == 0 and out_file.is_file() and out_file.stat().st_size > 0:
                extracted_paths.append(out_file)
                extracted_ts.append(ts)
        except (OSError, subprocess.TimeoutExpired):
            continue
    return extracted_paths, extracted_ts


class MediaInspector:
    """Inspects ad images, carousels, and video segments with memory + optional disk caching."""

    def __init__(
        self,
        vision_backend: Optional[VisionBackend] = None,
        cache_path: Optional[Path] = None,
    ) -> None:
        self._vision_backend = vision_backend
        self._cache_path = cache_path
        self._cache_lock = threading.Lock()
        self._memory_cache: dict[str, VisionInspectionOutput] = {}
        if cache_path and cache_path.is_file():
            try:
                raw = json.loads(cache_path.read_text(encoding="utf-8"))
                for key, payload in raw.items():
                    self._memory_cache[key] = VisionInspectionOutput.model_validate(payload)
            except (OSError, ValueError):
                pass

    def _build_cache_key(
        self,
        ad: Ad,
        resolved_files: list[Path],
        prompt_context: str,
    ) -> str:
        fingerprints = []
        for path in resolved_files:
            try:
                st = path.stat()
                fingerprints.append(f"{path.name}:{st.st_size}:{int(st.st_mtime)}")
            except OSError:
                fingerprints.append(f"{path.name}:missing")
        raw = json.dumps(
            {
                "ad_id": ad.ad_id,
                "media_paths": list(ad.media_paths),
                "files": fingerprints,
                "prompt_context": prompt_context,
            },
            sort_keys=True,
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _save_disk_cache(self) -> None:
        if not self._cache_path:
            return
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {k: v.model_dump() for k, v in self._memory_cache.items()}
        serialized = json.dumps(payload, indent=2, sort_keys=True)
        tmp_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="\n",
                dir=self._cache_path.parent,
                prefix=f".{self._cache_path.stem}.",
                suffix=".tmp",
                delete=False,
            ) as tmp:
                tmp_path = Path(tmp.name)
                tmp.write(serialized)
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(tmp_path, self._cache_path)
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    def inspect_ad(
        self,
        store: DataStore,
        ad: Ad,
        video_segments_by_delivery: Optional[dict[str, tuple[VideoSegmentMetric, ...]]] = None,
        restrictions: tuple[CreativeRestriction, ...] = (),
        prompt_context: str = "",
        target_timestamps_sec: Optional[list[float]] = None,
    ) -> AdMediaInspection:
        """Inspect a single Ad's copy, media files, and visible video segments."""
        resolved_paths = store.get_media_paths_for_ad(ad.ad_id)
        missing_files: list[str] = []
        unreadable_files: list[str] = []
        existing_images: list[Path] = []
        existing_videos: list[Path] = []

        for rel, full in zip(ad.media_paths, resolved_paths):
            if not full.is_file():
                missing_files.append(rel)
                continue
            try:
                if full.stat().st_size == 0:
                    unreadable_files.append(rel)
                    continue
            except OSError:
                unreadable_files.append(rel)
                continue

            suffix = full.suffix.lower()
            if suffix in (".jpg", ".jpeg", ".png", ".webp"):
                # Validate basic JPEG/image header readability
                try:
                    header = full.read_bytes()[:4]
                    if suffix in (".jpg", ".jpeg") and not header.startswith(b"\xff\xd8"):
                        unreadable_files.append(rel)
                        continue
                except OSError:
                    unreadable_files.append(rel)
                    continue
                existing_images.append(full)
            elif suffix == ".mp4":
                existing_videos.append(full)
            else:
                unreadable_files.append(rel)

        # Video segment analysis from strictly as_of-filtered metrics
        video_analyses: list[VideoSegmentAnalysis] = []
        findings: list[CreativeFinding] = []
        if video_segments_by_delivery:
            for delivery_id, segs in sorted(video_segments_by_delivery.items()):
                analysis = analyze_video_segments(delivery_id, ad.ad_id, segs)
                video_analyses.append(analysis)
                strong = analysis.strongest_cta_segment
                weak = analysis.weakest_cta_segment
                if (
                    strong is not None
                    and weak is not None
                    and strong.segment_report_id != weak.segment_report_id
                    and (strong.cta_rate_per_100 or 0.0) > (weak.cta_rate_per_100 or 0.0)
                    and strong.segment_start_ms > 0
                ):
                    findings.append(
                        CreativeFinding(
                            ad_id=ad.ad_id,
                            kind="improvement",
                            element="video opening",
                            reference=strong.timestamp_label,
                            detail=(
                                f"Segment {strong.timestamp_label} in {delivery_id} drew "
                                f"{strong.cta_clicks} CTA clicks across {strong.playbacks_at_start} "
                                f"playbacks ({strong.cta_rate_per_100} per 100), versus "
                                f"{weak.cta_rate_per_100} per 100 in {weak.timestamp_label}."
                            ),
                            evidence_refs=(strong.segment_report_id, weak.segment_report_id, ad.ad_id),
                        )
                    )

        # Classify media type
        if not ad.media_paths:
            media_type: Literal["text_only", "image", "carousel", "video", "mixed", "missing"] = "text_only"
        elif missing_files and not existing_images and not existing_videos:
            media_type = "missing"
        elif existing_videos and not existing_images:
            media_type = "video"
        elif len(existing_images) > 1 and not existing_videos:
            media_type = "carousel"
        elif len(existing_images) == 1 and not existing_videos:
            media_type = "image"
        elif existing_images and existing_videos:
            media_type = "mixed"
        else:
            media_type = "missing"

        # Probe video metadata and validate video readability
        video_duration: Optional[float] = None
        extracted_ts: list[float] = []
        for vid in existing_videos:
            dur = probe_video_duration_sec(vid)
            if dur is None:
                rel = str(vid.relative_to(store.config.dataset_dir))
                unreadable_files.append(rel)
            else:
                video_duration = dur

        for rel in missing_files:
            findings.append(
                CreativeFinding(
                    ad_id=ad.ad_id,
                    kind="unavailable",
                    element="media asset",
                    detail=f"Media file missing on disk: {rel}",
                    evidence_refs=(ad.ad_id,),
                )
            )
        for rel in unreadable_files:
            findings.append(
                CreativeFinding(
                    ad_id=ad.ad_id,
                    kind="unavailable",
                    element="media asset",
                    detail=f"Media file is unreadable or corrupt: {rel}",
                    evidence_refs=(ad.ad_id,),
                )
            )

        # Check deterministic copy/CTA/media-attachment restrictions
        for rest in restrictions:
            if rest.ad_id is not None and rest.ad_id != ad.ad_id:
                continue
            if rest.blocks_ad_by_limit:
                findings.append(
                    CreativeFinding(
                        ad_id=ad.ad_id,
                        kind="mismatch",
                        element="ad copy / placement restriction",
                        detail=rest.requirement_text,
                        evidence_refs=(rest.source_id, ad.ad_id),
                    )
                )

        # Multimodal vision inspection (with cache) when vision_backend is provided
        visual_performed = False
        from_cache = False
        visual_summary: Optional[str] = None
        detected_elements: tuple[str, ...] = ()
        compliance_matches: dict[str, bool] = {}

        if self._vision_backend is not None and (existing_images or (existing_videos and video_duration is not None)):
            files_for_key = existing_images + existing_videos
            cache_key = self._build_cache_key(ad, files_for_key, prompt_context)
            with self._cache_lock:
                cached = self._memory_cache.get(cache_key)
            if cached is not None:
                visual_performed = True
                from_cache = True
                visual_summary = cached.visual_summary
                detected_elements = cached.detected_elements
                compliance_matches = dict(cached.compliance_matches)
            else:
                if existing_images and not existing_videos:
                    vision_out = self._vision_backend.inspect_images(
                        ad, existing_images, prompt_context
                    )
                    visual_performed = True
                else:
                    # Extract video frames aligned to segment midpoints or default evenly spaced timestamps
                    vid = existing_videos[0]
                    ts_list = list(target_timestamps_sec or [])
                    if not ts_list and video_analyses:
                        ts_list = [
                            round((seg.segment_start_ms + seg.segment_end_ms) / 2000.0, 2)
                            for seg in video_analyses[0].segments
                        ]
                    if not ts_list and video_duration is not None:
                        ts_list = [
                            round(video_duration * frac, 2)
                            for frac in (0.1, 0.35, 0.65, 0.9)
                        ]
                    with tempfile.TemporaryDirectory() as tmp_dir:
                        frame_paths, extracted_ts = extract_video_frames(
                            vid, ts_list, Path(tmp_dir)
                        )
                        if frame_paths:
                            vision_out = self._vision_backend.inspect_images(
                                ad, frame_paths, prompt_context
                            )
                            visual_performed = True
                        else:
                            vision_out = None

                if visual_performed and vision_out is not None:
                    visual_summary = vision_out.visual_summary
                    detected_elements = vision_out.detected_elements
                    compliance_matches = dict(vision_out.compliance_matches)
                    with self._cache_lock:
                        self._memory_cache[cache_key] = vision_out
                        self._save_disk_cache()

        if missing_files or (unreadable_files and not existing_images and not video_analyses):
            status: Literal["inspected", "segments_only", "unavailable"] = "unavailable"
        elif not visual_performed and video_analyses:
            status = "segments_only"
        else:
            status = "inspected"

        return AdMediaInspection(
            ad_id=ad.ad_id,
            media_type=media_type,
            media_paths=ad.media_paths,
            missing_files=tuple(missing_files),
            unreadable_files=tuple(unreadable_files),
            video_duration_sec=video_duration,
            extracted_frame_timestamps_sec=tuple(extracted_ts),
            visual_inspection_performed=visual_performed,
            from_cache=from_cache,
            visual_summary=visual_summary,
            detected_elements=detected_elements,
            compliance_matches=compliance_matches,
            video_analyses=tuple(video_analyses),
            findings=tuple(findings),
            status=status,
        )

    def inspect_case_media(
        self,
        store: DataStore,
        case_id: str,
        snapshot: Optional[TemporalCaseSnapshot] = None,
        extracted_rules: Optional[ExtractedRules] = None,
        ad_ids: Optional[list[str]] = None,
        force: bool = False,
    ) -> MediaInspectionReport:
        """Inspect relevant ads for case_id only when creative/media details are relevant."""
        request = store.get_request_by_case_id(case_id)
        if request is None:
            raise KeyError(f"Unknown case_id: {case_id!r}")

        snap = snapshot or build_temporal_case_snapshot(store, case_id)
        relevant, trigger_reasons = should_inspect_media(request, extracted_rules, snap)
        if not relevant and not force:
            return MediaInspectionReport(
                case_id=case_id,
                inspection_triggered=False,
                trigger_reasons=(),
            )

        deliveries = store.get_deliveries_by_case_id(case_id)
        if ad_ids is None:
            target_ad_ids = sorted({d.ad_id for d in deliveries})
        else:
            target_ad_ids = list(dict.fromkeys(ad_ids))

        prompt_parts = [request.question]
        restrictions = extracted_rules.creative_restrictions if extracted_rules else ()
        if restrictions:
            prompt_parts.extend(r.requirement_text for r in restrictions)
        prompt_context = "\n".join(prompt_parts)

        inspections: list[AdMediaInspection] = []
        all_findings: list[CreativeFinding] = []
        refs: list[str] = []

        for aid in target_ad_ids:
            ad = store.get_ad(aid)
            if ad is None:
                continue
            ad_vsegs = {
                d.delivery_id: snap.video_segments_by_delivery_id[d.delivery_id]
                for d in deliveries
                if d.ad_id == aid and d.delivery_id in snap.video_segments_by_delivery_id
            }
            insp = self.inspect_ad(
                store=store,
                ad=ad,
                video_segments_by_delivery=ad_vsegs,
                restrictions=restrictions,
                prompt_context=prompt_context,
            )
            inspections.append(insp)
            all_findings.extend(insp.findings)
            refs.append(aid)
            for f in insp.findings:
                refs.extend(f.evidence_refs)

        dedup_refs = tuple(dict.fromkeys(refs))
        return MediaInspectionReport(
            case_id=case_id,
            inspection_triggered=True,
            trigger_reasons=trigger_reasons if trigger_reasons else ("forced",),
            ads_inspected=tuple(inspections),
            findings=tuple(all_findings),
            evidence_refs=dedup_refs,
        )
