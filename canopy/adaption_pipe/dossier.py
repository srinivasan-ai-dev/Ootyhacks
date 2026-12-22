"""Pillar 5: Grounded Dossiers & Question Answering (Adaption Stack -> Deterministic Offline Fallback)."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any

from canopy.config import CONFIG, get_adaption_key


def build_offline_dossier(detection_payload: dict[str, Any]) -> dict[str, Any]:
    """Deterministic zero-hallucination scientific dossier strictly from computed numbers."""
    gate = detection_payload.get("gate_status", "AMBIGUOUS")
    sub = detection_payload.get("gate_substatus", "NONE")
    taxon = detection_payload.get("predicted_common_name") or detection_payload.get("predicted_taxon")
    backoff_rank = detection_payload.get("taxonomic_backoff_rank")
    backoff_lbl = detection_payload.get("taxonomic_backoff_label")
    prio = detection_payload.get("priority_score", 0.0)
    eco = detection_payload.get("eco_plausibility", 0.75)
    alpha_a = detection_payload.get("audio_reliability", 0.0)
    alpha_v = detection_payload.get("vision_reliability", 0.0)
    ood = detection_payload.get("ood_distance", 0.0)
    xai = detection_payload.get("xai_evidence") or {}
    audio_diag = xai.get("audio_diagnostics") or {}
    vis_diag = xai.get("vision_diagnostics") or {}

    citations: list[str] = [
        f"gate_status={gate}",
        f"priority_score={prio:.1f}",
        f"alpha_a={alpha_a:.2f}",
        f"alpha_v={alpha_v:.2f}",
        f"ood_distance={ood:.2f}",
        f"eco_plausibility={eco:.2f}",
    ]
    if audio_diag.get("present"):
        citations.append(f"snr_active_db={audio_diag.get('snr_active_db')}")
        citations.append(f"ndsi={audio_diag.get('ndsi')}")
        citations.append(f"aci_norm={audio_diag.get('aci_norm')}")
    if vis_diag.get("present"):
        citations.append(f"sharpness={vis_diag.get('sharpness_score')}")
        citations.append(f"haze_fog={vis_diag.get('haze_fog_index')}")

    if gate == "KNOWN_SPECIES":
        headline = f"Verified Observation: {taxon}"
        if sub == "KNOWN_WITH_ECOLOGICAL_ANOMALY":
            action = "Schedule field transect check: perceptual ID is strong, but elevation/habitat/diel telemetry conflicts with species baseline."
        else:
            action = "Archive to confirmed biodiversity ledger; routine ecological occurrence."
    elif gate == "UNFAMILIAR_BIOLOGICAL":
        headline = f"Unfamiliar Biological Discovery (Backoff {backoff_rank}: {backoff_lbl})"
        action = "Escalate for expert bioacoustic/taxonomic voucher inspection and monitor cluster recurrence across adjacent sites."
    elif gate == "NOISE_ARTEFACT":
        if sub == "ANTHROPOGENIC_THREAT":
            headline = "Anthropogenic Disturbance Alert (Non-Wildlife Acoustic/Visual Threat)"
            action = "Dispatch ranger patrol / verify acoustic disturbance timestamp at sensor site."
        else:
            headline = "Environmental Noise / Blank Frame Filtered"
            action = "Exclude from biological richness counts; retained in sensor health audit log."
    else:
        headline = f"Ambiguous / Low-Confidence Observation ({sub})"
        action = "Hold for human verification or pair with adjacent camera-trap burst frames."

    reasons = " ".join(xai.get("decision_rationale") or [])
    dossier_text = (
        f"### {headline}\n"
        f"- **Adjudication:** `{gate}` (Substatus: `{sub}`), **Priority:** `{prio:.1f}/100`\n"
        f"- **Modality Reliability:** Audio `alpha_a={alpha_a:.2f}`, Vision `alpha_v={alpha_v:.2f}`, Ecological `P_e={eco:.2f}`\n"
        f"- **Evidence Rationale:** {reasons}\n"
        f"- **Recommended Scientific Action:** {action}"
    )
    return {
        "dossier_text": dossier_text,
        "dossier_source": "OFFLINE_DETERMINISTIC",
        "fallback_used": True,
        "grounded_evidence_keys": citations,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def generate_grounded_dossier(
    detection_payload: dict[str, Any],
    adapted_dataset_id: str | None = None,
) -> dict[str, Any]:
    """Use Adaption Stack (online, store=False) if enabled, else offline deterministic builder."""
    if CONFIG.offline_mode:
        return build_offline_dossier(detection_payload)

    api_key = get_adaption_key("data") or get_adaption_key("reserve")
    stack_name = os.getenv("ADAPTION_STACK_NAME", "").strip()
    if not api_key or not stack_name:
        return build_offline_dossier(detection_payload)

    try:
        from adaption import Adaption

        client = Adaption(api_key=api_key, timeout=8.0)
        compact_payload = {
            "obs_id": detection_payload.get("obs_id"),
            "gate_status": detection_payload.get("gate_status"),
            "gate_substatus": detection_payload.get("gate_substatus"),
            "predicted_taxon": detection_payload.get("predicted_taxon"),
            "taxonomic_backoff": {
                "rank": detection_payload.get("taxonomic_backoff_rank"),
                "label": detection_payload.get("taxonomic_backoff_label"),
                "score": detection_payload.get("taxonomic_backoff_score"),
            },
            "priority_score": detection_payload.get("priority_score"),
            "eco_plausibility": detection_payload.get("eco_plausibility"),
            "audio_reliability": detection_payload.get("audio_reliability"),
            "vision_reliability": detection_payload.get("vision_reliability"),
            "conflict_reason": detection_payload.get("conflict_reason"),
            "rationale": (detection_payload.get("xai_evidence") or {}).get("decision_rationale"),
        }
        tools = [{"type": "file_search", "dataset_ids": [adapted_dataset_id]}] if adapted_dataset_id else []
        resp = client.responses.create(
            model=f"stack:{stack_name}",
            instructions=(
                "Write a concise, evidence-cited ecological field dossier in markdown (4 bullet points max). "
                "Cite ONLY telemetry fields present in the JSON payload. Never invent species IDs."
            ),
            input=json.dumps(compact_payload),
            tools=tools,
            store=False,
        )
        out_text = getattr(resp, "output_text", None) or str(resp)
        if not out_text.strip():
            return build_offline_dossier(detection_payload)
        return {
            "dossier_text": out_text.strip(),
            "dossier_source": "ADAPTION_RESPONSES",
            "fallback_used": False,
            "grounded_evidence_keys": list(compact_payload.keys()),
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
    except Exception:
        return build_offline_dossier(detection_payload)

