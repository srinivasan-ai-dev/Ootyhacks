import type { GateStatus, GateSubstatus } from "../types/canopy";

const GATE_LABEL: Record<GateStatus, { text: string; cls: string }> = {
  KNOWN_SPECIES: { text: "KNOWN SPECIES", cls: "known" },
  UNFAMILIAR_BIOLOGICAL: { text: "UNFAMILIAR BIOLOGICAL", cls: "unfamiliar" },
  AMBIGUOUS: { text: "AMBIGUOUS / LOW CONF", cls: "ambiguous" },
  NOISE_ARTEFACT: { text: "NOISE / ARTEFACT", cls: "noise" },
};

export function GateBadge({
  gate,
  substatus,
}: {
  gate: GateStatus;
  substatus?: GateSubstatus;
}) {
  const cfg = GATE_LABEL[gate] ?? { text: gate, cls: "noise" };
  return (
    <span style={{ display: "inline-flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
      <span className={`pill ${cfg.cls}`}>{cfg.text}</span>
      {substatus && substatus !== "NONE" && (
        <span
          className={`pill ${
            substatus === "ANTHROPOGENIC_THREAT"
              ? "threat"
              : substatus === "CLEAN_CO_OCCURRENCE"
                ? "known"
                : "ambiguous"
          }`}
        >
          {substatus.replaceAll("_", " ")}
        </span>
      )}
    </span>
  );
}

