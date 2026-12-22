import React from "react";

interface MarkdownDossierProps {
  text: string;
  source?: string;
}

export const MarkdownDossier: React.FC<MarkdownDossierProps> = ({ text, source }) => {
  const lines = (text || "").split("\n");

  const renderInline = (content: string) => {
    const parts = content.split(/(\*\*.*?\*\*|`.*?`)/g);
    return parts.map((part, idx) => {
      if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
        return (
          <strong key={idx} style={{ color: "var(--text-main)", fontWeight: 600 }}>
            {part.slice(2, -2)}
          </strong>
        );
      }
      if (part.startsWith("`") && part.endsWith("`") && part.length > 2) {
        return (
          <code
            key={idx}
            className="mono"
            style={{
              background: "var(--bg-elevated)",
              color: "var(--cyan)",
              padding: "1px 5px",
              borderRadius: 4,
              fontSize: "0.88em",
              border: "1px solid var(--border)",
            }}
          >
            {part.slice(1, -1)}
          </code>
        );
      }
      return <React.Fragment key={idx}>{part}</React.Fragment>;
    });
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
      {source && (
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <span
            className="mono"
            style={{
              fontSize: 10.5,
              textTransform: "uppercase",
              letterSpacing: "0.06em",
              color: "var(--text-muted)",
              fontWeight: 600,
            }}
          >
            Grounded Scientific Dossier
          </span>
          <span
            className={`pill mono ${source.includes("ADAPTION") || source.includes("STACK") ? "known" : "noise"}`}
            style={{ fontSize: 10 }}
          >
            {source}
          </span>
        </div>
      )}

      <div style={{ fontSize: 12.8, lineHeight: 1.58, color: "var(--text-muted)" }}>
        {lines.map((rawLine, i) => {
          const line = rawLine.trim();
          if (!line) return <div key={i} style={{ height: 5 }} />;

          if (line.startsWith("### ")) {
            return (
              <h4
                key={i}
                className="font-display"
                style={{
                  margin: "8px 0 6px",
                  fontSize: 14,
                  fontWeight: 600,
                  color: "var(--text-main)",
                  borderBottom: "1px solid var(--border)",
                  paddingBottom: 4,
                }}
              >
                {renderInline(line.slice(4))}
              </h4>
            );
          }

          if (line.startsWith("## ")) {
            return (
              <h3
                key={i}
                className="font-display"
                style={{ margin: "10px 0 6px", fontSize: 15, fontWeight: 700, color: "var(--text-main)" }}
              >
                {renderInline(line.slice(3))}
              </h3>
            );
          }

          if (line.startsWith("- ") || line.startsWith("* ")) {
            return (
              <div key={i} style={{ display: "flex", gap: 8, paddingLeft: 4, marginBottom: 4 }}>
                <span style={{ color: "var(--emerald)", fontWeight: 700 }}>•</span>
                <span>{renderInline(line.slice(2))}</span>
              </div>
            );
          }

          return (
            <p key={i} style={{ margin: "0 0 4px" }}>
              {renderInline(line)}
            </p>
          );
        })}
      </div>
    </div>
  );
};
