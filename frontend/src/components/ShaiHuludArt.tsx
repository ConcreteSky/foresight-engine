import React, { useMemo } from "react";

interface SandwormMawMarkProps {
  size?: number;
}

/**
 * Front-facing 2D pen-and-ink circular sandworm maw mark:
 * organic irregular outer ring, 56 fine radiating inward ink teeth of varying lengths,
 * stark #080808 center void, and a single pinpoint 2.5px Fremen Eye Blue (#1d6fff) core dot.
 */
export const SandwormMawMark: React.FC<SandwormMawMarkProps> = React.memo(({ size = 24 }) => {
  const spines = useMemo(() => {
    const count = 56;
    const cx = 50;
    const cy = 50;
    const items: Array<{
      x1: number;
      y1: number;
      x2: number;
      y2: number;
      stroke: string;
      width: number;
    }> = [];

    for (let i = 0; i < count; i++) {
      const angle = (i / count) * Math.PI * 2;
      // Deterministic organic length variation (no Math.random so SSR/tests are stable)
      const harmonic =
        Math.sin(i * 3.7) * 2.4 + Math.cos(i * 7.1) * 1.8 + (i % 2 === 0 ? 2.2 : -1.5);
      const outerR = 44.5 + Math.sin(i * 2.3) * 1.1;
      const innerR = Math.max(15.5, 22.5 + harmonic);
      items.push({
        x1: cx + Math.cos(angle) * outerR,
        y1: cy + Math.sin(angle) * outerR,
        x2: cx + Math.cos(angle) * innerR,
        y2: cy + Math.sin(angle) * innerR,
        stroke: i % 3 === 0 ? "#d4d4d4" : "#6e6e6e",
        width: i % 4 === 0 ? 1.05 : 0.72,
      });
    }
    return items;
  }, []);

  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 100 100"
      aria-hidden="true"
      style={{ display: "block", flexShrink: 0 }}
    >
      {/* Organic slightly irregular outer pen ring */}
      <path
        d="M 50 4.5 C 75.5 4.2, 95.8 24.1, 95.3 50.2 C 94.9 75.8, 75.1 95.6, 49.8 95.4 C 24.2 95.2, 4.4 75.4, 4.7 49.9 C 5.0 24.5, 24.6 4.8, 50 4.5 Z"
        fill="#080808"
        stroke="#a3a3a3"
        strokeWidth={1.2}
      />
      <circle cx={50} cy={50} r={41.2} fill="none" stroke="#383838" strokeWidth={0.7} />

      {/* 56 fine radiating inward ink teeth */}
      {spines.map((s, idx) => (
        <line
          key={idx}
          x1={s.x1.toFixed(2)}
          y1={s.y1.toFixed(2)}
          x2={s.x2.toFixed(2)}
          y2={s.y2.toFixed(2)}
          stroke={s.stroke}
          strokeWidth={s.width}
          strokeLinecap="round"
        />
      ))}

      {/* Stark ink void + single pinpoint Fremen blue dot */}
      <circle cx={50} cy={50} r={14.2} fill="#080808" />
      <circle cx={50} cy={50} r={2.5} fill="#1d6fff" />
    </svg>
  );
});

interface SandwormCornerArtProps {
  variant: "intro" | "workspace";
}

/**
 * Minimalist 2D pen-and-ink side-profile curving segmented sandworms arching subtly
 * out of the bottom-left and top-right corners (pointer-events: none; z-index: 0).
 */
export const SandwormCornerArt: React.FC<SandwormCornerArtProps> = React.memo(({ variant }) => {
  const opacity = variant === "intro" ? 0.14 : 0.08;
  const ridgeIndices = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

  return (
    <div className="corner-art-layer" aria-hidden="true" style={{ opacity }}>
      {/* Bottom-left arching segmented sandworm */}
      <svg
        width="440"
        height="340"
        viewBox="0 0 440 340"
        style={{ position: "absolute", left: -12, bottom: -14 }}
      >
        {/* Outer body silhouette */}
        <path
          d="M -10 350 C 18 220, 96 122, 232 96 C 288 85, 344 98, 376 124 C 344 162, 294 188, 240 202 C 154 224, 98 278, 86 355"
          fill="none"
          stroke="#8a8a8a"
          strokeWidth="1.25"
        />
        <path
          d="M 14 352 C 42 238, 112 146, 236 120 C 284 110, 328 119, 356 138"
          fill="none"
          stroke="#525252"
          strokeWidth="0.85"
          strokeDasharray="3 4"
        />
        {/* Concentric ribbed segment ridge arcs */}
        {ridgeIndices.map((i) => {
          const t = i / 11;
          const x = 18 + t * 310;
          const y = 328 - Math.sin(t * Math.PI * 0.72) * 208;
          const rx = 34 - t * 14;
          const ry = 52 - t * 20;
          const rot = -58 + t * 76;
          return (
            <g key={`bl-${i}`} transform={`translate(${x.toFixed(1)}, ${y.toFixed(1)}) rotate(${rot.toFixed(1)})`}>
              <path
                d={`M ${-rx} 0 A ${rx} ${ry} 0 0 1 ${rx} 0`}
                fill="none"
                stroke={i % 2 === 0 ? "#8a8a8a" : "#525252"}
                strokeWidth={i % 2 === 0 ? 1.1 : 0.75}
              />
              <circle cx={0} cy={-ry * 0.45} r={0.9} fill="#8a8a8a" />
              <circle cx={-rx * 0.4} cy={-ry * 0.25} r={0.75} fill="#525252" />
            </g>
          );
        })}
      </svg>

      {/* Top-right arching segmented sandworm */}
      <svg
        width="400"
        height="300"
        viewBox="0 0 400 300"
        style={{ position: "absolute", right: -16, top: -12 }}
      >
        <path
          d="M 412 -10 C 378 96, 304 176, 174 198 C 122 206, 74 192, 46 168 C 76 132, 122 108, 174 96 C 254 78, 306 38, 322 -12"
          fill="none"
          stroke="#8a8a8a"
          strokeWidth="1.2"
        />
        {ridgeIndices.slice(0, 10).map((i) => {
          const t = i / 9;
          const x = 370 - t * 285;
          const y = 18 + Math.sin(t * Math.PI * 0.72) * 158;
          const rx = 28 - t * 11;
          const ry = 44 - t * 16;
          const rot = 122 - t * 74;
          return (
            <g key={`tr-${i}`} transform={`translate(${x.toFixed(1)}, ${y.toFixed(1)}) rotate(${rot.toFixed(1)})`}>
              <path
                d={`M ${-rx} 0 A ${rx} ${ry} 0 0 1 ${rx} 0`}
                fill="none"
                stroke={i % 2 === 0 ? "#8a8a8a" : "#525252"}
                strokeWidth={i % 2 === 0 ? 1.05 : 0.7}
              />
              <circle cx={0} cy={-ry * 0.4} r={0.85} fill="#8a8a8a" />
            </g>
          );
        })}
      </svg>
    </div>
  );
});
