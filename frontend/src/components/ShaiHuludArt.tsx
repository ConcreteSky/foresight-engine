import React, { useMemo } from "react";

interface SandwormMawMarkProps {
  size?: number;
}

/**
 * Front-facing 2D pen-and-ink circular sandworm maw mark:
 * organic irregular outer ring, 56 fine radiating inward ink teeth,
 * Discord dark-gray (#1e1f22) center void, and a single pinpoint 2.5px Fremen blue (#1d6fff) core dot.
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
      const harmonic =
        Math.sin(i * 3.7) * 2.4 + Math.cos(i * 7.1) * 1.8 + (i % 2 === 0 ? 2.2 : -1.5);
      const outerR = 44.5 + Math.sin(i * 2.3) * 1.1;
      const innerR = Math.max(15.5, 22.5 + harmonic);
      items.push({
        x1: cx + Math.cos(angle) * outerR,
        y1: cy + Math.sin(angle) * outerR,
        x2: cx + Math.cos(angle) * innerR,
        y2: cy + Math.sin(angle) * innerR,
        stroke: i % 3 === 0 ? "#dbdee1" : "#80848e",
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
      <path
        d="M 50 4.5 C 75.5 4.2, 95.8 24.1, 95.3 50.2 C 94.9 75.8, 75.1 95.6, 49.8 95.4 C 24.2 95.2, 4.4 75.4, 4.7 49.9 C 5.0 24.5, 24.6 4.8, 50 4.5 Z"
        fill="#1e1f22"
        stroke="#b5bac1"
        strokeWidth={1.2}
      />
      <circle cx={50} cy={50} r={41.2} fill="none" stroke="#4e5058" strokeWidth={0.75} />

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

      <circle cx={50} cy={50} r={14.2} fill="#1e1f22" />
      <circle cx={50} cy={50} r={2.5} fill="#1d6fff" />
    </svg>
  );
});

interface SandwormBackdropProps {
  variant?: "intro" | "workspace";
}

/**
 * Full-span 2D pen-and-ink segmented sandworm undulating smoothly in a sweeping S-curve
 * from the far left edge across the lower/middle backdrop to the far right edge.
 */
export const SandwormBackdrop: React.FC<SandwormBackdropProps> = React.memo(({ variant = "workspace" }) => {
  const opacity = variant === "intro" ? 0.14 : 0.11;

  const segments = useMemo(() => {
    const count = 44;
    const pts: Array<{ x: number; y: number; r: number; angle: number; idx: number }> = [];
    for (let i = 0; i < count; i++) {
      const t = i / (count - 1);
      const x = -40 + t * 1680;
      const y = 310 + Math.sin(t * Math.PI * 2.15 - 0.5) * 118 + Math.cos(t * Math.PI * 1.1) * 24;
      const dy =
        Math.cos(t * Math.PI * 2.15 - 0.5) * 118 * (Math.PI * 2.15) -
        Math.sin(t * Math.PI * 1.1) * 24 * (Math.PI * 1.1);
      const angle = (Math.atan2(dy / 1680, 1) * 180) / Math.PI;
      // Gently tapers toward the far ends, thickest through the sweeping mid-arch
      const r = 34 + Math.sin(t * Math.PI) * 32;
      pts.push({ x, y, r, angle, idx: i });
    }
    return pts;
  }, []);

  return (
    <div className="worm-backdrop-layer" aria-hidden="true" style={{ opacity }}>
      <svg className="worm-backdrop-svg" viewBox="0 0 1600 520" preserveAspectRatio="xMidYMax slice">
        {/* Upper and lower continuous graphite silhouette contours */}
        <path
          d="M -40 270 C 220 120, 480 120, 760 250 C 1040 380, 1320 390, 1640 220"
          fill="none"
          stroke="#80848e"
          strokeWidth="1.25"
        />
        <path
          d="M -40 365 C 220 225, 480 235, 760 365 C 1040 495, 1320 490, 1640 315"
          fill="none"
          stroke="#5c5f66"
          strokeWidth="1.15"
        />
        <path
          d="M -40 318 C 220 172, 480 178, 760 308 C 1040 438, 1320 440, 1640 268"
          fill="none"
          stroke="#5c5f66"
          strokeWidth="0.75"
          strokeDasharray="4 6"
        />

        {/* Ribbed pen-and-ink segment arcs & stipple shading */}
        {segments.map((seg) => (
          <g
            key={seg.idx}
            transform={`translate(${seg.x.toFixed(1)}, ${seg.y.toFixed(1)}) rotate(${seg.angle.toFixed(1)})`}
          >
            <path
              d={`M 0 ${(-seg.r).toFixed(1)} C ${(seg.r * 0.42).toFixed(1)} ${(-seg.r * 0.5).toFixed(1)}, ${(seg.r * 0.42).toFixed(1)} ${(seg.r * 0.5).toFixed(1)}, 0 ${seg.r.toFixed(1)}`}
              fill="none"
              stroke={seg.idx % 2 === 0 ? "#80848e" : "#5c5f66"}
              strokeWidth={seg.idx % 3 === 0 ? 1.15 : 0.8}
            />
            <circle cx={seg.r * 0.14} cy={-seg.r * 0.45} r={1.0} fill="#80848e" />
            <circle cx={-seg.r * 0.08} cy={seg.r * 0.35} r={0.85} fill="#5c5f66" />
          </g>
        ))}
      </svg>
    </div>
  );
});
