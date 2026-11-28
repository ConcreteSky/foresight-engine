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
 * Minimalist pen-and-ink Arrakis Sandworm (Shai-Hulud) coiling in a sweeping S-curve
 * from bottom-left to top-right across the full viewport, with mathematically exact
 * tubular contours, overlapping armored ring segments, and an open crysknife-toothed maw.
 */
export const SandwormBackdrop: React.FC<SandwormBackdropProps> = React.memo(({ variant = "workspace" }) => {
  const opacity = variant === "intro" ? 0.22 : 0.14;

  const geometry = useMemo(() => {
    // Sweeping S-curve cubic Bezier from bottom-left (-80, 870) to top-right (1450, 140)
    const p0 = { x: -80, y: 870 };
    const p1 = { x: 640, y: 940 };
    const p2 = { x: 620, y: 20 };
    const p3 = { x: 1445, y: 145 };

    const evalPoint = (t: number) => {
      const u = 1 - t;
      const x =
        u * u * u * p0.x + 3 * u * u * t * p1.x + 3 * u * t * t * p2.x + t * t * t * p3.x;
      const y =
        u * u * u * p0.y + 3 * u * u * t * p1.y + 3 * u * t * t * p2.y + t * t * t * p3.y;
      const dx =
        3 * u * u * (p1.x - p0.x) + 6 * u * t * (p2.x - p1.x) + 3 * t * t * (p3.x - p2.x);
      const dy =
        3 * u * u * (p1.y - p0.y) + 6 * u * t * (p2.y - p1.y) + 3 * t * t * (p3.y - p2.y);
      const len = Math.hypot(dx, dy) || 1;
      const tx = dx / len;
      const ty = dy / len;
      // Unit normal pointing "up-left" of travel direction
      const nx = -ty;
      const ny = tx;
      // Tapered tail (bottom-left) swelling into massive Arrakis worm body & flared collar at head
      const r = 16 + 74 * Math.pow(t, 0.58) + 12 * Math.sin(t * Math.PI * 0.85);
      return { x, y, tx, ty, nx, ny, r };
    };

    const samples = 84;
    const upperPts: string[] = [];
    const lowerPts: string[] = [];
    const spinePts: string[] = [];

    for (let i = 0; i <= samples; i++) {
      const t = i / samples;
      const p = evalPoint(t);
      const ux = p.x + p.nx * p.r;
      const uy = p.y + p.ny * p.r;
      const lx = p.x - p.nx * p.r;
      const ly = p.y - p.ny * p.r;
      upperPts.push(`${ux.toFixed(1)} ${uy.toFixed(1)}`);
      lowerPts.push(`${lx.toFixed(1)} ${ly.toFixed(1)}`);
      spinePts.push(`${p.x.toFixed(1)} ${p.y.toFixed(1)}`);
    }

    const upperPath = `M ${upperPts[0]} L ${upperPts.slice(1).join(" L ")}`;
    const lowerPath = `M ${lowerPts[0]} L ${lowerPts.slice(1).join(" L ")}`;
    const bodyFillPath = `M ${upperPts[0]} L ${upperPts.slice(1).join(" L ")} L ${[...lowerPts].reverse().join(" L ")} Z`;
    const dorsalRidgePath = `M ${spinePts[0]} L ${spinePts.slice(1).join(" L ")}`;

    // 64 overlapping armored chitin ring plates strictly following the S-curve normal & tangent
    const ringCount = 64;
    const rings: Array<{
      idx: number;
      mainArc: string;
      shadowArc: string;
      hatchTicks: Array<{ x1: number; y1: number; x2: number; y2: number }>;
    }> = [];

    for (let i = 2; i < ringCount; i++) {
      const t = i / ringCount;
      const p = evalPoint(t);
      const ux = p.x + p.nx * p.r;
      const uy = p.y + p.ny * p.r;
      const lx = p.x - p.nx * p.r;
      const ly = p.y - p.ny * p.r;
      // Cylindrical foreshortening: ring bows slightly forward along tangent
      const bulge = p.r * 0.44;
      const cx = p.x + p.tx * bulge;
      const cy = p.y + p.ty * bulge;
      const mainArc = `M ${ux.toFixed(1)} ${uy.toFixed(1)} Q ${cx.toFixed(1)} ${cy.toFixed(1)}, ${lx.toFixed(1)} ${ly.toFixed(1)}`;

      // Subtle trailing shadow crease behind each armored plate
      const lag = Math.min(7, p.r * 0.11);
      const sx1 = ux - p.tx * lag;
      const sy1 = uy - p.ty * lag;
      const sx2 = lx - p.tx * lag;
      const sy2 = ly - p.ty * lag;
      const scx = cx - p.tx * lag;
      const scy = cy - p.ty * lag;
      const shadowArc = `M ${sx1.toFixed(1)} ${sy1.toFixed(1)} Q ${scx.toFixed(1)} ${scy.toFixed(1)}, ${sx2.toFixed(1)} ${sy2.toFixed(1)}`;

      // Minimalist pen-and-ink shading ticks along the lower belly edge
      const hatchTicks: Array<{ x1: number; y1: number; x2: number; y2: number }> = [];
      if (i % 2 === 0 && p.r > 32) {
        const tickLen = Math.min(14, p.r * 0.22);
        const bx = p.x - p.nx * (p.r * 0.88);
        const by = p.y - p.ny * (p.r * 0.88);
        hatchTicks.push({
          x1: bx,
          y1: by,
          x2: bx + p.nx * tickLen + p.tx * 3,
          y2: by + p.ny * tickLen + p.ty * 3,
        });
      }
      rings.push({ idx: i, mainArc, shadowArc, hatchTicks });
    }

    // Iconic open Arrakis Sandworm Maw at the top-right leading end (t = 1.0)
    const head = evalPoint(1.0);
    const headAngle = (Math.atan2(head.ty, head.tx) * 180) / Math.PI;
    const mawRx = head.r * 0.44;
    const mawRy = head.r * 1.04;
    const teethCount = 34;
    const teeth: Array<{ x1: number; y1: number; x2: number; y2: number; major: boolean }> = [];
    for (let i = 0; i < teethCount; i++) {
      const a = (i / teethCount) * Math.PI * 2;
      const major = i % 2 === 0;
      const innerScale = major ? 0.42 : 0.62;
      teeth.push({
        x1: Math.cos(a) * mawRx,
        y1: Math.sin(a) * mawRy,
        x2: Math.cos(a) * mawRx * innerScale,
        y2: Math.sin(a) * mawRy * innerScale,
        major,
      });
    }

    return {
      upperPath,
      lowerPath,
      bodyFillPath,
      dorsalRidgePath,
      rings,
      head,
      headAngle,
      mawRx,
      mawRy,
      teeth,
    };
  }, []);

  return (
    <div className="worm-backdrop-layer" aria-hidden="true" style={{ opacity }}>
      <svg className="worm-backdrop-svg" viewBox="0 0 1600 900" preserveAspectRatio="xMidYMid slice">
        {/* Solid dark tubular body silhouette so the S-coil reads cleanly */}
        <path d={geometry.bodyFillPath} fill="#1e1f22" />

        {/* Subtle dorsal ridge centerline */}
        <path
          d={geometry.dorsalRidgePath}
          fill="none"
          stroke="#4e5058"
          strokeWidth="0.9"
          strokeDasharray="6 10"
        />

        {/* Overlapping armored Shai-Hulud ring segments */}
        {geometry.rings.map((ring) => (
          <g key={ring.idx}>
            <path
              d={ring.shadowArc}
              fill="none"
              stroke="#4e5058"
              strokeWidth="0.7"
            />
            <path
              d={ring.mainArc}
              fill="none"
              stroke={ring.idx % 3 === 0 ? "#b5bac1" : "#80848e"}
              strokeWidth={ring.idx % 3 === 0 ? "1.35" : "0.95"}
            />
            {ring.hatchTicks.map((tk, j) => (
              <line
                key={j}
                x1={tk.x1.toFixed(1)}
                y1={tk.y1.toFixed(1)}
                x2={tk.x2.toFixed(1)}
                y2={tk.y2.toFixed(1)}
                stroke="#6e727c"
                strokeWidth="0.85"
                strokeLinecap="round"
              />
            ))}
          </g>
        ))}

        {/* Crisp outer upper & lower body contours */}
        <path d={geometry.upperPath} fill="none" stroke="#b5bac1" strokeWidth="1.6" />
        <path d={geometry.lowerPath} fill="none" stroke="#80848e" strokeWidth="1.4" />

        {/* Leading top-right Arrakis Sandworm Maw with inward crysknife teeth */}
        <g
          transform={`translate(${geometry.head.x.toFixed(1)}, ${geometry.head.y.toFixed(1)}) rotate(${geometry.headAngle.toFixed(1)})`}
        >
          <ellipse
            cx={0}
            cy={0}
            rx={geometry.mawRx}
            ry={geometry.mawRy}
            fill="#1e1f22"
            stroke="#dbdee1"
            strokeWidth="1.8"
          />
          <ellipse
            cx={0}
            cy={0}
            rx={geometry.mawRx * 0.72}
            ry={geometry.mawRy * 0.72}
            fill="none"
            stroke="#5c5f66"
            strokeWidth="0.9"
          />
          {geometry.teeth.map((tooth, idx) => (
            <line
              key={idx}
              x1={tooth.x1.toFixed(1)}
              y1={tooth.y1.toFixed(1)}
              x2={tooth.x2.toFixed(1)}
              y2={tooth.y2.toFixed(1)}
              stroke={tooth.major ? "#dbdee1" : "#80848e"}
              strokeWidth={tooth.major ? "1.25" : "0.85"}
              strokeLinecap="round"
            />
          ))}
          <ellipse
            cx={0}
            cy={0}
            rx={geometry.mawRx * 0.3}
            ry={geometry.mawRy * 0.3}
            fill="#1e1f22"
          />
          <circle cx={0} cy={0} r={3.5} fill="#1d6fff" />
        </g>
      </svg>
    </div>
  );
});
