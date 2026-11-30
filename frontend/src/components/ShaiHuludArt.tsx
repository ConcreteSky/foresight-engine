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
 * Minimalist pen-and-ink Arrakis Sandworm (Shai-Hulud) coiling smoothly across the full
 * viewport in a graceful reverse-Z serpentine path from off-screen bottom-left to off-screen
 * top-right (both head and tail remain off-screen).
 */
export const SandwormBackdrop: React.FC<SandwormBackdropProps> = React.memo(({ variant = "workspace" }) => {
  const isWorkspace = variant === "workspace";
  const opacity = isWorkspace ? 0.095 : 0.19;

  const geometry = useMemo(() => {
    if (isWorkspace) {
      return null;
    }
    // 3 C1-continuous cubic Bezier segments forming a silky-smooth reverse-Z coil
    // entering off-screen bottom-left (-180, 830) and exiting off-screen top-right (1780, 95)
    const segs = [
      {
        p0: { x: -180, y: 830 },
        p1: { x: 440, y: 860 },
        p2: { x: 1220, y: 835 },
        p3: { x: 1220, y: 635 },
      },
      {
        p0: { x: 1220, y: 635 },
        p1: { x: 1220, y: 435 },
        p2: { x: 380, y: 465 },
        p3: { x: 380, y: 265 },
      },
      {
        p0: { x: 380, y: 265 },
        p1: { x: 380, y: 65 },
        p2: { x: 1160, y: 75 },
        p3: { x: 1780, y: 95 },
      },
    ];

    const evalSpline = (globalT: number) => {
      const scaled = Math.min(0.999999, Math.max(0, globalT)) * segs.length;
      const segIdx = Math.min(segs.length - 1, Math.floor(scaled));
      const t = scaled - segIdx;
      const { p0, p1, p2, p3 } = segs[segIdx];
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
      const nx = -ty;
      const ny = tx;
      // Sleek, monumental Arrakis sandworm girth — uniform with subtle organic taper
      const r = 48 + 8 * Math.sin(globalT * Math.PI);
      return { x, y, tx, ty, nx, ny, r };
    };

    // Build arc-length lookup table so annular rings are evenly spaced along the entire coil
    const denseN = 360;
    const rawPts: Array<ReturnType<typeof evalSpline> & { dist: number }> = [];
    let acc = 0;
    for (let i = 0; i <= denseN; i++) {
      const p = evalSpline(i / denseN);
      if (i > 0) {
        const prev = rawPts[i - 1];
        acc += Math.hypot(p.x - prev.x, p.y - prev.y);
      }
      rawPts.push({ ...p, dist: acc });
    }
    const totalLen = acc || 1;

    const sampleAtDist = (targetDist: number) => {
      let lo = 0;
      let hi = rawPts.length - 1;
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (rawPts[mid].dist < targetDist) lo = mid + 1;
        else hi = mid;
      }
      return rawPts[lo];
    };

    const upperPts: string[] = [];
    const lowerPts: string[] = [];
    const spinePts: string[] = [];
    const contourSteps = 180;
    for (let i = 0; i <= contourSteps; i++) {
      const p = sampleAtDist((i / contourSteps) * totalLen);
      upperPts.push(`${(p.x + p.nx * p.r).toFixed(1)} ${(p.y + p.ny * p.r).toFixed(1)}`);
      lowerPts.push(`${(p.x - p.nx * p.r).toFixed(1)} ${(p.y - p.ny * p.r).toFixed(1)}`);
      spinePts.push(`${p.x.toFixed(1)} ${p.y.toFixed(1)}`);
    }

    const upperPath = `M ${upperPts[0]} L ${upperPts.slice(1).join(" L ")}`;
    const lowerPath = `M ${lowerPts[0]} L ${lowerPts.slice(1).join(" L ")}`;
    const bodyFillPath = `M ${upperPts[0]} L ${upperPts.slice(1).join(" L ")} L ${[...lowerPts].reverse().join(" L ")} Z`;
    const dorsalRidgePath = `M ${spinePts[0]} L ${spinePts.slice(1).join(" L ")}`;

    // Evenly spaced armored chitin ring segments every ~34px along the arc length
    const ringSpacing = 34;
    const ringCount = Math.floor(totalLen / ringSpacing);
    const rings: Array<{
      idx: number;
      mainArc: string;
      shadowArc: string;
      scaleTick: { x1: number; y1: number; x2: number; y2: number } | null;
    }> = [];

    for (let i = 1; i < ringCount; i++) {
      const p = sampleAtDist(i * ringSpacing);
      const ux = p.x + p.nx * p.r;
      const uy = p.y + p.ny * p.r;
      const lx = p.x - p.nx * p.r;
      const ly = p.y - p.ny * p.r;
      // Cylindrical curvature bowing gently forward along the travel tangent
      const bulge = p.r * 0.36;
      const cx = p.x + p.tx * bulge;
      const cy = p.y + p.ty * bulge;
      const mainArc = `M ${ux.toFixed(1)} ${uy.toFixed(1)} Q ${cx.toFixed(1)} ${cy.toFixed(1)}, ${lx.toFixed(1)} ${ly.toFixed(1)}`;

      const lag = 6;
      const shadowArc = `M ${(ux - p.tx * lag).toFixed(1)} ${(uy - p.ty * lag).toFixed(1)} Q ${(cx - p.tx * lag).toFixed(1)} ${(cy - p.ty * lag).toFixed(1)}, ${(lx - p.tx * lag).toFixed(1)} ${(ly - p.ty * lag).toFixed(1)}`;

      const scaleTick =
        i % 2 === 0
          ? {
              x1: p.x - p.nx * (p.r * 0.86),
              y1: p.y - p.ny * (p.r * 0.86),
              x2: p.x - p.nx * (p.r * 0.62) + p.tx * 2.5,
              y2: p.y - p.ny * (p.r * 0.62) + p.ty * 2.5,
            }
          : null;

      rings.push({ idx: i, mainArc, shadowArc, scaleTick });
    }

    return { upperPath, lowerPath, bodyFillPath, dorsalRidgePath, rings };
  }, [isWorkspace]);

  if (isWorkspace || !geometry) {
    return (
      <div className="worm-backdrop-layer worm-backdrop-workspace" aria-hidden="true" style={{ opacity }}>
        <img
          src="/sandworm-workspace.jpg"
          alt=""
          className="worm-backdrop-img"
          decoding="async"
        />
      </div>
    );
  }

  return (
    <div className="worm-backdrop-layer" aria-hidden="true" style={{ opacity }}>
      <svg className="worm-backdrop-svg" viewBox="0 0 1600 900" preserveAspectRatio="xMidYMid slice">
        {/* Solid dark-gray tubular body silhouette */}
        <path d={geometry.bodyFillPath} fill="#1e1f22" />

        {/* Subtle dorsal spine line */}
        <path
          d={geometry.dorsalRidgePath}
          fill="none"
          stroke="#4e5058"
          strokeWidth="0.85"
          strokeDasharray="6 10"
        />

        {/* Evenly spaced overlapping Arrakis sandworm armored rings */}
        {geometry.rings.map((ring) => (
          <g key={ring.idx}>
            <path d={ring.shadowArc} fill="none" stroke="#4e5058" strokeWidth="0.65" />
            <path
              d={ring.mainArc}
              fill="none"
              stroke={ring.idx % 3 === 0 ? "#b5bac1" : "#80848e"}
              strokeWidth={ring.idx % 3 === 0 ? "1.25" : "0.9"}
            />
            {ring.scaleTick && (
              <line
                x1={ring.scaleTick.x1.toFixed(1)}
                y1={ring.scaleTick.y1.toFixed(1)}
                x2={ring.scaleTick.x2.toFixed(1)}
                y2={ring.scaleTick.y2.toFixed(1)}
                stroke="#6e727c"
                strokeWidth="0.8"
                strokeLinecap="round"
              />
            )}
          </g>
        ))}

        {/* Smooth outer body contours (both ends exit cleanly off-screen) */}
        <path d={geometry.upperPath} fill="none" stroke="#b5bac1" strokeWidth="1.5" />
        <path d={geometry.lowerPath} fill="none" stroke="#80848e" strokeWidth="1.35" />
      </svg>
    </div>
  );
});
