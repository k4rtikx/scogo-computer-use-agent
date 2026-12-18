import React, { useEffect, useRef } from "react";
import type { EngineState, NormCoords, OverlayEventMessage } from "../shared/types";

interface ActiveVisual {
  id: string;
  kind: "click" | "drag" | "scroll" | "annotate";
  shape: string;
  norm?: NormCoords;
  x?: number;
  y?: number;
  to_x?: number;
  to_y?: number;
  screenW: number;
  screenH: number;
  label?: string;
  createdAt: number;
  expiresAt: number;
}

function mapCoord(
  normVal: number | undefined,
  pxVal: number | undefined,
  srcExtent: number,
  dstExtent: number,
): number {
  const maxDst = Math.max(1, dstExtent - 1);
  if (typeof normVal === "number") {
    return (normVal / 999) * maxDst;
  }
  if (typeof pxVal === "number" && srcExtent > 1) {
    return (pxVal / (srcExtent - 1)) * maxDst;
  }
  return dstExtent / 2;
}

export function OverlayApp() {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const visualsRef = useRef<ActiveVisual[]>([]);
  const stateRef = useRef<EngineState>("idle");
  const screenRef = useRef<[number, number]>([window.innerWidth, window.innerHeight]);

  useEffect(() => {
    const off = window.skydiveShell?.onOverlayEvent((msg: OverlayEventMessage) => {
      if (msg.screen && msg.screen.length === 2) {
        screenRef.current = msg.screen;
      }
      if (msg.kind === "state" && msg.state) {
        stateRef.current = msg.state;
        return;
      }
      if (msg.kind === "clear") {
        visualsRef.current = [];
        return;
      }
      const now = performance.now();
      if (msg.kind === "auto_overlay" && msg.item) {
        const it = msg.item;
        const ttl = Math.max(500, it.ttl_ms || 1400);
        const kind =
          it.action_type === "drag" ? "drag" : it.action_type === "scroll" ? "scroll" : "click";
        visualsRef.current.push({
          id: `ao-${now}-${Math.random()}`,
          kind,
          shape: it.shape,
          norm: it.norm,
          x: it.x,
          y: it.y,
          to_x: it.to_x ?? undefined,
          to_y: it.to_y ?? undefined,
          screenW: screenRef.current[0],
          screenH: screenRef.current[1],
          label: it.label,
          createdAt: now,
          expiresAt: now + ttl,
        });
        return;
      }
      if (msg.kind === "annotation" && msg.annotation) {
        const ann = msg.annotation;
        const ttl = Math.max(500, Number(ann.ttl_ms || 4000));
        visualsRef.current.push({
          id: `ann-${now}-${Math.random()}`,
          kind: "annotate",
          shape: String(ann.shape || "circle"),
          norm: ann.norm as NormCoords | undefined,
          x: typeof ann.x === "number" ? ann.x : undefined,
          y: typeof ann.y === "number" ? ann.y : undefined,
          to_x: typeof ann.to_x === "number" ? ann.to_x : undefined,
          to_y: typeof ann.to_y === "number" ? ann.to_y : undefined,
          screenW: screenRef.current[0],
          screenH: screenRef.current[1],
          label: typeof ann.text === "string" ? ann.text : undefined,
          createdAt: now,
          expiresAt: now + ttl,
        });
      }
    });

    let raf = 0;
    const render = (now: number) => {
      const canvas = canvasRef.current;
      if (canvas) {
        const dpr = window.devicePixelRatio || 1;
        const w = window.innerWidth;
        const h = window.innerHeight;
        if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
          canvas.width = Math.round(w * dpr);
          canvas.height = Math.round(h * dpr);
        }
        const ctx = canvas.getContext("2d");
        if (ctx) {
          ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
          ctx.clearRect(0, 0, w, h);

          visualsRef.current = visualsRef.current.filter((v) => v.expiresAt > now);
          for (const v of visualsRef.current) {
            const progress = Math.min(1, Math.max(0, (now - v.createdAt) / (v.expiresAt - v.createdAt)));
            const fade = progress > 0.75 ? (1 - progress) / 0.25 : 1;
            const x = mapCoord(v.norm?.x, v.x, v.screenW, w);
            const y = mapCoord(v.norm?.y, v.y, v.screenH, h);

            ctx.save();
            ctx.globalAlpha = fade;

            if (v.kind === "click") {
              const rippleR = 14 + progress * 38;
              ctx.beginPath();
              ctx.arc(x, y, rippleR, 0, Math.PI * 2);
              ctx.strokeStyle = "#38bdf8";
              ctx.lineWidth = 3;
              ctx.stroke();

              ctx.beginPath();
              ctx.arc(x, y, 7, 0, Math.PI * 2);
              ctx.fillStyle = "rgba(56, 189, 248, 0.32)";
              ctx.fill();
              ctx.strokeStyle = "#fbbf24";
              ctx.lineWidth = 2;
              ctx.stroke();
            } else if (v.kind === "drag") {
              const tx = mapCoord(v.norm?.to_x, v.to_x, v.screenW, w);
              const ty = mapCoord(v.norm?.to_y, v.to_y, v.screenH, h);
              ctx.beginPath();
              if (v.norm?.path && v.norm.path.length >= 2) {
                const pts = v.norm.path;
                ctx.moveTo((pts[0][0] / 999) * w, (pts[0][1] / 999) * h);
                for (let i = 1; i < pts.length; i += 1) {
                  ctx.lineTo((pts[i][0] / 999) * w, (pts[i][1] / 999) * h);
                }
              } else {
                ctx.moveTo(x, y);
                ctx.lineTo(tx, ty);
              }
              ctx.strokeStyle = "#fbbf24";
              ctx.lineWidth = 4;
              ctx.setLineDash([8, 6]);
              ctx.stroke();
              ctx.setLineDash([]);
              drawArrowHead(ctx, x, y, tx, ty, "#fbbf24");
            } else if (v.kind === "scroll") {
              const dir = (v.norm?.amount ?? 1) >= 0 ? 1 : -1;
              ctx.strokeStyle = "#38bdf8";
              ctx.lineWidth = 3;
              ctx.beginPath();
              ctx.moveTo(x, y - 18 * dir);
              ctx.lineTo(x, y + 18 * dir);
              ctx.stroke();
              drawArrowHead(ctx, x, y - 18 * dir, x, y + 18 * dir, "#38bdf8");
            } else {
              // Explicit annotate action
              const tx =
                v.norm?.to_x !== undefined || v.to_x !== undefined
                  ? mapCoord(v.norm?.to_x, v.to_x, v.screenW, w)
                  : undefined;
              const ty =
                v.norm?.to_y !== undefined || v.to_y !== undefined
                  ? mapCoord(v.norm?.to_y, v.to_y, v.screenH, h)
                  : undefined;
              ctx.strokeStyle = "#fbbf24";
              ctx.lineWidth = 4;
              if (v.shape === "circle") {
                const r = tx !== undefined && ty !== undefined ? Math.max(24, Math.hypot(tx - x, ty - y)) : 54;
                ctx.beginPath();
                ctx.arc(x, y, r, 0, Math.PI * 2);
                ctx.stroke();
              } else if (v.shape === "rect" || v.shape === "highlight") {
                const x2 = tx ?? x + 160;
                const y2 = ty ?? y + 80;
                if (v.shape === "highlight") {
                  ctx.fillStyle = "rgba(251, 191, 36, 0.16)";
                  ctx.fillRect(Math.min(x, x2), Math.min(y, y2), Math.abs(x2 - x), Math.abs(y2 - y));
                }
                ctx.strokeRect(Math.min(x, x2), Math.min(y, y2), Math.abs(x2 - x), Math.abs(y2 - y));
              } else if (v.shape === "arrow") {
                const ex = tx ?? x + 120;
                const ey = ty ?? y + 60;
                ctx.beginPath();
                ctx.moveTo(x, y);
                ctx.lineTo(ex, ey);
                ctx.stroke();
                drawArrowHead(ctx, x, y, ex, ey, "#fbbf24");
              }
            }

            if (v.label) {
              drawLabelPill(ctx, x + 14, Math.max(28, y - 22), v.label);
            }
            ctx.restore();
          }
        }
      }
      raf = requestAnimationFrame(render);
    };

    raf = requestAnimationFrame(render);
    return () => {
      cancelAnimationFrame(raf);
      off?.();
    };
  }, []);

  return <canvas ref={canvasRef} className="overlay-canvas" />;
}

function drawArrowHead(
  ctx: CanvasRenderingContext2D,
  x1: number,
  y1: number,
  x2: number,
  y2: number,
  color: string,
) {
  const angle = Math.atan2(y2 - y1, x2 - x1);
  const head = 14;
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.moveTo(x2, y2);
  ctx.lineTo(x2 - head * Math.cos(angle - Math.PI / 6), y2 - head * Math.sin(angle - Math.PI / 6));
  ctx.lineTo(x2 - head * Math.cos(angle + Math.PI / 6), y2 - head * Math.sin(angle + Math.PI / 6));
  ctx.closePath();
  ctx.fill();
}

function drawLabelPill(ctx: CanvasRenderingContext2D, x: number, y: number, text: string) {
  const clipped = text.length > 48 ? `${text.slice(0, 45)}…` : text;
  ctx.font = "600 12px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  const metrics = ctx.measureText(clipped);
  const padX = 8;
  const pillW = metrics.width + padX * 2;
  const pillH = 22;
  const rx = Math.min(x, window.innerWidth - pillW - 12);

  ctx.fillStyle = "rgba(2, 6, 23, 0.88)";
  ctx.strokeStyle = "rgba(56, 189, 248, 0.7)";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.roundRect(rx, y - pillH / 2, pillW, pillH, 7);
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = "#f8fafc";
  ctx.textBaseline = "middle";
  ctx.fillText(clipped, rx + padX, y);
}
