// Top-down generic open-wheel car, drawn in metres with +x forward.

import type { Sample } from "./data";

export interface Livery {
  body: string;
  accent: string;
  helmet: string;
}

export const LIVERIES: Livery[] = [
  { body: "#2563d9", accent: "#f2f4f7", helmet: "#ffd200" },
  { body: "#d8282b", accent: "#f2f4f7", helmet: "#ffffff" },
];

const BODY: [number, number][] = [
  [2.75, 0.1],
  [2.2, 0.15],
  [1.2, 0.27],
  [0.6, 0.4],
  [0.3, 0.72],
  [-0.9, 0.72],
  [-1.5, 0.45],
  [-2.1, 0.3],
  [-2.35, 0.2],
];

function body(ctx: CanvasRenderingContext2D): void {
  ctx.beginPath();
  BODY.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
  for (let i = BODY.length - 1; i >= 0; i--) ctx.lineTo(BODY[i][0], -BODY[i][1]);
  ctx.closePath();
}

/** scale > 1 enlarges the car so it stays visible when zoomed out. */
export function drawCar(
  ctx: CanvasRenderingContext2D,
  s: Sample,
  livery: Livery,
  scale: number,
  alpha: number,
): void {
  ctx.save();
  ctx.translate(s.x, s.y);
  ctx.rotate(s.psi);
  ctx.scale(scale, scale);
  ctx.globalAlpha = alpha;

  // shadow (sun from the top-left of the screen)
  ctx.save();
  ctx.translate(0.25, -0.25);
  ctx.fillStyle = "rgba(0,0,0,0.35)";
  ctx.fillRect(-2.8, -0.95, 5.6, 1.9);
  ctx.restore();

  // suspension arms
  ctx.strokeStyle = "#1a1a1a";
  ctx.lineWidth = 0.07;
  ctx.beginPath();
  for (const sy of [-1, 1]) {
    ctx.moveTo(1.3, 0.25 * sy);
    ctx.lineTo(1.6, 0.72 * sy);
    ctx.moveTo(1.85, 0.2 * sy);
    ctx.lineTo(1.6, 0.72 * sy);
    ctx.moveTo(-1.4, 0.4 * sy);
    ctx.lineTo(-1.65, 0.74 * sy);
  }
  ctx.stroke();

  // tyres: rears wider, fronts steer with the input
  ctx.fillStyle = "#141414";
  for (const sy of [-1, 1]) {
    ctx.fillRect(-2.02, sy > 0 ? 0.55 : -0.98, 0.74, 0.43);
    ctx.save();
    ctx.translate(1.6, 0.77 * sy);
    ctx.rotate(s.steer * 0.35);
    ctx.fillRect(-0.33, -0.17, 0.66, 0.34);
    ctx.restore();
  }

  ctx.fillStyle = livery.body;
  body(ctx);
  ctx.fill();
  ctx.fillStyle = livery.accent;
  ctx.fillRect(-2.2, -0.07, 4.9, 0.14); // centre stripe
  ctx.fillRect(2.45, -0.95, 0.3, 1.9); // front wing
  ctx.fillStyle = livery.body;
  ctx.fillRect(2.5, -0.95, 0.12, 1.9);
  ctx.fillStyle = "#1c1c1c";
  ctx.fillRect(-2.85, -0.72, 0.4, 1.44); // rear wing
  ctx.fillStyle = livery.accent;
  ctx.fillRect(-2.8, -0.72, 0.12, 1.44);

  // cockpit and helmet
  ctx.fillStyle = "#101010";
  ctx.beginPath();
  ctx.ellipse(0.2, 0, 0.48, 0.27, 0, 0, 2 * Math.PI);
  ctx.fill();
  ctx.fillStyle = livery.helmet;
  ctx.beginPath();
  ctx.arc(0.08, 0, 0.17, 0, 2 * Math.PI);
  ctx.fill();
  ctx.restore();
}
