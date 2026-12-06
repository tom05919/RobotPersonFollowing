// Top-down view of what the robot knows (W11). Draws one /world snapshot
// (see topdown.py) on a canvas: occupancy grid, LiDAR scan, A* route, the
// person estimate with its 2-sigma ellipse, velocity and trail, other people,
// the chosen goal and the robot. The view follows the robot.
//
//   const view = new TopDown(canvas, {statusEl, onAvailable: (ok) => ...});
//   view.start();                 // polls /world
//   view.show(snapshot);          // or draw one snapshot yourself
//
// Screen: the odometry frame's +x (forward at start) points up and +y (left)
// points left. "Heading up" turns the map so the robot always faces up.
// Mouse wheel or +/- zooms, H toggles heading up.
(function () {
  "use strict";

  const COLOURS = {
    background: "#111",
    unknown: [22, 22, 22, 255],
    free: [42, 47, 56, 255],
    occupied: [232, 232, 232, 255],
    ring: "#2c2c2c",
    ringText: "#666",
    scan: "#ff5a36",
    route: "#3db8ff",
    seen: "#3ddc84",
    hidden: "#f0b400",
    other: "#9a9a9a",
    goal: "#e05cff",
    robot: "#ffffff",
    text: "#ddd",
  };
  const ROBOT_WIDTH = 0.22;          // m, wheel to wheel
  const ROBOT_LENGTH = 0.18;         // m, footprint drawn front to back
  const PERSON_RADIUS = 0.12;        // m, a dot about one person wide
  const MIN_SCALE = 15, MAX_SCALE = 400;   // px per m

  function decodeCells(b64) {
    const s = atob(b64);
    const out = new Uint8Array(s.length);
    for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
    return out;
  }

  class TopDown {
    constructor(canvas, opts = {}) {
      this.canvas = canvas;
      this.ctx = canvas.getContext("2d");
      this.url = opts.url || "/world";
      this.periodMs = opts.periodMs || 200;
      this.statusEl = opts.statusEl || null;
      this.mapStatus = opts.mapStatus || null;
      this.mapButtons = [opts.saveButton, opts.clearButton].filter(Boolean);
      this.mapBusy = false;
      if (opts.saveButton) opts.saveButton.onclick = () => this.mapAction("/save-map", "Saving map…");
      if (opts.clearButton) opts.clearButton.onclick = () => this.mapAction("/clear-map", "Clearing map…");
      this.onAvailable = opts.onAvailable || (() => {});
      this.scale = opts.scale || 60;            // px per m
      this.headingUp = !!opts.headingUp;
      this.snap = null;
      this.grid = null;                         // {rev, origin, res, w, h, image}
      this.available = null;
      canvas.addEventListener("wheel", (e) => {
        e.preventDefault();
        this.zoom(e.deltaY < 0 ? 1.25 : 0.8);
      }, {passive: false});
    }

    zoom(factor) {
      this.scale = Math.min(MAX_SCALE, Math.max(MIN_SCALE, this.scale * factor));
      this.draw();
    }

    toggleHeadingUp() {
      this.headingUp = !this.headingUp;
      this.draw();
    }

    async start() {
      for (;;) {
        let ok = false;
        try {
          const rev = this.grid ? "?grid=" + encodeURIComponent(this.grid.rev) : "";
          const r = await fetch(this.url + rev, {cache: "no-store"});
          if (r.status === 200) {
            this.show(await r.json());
            ok = true;
          }
        } catch (e) { /* no answer: try again later */ }
        if (ok !== this.available) {
          this.available = ok;
          this.onAvailable(ok);
        }
        for (const button of this.mapButtons) {
          button.hidden = !ok || !this.snap.can_save_map;
          button.disabled = this.mapBusy;
        }
        await new Promise((done) => setTimeout(done, ok ? this.periodMs : 2000));
      }
    }

    async mapAction(path, pending) {
      this.mapBusy = true;
      for (const button of this.mapButtons) button.disabled = true;
      this.mapStatus.textContent = pending;
      try {
        const response = await fetch(path, {method: "POST", headers: {"Content-Type": "application/json"}});
        const result = await response.json();
        this.mapStatus.textContent = response.ok ? result.message || "Saved " + result.path : result.error;
      } catch (e) {
        this.mapStatus.textContent = "Map request failed.";
      } finally {
        this.mapBusy = false;
        for (const button of this.mapButtons) button.disabled = false;
      }
    }

    show(snap) {
      const g = snap.grid;
      if (g && !g.same) this.grid = this.makeGrid(g);
      else if (!g) this.grid = null;
      this.snap = snap;
      this.draw();
    }

    makeGrid(g) {
      const cells = decodeCells(g.cells);
      const image = document.createElement("canvas");
      image.width = g.w;
      image.height = g.h;
      const ictx = image.getContext("2d");
      const data = ictx.createImageData(g.w, g.h);
      const palette = [COLOURS.unknown, COLOURS.free, COLOURS.occupied];
      for (let i = 0; i < cells.length; i++) {
        const c = palette[cells[i]] || COLOURS.unknown;
        data.data.set(c, i * 4);
      }
      ictx.putImageData(data, 0, 0);
      return {rev: g.rev, origin: g.origin, res: g.res, w: g.w, h: g.h, image};
    }

    // World (x forward, y left) to screen pixels, centred on the robot.
    transform() {
      const s = this.snap, r = s && s.robot;
      const cx = r ? r.x : 0, cy = r ? r.y : 0;
      const rot = this.headingUp && r ? -r.heading : 0;
      const k = this.scale * this.dpr, c = Math.cos(rot), sn = Math.sin(rot);
      const W = this.canvas.width, H = this.canvas.height;
      // sx = W/2 - k*(sn*dx + c*dy), sy = H/2 - k*(c*dx - sn*dy)
      const a = -k * sn, b = -k * c, cc = -k * c, d = k * sn;
      const e = W / 2 - a * cx - cc * cy, f = H / 2 - b * cx - d * cy;
      return {a, b, c: cc, d, e, f, k, rot};
    }

    draw() {
      const canvas = this.canvas, ctx = this.ctx;
      this.dpr = window.devicePixelRatio || 1;
      const w = Math.round(canvas.clientWidth * this.dpr), h = Math.round(canvas.clientHeight * this.dpr);
      if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.fillStyle = COLOURS.background;
      ctx.fillRect(0, 0, w, h);
      const s = this.snap;
      if (!s) return;
      const T = this.transform();
      const P = (x, y) => [T.a * x + T.c * y + T.e, T.b * x + T.d * y + T.f];
      const px = this.dpr;                      // one CSS pixel

      // Map: one image pixel per cell, placed in world coordinates.
      if (this.grid) {
        const g = this.grid;
        ctx.save();
        ctx.setTransform(T.a, T.b, T.c, T.d, T.e, T.f);
        ctx.imageSmoothingEnabled = false;
        ctx.drawImage(g.image, g.origin[0], g.origin[1], g.w * g.res, g.h * g.res);
        ctx.restore();
      }

      // Range rings round the robot, 1 m apart.
      const robot = s.robot;
      if (robot) {
        const [rx, ry] = P(robot.x, robot.y);
        const step = this.scale < 40 ? 2 : 1;
        const far = Math.hypot(w, h) / T.k;
        ctx.strokeStyle = COLOURS.ring;
        ctx.fillStyle = COLOURS.ringText;
        ctx.lineWidth = px;
        ctx.font = `${11 * px}px ui-monospace, monospace`;
        for (let m = step; m <= far; m += step) {
          ctx.beginPath();
          ctx.arc(rx, ry, m * T.k, 0, 2 * Math.PI);
          ctx.stroke();
          ctx.fillText(m + " m", rx + 3 * px, ry - m * T.k - 3 * px);
        }
      }

      // A* route.
      if (s.route && s.route.length >= 4) {
        ctx.strokeStyle = COLOURS.route;
        ctx.lineWidth = 2 * px;
        ctx.setLineDash([6 * px, 4 * px]);
        ctx.beginPath();
        for (let i = 0; i < s.route.length; i += 2) {
          const [x, y] = P(s.route[i], s.route[i + 1]);
          if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        }
        ctx.stroke();
        ctx.setLineDash([]);
      }

      // Scan end points.
      if (s.scan) {
        ctx.fillStyle = COLOURS.scan;
        const d = 2.5 * px;
        for (let i = 0; i < s.scan.length; i += 2) {
          const [x, y] = P(s.scan[i], s.scan[i + 1]);
          ctx.fillRect(x - d / 2, y - d / 2, d, d);
        }
      }

      // Other people.
      for (const [ox, oy] of s.people || []) {
        const [x, y] = P(ox, oy);
        ctx.strokeStyle = COLOURS.other;
        ctx.lineWidth = 2 * px;
        ctx.beginPath();
        ctx.arc(x, y, PERSON_RADIUS * T.k, 0, 2 * Math.PI);
        ctx.stroke();
      }

      // The person: trail, uncertainty, velocity, dot.
      const p = s.person;
      if (p) {
        const colour = p.seen ? COLOURS.seen : COLOURS.hidden;
        if (p.trail && p.trail.length >= 4) {
          ctx.strokeStyle = colour;
          ctx.globalAlpha = 0.45;
          ctx.lineWidth = 2 * px;
          ctx.beginPath();
          for (let i = 0; i < p.trail.length; i += 2) {
            const [x, y] = P(p.trail[i], p.trail[i + 1]);
            if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
          }
          ctx.stroke();
          ctx.globalAlpha = 1;
        }
        const [x, y] = P(p.x, p.y);
        if (p.ellipse) {
          const [ea, eb, ang] = p.ellipse;
          // World angle ang (from +x, left-positive) to a canvas angle.
          const [ux, uy] = P(p.x + Math.cos(ang), p.y + Math.sin(ang));
          const canvasAngle = Math.atan2(uy - y, ux - x);
          ctx.fillStyle = colour;
          ctx.globalAlpha = 0.15;
          ctx.beginPath();
          ctx.ellipse(x, y, Math.max(ea * T.k, px), Math.max(eb * T.k, px), canvasAngle, 0, 2 * Math.PI);
          ctx.fill();
          ctx.globalAlpha = 0.8;
          ctx.strokeStyle = colour;
          ctx.lineWidth = 1.5 * px;
          ctx.stroke();
          ctx.globalAlpha = 1;
        }
        if (Math.hypot(p.vx, p.vy) > 0.05) {     // where they'll be in 1 s
          const [vx, vy] = P(p.x + p.vx, p.y + p.vy);
          arrow(ctx, x, y, vx, vy, colour, 2 * px);
        }
        ctx.fillStyle = colour;
        ctx.beginPath();
        ctx.arc(x, y, PERSON_RADIUS * T.k, 0, 2 * Math.PI);
        ctx.fill();
        if (!p.seen) {
          ctx.font = `${12 * px}px system-ui, sans-serif`;
          // Below the dot, so it never sits on the goal's label (above right).
          ctx.textAlign = "center";
          ctx.textBaseline = "top";
          ctx.fillText(p.hidden_by && p.hidden_by !== "none" ? "hidden: " + p.hidden_by : "hidden",
                       x, y + PERSON_RADIUS * T.k + 6 * px);
          ctx.textAlign = "start";
          ctx.textBaseline = "alphabetic";
        }
      }

      // Goal: a ring with a cross, an arrow for the way to face, its kind.
      const g = s.goal;
      if (g) {
        const [x, y] = P(g.x, g.y);
        const r = 7 * px;
        ctx.strokeStyle = ctx.fillStyle = COLOURS.goal;
        ctx.lineWidth = 2 * px;
        ctx.beginPath();
        ctx.arc(x, y, r, 0, 2 * Math.PI);
        ctx.moveTo(x - r, y); ctx.lineTo(x + r, y);
        ctx.moveTo(x, y - r); ctx.lineTo(x, y + r);
        ctx.stroke();
        if (g.face != null) {
          const [fx, fy] = P(g.x + 0.35 * Math.cos(g.face), g.y + 0.35 * Math.sin(g.face));
          arrow(ctx, x, y, fx, fy, COLOURS.goal, 2 * px);
        }
        ctx.font = `${12 * px}px system-ui, sans-serif`;
        ctx.fillText(g.kind, x + r + 4 * px, y - r);
      }

      // Robot: its footprint, pointed at the front.
      if (robot) {
        const c = Math.cos(robot.heading), sn = Math.sin(robot.heading);
        const at = (f, l) => P(robot.x + f * c - l * sn, robot.y + f * sn + l * c);
        const L = ROBOT_LENGTH / 2, Wd = ROBOT_WIDTH / 2;
        const pts = [at(L * 1.6, 0), at(L, Wd), at(-L, Wd), at(-L, -Wd), at(L, -Wd)];
        ctx.fillStyle = COLOURS.robot;
        ctx.globalAlpha = 0.9;
        ctx.beginPath();
        pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
        ctx.closePath();
        ctx.fill();
        ctx.globalAlpha = 1;
      }

      // Scale bar and orientation, bottom left.
      ctx.fillStyle = COLOURS.text;
      ctx.strokeStyle = COLOURS.text;
      ctx.lineWidth = 2 * px;
      ctx.font = `${11 * px}px ui-monospace, monospace`;
      const bar = this.scale >= 120 ? 0.5 : this.scale >= 40 ? 1 : 2;
      const bx = 10 * px, by = h - 12 * px;
      ctx.beginPath();
      ctx.moveTo(bx, by); ctx.lineTo(bx + bar * T.k, by);
      ctx.stroke();
      ctx.fillText(bar + " m" + (this.headingUp ? "  heading up" : "  map up"), bx, by - 6 * px);

      if (this.statusEl) this.statusEl.textContent = statusText(s);
    }
  }

  function arrow(ctx, x0, y0, x1, y1, colour, width) {
    const ang = Math.atan2(y1 - y0, x1 - x0), head = 4 * width;
    ctx.strokeStyle = colour;
    ctx.lineWidth = width;
    ctx.beginPath();
    ctx.moveTo(x0, y0); ctx.lineTo(x1, y1);
    ctx.moveTo(x1, y1); ctx.lineTo(x1 - head * Math.cos(ang - 0.45), y1 - head * Math.sin(ang - 0.45));
    ctx.moveTo(x1, y1); ctx.lineTo(x1 - head * Math.cos(ang + 0.45), y1 - head * Math.sin(ang + 0.45));
    ctx.stroke();
  }

  function statusText(s) {
    const parts = ["t " + s.t.toFixed(1) + " s"];
    const p = s.person, r = s.robot;
    if (p) {
      const dist = r ? " " + Math.hypot(p.x - r.x, p.y - r.y).toFixed(2) + " m" : "";
      const why = p.hidden_by && p.hidden_by !== "none" ? " (" + p.hidden_by + ")" : "";
      parts.push("person " + (p.seen ? "seen" : "hidden" + why) + dist +
                 (p.ellipse ? " ±" + p.ellipse[0].toFixed(2) + " m" : ""));
    } else {
      parts.push("no person");
    }
    parts.push("goal " + (s.goal ? s.goal.kind : "-"));
    parts.push("scan " + (s.scan ? s.scan.length / 2 : 0) + " pts");
    if (s.status) parts.push(s.status);
    return parts.join(" | ");
  }

  window.TopDown = TopDown;
})();
