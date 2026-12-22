// Glass pipes on a canvas: they carry a coloured liquid, can be broken anywhere, leak, and be mended.
// A crawler (a copper ring with two eyes) runs along them, the way the program goes looking for a fault.

export const calm = matchMedia("(prefers-reduced-motion: reduce)")
export const LIQUID = { photos: "#e3174f", titles: "#ffd52e", table: "#12a883", answers: "#7a2fd0" }
const STEP = 4
const TAU = Math.PI * 2

/** A line through *corners*, with every corner rounded, as points a fixed distance apart. */
export function route(corners, radius) {
  const raw = [corners[0]]
  for (let i = 1; i < corners.length - 1; i++) {
    const [p, c, n] = [corners[i - 1], corners[i], corners[i + 1]]
    const a = Math.hypot(p[0] - c[0], p[1] - c[1]), b = Math.hypot(n[0] - c[0], n[1] - c[1])
    const r = Math.min(radius, a / 2, b / 2)
    const from = [c[0] + ((p[0] - c[0]) / a) * r, c[1] + ((p[1] - c[1]) / a) * r]
    const to = [c[0] + ((n[0] - c[0]) / b) * r, c[1] + ((n[1] - c[1]) / b) * r]
    for (let k = 0; k <= 12; k++) {
      const t = k / 12, u = 1 - t
      raw.push([u * u * from[0] + 2 * u * t * c[0] + t * t * to[0], u * u * from[1] + 2 * u * t * c[1] + t * t * to[1]])
    }
  }
  raw.push(corners.at(-1))
  const points = []
  let left = 0
  for (let i = 1; i < raw.length; i++) {
    const [a, b] = [raw[i - 1], raw[i]], d = Math.hypot(b[0] - a[0], b[1] - a[1])
    for (; left <= d && d > 0; left += STEP) points.push([a[0] + ((b[0] - a[0]) * left) / d, a[1] + ((b[1] - a[1]) * left) / d])
    left -= d
  }
  return points
}

export class Pipe {
  constructor(points, liquid, width) {
    Object.assign(this, { points, liquid, width, length: (points.length - 1) * STEP, dry: null, holes: [], sleeves: [], marks: [] })
    this.joints = []
  }
  at(s) {
    const i = Math.max(0, Math.min(this.points.length - 1, s / STEP)), k = Math.min(this.points.length - 2, Math.floor(i))
    const [a, b] = [this.points[k], this.points[k + 1]], t = i - k
    return { x: a[0] + (b[0] - a[0]) * t, y: a[1] + (b[1] - a[1]) * t, angle: Math.atan2(b[1] - a[1], b[0] - a[0]) }
  }
  nearest(x, y) {
    let best = { distance: Infinity, s: 0 }
    this.points.forEach(([px, py], i) => {
      const distance = Math.hypot(px - x, py - y)
      if (distance < best.distance) best = { distance, s: i * STEP }
    })
    return best
  }
  trace(g, from = 0, to = this.length) {
    const a = this.at(from), b = this.at(to)
    g.beginPath()
    g.moveTo(a.x, a.y)
    for (let i = Math.ceil(from / STEP); i * STEP < to; i++) g.lineTo(...this.points[i])
    g.lineTo(b.x, b.y)
  }
  /** Colour of the liquid at *s*: one colour, or a list of [until, colour]. */
  colour(s) {
    return typeof this.liquid === "string" ? this.liquid : (this.liquid.find(([until]) => s <= until) ?? this.liquid.at(-1))[1]
  }
  runs() {
    const parts = typeof this.liquid === "string" ? [[this.length, this.liquid]] : this.liquid
    const out = []
    let from = 0
    for (const [until, colour] of parts) {
      const cut = this.dry
      if (!cut) out.push([from, until, colour])
      else {
        if (cut[0] > from) out.push([from, Math.min(until, cut[0]), colour])
        if (cut[1] < until) out.push([Math.max(from, cut[1]), until, colour])
      }
      from = until
    }
    return out
  }
}

export class Scene {
  constructor(canvas, layout, { onTap, still = false } = {}) {
    Object.assign(this, { canvas, layout, still, g: canvas.getContext("2d"), drops: [], pieces: [], pipes: [], crawler: null, clock: 0 })
    this.pointer = null
    const place = (e) => {
      const box = canvas.getBoundingClientRect()
      return [e.clientX - box.left, e.clientY - box.top]
    }
    canvas.addEventListener("pointermove", (e) => { this.pointer = place(e); canvas.style.cursor = this.hit(...this.pointer) ? "pointer" : "" })
    canvas.addEventListener("pointerleave", () => (this.pointer = null))
    canvas.addEventListener("click", (e) => { const hit = this.hit(...place(e)); if (hit) onTap?.(hit) })
    new ResizeObserver(() => this.fit()).observe(canvas)
    new IntersectionObserver((changes) => {
      this.seen = changes.at(-1).isIntersecting
      if (this.seen) this.wake()
    }).observe(canvas)
    this.fit()
  }
  hit(x, y) {
    let best = null
    for (const pipe of this.pipes) {
      const near = pipe.nearest(x, y)
      if (near.distance < pipe.width * 0.5 + 14 && (!best || near.distance < best.distance)) best = { pipe, ...near }
    }
    return best
  }
  fit() {
    const { clientWidth: w, clientHeight: h } = this.canvas
    if (!w || !h || (w === this.w && h === this.h)) return
    const ratio = Math.min(devicePixelRatio || 1, 2)
    Object.assign(this, { w, h, ratio })
    this.canvas.width = w * ratio
    this.canvas.height = h * ratio
    this.drops = []
    this.pieces = []
    this.layout(this, w, h)
    this.draw()
  }
  wake() {
    if (this.running) return
    this.running = true
    let last = performance.now()
    const tick = (now) => {
      if (!this.seen) return void (this.running = false)
      const dt = Math.min(0.1, (now - last) / 1000)
      last = now
      this.clock += calm.matches ? 0 : dt
      this.move(dt)
      this.draw()
      requestAnimationFrame(tick)
    }
    requestAnimationFrame(tick)
  }
  move(dt) {
    for (const pipe of this.pipes) {
      for (const hole of pipe.holes) {
        if (!hole.flow) continue
        const p = pipe.at(hole.s), side = hole.side ?? -1
        hole.owed = (hole.owed ?? 0) + dt * hole.flow * (calm.matches ? 12 : 90)
        for (; hole.owed > 1; hole.owed--) {
          const angle = p.angle + (side * Math.PI) / 2 + (Math.random() - 0.5) * 0.9, speed = (120 + Math.random() * 260) * Math.min(1, hole.flow + 0.15)
          this.drops.push({
            x: p.x + Math.cos(p.angle + (side * Math.PI) / 2) * pipe.width * 0.45, y: p.y + Math.sin(p.angle + (side * Math.PI) / 2) * pipe.width * 0.45,
            vx: Math.cos(angle) * speed, vy: Math.sin(angle) * speed, r: (0.06 + Math.random() * 0.13) * pipe.width, colour: hole.colour ?? pipe.colour(hole.s),
          })
        }
      }
    }
    for (const list of [this.drops, this.pieces])
      for (const d of list) {
        d.vy += 900 * dt
        d.x += d.vx * dt
        d.y += d.vy * dt
        if (d.spin) d.angle += d.spin * dt
      }
    this.drops = this.drops.filter((d) => d.y < this.h + 40).slice(-900)
    this.pieces = this.pieces.filter((d) => d.y < this.h + 120)
    this.after?.(dt)
  }
  shatter(pipe, s) {
    const p = pipe.at(s)
    for (let i = 0; i < 16; i++)
      this.pieces.push({ x: p.x, y: p.y, vx: (Math.random() - 0.5) * 460, vy: -Math.random() * 380, angle: Math.random() * 6, spin: (Math.random() - 0.5) * 16, size: pipe.width * (0.12 + Math.random() * 0.22), kind: "glass" })
  }
  drop(pipe, s) {
    const p = pipe.at(s)
    this.pieces.push({ x: p.x, y: p.y, vx: 60, vy: -260, angle: p.angle, spin: 5, size: pipe.width, kind: "sleeve" })
  }

  draw() {
    const { g, w, h, ratio } = this
    if (!w) return
    this.ink = getComputedStyle(this.canvas).getPropertyValue("--shade").trim() || "#0003"
    this.rim = getComputedStyle(this.canvas).getPropertyValue("--rim").trim()
    this.wall = getComputedStyle(this.canvas).getPropertyValue("--wall").trim() || "#fff"
    g.setTransform(ratio, 0, 0, ratio, 0, 0)
    g.clearRect(0, 0, w, h)
    g.lineJoin = "round"
    this.behind?.(g)
    for (const pipe of this.pipes) this.drawPipe(pipe)
    for (const d of this.drops) {
      g.fillStyle = d.colour
      g.globalAlpha = this.fade ? Math.max(0, Math.min(1, (h - 10 - d.y) / this.fade)) : 1
      const long = Math.min(2.4, 1 + Math.hypot(d.vx, d.vy) / 500)
      g.beginPath()
      g.ellipse(d.x, d.y, d.r * long, d.r, Math.atan2(d.vy, d.vx), 0, TAU)
      g.fill()
    }
    g.globalAlpha = 1
    for (const p of this.pieces) {
      g.save()
      g.translate(p.x, p.y)
      g.rotate(p.angle)
      if (p.kind === "sleeve") sleeve(g, p.size, 1)
      else {
        g.fillStyle = "#ffffffd0"
        g.beginPath()
        g.moveTo(-p.size / 2, p.size / 3)
        g.lineTo(p.size / 2, p.size / 4)
        g.lineTo(p.size / 6, -p.size / 2)
        g.fill()
      }
      g.restore()
    }
    this.front?.(g) // over the drops, so words stay readable
    if (this.crawler) this.drawCrawler()
  }
  drawPipe(pipe) {
    const { g } = this, D = pipe.width
    g.lineCap = "butt"
    g.save()
    g.translate(D * 0.16, D * 0.3)
    pipe.trace(g)
    g.strokeStyle = this.ink
    g.lineWidth = D
    g.stroke()
    g.restore()

    if (this.rim) {
      pipe.trace(g)
      g.strokeStyle = this.rim
      g.lineWidth = D + 5
      g.stroke()
    }
    pipe.trace(g)
    g.strokeStyle = "#ffffffd9"
    g.lineWidth = D
    g.stroke()
    g.strokeStyle = this.empty ?? "#ffe9dcb0"
    g.lineWidth = D * 0.84
    g.stroke()
    for (const [from, to, colour] of pipe.runs()) {
      if (to - from < 1) continue
      pipe.trace(g, from, to)
      g.strokeStyle = colour
      g.lineWidth = D * 0.76
      g.stroke()
      // lighter streaks that travel with the liquid
      g.save()
      g.strokeStyle = "#ffffff59"
      g.lineWidth = D * 0.13
      g.lineCap = "round"
      g.setLineDash([D * 0.9, D * 1.7, D * 0.2, D * 1.3])
      g.lineDashOffset = -this.clock * 150 + from
      g.translate(0, D * 0.16)
      g.stroke()
      g.restore()
    }
    // the shine on the glass
    g.save()
    g.translate(-D * 0.2, -D * 0.23)
    pipe.trace(g, 4, pipe.length - 4)
    g.strokeStyle = "#ffffffb8"
    g.lineWidth = D * 0.1
    g.stroke()
    g.restore()

    for (const s of pipe.joints) this.on(pipe, s, () => joint(g, D))
    for (const hole of pipe.holes) this.on(pipe, hole.s, () => this.drawHole(D, hole))
    for (const one of pipe.sleeves) this.on(pipe, one.s, () => sleeve(g, D, one.shut, one.shake ? Math.sin(performance.now() / 22) * 3 : 0))
    for (const mark of pipe.marks) this.drawMark(pipe, mark)
  }
  on(pipe, s, paint) {
    const p = pipe.at(s)
    this.g.save()
    this.g.translate(p.x, p.y)
    this.g.rotate(p.angle)
    paint()
    this.g.restore()
  }
  drawHole(D, hole) {
    const { g } = this, side = hole.side ?? -1
    g.scale(1, -side)
    g.fillStyle = this.wall
    g.beginPath()
    g.moveTo(-D * 0.42, -D * 0.56)
    for (const [x, y] of [[-0.3, -0.24], [-0.16, -0.34], [-0.04, -0.08], [0.1, -0.3], [0.24, -0.16], [0.4, -0.56]]) g.lineTo(x * D, y * D)
    g.fill()
    g.strokeStyle = "#fff"
    g.lineWidth = Math.max(1.5, D * 0.05)
    g.beginPath()
    for (const line of [[-0.3, -0.24, -0.62, 0.02, -0.72, 0.3], [-0.04, -0.08, -0.1, 0.22, 0.06, 0.42], [0.24, -0.16, 0.5, 0.06, 0.8, 0.02]]) {
      g.moveTo(line[0] * D, line[1] * D)
      g.lineTo(line[2] * D, line[3] * D)
      g.lineTo(line[4] * D, line[5] * D)
    }
    g.stroke()
  }
  /** A paper note tied to the pipe, or a small copper pin where a leak was found. */
  drawMark(pipe, mark) {
    const { g } = this, p = pipe.at(mark.s), D = pipe.width
    g.save()
    g.translate(p.x, p.y)
    if (mark.kind === "note") {
      const size = Math.max(46, D * 1.35) * mark.grow
      g.rotate(calm.matches ? 0.06 : Math.sin(this.clock * 2.2) * 0.08)
      g.strokeStyle = "#3a160a"
      g.lineWidth = 2
      g.beginPath()
      g.moveTo(0, D * 0.5)
      g.lineTo(0, D * 0.5 + size * 0.3)
      g.stroke()
      g.translate(-size / 2, D * 0.5 + size * 0.3)
      g.fillStyle = "#fff"
      g.fillRect(0, 0, size, size * 1.2)
      g.fillStyle = "#3a160a"
      for (let i = 0; i < 4; i++) g.fillRect(size * 0.16, size * (0.24 + i * 0.22), size * (i === 3 ? 0.36 : 0.68), Math.max(2, size * 0.06))
    } else {
      const r = Math.max(11, D * 0.44) * mark.grow
      g.fillStyle = mark.on ? "#3a160a" : "#c4602c"
      g.strokeStyle = "#fff"
      g.lineWidth = Math.max(2, D * 0.08)
      g.beginPath()
      g.arc(0, 0, r, 0, TAU)
      g.fill()
      g.stroke()
      g.beginPath()
      g.moveTo(-r * 0.42, 0)
      g.lineTo(-r * 0.1, r * 0.34)
      g.lineTo(r * 0.46, -r * 0.34)
      g.stroke()
    }
    g.restore()
  }
  drawCrawler() {
    const { g } = this, { pipe, s, look = 1 } = this.crawler, D = pipe.width
    this.on(pipe, s, () => {
      const wide = D * 0.92, high = D * 1.5
      g.fillStyle = this.ink
      box(g, -wide / 2 + D * 0.1, -high / 2 + D * 0.2, wide, high, D * 0.26)
      g.fillStyle = "#b4501f"
      box(g, -wide / 2, -high / 2, wide, high, D * 0.26)
      g.fillStyle = "#f2a273"
      box(g, -wide * 0.42, -high * 0.46, wide * 0.84, high * 0.2, D * 0.12)
      for (const y of [-0.16, 0.2]) {
        g.fillStyle = "#fff"
        g.beginPath()
        g.arc(0, y * high, D * 0.21, 0, TAU)
        g.fill()
        g.fillStyle = "#2b0f06"
        g.beginPath()
        g.arc(D * 0.08 * look, y * high, D * 0.1, 0, TAU)
        g.fill()
      }
    })
  }
}

function box(g, x, y, w, h, r) {
  g.beginPath()
  g.roundRect(x, y, w, h, r)
  g.fill()
}
function joint(g, D) {
  g.fillStyle = "#b4501f"
  box(g, -D * 0.27, -D * 0.62, D * 0.54, D * 1.24, D * 0.1)
  g.fillStyle = "#dc7a45"
  box(g, -D * 0.19, -D * 0.62, D * 0.38, D * 1.24, D * 0.06)
  g.fillStyle = "#ffd0b0"
  box(g, -D * 0.19, -D * 0.42, D * 0.38, D * 0.16, D * 0.04)
}
/** The patch: two copper halves that close round the pipe. *shut* goes from 0 (open) to 1. */
function sleeve(g, D, shut, shake = 0) {
  const gap = (1 - shut) * D * 1.1, wide = D * 1.7
  for (const side of [-1, 1]) {
    g.save()
    g.translate(shake, side * gap)
    g.fillStyle = "#a94818"
    box(g, -wide / 2, side < 0 ? -D * 0.68 : 0, wide, D * 0.68, D * 0.12)
    g.fillStyle = side < 0 ? "#ee9560" : "#cf6a35"
    box(g, -wide / 2 + D * 0.08, side < 0 ? -D * 0.6 : 0, wide - D * 0.16, D * 0.6, D * 0.08)
    g.fillStyle = "#6e2a0b"
    for (const x of [-0.6, 0.6]) {
      g.beginPath()
      g.arc(x * D, side * D * 0.36, D * 0.1, 0, TAU)
      g.fill()
    }
    g.restore()
  }
}

export const wait = (ms) => new Promise((done) => setTimeout(done, calm.matches ? ms * 0.6 : ms))
/** Run *paint* with 0..1 for *ms*. Uses timers, so a story still finishes when the tab is hidden. */
export function tween(ms, paint, ease = (t) => (t < 0.5 ? 2 * t * t : 1 - (2 - 2 * t) ** 2 / 2)) {
  return new Promise((done) => {
    const start = performance.now()
    const timer = setInterval(() => {
      const t = calm.matches ? 1 : Math.min(1, (performance.now() - start) / ms)
      paint(ease(t))
      if (t === 1) { clearInterval(timer); done() }
    }, 16)
  })
}
