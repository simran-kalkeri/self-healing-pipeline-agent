import data from "./runs.js"
import { LIQUID, Pipe, Scene, route, tween, wait } from "./pipes.js"

const $ = (q) => document.querySelector(q)
const score = (n) => n.toFixed(3)

// new copper is the light theme, old green copper the dark one
const root = document.documentElement
const showAge = () => $("#age").setAttribute("aria-pressed", root.dataset.age === "old")
showAge()
$("#age").onclick = () => {
  root.dataset.age = root.dataset.age === "old" ? "new" : "old"
  try { localStorage.setItem("pipes-age", root.dataset.age) } catch {}
  showAge()
  for (const s of [hero, maze, valve]) s.draw()
}

/* ---------- moves shared by all three scenes ---------- */
const crawl = (scene, pipe, from, to, ms) => {
  scene.crawler = { pipe, s: from, look: Math.sign(to - from) || 1 }
  return tween(ms, (t) => (scene.crawler.s = from + (to - from) * t))
}
const smash = (scene, pipe, s, flow = 1) => {
  // spray up or to the right, away from the words
  const { angle } = pipe.at(s), hole = { s, flow, side: Math.sin(angle) + Math.cos(angle) > 0 ? -1 : 1 }
  pipe.holes.push(hole)
  scene.shatter(pipe, s)
  return hole
}
const clamp = async (pipe, s) => {
  const one = { s, shut: 0 }
  pipe.sleeves.push(one)
  await tween(420, (t) => (one.shut = t))
  return one
}

/* ---------- the four pipes into the model ---------- */
const tank = { level: 1, want: 1, plate: score(data.healthy) }
const hero = new Scene($("#pipes"), (scene, w, h) => {
  const tall = innerWidth <= 900, X = (u) => (tall ? u * w : (0.42 + 0.58 * u) * w), Y = (v) => v * h
  const D = tall ? 24 : Math.min(46, h * 0.056, w * 0.034), into = Y(0.7), out = w + 40
  const lines = {
    photos: [[X(0.09), -30], [X(0.09), Y(0.55)], [X(0.52), Y(0.55)], [X(0.52), into]],
    titles: [[X(0.24), -30], [X(0.24), Y(0.36)], [X(0.4), Y(0.36)], [X(0.4), Y(0.18)], [X(0.6), Y(0.18)], [X(0.6), into]],
    table: [[out, Y(0.15)], [X(0.88), Y(0.15)], [X(0.88), Y(0.28)], [X(0.71), Y(0.28)], [X(0.71), into]],
    answers: [[out, Y(0.42)], [X(0.82), Y(0.42)], [X(0.82), into]],
  }
  const old = Object.fromEntries(scene.pipes.map((p) => [p.name, p]))
  scene.pipes = Object.entries(lines).map(([name, corners]) => {
    const p = new Pipe(route(corners, D * 1.1), LIQUID[name], D), was = old[name]
    p.name = name
    p.joints = [0.17, 0.62, 0.84].map((k) => k * p.length)
    if (was) { // keep what is broken or mended when the window changes size
      const k = p.length / was.length
      for (const list of [was.holes, was.sleeves, was.marks]) for (const one of list) one.s *= k
      Object.assign(p, { holes: was.holes, sleeves: was.sleeves, marks: was.marks, dry: was.dry?.map((s) => s * k) ?? null })
      if (scene.crawler?.pipe === was) Object.assign(scene.crawler, { pipe: p, s: scene.crawler.s * k })
    }
    return p
  })
  scene.tank = { x: X(tall ? 0.4 : 0.42), y: Y(0.645), w: X(0.92) - X(tall ? 0.4 : 0.42), h: h - Y(0.645) - (tall ? 20 : 36) }
}, { onTap: ({ pipe, s }) => start(pipe.name, s) })
const ORDER = ["photos", "titles", "table", "answers"]

hero.behind = (g) => {
  const { x, y, w, h } = hero.tank, r = Math.min(h, w) * 0.3
  tank.level += (tank.want - tank.level) * 0.05
  g.fillStyle = hero.ink
  g.beginPath(); g.roundRect(x + 10, y + 16, w, h, r); g.fill()
  g.fillStyle = "#fff"
  g.beginPath(); g.roundRect(x, y, w, h, r); g.fill()
  g.save()
  g.beginPath(); g.roundRect(x + 7, y + 7, w - 14, h - 14, r - 6); g.clip()
  g.fillStyle = "#ffe9dc"
  g.fillRect(x, y, w, h)
  // the four liquids lie in the tank in bands, each with its own slow wave
  const full = (h - 14) * 0.82 * tank.level
  ORDER.forEach((name, i) => {
    const top = y + h - 7 - full * (1 - i / 4)
    g.fillStyle = LIQUID[name]
    g.beginPath(); g.moveTo(x, y + h)
    for (let k = 0; k <= 24; k++) g.lineTo(x + (w * k) / 24, top + Math.sin(k * 0.55 + i * 2 + hero.clock * (1.4 + i * 0.3)) * h * 0.022 * tank.level)
    g.lineTo(x + w, y + h); g.fill()
  })
  g.fillStyle = "#ffffff70"
  g.beginPath(); g.roundRect(x + w * 0.05, y + h * 0.16, w * 0.022, h * 0.6, 20); g.fill()
  g.restore()
}
hero.front = (g) => {
  const { x, y, w, h } = hero.tank, small = w < 300, pw = small ? w * 0.86 : Math.min(w * 0.62, 330), ph = Math.min(h * (small ? 0.56 : 0.46), 128), px = x + (w - pw) / 2, py = y + h * (small ? 0.35 : 0.42)
  g.fillStyle = "#a94818"
  g.beginPath(); g.roundRect(px, py, pw, ph, 14); g.fill()
  g.fillStyle = "#35120a"
  g.beginPath(); g.roundRect(px + 6, py + 6, pw - 12, ph - 12, 9); g.fill()
  g.textAlign = "center"
  g.fillStyle = "#ffd9c2"
  g.font = `600 ${ph * (small ? 0.17 : 0.15)}px Lexend, sans-serif`
  g.fillText("How well it sorts, out of 1", px + pw / 2, py + ph * 0.27, pw - 26)
  g.fillStyle = "#fff"
  g.font = `400 ${ph * 0.5}px "Tilt Neon", sans-serif`
  g.fillText(tank.plate, px + pw / 2, py + ph * 0.8, pw - 26)
}

const say = (text) => ($("#story").textContent = text)
let busy = false
async function story(name, s) {
  if (busy) return
  busy = true
  const buttons = document.querySelectorAll(".picks button")
  buttons.forEach((b) => (b.disabled = true))
  const pipe = () => hero.pipes.find((p) => p.name === name)
  Object.assign(pipe(), { holes: [], sleeves: [], marks: [], dry: null })
  const L = pipe().length
  s = Math.max(L * 0.12, Math.min(L * 0.8, s ?? L * 0.42))
  const run = data.hero[name], hole = smash(hero, pipe(), s)
  const drain = (ms) => tween(ms, (t) => (pipe().dry = [hole.s, hole.s + (pipe().length - hole.s) * t]))
  const refill = async (ms) => { await tween(ms, (t) => (pipe().dry = [hole.s + (pipe().length - hole.s) * t, pipe().length])); pipe().dry = null }
  const after = (plate, level) => { tank.plate = plate; tank.want = level }
  const patch = async (words) => { say(words); const one = await clamp(pipe(), hole.s); hole.flow = 0; return one }
  const note = async () => { const mark = { kind: "note", s: Math.max(20, hole.s - pipe().width * 3.6), grow: 0 }; pipe().marks.push(mark); await tween(350, (t) => (mark.grow = t)) }

  const broke = {
    photos: "Someone stamped a mark on the photos of six kinds of clothes. The model started reading the stamp, not the clothes.",
    titles: "The titles of one kind of clothes turned into Spanish.",
    table: "A column in the table got a new name. Training crashed.",
    answers: "One in five of the right answers it learns from is now wrong.",
  }
  say(broke[name])
  await drain(900)
  after(run.before == null ? "Crashed" : score(run.before), run.before == null ? 0.06 : 0.62)
  await wait(1900)
  say("It checks the pipes to find where it broke.")
  await crawl(hero, pipe(), pipe().length, hole.s + pipe().width * 1.7, 1700)

  if (name === "table") {
    await patch("Found it: baseColour is missing, but there is a base_colour. It changes the name back.")
    await refill(900)
    after(score(run.after), 1)
    await wait(700)
    say(`Training runs again. The score is ${score(run.after)}, the same as before it broke.`)
  } else if (name === "photos") {
    await patch("Found it: the same corner stamp. It paints over the stamp on 3,186 photos and keeps the rest of each picture.")
    await refill(900)
    after(score(run.after), 0.88)
    await wait(1900)
    await note()
    say(`From ${score(run.before)} up to ${score(run.after)}. Sandals still go wrong too often, so it leaves a note for a person.`)
  } else if (name === "answers") {
    const bad = await patch("Found them. It corrects 3,195 answers and throws out 1,116.")
    await refill(700)
    await wait(1100)
    say("It checks its own work: that made things worse. So the patch comes off.")
    bad.shake = true
    await wait(900)
    pipe().sleeves = []
    hero.drop(pipe(), hole.s)
    hole.flow = 1
    await drain(700)
    await wait(700)
    await patch("Second try: throw out all 4,311 answers it doubts.")
    await refill(900)
    after(score(run.after), 0.8)
    await wait(700)
    say(`Better this time: from ${score(run.before)} up to ${score(run.after)}. It keeps this one.`)
  } else {
    const one = await patch("Found them. It makes the model lean on the titles that still look normal.")
    await refill(900)
    after(score(run.after), 0.63)
    hole.flow = 0.13
    one.shut = 0.8
    await wait(2100)
    await note()
    say(`That barely helped: ${score(run.after)}. It doesn't pretend. It stops and leaves a note saying what it saw and what it tried.`)
  }
  await crawl(hero, pipe(), hole.s + pipe().width * 1.7, pipe().length, 900)
  hero.crawler = null
  buttons.forEach((b) => (b.disabled = false))
  busy = false
}
document.querySelectorAll(".picks button").forEach((b) => (b.onclick = () => {
  start(b.dataset.pipe)
}))
// every pick starts from healthy pipes, so the score on the tank belongs to one break only
function start(name, s) {
  if (busy) return
  for (const p of hero.pipes) Object.assign(p, { holes: [], sleeves: [], marks: [], dry: null })
  Object.assign(tank, { plate: score(data.healthy), want: 1 })
  return story(name, s)
}

/* ---------- 21 leaks in one long pipe ---------- */
const leaks = data.faults.map((f) => ({ ...f, seen: false }))
let chosen = -1
let hunting = false
const maze = new Scene($("#maze"), (scene, w, h) => {
  const tall = w <= 900, rows = tall ? 7 : 3, D = tall ? 24 : Math.min(44, h * 0.08), edge = tall ? 34 : Math.max(60, w * 0.06)
  const y = (r) => h * ((r + 0.62) / (rows + 0.1)), corners = [[-40, y(0)]]
  for (let r = 0; r < rows; r++) {
    const right = r % 2 === 0, end = r === rows - 1 ? (right ? w + 40 : -40) : right ? w - edge : edge
    corners.push([end, y(r)])
    if (r < rows - 1) corners.push([end, y(r + 1)])
  }
  const pipe = new Pipe(route(corners, D * 1.3), "", D), each = 21 / rows
  // same number of leaks on every row, clear of the bends
  leaks.forEach((leak, i) => {
    const r = Math.floor(i / each), k = ((i % each) + 0.5) / each, from = edge + D * 1.6, x = from + (w - 2 * from) * (r % 2 ? 1 - k : k)
    leak.s = pipe.nearest(x, y(r)).s
  })
  pipe.liquid = leaks.map((l, i) => [i === 20 ? pipe.length : (l.s + leaks[i + 1].s) / 2, LIQUID[l.pipe]])
  pipe.holes = leaks.map((l) => (l.hole = Object.assign(l.hole ?? { flow: 0.16 }, { s: l.s, side: Math.abs(pipe.at(l.s).angle) > 1 ? 1 : -1 })))
  pipe.joints = []
  for (let r = 0; r < rows - 1; r++) for (const row of [r, r + 1]) pipe.joints.push(pipe.nearest(r % 2 ? edge + D * 1.3 : w - edge - D * 1.3, y(row)).s)
  scene.pipes = [pipe]
  if (scene.crawler) scene.crawler.pipe = pipe
  mark(scene)
}, { onTap: ({ s }) => { if (!hunting) choose(leaks.reduce((best, l, i) => (Math.abs(l.s - s) < Math.abs(leaks[best].s - s) ? i : best), 0)) } })

function mark(scene = maze) {
  scene.pipes[0].marks = leaks.flatMap((l, i) => (l.seen ? [{ s: l.s, kind: "pin", grow: i === chosen ? 1.35 : 1, on: i === chosen }] : []))
}
function choose(i) {
  chosen = (i + leaks.length) % leaks.length
  const f = leaks[chosen]
  f.seen = true
  f.hole.flow = 0
  mark()
  $("#card").hidden = false
  $("#fault").textContent = f.words
  const found = `Found in ${f.found} of ${f.runs} tries.`
  const back = f.restored ? "Mended completely, every time."
    : f.back === null ? "It did the score almost no harm."
    : f.back > 0 ? `Won back ${f.back}% of the score it cost.`
    : f.back === 0 ? "It could not win the score back."
    : "Mending it did not win the score back."
  $("#result").textContent = `${found} ${back}${f.secret ? " This was one of the eight it had never been built for." : ""}`
}
$("#next").onclick = () => choose(chosen + 1)
$("#back").onclick = () => choose(chosen - 1)
$("#send").onclick = async () => {
  if (hunting) return
  hunting = true
  $("#send").disabled = true
  $("#card").hidden = true
  chosen = -1
  leaks.forEach((l) => { l.seen = false; l.hole.flow = 0.16 })
  mark()
  $("#count-word").textContent = "of 21 found."
  $("#count").textContent = "0"
  let at = 0
  for (const [i, leak] of leaks.entries()) {
    await crawl(maze, maze.pipes[0], at, leak.s, 300)
    at = leak.s
    leak.seen = true
    leak.hole.flow = 0
    mark()
    $("#count").textContent = i + 1
  }
  await crawl(maze, maze.pipes[0], at, maze.pipes[0].length, 500)
  maze.crawler = null
  $("#send").textContent = "Send it in again"
  $("#send").disabled = false
  hunting = false
  choose(0)
  $("#fault").textContent = "It found every one."
  $("#result").textContent = `Finding is what it does best. Mending is harder: it won back ${data.back.seen}% of the lost score on faults it knew, and ${data.back.unseen}% on new ones. Tap a leak, or use the arrows, to see each one.`
  chosen = -1
  mark()
}

maze.fade = 70

/* ---------- it asks before it touches your data ---------- */
const own = { hole: { flow: 0.3, side: 1 } }
const valve = new Scene($("#valve"), (scene, w, h) => {
  const D = Math.min(64, w * 0.09), pipe = new Pipe(route([[-40, h * 0.36], [w + 40, h * 0.36]], D), LIQUID.titles, D)
  const s = pipe.length / 2
  own.hole.s = s
  Object.assign(pipe, { holes: [own.hole], sleeves: own.done ? [{ s, shut: 1 }] : [], joints: [0.14, 0.86].map((k) => k * pipe.length) })
  scene.pipes = [pipe]
  scene.crawler = { pipe, s: s - D * 2.4 }
})
const answer = async (yes) => {
  $("#yes").disabled = $("#no").disabled = true
  const pipe = () => valve.pipes[0], D = pipe().width, s = own.hole.s
  if (yes) {
    await clamp(pipe(), s)
    own.done = true
    own.hole.flow = 0
    $("#ask").textContent = "Mended. You get back the repaired table, a list of every cell it changed, and a report."
  } else {
    await crawl(valve, pipe(), s - D * 2.4, s - D * 5, 700)
    $("#ask").textContent = "Then that patch is not used. Your table stays as you gave it."
  }
  await wait(4200)
  own.done = false
  own.hole.flow = 0.3
  pipe().sleeves = []
  if (yes) valve.shatter(pipe(), own.hole.s)
  valve.crawler = { pipe: pipe(), s: own.hole.s - D * 2.4 }
  $("#ask").textContent = "There is another leak, and a patch is ready. Should it go ahead?"
  $("#yes").disabled = $("#no").disabled = false
}
$("#yes").onclick = () => answer(true)
$("#no").onclick = () => answer(false)

/* ---------- run it yourself: copying a command fills its glass tube ---------- */
const NEED = {
  watch: "You need Python 3.11 or newer. No key, no data and no training.",
  own: "You need Docker. Bring a table, and photos if you have them. It all stays on your computer.",
}
const tabs = document.querySelectorAll("[data-show]")
for (const tab of tabs) tab.onclick = () => {
  for (const t of tabs) {
    t.setAttribute("aria-pressed", t === tab)
    $(`#${t.dataset.show}`).hidden = t !== tab
  }
  $("#need").textContent = NEED[tab.dataset.show]
}
for (const button of document.querySelectorAll(".tube button")) button.onclick = async () => {
  const tube = button.parentElement, code = tube.querySelector("code")
  try {
    await navigator.clipboard.writeText(code.textContent)
    button.textContent = "Copied"
  } catch { // copying is blocked: select the command, so it can be copied by hand
    getSelection().selectAllChildren(code)
    button.textContent = "Selected"
  }
  tube.classList.add("full")
  await wait(1800)
  tube.classList.remove("full")
  button.textContent = "Copy"
}

document.fonts?.ready.then(() => hero.draw())
