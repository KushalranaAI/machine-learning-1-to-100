"use client";
import Link from "next/link";
import { useEffect, useMemo, useRef } from "react";
import type { Place } from "@/app/design/world.js";
import { type Nav, allLessons, projectId } from "@/lib/nav";
import { streak, useProgress } from "@/lib/progress";
import { useConnection } from "@/lib/ai/settings";
import { useAI } from "./ai/AIProvider";
import Mermaid from "./Mermaid";
import { BASE, SLASH } from "./Nav";
import Icon, { type IconName, sectionIcon } from "./ui/Icon";
import Ring from "./ui/Ring";

const PIPELINE = `flowchart LR
  A[Collect data] --> B[Wrangle & clean] --> C[Explore EDA] --> D[Engineer features]
  D --> E[Select / extract features] --> F[Train models] --> G[Evaluate & tune]
  G -->|not good enough| D
  G --> H[Deploy & monitor]`;

/** A tiny animated learning pipeline, the course in one picture: data flows through features into two models. */
function HeroDiagram() {
  const wires = [
    "M86,130 C120,130 120,130 150,130",
    "M206,130 C236,130 236,70 270,70",
    "M206,130 C236,130 236,190 270,190",
    "M326,70 C356,70 356,100 390,112",
    "M326,190 C356,190 356,160 390,148",
  ];
  const nodes: { x: number; y: number; icon: IconName; label: string; kind: string; util?: number }[] = [
    { x: 30, y: 104, icon: "database", label: "Data", kind: "var(--muted)" },
    { x: 150, y: 104, icon: "sliders", label: "Features", kind: "var(--ai)" },
    { x: 270, y: 44, icon: "branch", label: "Trees", kind: "var(--info)", util: 0.62 },
    { x: 270, y: 164, icon: "network", label: "Network", kind: "var(--accent)", util: 0.74 },
    { x: 390, y: 104, icon: "target", label: "Evaluate", kind: "var(--hot)", util: 0.88 },
  ];
  return (
    <div className="hero-visual" aria-hidden="true">
      <svg viewBox="0 0 470 260" className="hero-svg">
        {wires.map((d, i) => (
          <g key={i}>
            <path d={d} className="hero-wire" />
            {[0, 1, 2].map((k) => (
              <circle key={k} r="3" className="hero-dot">
                <animateMotion dur="1.8s" repeatCount="indefinite" begin={`${-k * 0.6 - i * 0.2}s`} path={d} />
              </circle>
            ))}
          </g>
        ))}
      </svg>
      {nodes.map((n, i) => (
        <div key={i} className="hero-node" style={{ left: `${(n.x / 470) * 100}%`, top: `${(n.y / 340) * 100}%` }}>
          <span className="kind-icon" style={{ "--kind": n.kind } as React.CSSProperties}><Icon name={n.icon} size={14} /></span>
          <span>{n.label}</span>
          {n.util !== undefined && (
            <i className="hero-util"><b style={{ width: `${n.util * 100}%`, background: n.util > 0.8 ? "var(--accent)" : "var(--good)" }} /></i>
          )}
        </div>
      ))}
      <div className="hero-metrics">
        <span><small>Accuracy</small><b className="good">97.4%</b></span>
        <span><small>Loss</small><b>0.083</b></span>
        <span><small>Epoch</small><b>42 / 50</b></span>
      </div>
    </div>
  );
}

/** The interactive visualisers in the lab (components/widgets: one file each). */
const VISUALISERS = 16;

function Stat({ icon, label, value, hint }: { icon: IconName; label: string; value: string; hint?: string }) {
  return (
    <div className="stat-card card">
      <span className="stat-icon"><Icon name={icon} size={18} /></span>
      <div>
        <div className="stat-value">{value}</div>
        <div className="muted small">{label}</div>
        {hint && <div className="muted small">{hint}</div>}
      </div>
    </div>
  );
}

export default function Dashboard({ nav }: { nav: Nav }) {
  const p = useProgress();
  const ai = useAI();
  const { ready } = useConnection();
  const lessons = useMemo(() => allLessons(nav), [nav]);
  const done = lessons.filter((l) => p.done[l.id]);
  const total = lessons.length;
  const minutes = done.reduce((n, l) => n + l.minutes, 0);
  const s = streak(p);
  const projectsDone = nav.projects.filter((x) => p.done[projectId(x.slug)]).length;

  // "Up next": the first unfinished lessons at/after the one you touched last (so it follows you through the course)
  const lastIdx = p.last ? lessons.findIndex((l) => l.id === p.last!.id) : -1;
  const upNext = useMemo(() => {
    const order = [...lessons.slice(Math.max(lastIdx, 0)), ...lessons.slice(0, Math.max(lastIdx, 0))];
    return order.filter((l) => !p.done[l.id]).slice(0, 3);
  }, [lessons, lastIdx, p.done]);
  const resume = p.last && !p.done[p.last.id] ? p.last : null;
  const first = upNext[0];
  const started = done.length > 0 || !!p.last;
  const pct = total ? done.length / total : 0;

  // projects you have started but not finished, for "Pick up where you left off"
  const openProjects = nav.projects
    .map((pr) => ({ pr, steps: Array.from({ length: pr.steps }).filter((_, i) => p.done[`project/${pr.slug}/${i}`]).length }))
    .filter(({ pr, steps }) => !p.done[projectId(pr.slug)] && (steps > 0 || !!p.visited[projectId(pr.slug)]))
    .slice(0, 2);
  const nextLesson = resume ?? first ?? null;

  // The world map: one stop per part, lit as its lessons are finished. Pip stands on the part holding the next unfinished lesson.
  const places = useMemo<Place[]>(
    () => nav.sections.map((s) => ({ id: s.slug, title: s.title, href: `${BASE}/learn/${s.slug}${SLASH}`, done: s.lessons.filter((l) => p.done[`${s.slug}/${l.slug}`]).length, total: Math.max(1, s.lessons.length) })),
    [nav, p.done],
  );
  const world = useRef<HTMLElement & { places: Place[] }>(null);
  const here = first?.section;
  useEffect(() => {
    // Wait for the element (Family.tsx loads it after hydration): a property set earlier would hide its own `places` setter.
    // `here` is set as an attribute by hand: once drawn, the element has a `here` property and React would write to that instead.
    void customElements.whenDefined("kr-world").then(() => {
      const el = world.current;
      if (!el) return;
      if (here) el.setAttribute("here", here);
      else el.removeAttribute("here");
      el.places = places;
    });
  }, [places, here]);

  return (
    <div className="dashboard">
      <section className="hero">
        <div className="hero-copy">
          <p className="eyebrow">{started ? "Welcome back" : "Open source · runs locally · from the maths up"}</p>
          <h1>
            {started ? (pct >= 1 ? <>You finished the <em>whole course</em>.</> : <>Pick up where you <em>left off</em>.</>) : <>Learn machine learning by <em>building</em> it.</>}
          </h1>
          <p className="lead">
            {started
              ? `${done.length} of ${total} lessons done. ${s.current > 1 ? `${s.current}-day streak, keep it going.` : "A little every day beats a lot once."}`
              : "Every classical algorithm derived from its maths, written from scratch in Python, explored in interactive visuals and run on real data."}
          </p>
          <div className="row gap">
            {resume ? (
              <Link href={resume.href} className="btn primary big"><Icon name="play" size={18} /> Continue: {resume.title}</Link>
            ) : first ? (
              <Link href={first.href} className="btn primary big"><Icon name="play" size={18} /> {started ? "Next lesson" : "Start learning"}</Link>
            ) : null}
            <Link href="/map" className="btn big"><Icon name="map" size={18} /> Which algorithm do I need?</Link>
          </div>
          <p className="hero-stats">
            <span><b>{nav.sections.length}</b> parts</span>
            <span><b>{total}</b> lessons</span>
            <span><b>{VISUALISERS}</b> visualisers</span>
            <span><b>{nav.projects.length}</b> projects</span>
          </p>
        </div>
        <HeroDiagram />
      </section>

      <kr-world
        ref={world}
        current="ml"
        resume-href={first ? `${BASE}${first.href}${SLASH}` : undefined}
        resume-label={first?.title}
      />

      {started && (nextLesson || openProjects.length > 0) && (
        <section className="resume">
          <h2 className="section-title">Pick up where you left off</h2>
          <div className="resume-row">
            {nextLesson && (
              <Link href={nextLesson.href} className="resume-card">
                <span className="resume-icon"><Icon name="book" size={18} /></span>
                <span className="grow">
                  <small>{resume ? "Continue lesson" : "Next lesson"}</small>
                  <b>{nextLesson.title}</b>
                  <span className="meter"><span style={{ width: `${pct * 100}%` }} /></span>
                </span>
                <Icon name="arrow-right" size={18} className="muted" />
              </Link>
            )}
            {openProjects.map(({ pr, steps }) => (
              <Link key={pr.slug} href={`/projects/${pr.slug}`} className="resume-card">
                <span className="resume-icon"><Icon name="rocket" size={18} /></span>
                <span className="grow">
                  <small>Project · step {Math.min(steps + 1, pr.steps)} of {pr.steps}</small>
                  <b>{pr.title}</b>
                  <span className="meter"><span style={{ width: `${pr.steps ? (steps / pr.steps) * 100 : 0}%` }} /></span>
                </span>
                <Icon name="arrow-right" size={18} className="muted" />
              </Link>
            ))}
          </div>
        </section>
      )}

      <section>
        <h2 className="section-title">Four ways in</h2>
        <div className="entry-grid">
          {[
            { href: first?.href ?? "/", icon: "route" as const, title: "Follow the path", text: "Thirteen parts in order, from the maths to reinforcement learning." },
            { href: "/lab", icon: "flask" as const, title: "Play in the lab", text: "Drag points and sliders until the maths behind an algorithm feels obvious." },
            { href: "/map", icon: "map" as const, title: "Choose an algorithm", text: "Start from your task and data, compare the options, open the lesson." },
            { href: "/projects", icon: "rocket" as const, title: "Build a project", text: "Five end-to-end projects on real datasets, from house prices to MNIST." },
          ].map((e) => (
            <Link key={e.title} href={e.href} className="card entry">
              <span className="entry-icon"><Icon name={e.icon} size={20} /></span>
              <h3>{e.title}</h3>
              <p>{e.text}</p>
              <span className="entry-go">Open <Icon name="arrow-right" size={14} /></span>
            </Link>
          ))}
        </div>
      </section>

      {started && (
        <section className="stats" aria-label="Your stats">
          <Stat icon="circle-check" label="Lessons completed" value={`${done.length} / ${total}`} />
          <Stat icon="clock" label="Time invested" value={minutes >= 60 ? `${(minutes / 60).toFixed(1)} h` : `${minutes} min`} />
          <Stat icon="flame" label="Day streak" value={`${s.current}`} hint={s.longest > s.current ? `Best: ${s.longest}` : undefined} />
          <Stat icon="rocket" label="Projects finished" value={`${projectsDone} / ${nav.projects.length}`} />
        </section>
      )}

      {!ready && (
        <section className="ai-promo card">
          <span className="stat-icon accent"><Icon name="sparkles" size={20} /></span>
          <div>
            <b>Add an AI tutor in one minute</b>
            <p className="muted" style={{ margin: "2px 0 0" }}>
              Highlight any sentence, code block or visual and ask about it. Works with a free local model (Ollama) or your own Claude / OpenAI / Gemini key - stored only in this browser.
            </p>
          </div>
          <button type="button" className="btn primary" onClick={() => ai.openPanel("settings")}><Icon name="key" size={16} /> Connect AI</button>
        </section>
      )}

      {upNext.length > 0 && (
        <section>
          <div className="section-head"><h2>Up next</h2></div>
          <div className="grid">
            {upNext.map((l) => (
              <Link key={l.id} href={l.href} className="card link-card lift">
                <span className="muted small">{l.sectionTitle}</span>
                <b className="card-title">{l.title}</b>
                <span className="muted small clamp">{l.summary}</span>
                <span className="card-foot">
                  <span className={`pill ${l.level}`}>{l.level}</span>
                  <span className="muted small"><Icon name="clock" size={12} /> {l.minutes} min</span>
                </span>
              </Link>
            ))}
          </div>
        </section>
      )}

      <section>
        <div className="section-head"><h2>Your roadmap</h2><span className="muted small">{nav.sections.length} parts, from linear algebra to reinforcement learning</span></div>
        <div className="grid roadmap">
          {nav.sections.map((s) => {
            const d = s.lessons.filter((l) => p.done[`${s.slug}/${l.slug}`]).length;
            return (
              <Link key={s.slug} href={`/learn/${s.slug}`} className="card link-card lift part-card">
                <div className="part-top">
                  <Ring value={s.lessons.length ? d / s.lessons.length : 0} size={46} stroke={4}>
                    <Icon name={sectionIcon(s.slug)} size={18} />
                  </Ring>
                  <span className="muted small">Part {s.order}</span>
                </div>
                <b className="card-title">{s.title}</b>
                <span className="muted small clamp">{s.description}</span>
                <span className="card-foot"><span className="pill">{d}/{s.lessons.length} lessons</span></span>
              </Link>
            );
          })}
        </div>
      </section>

      <section>
        <div className="section-head"><h2>Build real things</h2><Link href="/projects" className="small">All {nav.projects.length} projects <Icon name="arrow-right" size={14} /></Link></div>
        <div className="grid">
          {nav.projects.map((pr) => {
            const stepsDone = Array.from({ length: pr.steps }).filter((_, i) => p.done[`project/${pr.slug}/${i}`]).length;
            const isDone = !!p.done[projectId(pr.slug)];
            return (
              <Link key={pr.slug} href={`/projects/${pr.slug}`} className="card link-card lift">
                <span className="card-foot" style={{ marginTop: 0 }}>
                  <span className={`pill ${pr.level.toLowerCase()}`}>{pr.level}</span>
                  {isDone && <span className="pill good"><Icon name="check" size={12} /> done</span>}
                </span>
                <b className="card-title">{pr.title}</b>
                <span className="muted small clamp">{pr.summary}</span>
                <div className="bar" aria-label={`${stepsDone} of ${pr.steps} steps`}><div style={{ width: `${pr.steps ? (100 * (isDone ? pr.steps : stepsDone)) / pr.steps : 0}%` }} /></div>
              </Link>
            );
          })}
        </div>
      </section>

      <section>
        <h2 className="section-title">How every lesson works</h2>
        <div className="how-grid">
          {[
            { icon: "sigma" as const, t: "Derive it", d: "Why it matters, the intuition, then the maths worked through step by step." },
            { icon: "sliders" as const, t: "Play with it", d: "Drag points and sliders in a visual that runs the real algorithm." },
            { icon: "code" as const, t: "Build it", d: "Read the from-scratch NumPy code, then run it on your machine." },
            { icon: "target" as const, t: "Check it", d: "Quiz yourself, compare with scikit-learn and keep notes in your own words." },
          ].map((x, i) => (
            <div key={x.t} className="how-step">
              <span className="how-num">{i + 1}</span>
              <Icon name={x.icon} size={18} className="how-icon" />
              <b>{x.t}</b>
              <p>{x.d}</p>
            </div>
          ))}
        </div>
        <details className="pipeline">
          <summary>The machine-learning workflow you will master <Icon name="chevron-down" size={14} /></summary>
          <Mermaid chart={PIPELINE} />
        </details>
      </section>

      <kr-next-roadmap current="ml" className="family-next" />
    </div>
  );
}
