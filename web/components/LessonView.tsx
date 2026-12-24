"use client";
// A lesson as one page: the lesson text first, then its uses, workflow, visuals, code, demo, quiz and notes, stacked
// in that order. "On this page" (lesson/Toc) links to each section, so nothing waits behind a tab.
import { useEffect, useMemo, useRef, useState } from "react";
import { type PageContext } from "@/lib/ai/prompts";
import Link from "next/link";
import { markVisited, useProgress } from "@/lib/progress";
import { useResolvedTheme } from "@/lib/theme";
import { usePageContext } from "./ai/AIProvider";
import AskButton from "./ai/AskButton";
import Notes from "./lesson/Notes";
import Quiz from "./lesson/Quiz";
import Toc from "./lesson/Toc";
import Markdown from "./Markdown";
import Mermaid from "./Mermaid";
import { BASE, SLASH } from "./Nav";
import MarkComplete from "./progress/MarkComplete";
import RunPanel from "./RunPanel";
import Icon from "./ui/Icon";
import { WIDGETS } from "./widgets";

type Snippet = { spec: string; file: string; symbol: string | null; language: string; code: string };

type Props = {
  id: string;
  href: string;
  title: string;
  sectionTitle: string;
  summary: string;
  facts: React.ReactNode; // the compact block above the lesson text: why, prerequisites, where it is used
  more: React.ReactNode; // background, use cases, strengths and weaknesses (null when the lesson has none)
  body: string;
  recall: { cues: string[]; qa: [string, string][] }; // what the recall card checks against (cuesFromMarkdown, on the server)
  workflow: string;
  widgets: string[];
  code: Snippet[];
  demo: string | null;
  next: { href: string; title: string } | null;
};

const prettify = (id: string) => id.replace(/-/g, " ").replace(/^./, (c) => c.toUpperCase());

/** Mounts its children once they are within a screen of the viewport, so a long lesson does not pay for every visual and code file up front. */
function Near({ children }: { children: React.ReactNode }) {
  const ref = useRef<HTMLDivElement>(null);
  const [on, setOn] = useState(false);
  useEffect(() => {
    if (on || !ref.current) return;
    const show = () => setOn(true);
    const io = new IntersectionObserver((entries) => entries.some((e) => e.isIntersecting) && show(), { rootMargin: "800px 0px" });
    io.observe(ref.current);
    window.addEventListener("beforeprint", show); // a printed lesson includes every section
    return () => {
      io.disconnect();
      window.removeEventListener("beforeprint", show);
    };
  }, [on]);
  return on ? <>{children}</> : <div ref={ref} className="skeleton" style={{ height: 240 }} aria-busy="true" />;
}

export default function LessonView({ id, href, title, sectionTitle, summary, facts, more, body, recall, workflow, widgets, code, demo, next }: Props) {
  const hasMore = !!more;
  // The section ids are the old tab names, so links such as #notes and ?tab=code still land in the right place.
  const sections = useMemo(
    () => [
      { id: "learn", label: "Lesson" },
      ...(hasMore ? [{ id: "context", label: "Uses and trade-offs" }] : []),
      ...(workflow ? [{ id: "workflow", label: "Workflow" }] : []),
      ...(widgets.length ? [{ id: "interact", label: "Try it" }] : []),
      ...(code.length ? [{ id: "code", label: "Code" }] : []),
      ...(demo ? [{ id: "run", label: "Run" }] : []),
      { id: "practice", label: "Quiz" },
      { id: "notes", label: "Notes" },
    ],
    [hasMore, workflow, widgets.length, code.length, demo],
  );
  const progress = useProgress();
  const theme = useResolvedTheme();
  const [step, setStep] = useState("learn"); // the section on screen, reported by "On this page"

  useEffect(() => {
    markVisited(id, href, title);
    // #code or an old ?tab=code link. Panels above the target grow as they mount,
    // so hold the target in place until the page settles or the reader moves.
    let ro: ResizeObserver | undefined;
    let timer = 0;
    const stop = () => {
      ro?.disconnect();
      window.clearTimeout(timer);
    };
    const go = () => {
      stop();
      const key = window.location.hash.slice(1) || new URLSearchParams(window.location.search).get("tab");
      const el = key ? document.getElementById(key) : null;
      if (!el?.parentElement) return;
      el.scrollIntoView();
      ro = new ResizeObserver(() => el.scrollIntoView());
      ro.observe(el.parentElement);
      timer = window.setTimeout(stop, 3000);
    };
    go();
    const moves = ["wheel", "touchstart", "keydown"];
    window.addEventListener("hashchange", go);
    moves.forEach((e) => window.addEventListener(e, stop, { passive: true }));
    return () => {
      stop();
      window.removeEventListener("hashchange", go);
      moves.forEach((e) => window.removeEventListener(e, stop));
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [id]);

  // what Ask AI can see
  const codeText = useMemo(() => code.map((c) => `// ${c.file}${c.symbol ? ` → ${c.symbol}` : ""}\n${c.code}`).join("\n\n"), [code]);
  const current = sections.find((s) => s.id === step);
  const context = useMemo<PageContext>(() => {
    const head = `Lesson: ${title}\nPart: ${sectionTitle}\nSummary: ${summary}`;
    const onCode = step === "code";
    return {
      key: `lesson:${id}`,
      kind: "lesson",
      title,
      noteId: id,
      focus: current ? `the “${current.label}” section${onCode ? " (the from-scratch code)" : step === "interact" ? ` (interactive visuals: ${widgets.map(prettify).join(", ")})` : step === "workflow" ? " (the ML workflow diagram)" : ""}` : undefined,
      text: onCode
        ? `${head}\n\n# From-scratch code on screen\n${codeText}\n\n# Lesson text\n${body}`
        : `${head}\n\n# Lesson text\n${body}${workflow ? `\n\n# Workflow diagram (mermaid)\n${workflow}` : ""}${codeText ? `\n\n# Code in this lesson\n${codeText}` : ""}`,
    };
  }, [id, title, sectionTitle, summary, body, workflow, widgets, codeText, step, current]);
  usePageContext(context);

  const done = !!progress.done[id];

  return (
    <div id="lesson-top" className="lesson with-toc">
      <Toc sections={sections} proseId="lesson-text" onActive={setStep} />
      <div className="lesson-flow">
        {facts}

        <section id="learn" aria-label="Lesson">
          <kr-guide className="kr-announce" />
          <div id="lesson-text"><Markdown>{body}</Markdown></div>
        </section>

        {more && (
          <section id="context">
            <h2 className="flow-title">Uses and trade-offs</h2>
            <div className="info-grid">{more}</div>
          </section>
        )}

        {workflow && (
          <section id="workflow">
            <h2 className="flow-title">Workflow</h2>
            <p className="muted">Where this lesson sits in a machine-learning workflow.</p>
            <Near><Mermaid chart={workflow} /></Near>
          </section>
        )}

        {widgets.length > 0 && (
          <section id="interact">
            <h2 className="flow-title">Try it</h2>
            <kr-guide className="kr-host">Each visual runs a real implementation in your browser. Predict what a change will do, then drag, slide or step to check.</kr-guide>
            <Near>
              {widgets.map((w) => {
                const Widget = WIDGETS[w];
                return (
                  <section key={w} className="widget-frame">
                    <header>
                      <h3>{prettify(w)}</h3>
                      <AskButton
                        label="Ask about this"
                        prompt={`Explain what the interactive visual “${prettify(w)}” on this page demonstrates, and give me three things to try with its controls and what I should notice each time.`}
                      />
                    </header>
                    {Widget ? <Widget key={theme} /> : <p className="muted">This visual is not available.</p>}
                  </section>
                );
              })}
            </Near>
          </section>
        )}

        {code.length > 0 && (
          <section id="code">
            <h2 className="flow-title">Code</h2>
            <p className="muted">The code in this repository, with no library between you and the maths. Open it in your editor and change something.</p>
            <Near>
              {code.map((c) => (
                <section key={c.spec} className="code-file">
                  <div className="code-file-head">
                    <Icon name="code" size={16} />
                    <code>{c.file}</code>
                    {c.symbol && <span className="pill accent">{c.symbol}</span>}
                  </div>
                  <Markdown>{"```" + c.language + "\n" + c.code + "\n```"}</Markdown>
                </section>
              ))}
            </Near>
          </section>
        )}

        {demo && (
          <section id="run">
            <h2 className="flow-title">Run</h2>
            <p className="muted">
              Runs <code>{demo.split("/").pop()}</code> with the Python you started this app with, the same as a terminal. Output and figures appear below.
            </p>
            <RunPanel script={demo} />
          </section>
        )}

        <section id="practice">
          <h2 className="flow-title">Quiz</h2>
          <Quiz id={id} title={title} text={body} />
        </section>

        <section id="notes">
          <h2 className="flow-title">Notes</h2>
          <Notes id={id} />
        </section>

        <kr-recall
          world="ml"
          lesson-id={id}
          title={title}
          href={`${BASE}${href}${SLASH}`}
          // Set as attributes by hand: the element also has `cues` and `qa` properties, and React would write these JSON strings to them.
          ref={(el: HTMLElement | null) => {
            el?.setAttribute("cues", JSON.stringify(recall.cues));
            el?.setAttribute("qa", JSON.stringify(recall.qa));
          }}
        />

        <div className="lesson-end">
          <MarkComplete id={id} next={next} size="lg" />
        </div>
        {done && next && (
          <div className="up-next card">
            <span className="muted small">Up next</span>
            <Link href={next.href}><b>{next.title}</b> <Icon name="arrow-right" size={16} /></Link>
          </div>
        )}
      </div>
    </div>
  );
}
