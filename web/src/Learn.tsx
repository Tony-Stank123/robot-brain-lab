/** The learning path: ten lessons, and where to go after them. */
import { useEffect } from "react";
import { Goals } from "./Goals";
import { Icon } from "./icons";
import type { Learning } from "./learning";
import { LESSONS, type Lesson } from "./lessons";
import { Next } from "./Next";
import { Button, IconButton } from "./ui";

const go = (where: string) => (location.hash = where ? `learn/${where}` : "learn");

export function Learn({ learning, item }: { learning: Learning; item: string | null }) {
  const lesson = LESSONS.find((l) => l.id === item);
  if (item === "next") return <Next />;
  if (lesson) return <LessonPage key={lesson.id} lesson={lesson} learning={learning} />;
  const count = learning.done.length;
  const first = LESSONS.find((l) => !learning.done.includes(l.id));
  return (
    <div className="panel scrolls">
      <header className="intro">
        <h2>{count ? "Learn how robots learn" : "Meet your robot"}</h2>
        <p className="soft">
          {count === LESSONS.length
            ? "You finished every lesson. The list below stays open for another look."
            : count
              ? "Each lesson has goals in the app itself, and they tick themselves off."
              : "It moves in a physics simulation on your computer. Ten short lessons take you from steering it to building and " +
                "training brains of your own, the way robotics engineers do."}
        </p>
        {first ? (
          <Button className="primary" onClick={() => (learning.start(first.id), go(first.id))}>
            {learning.active ? "Continue the lesson" : `Start lesson ${LESSONS.indexOf(first) + 1}`}
          </Button>
        ) : (
          <Button className="primary" onClick={() => go("next")}>
            Where to go next
          </Button>
        )}
      </header>
      <ol className="lessons">
        {LESSONS.map((l, i) => {
          const done = learning.done.includes(l.id);
          const reached = learning.reached[l.id] ?? 0;
          return (
            <li key={l.id}>
              <a href={`#learn/${l.id}`} aria-current={l === learning.lesson || undefined}>
                <span className={done ? "badge done" : "badge"}>{done ? <Icon name="checkmark" size={16} /> : i + 1}</span>
                <span className="main">
                  <b>{l.title}</b>
                  <small>{done ? "Done" : reached ? `${reached} of ${l.goals.length} goals` : `${l.goals.length} goals`}</small>
                </span>
                <Icon name="chevron_right" size={16} />
              </a>
            </li>
          );
        })}
      </ol>
      <div className="rows">
        <a href="#learn/next">
          <Icon name="rocket" />
          <span className="main">
            <b>Where to go next</b>
            <small>Maths, real robots and the tools that professionals use</small>
          </span>
          <Icon name="chevron_right" size={16} />
        </a>
      </div>
    </div>
  );
}

function LessonPage({ lesson, learning }: { lesson: Lesson; learning: Learning }) {
  const at = LESSONS.indexOf(lesson);
  const active = learning.lesson === lesson;
  const finished = active && !learning.goal;
  const next = LESSONS[at + 1];
  useEffect(() => {
    if (learning.ready && !learning.active && !learning.done.includes(lesson.id)) learning.start(lesson.id);
  }, [learning.ready]);
  return (
    <div className="panel scrolls lesson">
      <header className="back">
        <IconButton icon="arrow_left" label="All lessons" onClick={() => go("")} />
        <span className="soft">
          Lesson {at + 1} of {LESSONS.length}
        </span>
      </header>
      <h2>{lesson.title}</h2>
      <p>{lesson.idea}</p>
      {active ? (
        <Goals learning={learning} />
      ) : (
        <Button className="primary" onClick={() => learning.start(lesson.id)}>
          {learning.done.includes(lesson.id) ? "Do it again" : "Start this lesson"}
        </Button>
      )}
      {finished && (
        <div className="actions">
          {next ? (
            <Button className="primary" onClick={() => (learning.start(next.id), go(next.id))}>
              Next: {next.title}
            </Button>
          ) : (
            <Button className="primary" onClick={() => (learning.leave(), go("next"))}>
              Where to go next
            </Button>
          )}
        </div>
      )}
      <section className="section words">
        <h3>What engineers call it</h3>
        <dl>
          {lesson.words.map(([word, means]) => (
            <div key={word}>
              <dt>{word}</dt>
              <dd>{means}</dd>
            </div>
          ))}
        </dl>
      </section>
    </div>
  );
}
