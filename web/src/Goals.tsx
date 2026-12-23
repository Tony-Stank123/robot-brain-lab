/** The goals of a lesson. The next one is open, and says how to reach it. */
import { useState } from "react";
import { Icon } from "./icons";
import type { Learning } from "./learning";
import { isQuiz, type Quiz } from "./lessons";
import { Button, Prose } from "./ui";

/** Names for the places that goals point to. */
const PLACES: Record<string, string> = {
  watch: "Watch",
  build: "Build",
  test: "Test",
  "test/torture": "the torture test",
  "lab/rewards": "Rewards in the Lab",
  "train/runs": "Train",
  "train/example-walk": "the example run",
};
/** The pad, the code and the export are in reach from everywhere but the Lab. */
export const isHere = (go: string) =>
  go === "watch" ? !location.hash.startsWith("#lab") : location.hash.slice(1).startsWith(go);

export function Go({ to }: { to: string }) {
  if (isHere(to)) return null;
  return (
    <a className="button small" href={`#${to}`}>
      Open {PLACES[to] ?? to}
    </a>
  );
}

export function Question({ quiz, onRight }: { quiz: Quiz; onRight: () => void }) {
  const [picked, setPicked] = useState<number | null>(null);
  const right = picked === quiz.right;
  return (
    <div className="quiz">
      <ul>
        {quiz.options.map((o, i) => (
          <li key={o}>
            <button type="button" className={picked === i ? (right ? "right" : "wrong") : ""} disabled={right} onClick={() => setPicked(i)}>
              <Icon name={picked === i ? (right ? "checkmark_circle-filled" : "dismiss") : "circle"} />
              {o}
            </button>
          </li>
        ))}
      </ul>
      {picked !== null && !right && <p className="small soft">Not quite. Have another look.</p>}
      {right && (
        <>
          <p className="small soft">{quiz.why}</p>
          <Button className="primary" small onClick={onRight}>
            Continue
          </Button>
        </>
      )}
    </div>
  );
}

export function Goals({ learning }: { learning: Learning }) {
  const { lesson, goal } = learning;
  const count = lesson ? (learning.reached[lesson.id] ?? 0) : 0;
  return (
    <ol className="goals">
      {lesson?.goals.map((g, i) => (
        <li key={g.text} className={i < count ? "done" : g === goal ? "now" : ""}>
          <Icon name={i < count ? "checkmark_circle-filled" : "circle"} />
          <div>
            <b>{g.text}</b>
            {i < count && <span className="hidden"> Done</span>}
            {g === goal &&
              (isQuiz(g) ? (
                <Question key={g.text} quiz={g} onRight={learning.answered} />
              ) : (
                <>
                  <p className="soft">
                    <Prose text={g.how} />
                  </p>
                  <Go to={g.go} />
                </>
              ))}
          </div>
        </li>
      ))}
    </ol>
  );
}
