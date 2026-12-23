/** The current goal, on every screen, until the lesson is finished or closed. */
import { useState } from "react";
import type { Screen } from "./App";
import { Go, Question } from "./Goals";
import { Icon } from "./icons";
import type { Learning } from "./learning";
import { isQuiz, LESSONS } from "./lessons";
import { Button, IconButton, Prose } from "./ui";

export function Coach({ learning, screen }: { learning: Learning; screen: Screen }) {
  const [small, setSmall] = useState(innerWidth < 900);
  const { lesson, goal } = learning;
  if (!lesson || screen === "learn") return null;
  const count = learning.reached[lesson.id] ?? 0;
  const next = LESSONS[LESSONS.indexOf(lesson) + 1];
  if (small)
    return (
      <button type="button" className="coach small-coach" onClick={() => setSmall(false)}>
        <Icon name="hat_graduation" />
        {goal ? goal.text : "Lesson done"}
      </button>
    );
  return (
    <section className="coach" aria-label="Your lesson">
      <header>
        <a href={`#learn/${lesson.id}`}>{lesson.title}</a>
        <span className="soft small">
          {count} of {lesson.goals.length}
        </span>
        <IconButton icon="subtract" label="Make it small" onClick={() => setSmall(true)} />
        <IconButton icon="dismiss" label="Leave the lesson" onClick={learning.leave} />
      </header>
      {goal ? (
        <div key={goal.text} className="coach-goal">
          <b role="status">{goal.text}</b>
          {isQuiz(goal) ? (
            <Question quiz={goal} onRight={learning.answered} />
          ) : (
            <>
              <p className="soft">
                <Prose text={goal.how} />
              </p>
              <Go to={goal.go} />
            </>
          )}
        </div>
      ) : (
        <div className="coach-goal">
          <b role="status" className="finished">
            <Icon name="checkmark_circle-filled" />
            Lesson done
          </b>
          <div className="actions">
            {next ? (
              <Button className="primary" small onClick={() => (learning.start(next.id), (location.hash = `learn/${next.id}`))}>
                Next: {next.title}
              </Button>
            ) : (
              <a className="button small primary" href="#learn/next" onClick={learning.leave}>
                Where to go next
              </a>
            )}
          </div>
        </div>
      )}
    </section>
  );
}
