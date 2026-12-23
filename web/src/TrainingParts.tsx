/** The Windows app leaves out the big parts that only training needs. This fetches them, once. */
import { useState } from "react";
import { ask, usePolled } from "./api";

interface Parts {
  state: "there" | "missing" | "working" | "ready" | "failed";
  note: string;
  share: number;
  problem: string;
  download_gb: number;
  disk_gb: number;
}

export function useParts(): Parts | null {
  return usePolled<Parts>("training-parts", 2, (p) => p.state !== "there").value;
}

export function TrainingParts({ parts }: { parts: Parts }) {
  const [problem, setProblem] = useState("");
  const [asked, setAsked] = useState(false);
  const post = async (path: string) => {
    setProblem("");
    setAsked(true);
    try {
      await ask(path, {});
    } catch (e) {
      setProblem((e as Error).message);
      setAsked(false);
    }
  };
  if (parts.state === "working")
    return (
      <div role="status">
        <h3>Getting the training parts</h3>
        <progress max={1} value={parts.note === "Downloading" ? parts.share : undefined} />
        <p className="soft">
          {parts.note}
          {parts.note === "Downloading" && `, ${Math.floor(parts.share * 100)}% of ${parts.download_gb} GB`}. You can use
          the rest of the app meanwhile, but keep it open.
        </p>
      </div>
    );
  if (parts.state === "ready")
    return (
      <>
        <p>The training parts are here. The app has to start again to use them.</p>
        <div className="actions">
          <button className="main" disabled={asked} onClick={() => void post("restart")}>
            {asked ? "Starting again" : "Start again now"}
          </button>
        </div>
      </>
    );
  return (
    <>
      <h3>One download before your first training</h3>
      <p className="soft">
        Training runs on your NVIDIA graphics card and needs {parts.download_gb} GB of extra parts from PyTorch and NVIDIA.
        They take up about {parts.disk_gb} GB. Everything else in the app works without them.
      </p>
      {(problem || parts.problem) && (
        <p className="warning" role="alert">
          {problem || parts.problem}
        </p>
      )}
      <div className="actions">
        <button className="main" onClick={() => void post("training-parts")}>
          {parts.state === "failed" ? "Try again" : "Download the training parts"}
        </button>
      </div>
    </>
  );
}
