/** The Windows app leaves out the big parts that only training needs. This fetches them, once. */
import { useState } from "react";
import { ask, usePolled } from "./api";
import { Button, Notice } from "./ui";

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
    }
    setAsked(false);
  };
  const loading = parts.note === "Downloading";
  if (parts.state === "working")
    return (
      <div className="working">
        <p role="status">
          {loading ? "Downloading the training parts" : parts.note}
          <span className="soft">{loading && `${(parts.share * parts.download_gb).toFixed(1)} of ${parts.download_gb} GB`}</span>
        </p>
        <progress max={1} value={loading ? parts.share : undefined} aria-label="Download" />
        <p className="small soft">You can use the rest of the app meanwhile. Keep it open.</p>
      </div>
    );
  if (parts.state === "ready")
    return (
      <>
        <p>The training parts are here. The app has to start again to use them.</p>
        <Button className="primary" wide disabled={asked} onClick={() => void post("restart")}>
          {asked ? "Starting again" : "Start again now"}
        </Button>
      </>
    );
  return (
    <>
      <Notice kind="bad">{problem || parts.problem}</Notice>
      <Button className="primary" wide icon="arrow_download" disabled={asked} onClick={() => void post("training-parts")}>
        {parts.state === "failed" ? "Try the download again" : `Download the training parts, ${parts.download_gb} GB`}
      </Button>
      <p className="small soft">
        Needed once, before your first training. They come from PyTorch and NVIDIA and take up about {parts.disk_gb} GB.
      </p>
    </>
  );
}
