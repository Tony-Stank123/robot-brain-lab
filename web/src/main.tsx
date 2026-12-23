import "@fontsource-variable/mona-sans/wdth.css";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import { startTheme } from "./theme";
import "./styles/tokens.css";
import "./styles/base.css";
import "./styles/controls.css";
import "./styles/shell.css";
import "./styles/screens.css";

startTheme();
createRoot(document.getElementById("root")!).render(<App />);
