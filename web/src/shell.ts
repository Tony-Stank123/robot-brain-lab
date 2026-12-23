/** In the Windows app, the window around the page wants to know a few things. In a browser there is no such window. */
interface Shell {
  postMessage(message: object): void;
}
export const shell = (globalThis as unknown as { chrome?: { webview?: Shell } }).chrome?.webview;
export const tellWindow = (message: object) => shell?.postMessage(message);
