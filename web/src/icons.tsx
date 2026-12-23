/** Fluent UI System Icons by Microsoft, under the MIT licence. They take the colour of the text around them. */
const files = import.meta.glob<string>("./icons/*.svg", { query: "?raw", import: "default", eager: true });

export function Icon({ name, size }: { name: string; size?: number }) {
  return (
    <span
      className="icon"
      style={size ? ({ "--size": `${size}px` } as React.CSSProperties) : undefined}
      aria-hidden="true"
      dangerouslySetInnerHTML={{ __html: files[`./icons/${name}.svg`] ?? "" }}
    />
  );
}

/** The app's own mark: a robot dog from the side. The same drawing as in icon.svg, which is the icon in Windows. */
export const Mark = ({ size = 24 }: { size?: number }) => (
  <svg className="mark" width={size} height={size} viewBox="0 0 24 24" aria-hidden="true">
    <g fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round">
      <path d="M8 13 5.4 16.6 7.6 20.4M17 13 14.4 16.6 16.6 20.4" />
    </g>
    <path d="M4.6 6.2H15.5L16.5 4.2H19.8C21.1 4.2 22 5.1 22 6.3V8.8C22 10 21.1 10.9 19.9 10.9H19V11.1C19 12.3 18.1 13.2 16.9 13.2H5.3C4 13.2 3 12.2 3 10.9V7.8C3 6.9 3.7 6.2 4.6 6.2Z" fill="currentColor" />
  </svg>
);
