// Mermaid 13.0.0 (npm dist/mermaid.min.js). No access to the editor's origin.
mermaid.initialize({
  startOnLoad: false,
  securityLevel: "strict",
  htmlLabels: false,
  theme: "neutral",
  fontFamily: "sans-serif",
  flowchart: { useMaxWidth: false },
  sequence: {
    useMaxWidth: false, showSequenceNumbers: true,
    width: 116, actorMargin: 28, messageFontSize: 17, actorFontSize: 17,
  },
});
let serial = 0;
window.addEventListener("message", async ({ source, data, ports }) => {
  if (source !== parent || typeof data !== "string" || !ports.length) return;
  const [port] = ports;
  try {
    const { svg } = await mermaid.render("chart" + ++serial, data);
    port.postMessage(svg);
  } catch {
    port.postMessage(null);
  } finally {
    port.close();
  }
});
