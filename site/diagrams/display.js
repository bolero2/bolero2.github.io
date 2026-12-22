// Only the fenced diagram text crosses the sandbox boundary.
let renderer;
function getRenderer() {
  if (!renderer) {
    renderer = new Promise((resolve) => {
      const frame = document.createElement("iframe");
      frame.sandbox = "allow-scripts";
      frame.title = "Mermaid";
      frame.className = "diagram-renderer";
      frame.tabIndex = -1;
      frame.setAttribute("aria-hidden", "true");
      frame.onload = () => resolve(frame.contentWindow);
      frame.src = "/diagrams/frame.html";
      document.body.append(frame);
    });
  }
  return renderer;
}

const urls = new Map();
async function draw(code) {
  const block = code.parentElement;
  const text = code.textContent;
  const view = document.createElement("figure");
  view.className = "diagram";
  const caption = document.createElement("figcaption");
  caption.textContent = "다이어그램을 그리는 중…";
  view.append(caption);
  block.before(view);
  const { port1, port2 } = new MessageChannel();
  function fail() {
    caption.textContent = "다이어그램을 표시할 수 없습니다. 아래 Mermaid 문법을 확인하세요.";
    port1.close();
  }
  const timer = setTimeout(fail, 12000);
  port1.onmessage = async ({ data }) => {
    clearTimeout(timer);
    port1.close();
    if (!view.isConnected) return;
    if (typeof data !== "string" || !data.includes("<svg")) return fail();
    // Load as a non-interactive image, never insert generated markup in the page.
    const img = new Image();
    img.alt = (text.match(/^\s*accTitle:\s*(.+)$/m) || [])[1] || "Mermaid 다이어그램";
    img.src = URL.createObjectURL(new Blob([data], { type: "image/svg+xml" }));
    try {
      await img.decode();
    } catch {
      URL.revokeObjectURL(img.src);
      return fail();
    }
    if (!view.isConnected) return URL.revokeObjectURL(img.src);
    urls.set(view, img.src);
    const details = document.createElement("details");
    const label = document.createElement("summary");
    label.textContent = "Mermaid 원문 보기";
    details.append(label);
    const copy = view.previousElementSibling;
    if (copy?.matches("button.copy")) details.append(copy);
    details.append(block);
    const viewport = document.createElement("div");
    viewport.className = "diagram-viewport";
    const zoom = document.createElement("button");
    zoom.type = "button";
    zoom.className = "diagram-zoom";
    zoom.setAttribute("aria-pressed", "false");
    zoom.setAttribute("aria-label", "다이어그램 확대");
    zoom.onclick = () => {
      const enlarged = zoom.classList.toggle("enlarged");
      zoom.setAttribute("aria-pressed", String(enlarged));
      zoom.setAttribute("aria-label", enlarged ? "다이어그램 축소" : "다이어그램 확대");
      if (!enlarged) viewport.scrollLeft = 0;
    };
    zoom.append(img);
    viewport.append(zoom);
    view.replaceChildren(viewport, details);
  };
  const frame = await getRenderer();
  if (view.isConnected) frame.postMessage(text, "*", [port2]);
}

export function diagrams(root) {
  for (const [view, url] of urls) {
    if (!view.isConnected) {
      URL.revokeObjectURL(url);
      urls.delete(view);
    }
  }
  for (const code of root.querySelectorAll("pre > code.language-mermaid")) draw(code);
}
