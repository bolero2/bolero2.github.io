if (navigator.clipboard) {
  for (const block of document.querySelectorAll("pre")) {
    const button = document.createElement("button");
    button.textContent = "코드 복사";
    button.className = "copy";
    button.onclick = async () => {
      try {
        await navigator.clipboard.writeText(
          block.innerText.replaceAll("\u200b", "").trimEnd(),
        );
        button.textContent = "복사했어요";
      } catch {
        button.textContent = "코드를 직접 선택해 복사해 주세요";
      }
      setTimeout(() => (button.textContent = "코드 복사"), 2200);
    };
    block.before(button);
  }
}
if (document.querySelector("pre > code.language-mermaid")) {
  import("/diagrams/display.js").then(({ diagrams }) => diagrams(document));
}

const chapters = document.querySelector(".series-card details");
if (chapters) {
  const wide = matchMedia("(min-width: 1024px)");
  function positionChapters() {
    chapters.open = wide.matches;
    const active = chapters.querySelector('[aria-current="page"]');
    if (wide.matches && active) {
      chapters.scrollTop = Math.max(0, active.offsetTop - chapters.clientHeight / 2);
    }
  }
  positionChapters();
  wide.addEventListener("change", positionChapters);
}
