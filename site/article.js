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
