const form = document.querySelector("form");
form.onsubmit = (event) => {
  event.preventDefault();
  const data = Object.fromEntries(new FormData(form));
  const today = new Intl.DateTimeFormat("sv-SE", {
    timeZone: "Asia/Seoul",
  }).format(new Date());
  const header = {
    title: data.title.trim(),
    date: today,
    category: data.category,
    topic: data.middle.trim() + "/" + data.leaf.trim(),
  };
  const url = new URL(
    "https://github.com/bolero2/bolero2.github.io/new/master/content/posts",
  );
  url.searchParams.set("filename", data.slug + ".md");
  url.searchParams.set("value", JSON.stringify(header) + "\n\n## 0. Intro\n\n");
  location.assign(url);
};
const search = document.querySelector("input[type=search]");
search.oninput = () => {
  for (const item of document.querySelectorAll(".entry"))
    item.hidden = !item.textContent
      .toLowerCase()
      .includes(search.value.toLowerCase());
};
