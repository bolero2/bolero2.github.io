const input = document.querySelector("input");
const buttons = [...document.querySelectorAll(".filters button")];
const rows = [...document.querySelectorAll(".row")];
const params = new URLSearchParams(location.search);
const strip = document.querySelector(".topic-strip");
const topics = document.querySelector("#middle");
const prev = document.querySelector("#prev-topic");
const next = document.querySelector("#next-topic");
const series = document.querySelector("#series-filter");
const sort = document.querySelector("#sort");
const collator = new Intl.Collator("ko", { numeric: true, sensitivity: "base" });
const entries = rows.map((row) => ({
  row,
  title: row.querySelector("b").textContent,
  date: row.querySelector("time").dateTime,
  number: row.dataset.number,
}));
function sortPosts() {
  const [key, order] = sort.value.split("-");
  const direction = order === "asc" ? 1 : -1;
  const sorted = entries.slice().sort((a, b) =>
    direction * collator.compare(a[key], b[key]),
  );
  document.querySelector("#empty").before(...sorted.map(({ row }) => row));
}

let category = params.get("category") || "";
if (!buttons.some((b) => b.value === category)) category = "";
let middle = "";
input.value = params.get("q") || "";
let fulltext = {}, loading = false;

function inCategory(row) {
  return !category || row.dataset.category === category;
}
function inTopic(row) {
  return inCategory(row) && (!middle || row.dataset.middle === middle);
}
function choices(key, matches) {
  return [...new Set(rows.filter(matches).map(r => r.dataset[key]).filter(Boolean))]
    .sort(collator.compare);
}

function arrows() {
  if (strip.hidden) return;
  // Compare the full content against the space available without arrows.
  const fits = topics.scrollWidth <= strip.clientWidth + 1;
  prev.hidden = next.hidden = fits;
  prev.disabled = topics.scrollLeft < 1;
  next.disabled = topics.scrollLeft + topics.clientWidth >= topics.scrollWidth - 1;
}
topics.addEventListener("scroll", arrows, { passive: true });
new ResizeObserver(arrows).observe(strip);
for (const [button, direction] of [[prev, -1], [next, 1]]) {
  button.onclick = () => topics.scrollBy({
    left: direction * topics.clientWidth * 0.8,
    behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth",
  });
}

// Touch and trackpad scrolling are native. Capture a mouse drag only after
// the pointer moves so a normal button click keeps its focus and action.
let drag;
topics.onpointerdown = (event) => {
  if (event.pointerType === "mouse" && event.button === 0 && !next.hidden)
    drag = { x: event.clientX, left: topics.scrollLeft };
};
topics.onpointermove = (event) => {
  if (!drag || !(event.buttons & 1)) return;
  const delta = event.clientX - drag.x;
  if (!topics.hasPointerCapture(event.pointerId)) {
    if (Math.abs(delta) < 6) return;
    topics.setPointerCapture(event.pointerId);
    topics.classList.add("dragging");
  }
  topics.scrollLeft = drag.left - delta;
};
topics.onpointerup = topics.onpointercancel = topics.onlostpointercapture = () => {
  drag = null;
  topics.classList.remove("dragging");
};
topics.onkeydown = (event) => {
  if (!["ArrowLeft", "ArrowRight"].includes(event.key)) return;
  const button = event.key === "ArrowLeft"
    ? event.target.previousElementSibling : event.target.nextElementSibling;
  if (button) {
    event.preventDefault();
    button.focus({ preventScroll: true });
    revealTopic(button);
  }
};

function buildTopics(value) {
  strip.hidden = !category;
  const names = category ? choices("middle", inCategory) : [];
  middle = names.includes(value) ? value : "";
  topics.replaceChildren();
  if (!category) return;
  for (const name of ["", ...names]) {
    const button = document.createElement("button");
    button.value = name;
    button.textContent = name || "전체";
    button.setAttribute("aria-pressed", name === middle);
    button.onclick = () => {
      middle = name;
      for (const item of topics.children)
        item.setAttribute("aria-pressed", item === button);
      revealTopic(button);
      setSeries("");
    };
    topics.append(button);
  }
  topics.scrollLeft = 0;
  arrows();
  revealTopic(topics.querySelector('[aria-pressed="true"]'));
}
function revealTopic(button) {
  const offset = button.offsetLeft - (topics.clientWidth - button.offsetWidth) / 2;
  topics.scrollLeft = Math.max(0, offset);
  arrows();
}

function setSeries(value, requestedSort = sort.value) {
  const names = choices("series", inTopic);
  series.replaceChildren(
    new Option("시리즈 전체", ""),
    ...names.map((s) => new Option(s, s)),
  );
  series.value = names.includes(value) ? value : "";
  series.disabled = !names.length;
  sort.querySelector('[value="number-asc"]')?.remove();
  if (series.value) sort.prepend(new Option("시리즈 순서", "number-asc"));
  sort.value = requestedSort;
  if (!sort.value) sort.selectedIndex = 0;
  sortPosts();
  filter();
}

function filter() {
  const query = input.value.trim().toLowerCase();
  if (query && !loading) {
    loading = true;
    fetch("/search.json")
      .then((r) => r.json())
      .then((data) => {
        fulltext = data;
        filter();
      })
      .catch(() => {});
  }
  let count = 0;
  for (const row of rows) {
    const text = [row.textContent, fulltext[row.getAttribute("href")] || ""]
      .join(" ").toLowerCase();
    row.hidden = !inTopic(row) ||
      (series.value && row.dataset.series !== series.value) ||
      !query.split(/\s+/).every((word) => text.includes(word));
    if (!row.hidden) count++;
  }
  for (const b of buttons) b.setAttribute("aria-pressed", b.value === category);
  document.querySelector("#empty").hidden = count > 0;
  document.querySelector("output").textContent = count + "편";
  const url = new URL(location.href);
  url.searchParams.delete("leaf");
  const defaultSort = series.value ? "number-asc" : "date-desc";
  for (const [k, v] of Object.entries({
    category, middle, series: series.value, q: query,
    sort: sort.value === defaultSort ? "" : sort.value,
  })) {
    if (v) url.searchParams.set(k, v);
    else url.searchParams.delete(k);
  }
  history.replaceState(null, "", url);
}

for (const b of buttons) b.onclick = () => {
  category = b.value;
  buildTopics("");
  setSeries("");
};
series.onchange = () => setSeries(series.value, series.value ? "number-asc" : "date-desc");
input.oninput = filter;
sort.onchange = () => {
  sortPosts();
  filter();
};
document.querySelector("#reset").onclick = () => {
  input.value = "";
  category = "";
  buildTopics("");
  setSeries("", "date-desc");
};
buildTopics(params.get("middle"));
setSeries(params.get("series"), params.get("sort") || "");
