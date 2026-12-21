const input = document.querySelector("input");
const buttons = [...document.querySelectorAll(".filters button")];
const rows = [...document.querySelectorAll(".row")];
const params = new URLSearchParams(location.search);
const middle = document.querySelector("#middle"),
  leaf = document.querySelector("#leaf");
let category = params.get("category") || "";
if (!buttons.some((b) => b.value === category)) category = "";
input.value = params.get("q") || "";
let fulltext = {},
  loading = false;
function options(select, key, label, value) {
  const items = [
    ...new Set(
      rows
        .filter(
          (row) =>
            (!category || row.dataset.category === category) &&
            (key === "middle" ||
              !middle.value ||
              row.dataset.middle === middle.value),
        )
        .map((row) => row.dataset[key]),
    ),
  ].sort((a, b) => a.localeCompare(b, "ko"));
  select.replaceChildren(
    new Option(label + " 전체", ""),
    ...items.map((x) => new Option(x, x)),
  );
  select.value = items.includes(value) ? value : "";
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
    const text = [
      row.textContent,
      row.dataset.tags,
      fulltext[row.getAttribute("href")] || "",
    ]
      .join(" ")
      .toLowerCase();
    row.hidden = !!(
      (category && row.dataset.category !== category) ||
      (middle.value && row.dataset.middle !== middle.value) ||
      (leaf.value && row.dataset.leaf !== leaf.value) ||
      !query.split(/\s+/).every((word) => text.includes(word))
    );
    if (!row.hidden) count++;
  }
  for (const b of buttons) b.setAttribute("aria-pressed", b.value === category);
  document.querySelector("#empty").hidden = count > 0;
  document.querySelector("output").textContent = count + "편";
  const url = new URL(location.href);
  for (const [k, v] of Object.entries({
    category,
    middle: middle.value,
    leaf: leaf.value,
    q: query,
  })) {
    if (v) url.searchParams.set(k, v);
    else url.searchParams.delete(k);
  }
  history.replaceState(null, "", url);
}
function change(top, sub = "", detail = "") {
  category = top;
  options(middle, "middle", "중분류", sub);
  options(leaf, "leaf", "소분류", detail);
  filter();
}
for (const b of buttons) b.onclick = () => change(b.value);
middle.onchange = () => change(category, middle.value);
leaf.onchange = filter;
input.oninput = filter;
document.querySelector("#reset").onclick = () => {
  input.value = "";
  change("");
};
change(category, params.get("middle"), params.get("leaf"));
