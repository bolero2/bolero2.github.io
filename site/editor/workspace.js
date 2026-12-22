import { diagrams } from "/diagrams/display.js";
import { storage } from "./storage.js";
import "./marked.js";
import "./purify.js";

const $ = (id) => document.getElementById(id);
const text = new TextEncoder();
const pages = {
  "content/about.md": "소개",
  "content/projects.md": "프로젝트",
  "content/profile.md": "프로필",
  "content/settings.json": "홈 · 분류 설정",
};
const fields = [
  "title",
  "slug",
  "date",
  "category",
  "middle",
  "series",
  "order",
  "body",
  "heading",
  "siteName",
  "intro",
  "description",
  "cats",
];
const say = (msg) => ($("message").textContent = msg);
async function load(path) {
  const res = await fetch(path, { cache: "no-store" });
  if (!res.ok) throw Error("편집기 파일을 불러오지 못했습니다.");
  return res.text();
}
function button(label, action, cls = "") {
  const b = document.createElement("button");
  b.className = cls;
  b.textContent = label;
  b.onclick = action;
  return b;
}
function list(id, items) {
  $(id).replaceChildren(
    ...[...new Set(items.filter(Boolean))].map((x) => new Option(x, x)),
  );
}
function parse(value) {
  const cut = value.indexOf("\n");
  return { meta: JSON.parse(value.slice(0, cut)), body: value.slice(cut + 1) };
}
function fileUrl(path) {
  return "https://github.com/bolero2/bolero2.github.io/blob/master/" + path;
}
export async function start(auth) {
  const [html, data, store] = await Promise.all([
    load("/editor/panel.html"),
    load("/editor/content.json"),
    storage(),
  ]);
  const files = JSON.parse(data);
  const config = JSON.parse(files["content/settings.json"]);
  const drafts = new Map();
  const encrypted = await store("readonly", (s) =>
    s.getAll(IDBKeyRange.bound(auth.draftKey + ":", auth.draftKey + ":\uffff")),
  );
  for (const record of encrypted) {
    const json = await crypto.subtle.decrypt(
      { name: "AES-GCM", iv: record.iv },
      auth.key,
      record.bytes,
    );
    const item = JSON.parse(new TextDecoder().decode(json));
    drafts.set(item.id, item);
  }
  $("workspace").innerHTML = html;
  let current,
    queue = Promise.resolve(),
    timer,
    busy = false;
  const posts = () =>
    Object.keys(files)
      .filter((f) => !pages[f])
      .map((file) => ({ file, ...parse(files[file]).meta }))
      .sort((a, b) => b.date.localeCompare(a.date));
  const renderList = () => {
    const all = posts(),
      term = $("query").value.toLowerCase();
    $("count").textContent = all.length;
    $("items").replaceChildren();
    for (const p of all) {
      const label = [
        p.date,
        config.categories[p.category],
        p.topic,
        p.series,
        p.source,
      ]
        .filter(Boolean)
        .join(" · ");
      if (!(p.title + " " + label).toLowerCase().includes(term)) continue;
      const line = document.createElement("div");
      line.className = "line";
      const name = button(p.title, () => open(p.file), "name");
      const meta = document.createElement("small");
      meta.textContent = label;
      name.append(meta);
      const a = document.createElement("a");
      a.href =
        p.path || "/posts/" + p.file.split("/").pop().split(".")[0] + "/";
      a.textContent = "보기 ↗";
      a.target = "_blank";
      a.rel = "noopener";
      line.append(name, a);
      $("items").append(line);
    }
    $("drafts").replaceChildren();
    if (!drafts.size) $("drafts").textContent = "저장된 초안이 없습니다.";
    for (const draft of drafts.values()) {
      const line = document.createElement("div");
      line.className = "line";
      line.append(
        button(
          pages[draft.file] || draft.values.title || "제목 없음",
          () => open(draft.file, draft),
          "name",
        ),
        button(
          "초안 삭제",
          async () => {
            if (confirm("이 브라우저의 초안만 삭제할까요?")) {
              await discard(draft);
              renderList();
            }
          },
          "danger",
        ),
      );
      $("drafts").append(line);
    }
  };
  function seriesOwner(file, all) {
    if (!file) return;
    const slug = (path) => path.split("/").pop().replace(/\.(html|md)$/, "");
    const group = all.find((p) => p.editions &&
      (p.file === file || p.editions.includes(slug(file))));
    return group && all.find((p) => p.file !== file && p.series &&
      (p.file === group.file || group.editions.includes(slug(p.file))));
  }
  function open(file, draft) {
    if (file && !files[file]) return say("원본을 찾지 못했습니다.");
    const existing =
      draft || [...drafts.values()].find((d) => file && d.file === file);
    const raw = file ? files[file] : undefined;
    const { meta, body } =
      file && !pages[file] ? parse(raw) : { meta: {}, body: raw || "" };
    const defaults = {
      title: meta.title,
      slug: file?.split("/").pop().split(".")[0],
      date:
        meta.date ||
        new Intl.DateTimeFormat("sv-SE", { timeZone: "Asia/Seoul" }).format(
          new Date(),
        ),
      category: meta.category || Object.keys(config.categories)[0],
      middle: meta.topic,
      series: meta.series,
      order: meta.order,
      body,
      siteName: config.title,
      heading: config.heading,
      intro: config.intro,
      description: config.description,
      cats: Object.entries(config.categories)
        .map(([k, v]) => k + "=" + v)
        .join("\n"),
    };
    current = existing
      ? structuredClone(existing)
      : {
          id: crypto.randomUUID(),
          file,
          original: raw,
          meta,
          values: defaults,
          images: {},
        };
    $("category").replaceChildren(
      ...Object.entries(config.categories).map(([k, v]) => new Option(v, k)),
    );
    for (const id of fields) $(id).value = current.values[id] ?? "";
    const all = posts();
    const owner = seriesOwner(file, all);
    const names = [...new Set(all.map((p) => p.series).filter(Boolean))]
      .sort((a, b) => a.localeCompare(b, "ko"));
    const choice = $("series-choice");
    choice.replaceChildren(
      new Option(owner ? owner.series + " · 다른 판본에서 관리" : "단편", ""),
      ...names.map((name) => new Option(name, name)),
      new Option("＋ 새 시리즈 만들기", ""),
    );
    choice.selectedIndex = !$("series").value ? 0 :
      names.includes($("series").value) ? names.indexOf($("series").value) + 1 : names.length + 1;
    choice.disabled = !!owner && !current.values.series;
    updateSeries(false);
    $("slug").disabled = !!file;
    $("meta").hidden = !!pages[file];
    $("settings").hidden = file !== "content/settings.json";
    $("writing").hidden = !$("settings").hidden;
    $("remove").hidden = !file || !!pages[file];
    $("github").hidden = !file;
    if (file) $("github").href = fileUrl(file);
    $("format").textContent = file?.endsWith(".html") ? "HTML" : "Markdown";
    $("mode").textContent =
      (pages[file] || file || "새 글") +
      " · 임시 저장은 이 브라우저에만 남습니다.";
    $("library").hidden = true;
    $("editor").hidden = false;
    say(
      current.original !== raw
        ? "원본이 변경됐습니다. 초안을 백업하고 최신 원본에 반영하세요."
        : "",
    );
    suggestions();
    preview();
    scrollTo(0, 0);
  }
  function suggestions() {
    const all = posts().filter((p) => p.category === $("category").value);
    list("middles", all.map((p) => p.topic));
  }
  function updateSeries(reset) {
    const choice = $("series-choice");
    const creating = choice.selectedIndex === choice.length - 1;
    $("new-series").hidden = !creating;
    $("series").required = creating;
    $("order").disabled = choice.selectedIndex === 0;
    if (reset) {
      $("series").value = choice.value;
      $("order").value = choice.value === current.meta?.series ? current.meta.order ?? "" : "";
      if (creating) $("series").focus();
    }
  }
  $("series-choice").oninput = () => updateSeries(true);
  const pendingMedia = {};
  let diagramTimer;
  function preview() {
    if (!current || $("writing").hidden) return;
    const raw = $("body").value;
    const rendered = current.file?.endsWith(".html")
      ? raw
      : window.marked.parse(raw);
    const fragment = DOMPurify.sanitize(rendered, {
      RETURN_DOM_FRAGMENT: true,
      USE_PROFILES: { html: true },
      FORBID_TAGS: [
        "style",
        "input",
        "button",
        "form",
        "video",
        "audio",
        "source",
        "object",
        "iframe",
        "link",
        "meta",
      ],
      FORBID_ATTR: ["style", "id", "name", "srcset"],
    });
    for (const img of fragment.querySelectorAll("img")) {
      const src = img.getAttribute("src") || "";
      if (!/^\/media\/[A-Za-z0-9_.-]+$/.test(src)) {
        img.remove();
        continue;
      }
      img.src =
        current.images[src.slice(7)] || pendingMedia[src.slice(7)] || src;
    }
    fragment.querySelectorAll("a").forEach((a) => a.removeAttribute("href"));
    $("render").replaceChildren(fragment);
    clearTimeout(diagramTimer);
    diagramTimer = setTimeout(() => diagrams($("render")), 300);
  }
  function capture() {
    current.values = Object.fromEntries(fields.map((id) => [id, $(id).value]));
    return structuredClone(current);
  }
  async function save() {
    clearTimeout(timer);
    timer = 0;
    if (!current) return;
    const snapshot = capture();
    queue = queue
      .catch(() => {})
      .then(async () => {
        const iv = crypto.getRandomValues(new Uint8Array(12));
        const bytes = await crypto.subtle.encrypt(
          { name: "AES-GCM", iv },
          auth.key,
          text.encode(JSON.stringify(snapshot)),
        );
        await store("readwrite", (s) =>
          s.put({ bytes, iv }, auth.draftKey + ":" + snapshot.id),
        );
        drafts.set(snapshot.id, snapshot);
        if (current?.id === snapshot.id)
          $("mode").textContent =
            "이 브라우저에 임시 저장됨 · " +
            new Date().toLocaleTimeString("ko-KR");
      });
    try {
      await queue;
      return true;
    } catch {
      say("임시 저장에 실패했습니다. 파일로 백업하세요.");
      return false;
    }
  }
  async function discard(item) {
    await store("readwrite", (s) => s.delete(auth.draftKey + ":" + item.id));
    drafts.delete(item.id);
  }
  function change() {
    if (!current || busy) return;
    current.dirty = true;
    clearTimeout(timer);
    timer = setTimeout(save, 750);
    suggestions();
    preview();
  }
  function library() {
    clearTimeout(timer);
    current = null;
    $("library").hidden = false;
    $("editor").hidden = true;
    renderList();
    scrollTo(0, 0);
  }
  function source() {
    const { values: v, file, meta } = capture();
    for (const node of $("fields").querySelectorAll("input,textarea,select")) {
      if (!node.closest("[hidden]") && !node.reportValidity())
        throw Error("입력값을 확인하세요.");
    }
    if (file === "content/settings.json") {
      const categories = {};
      for (const line of v.cats.trim().split("\n")) {
        const [key, label, ...extra] = line.split("=").map((t) => t.trim());
        if (
          !/^[a-zA-Z][a-zA-Z0-9_-]*$/.test(key) ||
          !label ||
          extra.length ||
          Object.hasOwn(categories, key)
        )
          throw Error("대분류는 중복 없이 코드=이름으로 작성하세요.");
        categories[key] = label;
      }
      if (posts().some((p) => !categories[p.category]))
        throw Error(
          "글이 남아 있는 대분류 코드는 변경하거나 지울 수 없습니다.",
        );
      return (
        JSON.stringify(
          {
            ...config,
            categories,
            title: v.siteName,
            heading: v.heading,
            intro: v.intro,
            description: v.description,
          },
          null,
          2,
        ) + "\n"
      );
    }
    if (!v.body.trim()) throw Error("본문을 입력하세요.");
    if (pages[file]) return v.body;
    if (!v.title.trim() || !v.middle.trim())
      throw Error("제목과 분류가 필요합니다.");
    const header = {
      ...meta,
      title: v.title,
      category: v.category,
      topic: v.middle.trim(),
      date: v.date,
    };
    if (!$("new-series").hidden && !v.series.trim()) throw Error("시리즈 이름을 입력하세요.");
    if (v.series.trim()) {
      header.series = v.series.trim();
      const all = posts();
      const owner = seriesOwner(file, all);
      if (owner) throw Error("다른 판본에서 시리즈를 관리하고 있습니다. " + owner.title);
      const others = all.filter(
        (p) => p.series === header.series && p.file !== file,
      );
      header.order = v.order
        ? Number(v.order)
        : 1 + Math.max(0, ...others.map((p) => Number(p.order || 0)));
      if (!Number.isSafeInteger(header.order) || header.order < 1)
        throw Error("시리즈 순서는 1 이상의 정수로 입력하세요.");
      if (others.some((p) => Number(p.order) === header.order))
        throw Error("같은 시리즈에 이미 사용 중인 순서입니다.");
    } else {
      delete header.series;
      delete header.order;
    }
    return JSON.stringify(header) + "\n" + v.body;
  }
  async function publish(remove = false) {
    if (busy || !current) return;
    try {
      const file = current.file || "content/posts/" + $("slug").value + ".md";
      const next = remove ? null : source();
      if (next === current.original) throw Error("변경한 내용이 없습니다.");
      if (
        next &&
        /github_pat_|ghp_[a-zA-Z0-9]{30}|-----BEGIN .*PRIVATE KEY|(?:notion\.site|notion\.so)\//i.test(
          next,
        )
      )
        throw Error("공개할 수 없는 키 또는 Notion 링크를 확인하세요.");
      if (
        !confirm(
          remove
            ? "글을 공개 목록과 저장소에서 삭제할까요? Git 기록에는 남습니다."
            : "공개 저장소에 반영하고 블로그에 배포할까요?",
        )
      )
        return;
      busy = true;
      $("workspace").inert = true;
      clearTimeout(timer);
      if (current.dirty) await save();
      await queue;
      say("GitHub 원본과 권한을 확인하고 있습니다.");
      const sha = await auth.commit(
        file,
        current.original,
        next,
        current.images,
      );
      if (!remove) Object.assign(pendingMedia, current.images);
      if (remove) delete files[file];
      else files[file] = next;
      if (file === "content/settings.json")
        Object.assign(config, JSON.parse(next));
      await discard(current);
      library();
      say(
        "GitHub 저장 완료 · " +
          sha.slice(0, 7) +
          " · 배포 기록에서 진행 상태를 확인하세요.",
      );
    } catch (e) {
      say(e.message);
    } finally {
      busy = false;
      $("workspace").inert = false;
    }
  }
  async function addImages(files) {
    for (const f of files) {
      if (
        !/^image\/(png|jpeg|gif|webp)$/.test(f.type) ||
        f.size > 5 * 1024 * 1024
      ) {
        say("5MB 이하의 PNG, JPEG, GIF, WebP만 가능합니다.");
        continue;
      }
      const target = current;
      const name =
        crypto.randomUUID() + "." + f.type.split("/")[1].replace("jpeg", "jpg");
      const url = await new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result);
        reader.onerror = reject;
        reader.readAsDataURL(f);
      });
      if (target !== current || busy) return;
      current.images[name] = url;
      const field = $("body");
      const snippet = current.file?.endsWith(".html")
        ? '<img src="/media/' + name + '" alt="그림">'
        : "![그림](/media/" + name + ")";
      field.setRangeText(
        "\n" + snippet + "\n",
        field.selectionStart,
        field.selectionEnd,
        "end",
      );
      change();
    }
  }
  $("fields").oninput = change;
  $("images").onchange = (e) => {
    addImages(Array.from(e.target.files));
    e.target.value = "";
  };
  $("body").ondragover = (e) => e.preventDefault();
  $("body").ondrop = (e) => {
    e.preventDefault();
    addImages(e.dataTransfer.files);
  };
  $("query").oninput = renderList;
  $("new").onclick = () => open();
  document
    .querySelectorAll("[data-file]")
    .forEach((b) => (b.onclick = () => open(b.dataset.file)));
  $("save").onclick = save;
  $("back").onclick = async () => {
    if (!current.dirty || (await save())) {
      say("");
      library();
    }
  };
  $("publish").onclick = () => publish();
  $("remove").onclick = () => publish(true);
  $("backup").onclick = () => {
    const link = document.createElement("a");
    link.download = "draft-" + current.id + ".json";
    link.href = URL.createObjectURL(
      new Blob([JSON.stringify(capture(), null, 2)], {
        type: "application/json",
      }),
    );
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 5000);
  };
  $("logout").onclick = async () => {
    if (busy || (current?.dirty && !(await save()))) return;
    await auth.forget();
    location.replace("/admin/");
  };
  window.addEventListener("beforeunload", (e) => {
    if (busy || (current?.dirty && timer)) {
      e.preventDefault();
      e.returnValue = "";
    }
  });
  renderList();
}
