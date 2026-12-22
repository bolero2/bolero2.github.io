import { forget, remember, restore } from "./restore.js";
const repo = "/repos/bolero2/bolero2.github.io";
const notice = document.querySelector("#notice");
const form = document.querySelector("#login");
const field = document.querySelector("#credential");

const encoder = new TextEncoder();
const hex = (bytes) =>
  [...new Uint8Array(bytes)]
    .map((x) => x.toString(16).padStart(2, "0"))
    .join("");

async function session(token) {
  if (!/^github_pat_[A-Za-z0-9_]+$/.test(token))
    throw Error("GitHub 세부 권한 토큰을 확인하세요.");
  const request = async (path, payload, method) => {
    const response = await fetch("https://api.github.com" + path, {
      method: method || (payload ? "POST" : "GET"),
      headers: {
        Authorization: "Bearer " + token,
        Accept: "application/vnd.github+json",
        "Content-Type": "application/json",
      },
      body: payload ? JSON.stringify(payload) : undefined,
      cache: "no-store",
      redirect: "error",
      credentials: "omit",
      referrerPolicy: "no-referrer",
    });
    if (!response.ok) {
      const messages = {
        401: "인증 정보가 유효하지 않거나 만료됐습니다.",
        403: "저장소 권한 또는 GitHub 요청 한도를 확인하세요.",
        404: "저장소 접근 권한을 확인하세요.",
        409: "다른 변경 사항이 있습니다. 최신 버전을 확인하세요.",
        422: "저장소가 변경됐거나 입력값이 올바르지 않습니다.",
      };
      throw Error(
        messages[response.status] ||
          "GitHub 요청 실패 (" + response.status + ")",
      );
    }
    return response.json();
  };
  async function verify() {
    const user = await request("/user");
    if (user.login !== "bolero2" || user.id !== 41134624)
      throw Error("bolero2 계정만 사용할 수 있습니다.");
    const project = await request(repo);
    if (
      project.owner.id !== user.id ||
      !project.permissions?.push ||
      project.default_branch !== "master"
    )
      throw Error("소유자와 저장소 쓰기 권한을 확인하세요.");
  }
  await verify();
  const key = await crypto.subtle.importKey(
    "raw",
    await crypto.subtle.digest(
      "SHA-256",
      encoder.encode("bolero2.blog drafts v1:" + token),
    ),
    "AES-GCM",
    false,
    ["encrypt", "decrypt"],
  );
  const draftKey =
    "blog-" +
    hex(
      await crypto.subtle.digest(
        "SHA-256",
        encoder.encode("draft id:" + token),
      ),
    ).slice(0, 24);
  async function commit(file, previous, next, images) {
    if (
      !/^content\/(?:(?:articles|posts)\/[a-zA-Z0-9_-]+\.(?:md|html)|(?:about|projects|profile)\.md|settings\.json)$/.test(
        file,
      )
    )
      throw Error("파일 경로를 확인하세요.");
    await verify();
    const ref = await request(repo + "/git/ref/heads/master");
    const head = await request(repo + "/git/commits/" + ref.object.sha);
    const base = await request(
      repo + "/git/trees/" + head.tree.sha + "?recursive=1",
    );
    if (base.truncated) throw Error("파일 목록이 너무 큽니다.");
    const old = base.tree.find((entry) => entry.path === file);
    if (previous === undefined ? old : !old)
      throw Error("다른 글과 주소가 겹치거나 원본이 삭제되었습니다.");
    if (old) {
      const bytes = encoder.encode(previous);
      const prefix = encoder.encode("blob " + bytes.length + "\0");
      const data = new Uint8Array(prefix.length + bytes.length);
      data.set(prefix);
      data.set(bytes, prefix.length);
      if (hex(await crypto.subtle.digest("SHA-1", data)) !== old.sha)
        throw Error(
          "원본이 변경됐습니다. 초안을 백업하고 최신 배포 후 다시 열어주세요.",
        );
    }
    const tree = [
      {
        path: file,
        mode: "100644",
        type: "blob",
        ...(next === null ? { sha: null } : { content: next }),
      },
    ];
    for (const [name, image] of Object.entries(images)) {
      if (!next?.includes("/media/" + name)) continue;
      if (!/^[a-f0-9-]+\.(png|jpg|webp|gif)$/.test(name))
        throw Error("허용되지 않은 이미지입니다.");
      const path = "content/media/" + name;
      if (base.tree.some((item) => item.path === path))
        throw Error("같은 이미지 파일명이 이미 있습니다.");
      const blob = await request(repo + "/git/blobs", {
        content: image.split(",")[1],
        encoding: "base64",
      });
      tree.push({ path, mode: "100644", type: "blob", sha: blob.sha });
    }
    const updated = await request(repo + "/git/trees", {
      base_tree: head.tree.sha,
      tree,
    });
    const change = await request(repo + "/git/commits", {
      message: (next === null ? "Delete " : old ? "Edit " : "Publish ") + file,
      tree: updated.sha,
      parents: [head.sha],
    });
    await request(
      repo + "/git/refs/heads/master",
      { sha: change.sha, force: false },
      "PATCH",
    );
    return change.sha;
  }
  return { commit, key, draftKey };
}
const button = form.querySelector("button");
const option = document.querySelector("#remember");

async function login(token, restoring) {
  button.disabled = field.disabled = option.disabled = true;
  notice.textContent = "GitHub에서 계정을 확인하고 있습니다.";
  try {
    const auth = await session(token);
    const { start } = await import("./workspace.js?v=3");
    await start({ ...auth, forget });
    if (!restoring && option.checked) {
      try {
        await remember(token);
      } catch {
        document.querySelector("#message").textContent =
          "로그인했지만 이 브라우저에서 새로고침 시 복원할 수 없습니다.";
      }
    }
    document.querySelector("#gate").hidden = true;
    document.querySelector("#workspace").hidden = false;
  } catch (e) {
    await forget();
    notice.textContent = e.message || "로그인에 실패했습니다.";
  } finally {
    button.disabled = field.disabled = option.disabled = false;
  }
}
form.onsubmit = async (event) => {
  event.preventDefault();
  if (button.disabled) return;
  const token = field.value.trim();
  field.value = "";
  await login(token, false);
};
window.addEventListener("pageshow", (e) => {
  if (e.persisted) location.reload();
});

button.disabled = field.disabled = option.disabled = true;
try {
  const token = await restore();
  if (token) await login(token, true);
} catch {
  await forget();
  notice.textContent = "로그인 복원 기간이 끝났거나 복원할 수 없습니다. 다시 로그인하세요.";
} finally {
  button.disabled = field.disabled = option.disabled = false;
}
