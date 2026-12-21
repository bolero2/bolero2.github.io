import { storage } from "./storage.js";

const slot = "bolero2.admin.v1";
const prefix = "session:";
const lifetime = 60 * 60 * 1000;
let timer;

// Only the ciphertext lives in the tab. Never store the PAT in plaintext.
// Same-origin scripts can still use both stores, so keep the admin CSP strict.
export async function forget() {
  clearTimeout(timer);
  try {
    const saved = sessionStorage.getItem(slot);
    sessionStorage.removeItem(slot);
    if (!saved) return;
    const { id } = JSON.parse(saved);
    if (typeof id === "string" && id.startsWith(prefix)) {
      const store = await storage();
      await store("readwrite", (s) => s.delete(id));
    }
  } catch {
    // The tab copy is gone. Expired keys are swept on future visits.
  }
}

function scheduleExpiry(id, expiry) {
  clearTimeout(timer);
  timer = setTimeout(() => {
    if (JSON.parse(sessionStorage.getItem(slot))?.id === id) void forget();
  }, Math.max(0, expiry - Date.now()));
}

export async function remember(token) {
  const expiry = Date.now() + lifetime;
  const id = prefix + expiry + ":" + crypto.randomUUID();
  const key = await crypto.subtle.generateKey(
    { name: "AES-GCM", length: 256 }, false, ["encrypt", "decrypt"],
  );
  const iv = crypto.getRandomValues(new Uint8Array(12));
  const bytes = await crypto.subtle.encrypt(
    { name: "AES-GCM", iv }, key, new TextEncoder().encode(token),
  );
  const store = await storage();
  await store("readwrite", (s) => s.put({ key, expiry }, id));
  sessionStorage.setItem(slot, JSON.stringify({
    id, iv: [...iv], data: [...new Uint8Array(bytes)],
  }));
  scheduleExpiry(id, expiry);
}

export async function restore() {
  const store = await storage();
  const expired = IDBKeyRange.bound(prefix, prefix + Date.now() + ":\uffff");
  await store("readwrite", (s) => s.delete(expired));
  const saved = sessionStorage.getItem(slot);
  if (!saved) return null;
  const { id, iv, data } = JSON.parse(saved);
  if (typeof id !== "string" || !id.startsWith(prefix)) throw Error();
  const record = await store("readonly", (s) => s.get(id));
  if (!record || record.expiry <= Date.now()) throw Error();
  const bytes = await crypto.subtle.decrypt(
    { name: "AES-GCM", iv: new Uint8Array(iv) },
    record.key, new Uint8Array(data),
  );
  scheduleExpiry(id, record.expiry);
  return new TextDecoder().decode(bytes);
}
