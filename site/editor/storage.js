let connection;
export function storage() {
  return (connection ??= openVault());
}
async function openVault() {
  const db = await new Promise((resolve, reject) => {
    const r = indexedDB.open("bolero2-local", 1);
    r.onupgradeneeded = () => r.result.createObjectStore("vault");
    r.onsuccess = () => resolve(r.result);
    r.onerror = () => reject(r.error);
  });
  return (mode, op) =>
    new Promise((resolve, reject) => {
      const tx = db.transaction("vault", mode);
      const r = op(tx.objectStore("vault"));
      tx.oncomplete = () => resolve(r.result);
      tx.onabort = () => reject(tx.error);
    });
}
