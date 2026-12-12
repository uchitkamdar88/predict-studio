import type { PersistedWorkspaceState } from '../types';

const DB_NAME = 'predict_studio_db';
const STORE_NAME = 'workspace';
const STATE_KEY = 'current_state';

let writeQueue: Promise<void> = Promise.resolve();

function openDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === 'undefined') {
      reject(new Error('IndexedDB unavailable'));
      return;
    }
    const req = indexedDB.open(DB_NAME, 1);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        db.createObjectStore(STORE_NAME);
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error ?? new Error('Failed to open IndexedDB'));
  });
}

export function saveWorkspaceState(state: PersistedWorkspaceState): Promise<void> {
  writeQueue = writeQueue
    .then(async () => {
      const db = await openDb();
      await new Promise<void>((resolve, reject) => {
        const tx = db.transaction(STORE_NAME, 'readwrite');
        tx.objectStore(STORE_NAME).put(state, STATE_KEY);
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error ?? new Error('Failed to save workspace'));
      });
      db.close();
    })
    .catch(() => undefined);
  return writeQueue;
}

export async function loadWorkspaceState(): Promise<PersistedWorkspaceState | null> {
  await writeQueue;
  try {
    const db = await openDb();
    const res = await new Promise<PersistedWorkspaceState | null>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readonly');
      const req = tx.objectStore(STORE_NAME).get(STATE_KEY);
      req.onsuccess = () => resolve((req.result as PersistedWorkspaceState) ?? null);
      req.onerror = () => reject(req.error ?? new Error('Failed to read workspace'));
    });
    db.close();
    return res;
  } catch {
    return null;
  }
}

export function clearWorkspaceState(): Promise<void> {
  writeQueue = writeQueue
    .then(async () => {
      const db = await openDb();
      await new Promise<void>((resolve, reject) => {
        const tx = db.transaction(STORE_NAME, 'readwrite');
        tx.objectStore(STORE_NAME).delete(STATE_KEY);
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error);
      });
      db.close();
    })
    .catch(() => undefined);
  return writeQueue;
}
