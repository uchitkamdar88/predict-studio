import type { DatasetProfile, PreparedSplit } from '../types';
import { trainAllModels } from './trainer';

let cancelled = false;

self.onmessage = (event: MessageEvent) => {
  const msg = event.data;
  if (!msg || typeof msg !== 'object') return;

  if (msg.type === 'cancel') {
    cancelled = true;
    return;
  }

  if (msg.type === 'train') {
    cancelled = false;
    try {
      const result = trainAllModels(
        msg.prepared as PreparedSplit,
        msg.profile as DatasetProfile,
        msg.seed ?? 42,
        (progress) => {
          self.postMessage({ type: 'progress', ...progress });
        },
        () => cancelled,
      );
      self.postMessage({ type: 'done', result });
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      if (message === 'CANCELLED') {
        self.postMessage({ type: 'cancelled' });
      } else {
        self.postMessage({ type: 'error', error: message });
      }
    }
  }
};
