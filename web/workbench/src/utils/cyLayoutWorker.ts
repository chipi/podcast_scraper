/// <reference lib="webworker" />
/**
 * The graph's layout worker: fcose and betweenness off the page's main thread (S6, 2026-12-12).
 * Started by `cyWorkerLayout.ts`; the work itself is `cyWorkerLayoutCore.ts`.
 */
import { answer, type WorkerRequest } from './cyWorkerLayoutCore'

self.onmessage = (event: MessageEvent<WorkerRequest>) => {
  self.postMessage(answer(event.data))
}
