import type { QueuedJob } from './api'
import { waitingFor } from './generation'
import { t } from './i18n/index.svelte'

/** What a queued training or generation of this project waits for, in words. */
export function waitText(ahead: QueuedJob[], projectId: number): string {
  const wait = waitingFor(ahead, projectId)
  return wait ? t().queue.waiting(wait.kind, wait.project, wait.more) : t().queue.next
}
