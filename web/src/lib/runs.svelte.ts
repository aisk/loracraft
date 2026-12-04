// The open project's training runs, newest first. One poll serves every view that shows them:
// often while a run is queued or training, less often otherwise.

import { runApi, type Run } from './api'

const ACTIVE_INTERVAL = 2000
const IDLE_INTERVAL = 4000

const isActive = (run: Run) => run.status === 'queued' || run.status === 'running'

class ProjectRuns {
  /** null until the first answer for the current project. */
  list = $state<Run[] | null>(null)
  /** Why the list could not be read; cleared by the next answer. */
  error = $state('')
  private projectId: number | null = null
  private timer: ReturnType<typeof setTimeout> | undefined
  private holds = 0

  /** Follow the runs of this project, or of none. */
  watch(projectId: number | null) {
    if (projectId === this.projectId) return
    this.projectId = projectId
    this.list = null
    this.error = ''
    clearTimeout(this.timer)
    if (projectId !== null) this.poll()
  }

  /** Read the list again now, e.g. after starting, resuming or stopping a run. */
  async refresh() {
    const projectId = this.projectId
    if (projectId === null) return
    try {
      const fresh = await runApi.list(projectId)
      // An answer for a project no longer open, or arriving while an edit is being saved, is stale.
      if (projectId === this.projectId && !this.holds) this.list = fresh
      this.error = ''
    } catch (error) {
      if (projectId === this.projectId) this.error = String(error)
    }
  }

  private async poll() {
    const projectId = this.projectId
    await this.refresh()
    if (projectId !== this.projectId) return // watch() started another poll
    clearTimeout(this.timer)
    this.timer = setTimeout(() => this.poll(), this.list?.some(isActive) ? ACTIVE_INTERVAL : IDLE_INTERVAL)
  }

  /** Keep polls from overwriting the list until the returned function is called. */
  hold(): () => void {
    this.holds++
    let released = false
    return () => {
      if (!released) (released = true), this.holds--
    }
  }

  /** Put in a run as the server just returned it. */
  replace(updated: Run) {
    if (this.list) this.list = this.list.map((r) => (r.id === updated.id ? updated : r))
  }

  remove(runId: number) {
    if (this.list) this.list = this.list.filter((r) => r.id !== runId)
  }
}

export const projectRuns = new ProjectRuns()
