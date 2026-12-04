import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { runApi, type Run } from './api'
import { projectRuns } from './runs.svelte'

const run = (id: number, status: Run['status'] = 'done', notes = '') => ({ id, status, notes }) as Run

describe('projectRuns', () => {
  let answers: Map<number, Run[]>

  beforeEach(() => {
    vi.useFakeTimers()
    answers = new Map()
    vi.spyOn(runApi, 'list').mockImplementation(async (projectId) => structuredClone(answers.get(projectId) ?? []))
  })
  afterEach(() => {
    projectRuns.watch(null)
    vi.useRealTimers()
    vi.restoreAllMocks()
  })

  it('polls often while a run is active and less often otherwise', async () => {
    answers.set(1, [run(1, 'running')])
    projectRuns.watch(1)
    await vi.advanceTimersByTimeAsync(0)
    expect(projectRuns.list?.map((r) => r.id)).toEqual([1])

    answers.set(1, [run(1, 'done')])
    await vi.advanceTimersByTimeAsync(2000)
    expect(projectRuns.list?.[0].status).toBe('done')
    const calls = vi.mocked(runApi.list).mock.calls.length
    await vi.advanceTimersByTimeAsync(2000)
    expect(vi.mocked(runApi.list).mock.calls.length).toBe(calls) // idle: not yet
    await vi.advanceTimersByTimeAsync(2000)
    expect(vi.mocked(runApi.list).mock.calls.length).toBe(calls + 1)
  })

  it('keeps an edit being saved from being overwritten by a poll', async () => {
    answers.set(1, [run(1)])
    projectRuns.watch(1)
    await vi.advanceTimersByTimeAsync(0)

    const release = projectRuns.hold()
    projectRuns.list![0].notes = 'typing'
    await vi.advanceTimersByTimeAsync(4000)
    expect(projectRuns.list![0].notes).toBe('typing')

    release()
    answers.set(1, [run(1, 'done', 'typing')])
    await vi.advanceTimersByTimeAsync(4000)
    expect(projectRuns.list![0].notes).toBe('typing')
  })

  it('drops an answer for a project that is no longer open', async () => {
    answers.set(2, [run(2)])
    vi.mocked(runApi.list).mockImplementationOnce(async () => {
      await new Promise((resolve) => setTimeout(resolve, 100)) // slower than the answer for project 2
      return [run(1)]
    })
    projectRuns.watch(1)
    projectRuns.watch(2)
    await vi.advanceTimersByTimeAsync(100)
    expect(projectRuns.list?.map((r) => r.id)).toEqual([2])
  })
})
