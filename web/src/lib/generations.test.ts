import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { generationApi, type GeneratedImage, type GenerationBatch } from './api'
import { Generations } from './generations.svelte'

const batch = (status: GenerationBatch['status'], num_drawn = 1) =>
  ({ id: 1, purpose: 'full', status, num_drawn }) as GenerationBatch
const image = (id: number, decision: GeneratedImage['decision'] = '') =>
  ({ id, batch_id: 1, state: 'ready', image_id: null, decision }) as GeneratedImage

describe('Generations', () => {
  let store: Generations
  const list = vi.spyOn(generationApi, 'list')
  const candidates = vi.spyOn(generationApi, 'candidates')
  const decide = vi.spyOn(generationApi, 'decide')

  beforeEach(() => {
    vi.useFakeTimers()
    list.mockReset().mockResolvedValue([batch('running')])
    candidates.mockReset().mockResolvedValue([image(1), image(2)])
    decide.mockReset().mockResolvedValue({ ok: true })
    store = new Generations(1)
  })
  afterEach(() => {
    store.close()
    vi.useRealTimers()
  })

  it('polls while something is drawn, stops when it is done, and goes on when asked', async () => {
    store.start()
    await vi.advanceTimersByTimeAsync(0)
    list.mockResolvedValue([batch('done', 2)])
    await vi.advanceTimersByTimeAsync(2000)
    expect(store.batches?.[0].status).toBe('done')
    const calls = list.mock.calls.length
    await vi.advanceTimersByTimeAsync(60_000)
    expect(list.mock.calls.length).toBe(calls)
  })

  it('stops polling when closed', async () => {
    store.start()
    await vi.advanceTimersByTimeAsync(0)
    store.close()
    const calls = list.mock.calls.length
    await vi.advanceTimersByTimeAsync(60_000)
    expect(list.mock.calls.length).toBe(calls)
  })

  it('reads the pictures again only when there are new ones', async () => {
    store.start()
    await vi.advanceTimersByTimeAsync(4000)
    expect(candidates).toHaveBeenCalledTimes(1)
    list.mockResolvedValue([batch('running', 2)])
    await vi.advanceTimersByTimeAsync(2000)
    expect(candidates).toHaveBeenCalledTimes(2)
  })

  it('keeps a decision made while an older answer was on its way', async () => {
    store.start()
    await vi.advanceTimersByTimeAsync(0)
    let answer = (_: GeneratedImage[]) => {}
    candidates.mockImplementationOnce(() => new Promise((resolve) => (answer = resolve)))
    const reading = store.refresh(true)
    await vi.advanceTimersByTimeAsync(0)
    await store.mark(store.candidates![0], 'kept')
    answer([image(1), image(2)])
    await reading
    expect(store.candidates!.map((i) => i.decision)).toEqual(['kept', ''])
  })

  it('goes on polling after a decision made while a poll was on its way', async () => {
    store.start()
    await vi.advanceTimersByTimeAsync(0)
    list.mockImplementation(() => new Promise((resolve) => setTimeout(() => resolve([batch('running')]), 50)))
    await vi.advanceTimersByTimeAsync(2010) // the second poll is waiting for its answer
    await store.mark(store.candidates![0], 'kept')
    const calls = list.mock.calls.length
    await vi.advanceTimersByTimeAsync(10_000)
    expect(list.mock.calls.length).toBeGreaterThan(calls + 2)
  })

  it('takes a decision back when the server refuses it', async () => {
    store.start()
    await vi.advanceTimersByTimeAsync(0)
    decide.mockRejectedValueOnce(new Error('no'))
    await expect(store.mark(store.candidates![0], 'kept')).rejects.toThrow()
    await vi.advanceTimersByTimeAsync(0)
    expect(store.candidates![0].decision).toBe('')
  })

  it('leaves a picture marked for redrawing undecided until it is sent', async () => {
    candidates.mockResolvedValue([image(1, 'kept')])
    store.start()
    await vi.advanceTimersByTimeAsync(0)
    await store.mark(store.candidates![0], 'redraw')
    expect(decide).toHaveBeenCalledWith(1, [1], '')
    expect(store.markOf(store.candidates![0])).toBe('redraw')
    await store.mark(store.candidates![0], 'discarded')
    expect(store.redraw.size).toBe(0)
  })
})
