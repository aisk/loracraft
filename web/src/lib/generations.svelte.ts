// The batches of pictures of the project whose generation panel is open. Read once when the panel
// opens, then again every few seconds for as long as something is being drawn or waits to be.

import { generationApi, type Decision, type GeneratedImage, type GenerationBatch } from './api'
import {
  drawnSignature,
  isActive,
  markOf,
  withLocalDecisions,
  type LocalDecision,
  type Mark,
} from './generation'
import { readStored, writeStored } from './storage'

const ACTIVE_INTERVAL = 2000
const RETRY_INTERVAL = 4000

export class Generations {
  /** Newest first; null until the first answer. */
  batches = $state<GenerationBatch[] | null>(null)
  /** Pictures of the full batches, oldest first. */
  candidates = $state<GeneratedImage[] | null>(null)
  /** Pictures of the trial being looked at. */
  trial = $state<{ id: number; images: GeneratedImage[] } | null>(null)
  /** Why the lists could not be read; cleared by the next answer. */
  error = $state('')
  /** Candidates marked to be drawn again. */
  redraw = $state(new Set<number>())
  /** Batches asked to stop that are still finishing a picture. */
  stopping = $state(new Set<number>())

  private readonly storageKey: string
  private timer: ReturnType<typeof setTimeout> | undefined
  private open = false
  private clock = 0 // orders what was asked and what was answered
  private latestRefresh = 0
  private shownAt = 0
  private seenCandidates = ''
  private seenTrial = ''
  private trialId: number | null = null
  private local = new Map<number, LocalDecision>()
  private sending: Promise<unknown> = Promise.resolve()

  constructor(readonly projectId: number) {
    this.storageKey = `redraw:${projectId}`
    const saved = readStored(this.storageKey)
    if (Array.isArray(saved)) this.redraw = new Set(saved.filter((id) => typeof id === 'number'))
  }

  start() {
    this.open = true
    this.refresh()
  }

  close() {
    this.open = false
    clearTimeout(this.timer)
  }

  /** Read everything again now, and keep reading while something is active. */
  async refresh(all = false) {
    clearTimeout(this.timer)
    const askedAt = (this.latestRefresh = ++this.clock)
    try {
      const batches = await generationApi.list(this.projectId)
      const full = drawnSignature(batches.filter((b) => b.purpose === 'full'))
      const candidates =
        all || this.candidates === null || full !== this.seenCandidates
          ? await generationApi.candidates(this.projectId)
          : null
      const shown = batches.find((b) => b.id === this.trialId)
      const trialState = shown ? drawnSignature([shown]) : ''
      const trial = shown && trialState !== this.seenTrial ? await generationApi.get(shown.id) : null

      if (!this.open || askedAt < this.shownAt) return // closed, or a later question was answered first
      this.shownAt = askedAt
      this.batches = batches
      this.error = ''
      for (const id of this.stopping) if (!batches.some((b) => b.id === id && isActive(b))) this.stopping.delete(id)
      this.stopping = new Set(this.stopping)
      if (candidates) {
        this.candidates = withLocalDecisions(candidates, this.local, askedAt)
        this.seenCandidates = full
        for (const [id, own] of this.local) if (own.settledAt !== null && own.settledAt < askedAt) this.local.delete(id)
        this.keepRedraw([...this.redraw].filter((id) => candidates.some((image) => image.id === id)))
      }
      if (trial && trial.id === this.trialId) {
        this.trial = { id: trial.id, images: trial.images }
        this.seenTrial = trialState
      }
    } catch (error) {
      if (askedAt < this.shownAt) return
      this.error = String(error)
    }
    if (!this.open || askedAt !== this.latestRefresh) return // a later question goes on from here
    if (this.error) this.timer = setTimeout(() => this.refresh(), RETRY_INTERVAL)
    else if (this.batches?.some(isActive)) this.timer = setTimeout(() => this.refresh(), ACTIVE_INTERVAL)
  }

  /** Follow the pictures of this trial. */
  showTrial(id: number | null) {
    if (id === this.trialId) return
    this.trialId = id
    this.trial = null
    this.seenTrial = ''
    if (id !== null) this.refresh()
  }

  // --- Marking candidates: shown at once, sent in order ---

  markOf = (image: GeneratedImage): Mark => markOf(image, this.redraw)

  /** Resolves once the server has it; the error is the caller's to show. */
  async mark(image: GeneratedImage, mark: Mark) {
    const redraw = new Set(this.redraw)
    mark === 'redraw' ? redraw.add(image.id) : redraw.delete(image.id)
    this.keepRedraw([...redraw])
    const decision = mark === 'redraw' ? '' : mark
    if (decision !== image.decision) await this.decide(image.id, decision)
  }

  private async decide(id: number, decision: Decision) {
    const own: LocalDecision = { decision, settledAt: null }
    this.local.set(id, own)
    this.candidates = this.candidates?.map((image) => (image.id === id ? { ...image, decision } : image)) ?? null
    const sent = this.sending.then(() => generationApi.decide(this.projectId, [id], decision))
    this.sending = sent.catch(() => {})
    try {
      await sent
      own.settledAt = ++this.clock
    } catch (error) {
      if (this.local.get(id) === own) this.local.delete(id)
      this.refresh(true) // show what the server has
      throw error
    }
  }

  private keepRedraw(ids: number[]) {
    this.redraw = new Set(ids)
    writeStored(this.storageKey, ids)
  }

  /** Draw the marked pictures again, as one batch for each they came from. */
  async sendRedraw(ids: number[]) {
    await this.sending
    await generationApi.redraw(this.projectId, ids)
    this.keepRedraw([...this.redraw].filter((id) => !ids.includes(id)))
    await this.refresh(true)
  }

  /** Copy the kept pictures into the dataset. */
  async add() {
    await this.sending // what was just marked counts
    const result = await generationApi.add(this.projectId)
    await this.refresh(true)
    return result
  }

  // --- Batches ---

  async stop(batch: GenerationBatch) {
    this.stopping = new Set([...this.stopping, batch.id])
    try {
      await generationApi.stop(batch.id)
      await this.refresh()
    } catch (error) {
      this.stopping = new Set([...this.stopping].filter((id) => id !== batch.id))
      throw error
    }
  }

  async resume(batch: GenerationBatch) {
    await generationApi.resume(batch.id)
    await this.refresh()
  }

  async remove(batch: GenerationBatch) {
    await generationApi.remove(batch.id)
    await this.refresh(true)
  }
}
