// Drawing a dataset with another model: the form behind the questions, and how the user moves
// through the candidates. No state and no texts here; see generations.svelte.ts and GeneratePanel.

import {
  splitTags,
  type Decision,
  type GeneratedImage,
  type GenerationBatch,
  type GenerationRequest,
  type GenerationSource,
  type GenerationWarning,
  type ModelFile,
  type ModelFiles,
  type Project,
  type QueuedJob,
} from './api'

/** The questions, in order: which look, what is in the pictures, which ones are good. */
export const GENERATE_STEPS = ['look', 'content', 'pick'] as const
export type GenerateStep = (typeof GENERATE_STEPS)[number]

export const DIRECTIONS = ['any', 'everyday', 'fantasy', 'scifi', 'nature'] as const
export const SAMPLERS = ['euler_a', 'dpmpp_2m_karras', 'euler'] as const
export const MAX_STYLES = 8
export const MAX_LORAS = 8
export const MAX_IMAGES = 1000 // of one batch, as on the server

// --- The form ---

/** A LoRA to draw with. It is kept, but not used, while a model of another architecture is chosen. */
export interface FormLora {
  path: string
  weight: number | null
  architecture: GenerationSource['architecture']
}

const lorasOf = (source: GenerationSource | null): FormLora[] =>
  (source?.loras ?? []).map((lora) => ({ ...lora, architecture: source!.architecture }))

/** The answers as they are typed: lists are text, and number fields may be empty for a moment. */
export interface GenerationForm {
  /** The model chosen; `source` is null while files it needs are missing. */
  model: string
  source: GenerationSource | null
  /** These count, not those in `source`. */
  loras: FormLora[]
  sampling: GenerationRequest['sampling']
  negative: string
  /** Looks to compare; the pictures are drawn with styles[chosen]. */
  styles: string[]
  chosen: number
  preset: GenerationRequest['preset']
  direction: GenerationRequest['direction']
  count: number | null
  ownPrompts: string // one per line
  imagesPerPrompt: number | null
  fixedTags: string // comma-separated
  /** Settles what is made up, so that what the page shows is what gets drawn. */
  seed: number
  /** What the server suggested, to tell it from what the user wrote. */
  suggested: { style: string; negative: string; sampling: GenerationRequest['sampling'] }
}

export const randomSeed = () => Math.floor(Math.random() * 2 ** 31)

export function formFrom(request: GenerationRequest, seed = randomSeed()): GenerationForm {
  return {
    model: request.source?.base_model ?? '',
    source: request.source,
    loras: lorasOf(request.source),
    sampling: request.sampling,
    negative: request.negative,
    styles: request.styles,
    chosen: 0,
    preset: request.preset,
    direction: request.direction,
    count: request.count,
    ownPrompts: request.own_prompts.join('\n'),
    imagesPerPrompt: request.images_per_prompt,
    fixedTags: request.fixed_tags.join(', '),
    seed,
    suggested: { style: request.styles[0], negative: request.negative, sampling: { ...request.sampling } },
  }
}

/** The form as it was left, over `fresh`: whatever is missing or not of the right type comes from there. */
export function restoreForm(saved: unknown, fresh: GenerationForm): GenerationForm {
  if (typeof saved !== 'object' || saved === null) return fresh
  const form = { ...fresh }
  for (const key of Object.keys(fresh) as (keyof GenerationForm)[]) {
    const value = (saved as Record<string, unknown>)[key]
    const nullable = key === 'source' || key === 'preset' || key === 'count' || key === 'imagesPerPrompt'
    const same = typeof value === typeof fresh[key] || (nullable && value === null)
    if (same && (value !== null || nullable)) (form as Record<string, unknown>)[key] = value
  }
  if (!Array.isArray(form.loras)) form.loras = fresh.loras
  if (!Array.isArray(form.styles) || !form.styles.length) form.styles = fresh.styles
  form.suggested = { ...fresh.suggested, ...form.suggested }
  form.chosen = clamp(form.chosen, 0, form.styles.length - 1, 0)
  return form
}

/**
 * Point the form at another model, in place, given the server's request for that model. The settings
 * follow the model, unless both models want the same ones: then changes to them stay. So does a style
 * or negative the user wrote; only a suggested one is swapped.
 */
export function followModel(form: GenerationForm, model: string, request: GenerationRequest) {
  const before = form.suggested
  form.model = model
  form.source = request.source
  if (!request.source) return // not usable yet: nothing is known to follow
  if (!sameSampling(before.sampling, request.sampling)) form.sampling = { ...request.sampling }
  form.styles = form.styles.map((style) => (!style.trim() || style === before.style ? request.styles[0] : style))
  if (!form.negative.trim() || form.negative === before.negative) form.negative = request.negative
  form.suggested = { style: request.styles[0], negative: request.negative, sampling: { ...request.sampling } }
}

/**
 * Point a form that was left earlier at its files as they are listed now: spelt as in the lists, and
 * with another text encoder and VAE if its own are gone. Without any, `source` becomes null.
 */
export function relocate(form: GenerationForm, found: Pick<ModelFiles, 'models' | 'text_encoders' | 'vaes' | 'loras'>) {
  const listed = (files: ModelFile[], path: string | null) => files.find((file) => samePath(file.path, path ?? ''))?.path
  form.model = listed(found.models, form.model) ?? form.model
  form.loras = form.loras.map((lora) => ({ ...lora, path: listed(found.loras, lora.path) ?? lora.path }))
  if (!form.source) return
  const source = { ...form.source, base_model: listed(found.models, form.source.base_model) ?? form.source.base_model }
  if (source.architecture === 'anima') {
    source.text_encoder = listed(found.text_encoders, source.text_encoder) ?? found.text_encoders[0]?.path ?? null
    source.vae = listed(found.vaes, source.vae) ?? found.vaes[0]?.path ?? null
  }
  form.source = source.architecture === 'anima' && !(source.text_encoder && source.vae) ? null : source
}

const sameSampling = (a: GenerationRequest['sampling'], b: GenerationRequest['sampling']) =>
  a.steps === b.steps && a.cfg_scale === b.cfg_scale && a.sampler === b.sampler

const clamp = (value: number | null, min: number, max: number, otherwise: number) =>
  typeof value === 'number' && Number.isFinite(value) ? Math.min(max, Math.max(min, Math.round(value))) : otherwise

/** As the server tidies a prompt: one line, no instructions to the WebUI, no stray commas. */
export const tidy = (text: string) =>
  text
    .replace(/<(?:lora|lyco|hypernet):[^<>]*>|\bBREAK\b/g, ',')
    .split(/\s+/)
    .join(' ')
    .replace(/,(?:\s*,)+/g, ',')
    .replace(/^[, ]+|[, ]+$/g, '')

export const ownPromptList = (form: GenerationForm) => form.ownPrompts.split('\n').map(tidy).filter(Boolean)

/** How many pictures the form asks for. */
export const plannedImages = (form: GenerationForm) =>
  clamp(form.count, 0, MAX_IMAGES, 0) + ownPromptList(form).length * clamp(form.imagesPerPrompt, 1, 100, 1)

export function fullRequest(form: GenerationForm): GenerationRequest {
  return {
    purpose: 'full',
    source: form.source && {
      ...form.source,
      loras: form.loras
        .filter((lora) => lora.architecture === form.source!.architecture)
        .map(({ path, weight }) => ({ path, weight: Math.min(2, Math.max(-2, weight ?? 1)) })),
    },
    sampling: {
      sampler: form.sampling.sampler,
      steps: clamp(form.sampling.steps, 1, 150, form.suggested.sampling.steps),
      cfg_scale: Math.min(30, Math.max(1, form.sampling.cfg_scale || form.suggested.sampling.cfg_scale)),
    },
    styles: [form.styles[form.chosen] ?? ''],
    negative: form.negative,
    preset: form.preset,
    direction: form.direction,
    count: clamp(form.count, 0, MAX_IMAGES, 0),
    own_prompts: ownPromptList(form),
    images_per_prompt: clamp(form.imagesPerPrompt, 1, 100, 1),
    fixed_tags: splitTags(form.fixedTags.replaceAll('\n', ',')),
    seed: form.seed,
  }
}

export const TRIAL_CONTENTS = 3
// The same contents and seeds in every trial, so that one can be compared with the one before. For a
// style, unless a setting was asked for, this seed makes up an upper body, a scenery with nobody in it
// and a full body (test_scenes.py checks that).
const TRIAL_SEED = 2

/** The looks a trial compares: each once, and an empty one only if there is no other. */
export function trialStyles(form: GenerationForm): string[] {
  const written = [...new Set(form.styles.map(tidy))].filter(Boolean)
  return written.length ? written : ['']
}

/** The same few pictures in each look: what the user wrote first, made-up ones for the rest. */
export function trialRequest(form: GenerationForm): GenerationRequest {
  const full = fullRequest(form)
  const own = full.own_prompts.slice(0, TRIAL_CONTENTS)
  return {
    ...full,
    purpose: 'trial',
    styles: trialStyles(form),
    // A character nobody has described yet would only be an anonymous one, three times.
    preset: full.fixed_tags.length ? full.preset : 'varied',
    own_prompts: own,
    images_per_prompt: 1,
    count: TRIAL_CONTENTS - own.length,
    seed: TRIAL_SEED,
  }
}

/** A Windows path in one spelling: programs that use the API may write `c:/loras/a` for `C:\\loras\\a`. */
const pathKey = (path: string) => path.replaceAll('\\', '/').toLowerCase()
export const samePath = (a: string | undefined, b: string | undefined) => !!a && !!b && pathKey(a) === pathKey(b)

const sameLoras = (a: GenerationSource | null, b: GenerationSource | null) => {
  const key = (source: GenerationSource | null) => (source?.loras ?? []).map((l) => `${pathKey(l.path)}:${l.weight}`).join('|')
  return key(a) === key(b)
}

/** Whether this trial already shows every look in the form, drawn as the form would draw it now. */
export function trialCovers(trial: GenerationRequest, form: GenerationForm): boolean {
  const now = trialRequest(form)
  return (
    samePath(trial.source?.base_model, now.source?.base_model) &&
    sameLoras(trial.source, now.source) &&
    sameSampling(trial.sampling, now.sampling) &&
    tidy(trial.negative) === tidy(now.negative) &&
    now.styles.every((style) => trial.styles.includes(style))
  )
}

/** Draw with a look seen in a trial, and with the model and settings it was drawn with, in place. */
export function useTrialStyle(form: GenerationForm, trial: GenerationRequest, style: string) {
  if (trial.source) {
    form.source = trial.source
    form.model = trial.source.base_model
    const { architecture } = trial.source
    form.loras = [...form.loras.filter((lora) => lora.architecture !== architecture), ...lorasOf(trial.source)]
  }
  form.sampling = trial.sampling
  form.negative = trial.negative
  const at = form.styles.findIndex((s) => tidy(s) === style)
  if (at >= 0) {
    form.chosen = at
  } else {
    if (form.styles.length < MAX_STYLES) form.styles = [...form.styles, style]
    else form.styles[MAX_STYLES - 1] = style
    form.chosen = form.styles.length - 1
  }
}

export function removeStyle(form: GenerationForm, index: number) {
  form.styles.splice(index, 1)
  if (form.chosen > index || form.chosen >= form.styles.length) form.chosen--
}

/** What to say about the look, and what about the contents. */
export const TRAIT_WARNINGS: GenerationWarning[] = ['single_character', 'not_described', 'subject_not_counted']

/** Where the answers about who is in the pictures differ by what the LoRA is to learn. */
export const asksForTraits = (kind: Project['kind'], form: GenerationForm) =>
  kind !== 'style' || form.preset === 'character' || !!form.fixedTags.trim()

/** The parts of a prompt, each with whether the caption leaves it out: that is what the trigger word learns. */
export function promptParts(prompt: string, caption: string): { text: string; leftOut: boolean }[] {
  const plain = (part: string) =>
    part
      .replace(/:\s*[\d.]+\s*(?=[)\]])/g, '') // a weight
      .replace(/(\\)?[()[\]]/g, (bracket, escaped) => (escaped ? bracket[1] : ''))
      .replaceAll('_', ' ')
      .trim()
      .toLowerCase()
  const tags = new Set(splitTags(caption).map((tag) => tag.replaceAll('_', ' ').toLowerCase()))
  const apart = prompt.replace(/(?<!\\)([)\]])(?=[([])/g, '$1, ') // `(a)(b)` are two, as on the server
  return splitTags(apart).map((text) => ({ text, leftOut: !tags.has(plain(text)) }))
}

// --- Batches ---

export const isActive = (batch: GenerationBatch) => batch.status === 'queued' || batch.status === 'running'

/** The batch being drawn, or else the next one in the queue. `batches` is newest first. */
export const currentBatch = (batches: GenerationBatch[]) =>
  batches.find((b) => b.status === 'running') ?? batches.filter((b) => b.status === 'queued').at(-1) ?? null

export type Stage = 'queued' | 'starting' | 'loading' | 'drawing'
export function stageOf(batch: GenerationBatch): Stage {
  if (batch.status === 'queued') return 'queued'
  return batch.phase === 'loading_model' ? 'loading' : batch.phase === 'drawing' ? 'drawing' : 'starting'
}

/** Changes whenever pictures of these batches were drawn or stopped being expected. */
export const drawnSignature = (batches: GenerationBatch[]) =>
  batches.map((b) => `${b.id}:${b.status}:${b.num_drawn}`).join(' ')

/** Seconds that `images` will take, going by the last batch drawn with the same model; null if none was. */
export function estimateSeconds(batches: GenerationBatch[], model: string, images: number): number | null {
  const known = batches.find((b) => b.seconds_per_image !== null && samePath(b.request.source?.base_model, model))
  return known ? known.seconds_per_image! * images : null
}

/** What a queued job waits for: the first thing in front of it, and how many more there are. */
export function waitingFor(ahead: QueuedJob[], projectId: number) {
  const [first, ...rest] = ahead
  if (!first) return null
  return { kind: first.kind, project: first.project_id === projectId ? null : first.project_name, more: rest.length }
}

// --- Candidates ---

/** 'redraw' is a wish kept in the browser until it is sent, as one batch: each one loads the model again. */
export type Mark = Decision | 'redraw'

export const canMark = (image: GeneratedImage) => image.state === 'ready' && image.image_id === null

export function markOf(image: GeneratedImage, redraw: ReadonlySet<number>): Mark {
  return image.decision === '' && canMark(image) && redraw.has(image.id) ? 'redraw' : image.decision
}

/** A decision made here: `settledAt` is when the server had it, null until then. */
export interface LocalDecision {
  decision: Decision
  settledAt: number | null
}

/** A list read from the server at `askedAt`, with the decisions it may have missed put back in. */
export function withLocalDecisions(
  images: GeneratedImage[],
  local: ReadonlyMap<number, LocalDecision>,
  askedAt: number,
): GeneratedImage[] {
  return images.map((image) => {
    const own = local.get(image.id)
    const missed = own && (own.settledAt === null || own.settledAt > askedAt)
    return missed && image.image_id === null ? { ...image, decision: own.decision } : image
  })
}

/** How many candidates there are of each sort. `kept` are those that adding would copy. */
export function tally(images: GeneratedImage[], redraw: ReadonlySet<number>) {
  const counts = { all: 0, undecided: 0, kept: 0, discarded: 0, redraw: 0, added: 0 }
  for (const image of images) {
    if (image.state !== 'ready') continue
    counts.all++
    if (image.image_id !== null) counts.added++
    else counts[markOf(image, redraw) || 'undecided']++
  }
  return counts
}

export const FILTERS = ['all', 'undecided', 'kept', 'discarded'] as const
export type Filter = (typeof FILTERS)[number]

export function matchesFilter(image: GeneratedImage, filter: Filter, redraw: ReadonlySet<number>): boolean {
  if (filter === 'all') return true
  if (filter === 'kept') return image.image_id !== null || image.decision === 'kept'
  if (image.image_id !== null) return false
  return (markOf(image, redraw) || 'undecided') === filter
}

/** Where to go once `current` is decided: the next picture without a decision, else stay. */
export function nextUndecided(images: GeneratedImage[], current: number, redraw: ReadonlySet<number>): number {
  const from = images.findIndex((image) => image.id === current)
  const next = images.slice(from + 1).find((image) => canMark(image) && markOf(image, redraw) === '')
  return next?.id ?? current
}

/** What a key does to the picture in hand. */
export function markForKey(key: string): Mark | null {
  const marks: Record<string, Mark> = { k: 'kept', x: 'discarded', r: 'redraw', u: '' }
  return marks[key.toLowerCase()] ?? null
}

export interface Box {
  left: number
  top: number
  width: number
}

/** The index an arrow key leads to in pictures laid out in rows of different widths. */
export function moveInRows(boxes: Box[], index: number, key: string): number {
  if (index < 0) return boxes.length ? 0 : -1
  if (key === 'ArrowLeft') return Math.max(0, index - 1)
  if (key === 'ArrowRight') return Math.min(boxes.length - 1, index + 1)
  const from = boxes[index]
  const down = key === 'ArrowDown'
  const beyond = boxes.map((box, i) => ({ box, i })).filter(({ box }) => (down ? box.top > from.top + 1 : box.top < from.top - 1))
  if (!beyond.length) return index
  const row = (down ? Math.min : Math.max)(...beyond.map(({ box }) => box.top))
  const centre = (box: Box) => box.left + box.width / 2
  return beyond
    .filter(({ box }) => Math.abs(box.top - row) <= 1)
    .reduce((best, one) => (Math.abs(centre(one.box) - centre(from)) < Math.abs(centre(best.box) - centre(from)) ? one : best)).i
}
