import { t } from './i18n/index.svelte'

export interface Project {
  id: number
  name: string
  kind: 'character' | 'style' | 'concept'
  trigger: string
  notes: string
  created_at: string
  image_count?: number
  run_count?: number
  uncaptioned_count?: number
  active_runs?: number
  /** Batches of images being drawn or waiting to be. */
  active_generations?: number
  cover_image_id?: number | null
}

export interface DatasetImage {
  id: number
  project_id: number
  filename: string
  width: number
  height: number
  caption: string
}

export interface ImportResult {
  added: DatasetImage[]
  skipped_duplicates: number
  unreadable: string[]
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`/api${path}`, init)
  if (!response.ok) {
    const detail = await response.json().catch(() => null)
    const error = new Error(typeof detail?.detail === 'string' ? detail.detail : `${response.status} ${response.statusText}`)
    error.name = '' // so that String(error) is the message alone, ready to show
    throw Object.assign(error, { status: response.status })
  }
  return response.json()
}

/**
 * An error ready to show. `conflict` replaces the server's text for HTTP 409, which the server
 * sends when something is still training or being drawn: the client knows the situation and can say it in the
 * user's language.
 */
export function errorText(error: unknown, conflict?: string): string {
  if (conflict && (error as { status?: number })?.status === 409) return conflict
  return String(error)
}

function json(method: string, body: unknown): RequestInit {
  return { method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }
}

/** Files in groups small enough for one request (the server takes 1000), a caption with its image. */
export function uploadParts(files: File[], size = 500): File[][] {
  const byName = new Map<string, File[]>()
  for (const file of files) {
    const stem = file.name.replace(/\.[^.]*$/, '')
    byName.set(stem, [...(byName.get(stem) ?? []), file])
  }
  const parts: File[][] = []
  for (const together of byName.values()) {
    const last = parts.at(-1)
    if (last && last.length + together.length <= size) last.push(...together)
    else parts.push([...together])
  }
  return parts
}

export const api = {
  listProjects: () => request<Project[]>('/projects'),
  createProject: (body: Pick<Project, 'name' | 'kind' | 'trigger'>) => request<Project>('/projects', json('POST', body)),
  updateProject: (id: number, body: Partial<Project>) => request<Project>(`/projects/${id}`, json('PATCH', body)),
  deleteProject: (id: number) => request<{ ok: boolean }>(`/projects/${id}`, { method: 'DELETE' }),

  listImages: (projectId: number) => request<DatasetImage[]>(`/projects/${projectId}/images`),
  uploadImages: async (projectId: number, files: File[]) => {
    const all: ImportResult = { added: [], skipped_duplicates: 0, unreadable: [] }
    for (const part of uploadParts(files)) {
      const form = new FormData()
      for (const file of part) form.append('files', file)
      const result = await request<ImportResult>(`/projects/${projectId}/images`, { method: 'POST', body: form })
      all.added.push(...result.added)
      all.skipped_duplicates += result.skipped_duplicates
      all.unreadable.push(...result.unreadable)
    }
    return all
  },
  importFolder: (projectId: number, path: string) =>
    request<ImportResult>(`/projects/${projectId}/images/import`, json('POST', { path })),
  updateCaption: (imageId: number, caption: string) =>
    request<DatasetImage>(`/images/${imageId}`, json('PATCH', { caption })),
  deleteImages: (imageIds: number[]) => request<{ ok: boolean }>('/images/delete', json('POST', { image_ids: imageIds })),
  editTags: (body: {
    image_ids: number[]
    add?: string[]
    add_position?: 'start' | 'end'
    remove?: string[]
    replace?: Record<string, string>
  }) => request<DatasetImage[]>('/tags/edit', json('POST', body)),
}

export const thumbUrl = (imageId: number) => `/api/images/${imageId}/thumb`
export const fileUrl = (imageId: number) => `/api/images/${imageId}/file`

export const splitTags = (caption: string) =>
  caption
    .split(',')
    .map((t) => t.trim())
    .filter(Boolean)

// --- Training runs ---

export interface SamplePrompt {
  prompt: string
  negative_prompt: string
  width: number
  height: number
  steps: number
  cfg_scale: number
  seed: number
}

export type Architecture = 'sdxl' | 'anima'

/** TrainConfig without the dataset snapshot. Mirrors src/loracraft/trainer/config.py. */
export interface TrainSettings {
  /** Absent in runs made before Anima was supported: those are SDXL. */
  architecture?: Architecture
  /** SDXL: the checkpoint. Anima: the DiT. */
  base_model: string
  /** Anima: the Qwen3-0.6B text encoder. */
  text_encoder?: string | null
  /** SDXL: overrides the checkpoint's own (not offered in the UI). Anima: the Qwen-Image VAE. */
  vae?: string | null
  prediction_type: 'epsilon' | 'v_prediction'
  zero_terminal_snr: boolean
  output_name: string
  resolution: number
  repeats: number
  shuffle_caption: boolean
  keep_tokens: number
  caption_dropout_rate: number
  network_dim: number
  network_alpha: number
  epochs: number
  batch_size: number
  optimizer: 'adamw' | 'prodigy'
  unet_lr: number
  train_text_encoder: boolean
  text_encoder_lr: number
  lr_scheduler: 'constant' | 'constant_with_warmup' | 'cosine' | 'cosine_with_restarts' | 'linear'
  lr_warmup_steps: number
  /** Anima: how the noise levels of training are drawn. */
  timestep_sampling: 'sigmoid' | 'shift' | 'uniform'
  sigmoid_scale: number
  discrete_flow_shift: number
  /** SDXL. */
  min_snr_gamma: number | null
  noise_offset: number | null
  mixed_precision: 'no' | 'fp16' | 'bf16'
  seed: number
  save_every_n_epochs: number
  sample_every_n_epochs: number
  sample_prompts: SamplePrompt[]
}

/** What a new run starts from: the last run's settings, or what suits the project. */
export interface RunDraft {
  config: TrainSettings
  num_images: number
  total_steps: number
  /** What would stop the run from starting or make it go badly. */
  problems: string[]
}

export type RunStatus = 'queued' | 'running' | 'done' | 'stopped' | 'failed'

export interface Run {
  id: number
  project_id: number
  name: string
  status: RunStatus
  config: TrainSettings
  num_images: number
  notes: string
  rating: number
  best_checkpoint: string
  created_at: string
  started_at: string | null
  finished_at: string | null
  progress: {
    phase: string | null
    step: number
    total_steps: number | null
    steps_per_epoch: number | null
    epoch: number
    loss_avg: number | null
    seconds_per_step: number | null
    cache_done: number
    error: string | null
  }
  /** The run's folder on this machine: checkpoints/ and samples/ are in it. */
  directory: string
  checkpoints: string[]
  samples: string[]
  /** Ended early with its state saved: training can carry on from where it stopped. */
  resumable: boolean
  /** While queued: what has the GPU before it, in order. */
  ahead: QueuedJob[]
}

/** A training or a batch of images that is on the GPU, or gets it earlier. Possibly another project's. */
export interface QueuedJob {
  kind: 'training' | 'generation'
  id: number
  project_id: number
  project_name: string
  status: 'queued' | 'running'
}

export interface RunEvent {
  type: string
  time: number
  [key: string]: unknown
}

/** Whether the Python environment can train. `problem` says why not. */
export interface TrainerStatus {
  ready: boolean
  problem: 'missing' | 'no_gpu' | 'broken' | null
  torch_version: string
  /** What the trainer will run on: `mps` is Apple Silicon. */
  device: 'cuda' | 'mps' | null
  python: string
}

export interface ModelFile {
  path: string
  name: string
  size_gb: number
}

export interface BaseModel extends ModelFile {
  architecture: Architecture
  v_prediction: boolean
  zero_terminal_snr: boolean
}

export interface LoraFile extends ModelFile {
  architecture: Architecture
  /** What most of its training images were tagged with, if the file says so: the trigger word is among them. */
  tags: string[]
}

/** What the model folders hold: base models, the text encoders and VAEs Anima needs, and LoRAs. */
export interface ModelFiles {
  models: BaseModel[]
  text_encoders: ModelFile[]
  vaes: ModelFile[]
  loras: LoraFile[]
  missing_dirs: string[]
}

export interface Settings {
  model_dirs: string[]
  export_dir: string
  tagger_backend: 'local' | 'llm'
  tagger_local_model: string
  tagger_base_url: string
  tagger_api_key: string
  tagger_model: string
}

export const runApi = {
  list: (projectId: number) => request<Run[]>(`/projects/${projectId}/runs`),
  draft: (projectId: number) => request<RunDraft>(`/projects/${projectId}/runs/draft`),
  create: (projectId: number, name: string, config: TrainSettings) =>
    request<Run>(`/projects/${projectId}/runs`, json('POST', { name, config })),
  /** Events from byte `offset` of the run's log; ask again from `next`. */
  events: (runId: number, offset: number) =>
    request<{ status: RunStatus; events: RunEvent[]; next: number }>(`/runs/${runId}/events?offset=${offset}`),
  stop: (runId: number) => request<{ ok: boolean }>(`/runs/${runId}/stop`, { method: 'POST' }),
  resume: (runId: number) => request<Run>(`/runs/${runId}/resume`, { method: 'POST' }),
  update: (runId: number, body: Partial<Pick<Run, 'name' | 'notes' | 'rating' | 'best_checkpoint'>>) =>
    request<Run>(`/runs/${runId}`, json('PATCH', body)),
  remove: (runId: number) => request<{ ok: boolean }>(`/runs/${runId}`, { method: 'DELETE' }),
  exportCheckpoint: (runId: number, checkpoint: string) =>
    request<{ path: string }>(`/runs/${runId}/export`, json('POST', { checkpoint })),

  models: () => request<ModelFiles>('/models'),
  trainer: () => request<TrainerStatus>('/trainer'),
  getSettings: () => request<Settings>('/settings'),
  /** Saves the settings given and keeps the rest as they are. */
  saveSettings: (changes: Partial<Settings>) => request<Settings>('/settings', json('PATCH', changes)),
}

export const sampleUrl = (runId: number, name: string) => `/api/runs/${runId}/samples/${name}`

/** "e003_p01.png" -> { epoch: 3, prompt: 1 } */
export function parseSampleName(name: string) {
  const match = /^e(\d+)_p(\d+)\.png$/.exec(name)
  return match ? { epoch: Number(match[1]), prompt: Number(match[2]) } : null
}

/** "name-000004.safetensors" -> 4 */
export const checkpointEpoch = (name: string) => Number(/-(\d+)\.safetensors$/.exec(name)?.[1] ?? 0)

export function formatDuration(seconds: number) {
  if (!isFinite(seconds) || seconds < 0) return '—'
  const m = t().common
  if (seconds < 90) return m.seconds(Math.round(seconds))
  const minutes = Math.round(seconds / 60)
  if (minutes < 90) return m.minutes(minutes)
  return m.hoursMinutes(Math.floor(minutes / 60), minutes % 60)
}

// --- Auto-captioning ---

export interface TaggingProfile {
  goal: 'character' | 'style' | 'concept' | 'general'
  format: 'danbooru' | 'natural' | 'mixed'
  fixed_traits: string[]
  concept: string
  preferred_tags: string[]
  preferred_only: boolean
  banned_tags: string[]
  extra_instructions: string
  threshold: number
  skip_identity_tags: boolean
}

export interface TagIssue {
  tag: string
  kind: 'unknown' | 'corrected' | 'banned' | 'fixed_trait' | 'not_in_vocabulary'
  original?: string
}

export interface TagSuggestion {
  image_id: number
  caption: string
  groups: Record<string, string[]>
  issues: TagIssue[]
  model: string
  goal: string
}

export interface TaggingState {
  profile: TaggingProfile
  prompt: string
  configured: boolean
  local_models: { repo: string; size_gb: number }[]
  dictionary_size: number
  job: {
    total: number
    done: number
    running: boolean
    preparing: boolean
    download: number | null
    errors: { image_id: number; message: string }[]
  } | null
  suggestions: TagSuggestion[]
}

export const taggingApi = {
  get: (projectId: number) => request<TaggingState>(`/projects/${projectId}/tagging`),
  prompt: (profile: TaggingProfile) => request<{ prompt: string }>('/tagging/prompt', json('POST', profile)),
  run: (projectId: number, imageIds: number[], profile: TaggingProfile) =>
    request<unknown>(`/projects/${projectId}/tagging/run`, json('POST', { image_ids: imageIds, profile })),
  cancel: (projectId: number) => request<unknown>(`/projects/${projectId}/tagging/cancel`, { method: 'POST' }),
  accept: (imageIds: number[], captions: Record<number, string> = {}) =>
    request<DatasetImage[]>('/tagging/accept', json('POST', { image_ids: imageIds, captions })),
  discard: (imageIds: number[]) => request<unknown>('/tagging/discard', json('POST', { image_ids: imageIds })),
}

// --- Drawing a dataset with another model ---

/** The model to draw with. Mirrors LocalSource in src/loracraft/generator/config.py. */
export interface GenerationSource {
  kind: 'local'
  architecture: Architecture
  base_model: string
  vae: string | null
  text_encoder: string | null
  prediction_type: 'epsilon' | 'v_prediction'
  zero_terminal_snr: boolean
  /** On top of the model, for the same architecture. */
  loras: { path: string; weight: number }[]
}

export interface GenerationSampling {
  /** SDXL only; Anima has one of its own. */
  sampler: 'euler_a' | 'dpmpp_2m_karras' | 'euler'
  steps: number
  cfg_scale: number
}

export type ScenePreset = 'varied' | 'character'
export type SceneDirection = 'any' | 'everyday' | 'fantasy' | 'scifi' | 'nature'

/** What to draw. Mirrors GenerationIn in src/loracraft/server/generation.py. */
export interface GenerationRequest {
  /** trial: the same few images once per style, to compare; full: candidates for the dataset. */
  purpose: 'trial' | 'full'
  source: GenerationSource | null
  sampling: GenerationSampling
  styles: string[]
  negative: string
  /** null: what suits the kind of project. */
  preset: ScenePreset | null
  direction: SceneDirection
  count: number
  own_prompts: string[]
  images_per_prompt: number
  fixed_tags: string[]
  /** null: a new one. */
  seed: number | null
}

export type GenerationWarning =
  | 'subject_in_style'
  | 'single_character'
  | 'not_described'
  | 'subject_not_counted'
  | 'no_trigger'

export interface GenerationPreview {
  total: number
  seed: number
  warnings: GenerationWarning[]
  images: { style: string; content: string; prompt: string; caption: string; width: number; height: number; seed: number }[]
}

export interface GenerationBatch {
  id: number
  project_id: number
  purpose: 'trial' | 'full'
  status: RunStatus
  request: GenerationRequest
  created_at: string
  num_images: number
  num_drawn: number
  phase: 'loading_model' | 'drawing' | null
  /** May be null for a batch that failed: its process ended without saying why. */
  error: string | null
  seconds_per_image: number | null
  /** Only while it is running and has drawn something. */
  eta_seconds: number | null
  resumable: boolean
  ahead: QueuedJob[]
  directory: string
}

export type Decision = '' | 'kept' | 'discarded'

export interface GeneratedImage {
  id: number
  batch_id: number
  index: number
  style: string
  content: string
  /** Its caption in the dataset, but for the trigger word. */
  caption: string
  width: number
  height: number
  seed: number
  decision: Decision
  /** The dataset image it became. */
  image_id: number | null
  state: 'ready' | 'pending' | 'missing'
  error: string | null
}

export const generationApi = {
  /** What to start from; with `baseModel`, what suits that model. */
  draft: (projectId: number, baseModel = '') =>
    request<{ request: GenerationRequest; problems: string[] }>(
      `/projects/${projectId}/generations/draft?base_model=${encodeURIComponent(baseModel)}`,
    ),
  preview: (projectId: number, body: GenerationRequest) =>
    request<GenerationPreview>(`/projects/${projectId}/generations/preview`, json('POST', body)),
  create: (projectId: number, body: GenerationRequest) =>
    request<GenerationBatch>(`/projects/${projectId}/generations`, json('POST', body)),
  list: (projectId: number) => request<GenerationBatch[]>(`/projects/${projectId}/generations`),
  get: (batchId: number) => request<GenerationBatch & { images: GeneratedImage[] }>(`/generations/${batchId}`),
  stop: (batchId: number) => request<{ ok: boolean }>(`/generations/${batchId}/stop`, { method: 'POST' }),
  resume: (batchId: number) => request<GenerationBatch>(`/generations/${batchId}/resume`, { method: 'POST' }),
  remove: (batchId: number) => request<{ ok: boolean }>(`/generations/${batchId}`, { method: 'DELETE' }),
  /** The images of all the project's full batches, oldest first. */
  candidates: (projectId: number) => request<GeneratedImage[]>(`/projects/${projectId}/generations/images`),
  decide: (projectId: number, imageIds: number[], decision: Decision) =>
    request<{ ok: boolean }>(`/projects/${projectId}/generations/decide`, json('POST', { image_ids: imageIds, decision })),
  /** Copies the kept images into the dataset. */
  add: (projectId: number) =>
    request<{ added: DatasetImage[]; already_there: DatasetImage[] }>(`/projects/${projectId}/generations/add`, { method: 'POST' }),
  redraw: (projectId: number, imageIds: number[]) =>
    request<GenerationBatch[]>(`/projects/${projectId}/generations/redraw`, json('POST', { image_ids: imageIds })),
}

export const generatedThumbUrl = (id: number) => `/api/generated/${id}/thumb`
export const generatedFileUrl = (id: number) => `/api/generated/${id}/file`
