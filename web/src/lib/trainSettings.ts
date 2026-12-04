import { splitTags, type Architecture, type BaseModel, type DatasetImage, type Project, type TrainSettings } from './api'

// How previews are rendered, by the kind of model: each as its makers recommend. Anima's turbo
// (distilled) model wants few steps and no CFG; it cannot be told from the base model by its
// contents, only by its name.
const ANIMA_NEGATIVE = 'worst quality, low quality, score_1, score_2, score_3, blurry, jpeg artifacts, sepia'
export const SAMPLING = {
  sdxl: { steps: 24, cfg_scale: 6, negative: 'worst quality, low quality, lowres, bad anatomy' },
  anima: { steps: 30, cfg_scale: 4, negative: ANIMA_NEGATIVE },
  animaTurbo: { steps: 8, cfg_scale: 1, negative: ANIMA_NEGATIVE },
} as const
export type Sampling = keyof typeof SAMPLING

export function samplingFor(architecture: string | undefined, modelPath: string): Sampling {
  if (architecture !== 'anima') return 'sdxl'
  return /turbo/i.test(modelPath.split(/[\\/]/).pop() ?? '') ? 'animaTurbo' : 'anima'
}
export const SIZES = [
  { shape: 'portrait', width: 832, height: 1216 },
  { shape: 'square', width: 1024, height: 1024 },
  { shape: 'landscape', width: 1216, height: 832 },
] as const
// How much the LoRA can hold. Alpha follows at half the rank.
export const CAPACITIES = [8, 16, 32] as const
// Loss settings each family starts from; the other family's are reset to these on switching.
export const FAMILY_DEFAULTS = {
  sdxl: { min_snr_gamma: 5, noise_offset: null },
  anima: { timestep_sampling: 'sigmoid', sigmoid_scale: 1, discrete_flow_shift: 1 },
} as const satisfies Record<Architecture, Partial<TrainSettings>>
export const TIMESTEPS = ['sigmoid', 'shift', 'uniform'] as const
export const SCHEDULERS = ['cosine', 'constant', 'constant_with_warmup', 'cosine_with_restarts', 'linear'] as const
// Rough number of steps that usually works at batch size 1, by what is being taught.
export const TARGET_STEPS = { character: 1600, style: 2400, concept: 2000 }
export const ROUNDS = 10 // each round saves a LoRA and renders previews; ten gives enough to choose from

// Shuffling suits tag lists. On sentences it would scramble the clauses between commas.
export function captionsAreSentences(images: DatasetImage[]): boolean {
  const pieces = images.flatMap((image) => splitTags(image.caption))
  const long = pieces.filter((piece) => piece.split(/\s+/).length > 4).length
  return pieces.length > 0 && long / pieces.length > 0.3
}

/** The last run's settings when there is one (a plain object, not reactive state), else a start that suits the project. */
export function initialSettings(project: Project, images: DatasetImage[], lastConfig: TrainSettings | null): TrainSettings {
  if (lastConfig) {
    const inherited = structuredClone(lastConfig)
    return { architecture: 'sdxl', text_encoder: null, vae: null, ...FAMILY_DEFAULTS.anima, ...inherited }
  }

  const lead = project.trigger ? `${project.trigger}, ` : ''
  const prompts =
    project.kind === 'style'
      ? [`${lead}1girl, solo, upper body, looking at viewer`, `${lead}scenery, outdoors, no humans`]
      : [`${lead}solo, upper body, looking at viewer, simple background`, `${lead}solo, full body, standing, outdoors`]
  const dim = project.kind === 'style' ? 32 : 16
  // Small datasets repeat each image within a round, so that ten rounds add up to the target.
  const repeats = Math.max(1, Math.round(TARGET_STEPS[project.kind] / (ROUNDS * Math.max(1, images.length))))
  return {
    architecture: 'sdxl',
    base_model: '',
    text_encoder: null,
    vae: null,
    prediction_type: 'epsilon',
    zero_terminal_snr: false,
    output_name: project.name.replace(/[^\p{L}\p{N}_-]+/gu, '_') || 'lora',
    resolution: 1024,
    repeats,
    shuffle_caption: !captionsAreSentences(images),
    keep_tokens: project.trigger ? 1 : 0,
    caption_dropout_rate: 0,
    network_dim: dim,
    network_alpha: dim / 2,
    epochs: ROUNDS,
    batch_size: 1,
    optimizer: 'adamw',
    unet_lr: 1e-4,
    train_text_encoder: false,
    text_encoder_lr: 5e-5,
    lr_scheduler: 'cosine',
    lr_warmup_steps: 0,
    ...FAMILY_DEFAULTS.sdxl,
    ...FAMILY_DEFAULTS.anima,
    mixed_precision: 'fp16',
    seed: 42,
    save_every_n_epochs: 1,
    sample_every_n_epochs: 1,
    sample_prompts: prompts.map((prompt, i) => ({
      prompt,
      negative_prompt: SAMPLING.sdxl.negative,
      width: SIZES[0].width,
      height: SIZES[0].height,
      steps: SAMPLING.sdxl.steps,
      cfg_scale: SAMPLING.sdxl.cfg_scale,
      seed: 1000 + i,
    })),
  }
}

/**
 * Point the settings at another base model, in place. When the family changes, the other
 * family's settings go back to their defaults and previews follow the new kind of model. Anima's
 * text encoder and VAE are left to the caller, which knows which files there are.
 */
export function switchModel(settings: TrainSettings, path: string, model: BaseModel | undefined) {
  const before = samplingFor(settings.architecture, settings.base_model)
  settings.base_model = path
  if (!model) return
  if (model.architecture !== settings.architecture) Object.assign(settings, FAMILY_DEFAULTS[model.architecture])
  settings.architecture = model.architecture
  if (model.architecture === 'anima') {
    settings.prediction_type = 'epsilon'
    settings.zero_terminal_snr = false
    settings.train_text_encoder = false
  } else {
    settings.prediction_type = model.v_prediction ? 'v_prediction' : 'epsilon'
    settings.zero_terminal_snr = model.zero_terminal_snr
    settings.text_encoder = null
    settings.vae = null
  }
  const after = samplingFor(settings.architecture, path)
  if (after !== before) {
    // Previews made the way the new kind of model is meant to be used. A negative prompt the
    // user wrote stays; only the previous default is swapped for the new one.
    for (const p of settings.sample_prompts) {
      p.steps = SAMPLING[after].steps
      p.cfg_scale = SAMPLING[after].cfg_scale
      if (!p.negative_prompt.trim() || p.negative_prompt === SAMPLING[before].negative)
        p.negative_prompt = SAMPLING[after].negative
    }
  }
}
