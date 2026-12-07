import type { Architecture, BaseModel, TrainSettings } from './api'

// A new run's settings come from the server (src/loracraft/server/drafts.py); changing the model in
// the form happens here, by the same rules as `switch_model` there: keep the two in step.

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
